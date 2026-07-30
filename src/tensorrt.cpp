#include "tensorrt.h"
#include "cuda_check.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace depthify {

namespace {

constexpr const char* kInput = "image";
constexpr const char* kOutput = "depth";

std::filesystem::path
cachePath(const EngineKey& key)
{
    const char* base = std::getenv("LOCALAPPDATA");
    if (!base)
        return {};

    char name[256];
    std::snprintf(name, sizeof(name), "%s_%dx%d_p%d.engine",
                  key.modelId, key.width, key.height, int(key.precision));
    return std::filesystem::path(base) / "depthify" / "engines" / name;
}

std::vector<uint8_t>
readPlan(const std::filesystem::path& p)
{
    std::error_code ec;
    if (p.empty() || !std::filesystem::exists(p, ec))
        return {};

    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f)
        return {};
    const size_t n = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(n));
    return buf;
}

void
writePlan(const std::filesystem::path& p, const void* data, size_t bytes)
{
    if (p.empty())
        return;

    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);

    // a torn engine file must never be loadable, so publish it atomically
    const std::filesystem::path tmp = p.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f)
            return;
        f.write(static_cast<const char*>(data), std::streamsize(bytes));
        if (!f)
            return;
    }
    std::filesystem::rename(tmp, p, ec);
}

size_t
volume(const nvinfer1::Dims& d)
{
    size_t n = 1;
    for (int i = 0; i < d.nbDims; ++i)
        n *= size_t(d.d[i] < 0 ? 0 : d.d[i]);
    return n;
}

}

class TrtLogger : public nvinfer1::ILogger
{
public:
    void log(Severity s, const char* msg) noexcept override
    {
        if (s > Severity::kWARNING)
            return;
        if (myLines.size() >= 64)
            myLines.erase(myLines.begin());
        myLines.emplace_back(msg);
    }

    std::vector<std::string> myLines;
};

TensorRTBackend::TensorRTBackend() :
    myLogger(std::make_unique<TrtLogger>())
{
}

TensorRTBackend::~TensorRTBackend()
{
    release();
}

const std::vector<std::string>&
TensorRTBackend::log() const
{
    return myLogger->myLines;
}

void
TensorRTBackend::release()
{
    delete myContext;
    delete myEngine;
    delete myRuntime;
    myContext = nullptr;
    myEngine = nullptr;
    myRuntime = nullptr;

    if (myInput)
        cudaFree(myInput);
    if (myOutput)
        cudaFree(myOutput);
    myInput = nullptr;
    myOutput = nullptr;

    if (myStart)
        cudaEventDestroy(myStart);
    if (myStop)
        cudaEventDestroy(myStop);
    myStart = nullptr;
    myStop = nullptr;
    myRecorded = false;
}

bool
TensorRTBackend::load(const uint8_t* onnx, size_t bytes)
{
    myOnnx = onnx;
    myOnnxBytes = bytes;
    return onnx && bytes;
}

bool
TensorRTBackend::buildOrLoadEngine(const EngineKey& key)
{
    release();

    myRuntime = nvinfer1::createInferRuntime(*myLogger);

    const std::filesystem::path cache = cachePath(key);
    const std::vector<uint8_t> cached = readPlan(cache);
    if (!cached.empty())
    {
        myEngine = myRuntime->deserializeCudaEngine(cached.data(), cached.size());
        if (myEngine)
            return finishEngine(key);
        // a driver update invalidates engines, so fall through and rebuild silently
    }

    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(*myLogger));
    if (!builder)
    {
        myError = "Could not create the TensorRT builder.";
        return false;
    }

    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, *myLogger));

    if (!parser->parse(myOnnx, myOnnxBytes))
    {
        myError = "The embedded model could not be parsed by TensorRT.";
        return false;
    }

    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    config->setBuilderOptimizationLevel(5);
    if (key.precision == Precision::FP16)
        config->setFlag(nvinfer1::BuilderFlag::kFP16);

    auto plan = std::unique_ptr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan)
    {
        myError = "TensorRT could not build an engine for this model.";
        return false;
    }

    myEngine = myRuntime->deserializeCudaEngine(plan->data(), plan->size());
    if (!myEngine)
    {
        myError = "The built engine could not be deserialized.";
        return false;
    }

    writePlan(cache, plan->data(), plan->size());
    return finishEngine(key);
}

bool
TensorRTBackend::finishEngine(const EngineKey& key)
{
    const nvinfer1::Dims in = myEngine->getTensorShape(kInput);
    const nvinfer1::Dims out = myEngine->getTensorShape(kOutput);
    if (in.nbDims != 4 || in.d[2] != key.height || in.d[3] != key.width)
    {
        myError = "The embedded model does not match the requested resolution.";
        return false;
    }

    myContext = myEngine->createExecutionContext();
    myInputCount = volume(in);
    myOutputCount = volume(out);

    CudaStatus st;
    CUDA_CHECK(st, cudaMalloc(&myInput, myInputCount * sizeof(float)));
    CUDA_CHECK(st, cudaMalloc(&myOutput, myOutputCount * sizeof(float)));
    CUDA_CHECK(st, cudaEventCreate(&myStart));
    CUDA_CHECK(st, cudaEventCreate(&myStop));
    if (!st.ok())
    {
        myError = "Could not allocate device memory for the model.";
        return false;
    }

    myContext->setTensorAddress(kInput, myInput);
    myContext->setTensorAddress(kOutput, myOutput);
    myError.clear();
    return true;
}

bool
TensorRTBackend::enqueue(cudaStream_t stream)
{
    // a never-recorded event reports complete, so guard before asking for its elapsed time
    if (myRecorded && cudaEventQuery(myStop) == cudaSuccess)
        cudaEventElapsedTime(&myInferenceMs, myStart, myStop);

    CudaStatus st;
    CUDA_CHECK(st, cudaEventRecord(myStart, stream));
    const bool ok = myContext->enqueueV3(stream);
    CUDA_CHECK(st, cudaEventRecord(myStop, stream));
    myRecorded = true;

    if (!ok)
        myError = "TensorRT refused to enqueue the inference.";
    else if (!st.ok())
        myError = cudaGetErrorString(st.code);

    return ok && st.ok();
}

}
