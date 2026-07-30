#include "tensorrt.h"
#include "cuda_check.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>

namespace depthify {

namespace {

constexpr const char* kInput = "image";
constexpr const char* kOutput = "depth";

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

    myRuntime = nvinfer1::createInferRuntime(*myLogger);
    myEngine = myRuntime->deserializeCudaEngine(plan->data(), plan->size());
    if (!myEngine)
    {
        myError = "The built engine could not be deserialized.";
        return false;
    }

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
    if (myStop && cudaEventQuery(myStop) == cudaSuccess)
        cudaEventElapsedTime(&myInferenceMs, myStart, myStop);

    cudaEventRecord(myStart, stream);
    const bool ok = myContext->enqueueV3(stream);
    cudaEventRecord(myStop, stream);

    if (!ok)
        myError = "TensorRT refused to enqueue the inference.";
    return ok;
}

}
