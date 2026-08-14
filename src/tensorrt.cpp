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
cacheDir()
{
    const char* base = std::getenv("LOCALAPPDATA");
    if (!base)
        return {};
    return std::filesystem::path(base) / "depthify" / "engines";
}

// engines are invalidated by driver, tensorrt and device changes, so every one of those
// belongs in the file name rather than in a hash nobody can read
std::string
cacheName(const EngineKey& key)
{
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    int driver = 0;
    cudaDriverGetVersion(&driver);

    std::string device = prop.name;
    for (char& c : device)
        if (!isalnum(static_cast<unsigned char>(c)))
            c = '-';

    char name[512];
    std::snprintf(name, sizeof(name), "%s_%dx%d_p%d_trt%d_cuda%d_sm%d%d_drv%d_%s.engine",
                  key.modelId, key.width, key.height, int(key.precision),
                  getInferLibVersion(), CUDART_VERSION, prop.major, prop.minor, driver,
                  device.c_str());
    return name;
}

std::vector<uint8_t>
readFile(const std::filesystem::path& p)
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
writeFile(const std::filesystem::path& p, const void* data, size_t bytes)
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

}

class TrtLogger : public nvinfer1::ILogger
{
public:
    void log(Severity s, const char* msg) noexcept override
    {
        if (s > Severity::kWARNING)
            return;

        std::lock_guard<std::mutex> guard(myLock);
        if (myLines.size() >= 64)
            myLines.erase(myLines.begin());
        myLines.emplace_back(msg);
    }

    std::mutex myLock;
    std::vector<std::string> myLines;
};

TensorRTBackend::TensorRTBackend() :
    myLogger(std::make_unique<TrtLogger>())
{
}

TensorRTBackend::~TensorRTBackend()
{
    join();
    release();
}

const std::vector<std::string>&
TensorRTBackend::log() const
{
    return myLogger->myLines;
}

void
TensorRTBackend::join()
{
    if (myWorker.joinable())
        myWorker.join();
}

void
TensorRTBackend::release()
{
    for (Slot& s : mySlots)
    {
        delete s.context;
        s.context = nullptr;

        if (s.input)
            cudaFree(s.input);
        if (s.output)
            cudaFree(s.output);
        s.input = nullptr;
        s.output = nullptr;

        if (s.start)
            cudaEventDestroy(s.start);
        if (s.stop)
            cudaEventDestroy(s.stop);
        s.start = nullptr;
        s.stop = nullptr;
        s.recorded = false;
    }

    delete myEngine;
    delete myRuntime;
    myEngine = nullptr;
    myRuntime = nullptr;
    myDeviceBytes = 0;
}

bool
TensorRTBackend::load(const uint8_t* onnx, size_t bytes)
{
    myOnnx = onnx;
    myOnnxBytes = bytes;
    return onnx && bytes;
}

std::vector<uint8_t>
TensorRTBackend::buildPlan(const EngineKey& key)
{
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(*myLogger));
    if (!builder)
        return {};

    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, *myLogger));

    if (!parser->parse(myOnnx, myOnnxBytes))
        return {};

    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    // Level 3 builds in a fraction of the level-5 time for near-identical inference
    // speed, and capping the workspace stops the builder from claiming every free byte
    // of VRAM — unbounded, a first build on a laptop pages the whole desktop out and
    // the machine appears frozen for minutes.
    config->setBuilderOptimizationLevel(3);
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 2ull << 30);
    if (key.precision == Precision::FP16)
        config->setFlag(nvinfer1::BuilderFlag::kFP16);

    const std::filesystem::path timingPath = cacheDir() / "timing.cache";
    const std::vector<uint8_t> seed = readFile(timingPath);
    auto timing = std::unique_ptr<nvinfer1::ITimingCache>(
        config->createTimingCache(seed.empty() ? nullptr : seed.data(), seed.size()));
    if (timing)
        config->setTimingCache(*timing, false);

    auto plan = std::unique_ptr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan)
        return {};

    if (timing)
    {
        auto blob = std::unique_ptr<nvinfer1::IHostMemory>(timing->serialize());
        if (blob)
            writeFile(timingPath, blob->data(), blob->size());
    }

    const uint8_t* bytes = static_cast<const uint8_t*>(plan->data());
    return std::vector<uint8_t>(bytes, bytes + plan->size());
}

void
TensorRTBackend::buildOrLoadEngine(const EngineKey& key)
{
    join();
    release();

    myPending = key;
    myPendingId = key.modelId;
    myPending.modelId = myPendingId.c_str();
    myError.clear();
    myFailed = false;

    const std::filesystem::path path = cacheDir() / cacheName(myPending);
    std::vector<uint8_t> cached = readFile(path);
    if (!cached.empty())
    {
        std::lock_guard<std::mutex> guard(myPlanLock);
        myPlan = std::move(cached);
        return;
    }

    myBuilding = true;
    myWorker = std::thread([this, path]() {
        std::vector<uint8_t> plan = buildPlan(myPending);
        if (!plan.empty())
            writeFile(path, plan.data(), plan.size());
        else
            myFailed = true;
        {
            std::lock_guard<std::mutex> guard(myPlanLock);
            myPlan = std::move(plan);
        }
        // must drop last: publish() treats a clear flag as permission to take the plan
        myBuilding = false;
    });
}

bool
TensorRTBackend::publish()
{
    if (myBuilding)
        return false;

    join();

    std::vector<uint8_t> plan;
    {
        std::lock_guard<std::mutex> guard(myPlanLock);
        if (myPlan.empty())
            return false;
        plan = std::move(myPlan);
        myPlan.clear();
    }

    myRuntime = nvinfer1::createInferRuntime(*myLogger);
    myEngine = myRuntime->deserializeCudaEngine(plan.data(), plan.size());
    if (!myEngine)
    {
        myError = "The engine could not be deserialized.";
        return false;
    }

    const nvinfer1::Dims in = myEngine->getTensorShape(kInput);
    const nvinfer1::Dims out = myEngine->getTensorShape(kOutput);
    if (in.nbDims != 4 || in.d[2] != myPending.height || in.d[3] != myPending.width)
    {
        myError = "The embedded model does not match the requested resolution.";
        release();
        return false;
    }

    size_t inCount = 1;
    for (int i = 0; i < in.nbDims; ++i)
        inCount *= size_t(in.d[i]);
    size_t outCount = 1;
    for (int i = 0; i < out.nbDims; ++i)
        outCount *= size_t(out.d[i]);

    CudaStatus st;
    for (Slot& s : mySlots)
    {
        s.context = myEngine->createExecutionContext();
        CUDA_CHECK(st, cudaMalloc(&s.input, inCount * sizeof(float)));
        CUDA_CHECK(st, cudaMalloc(&s.output, outCount * sizeof(float)));
        CUDA_CHECK(st, cudaEventCreate(&s.start));
        CUDA_CHECK(st, cudaEventCreate(&s.stop));
        if (!s.context || !st.ok())
        {
            myError = "Could not allocate device memory for the model.";
            release();
            return false;
        }
        s.context->setTensorAddress(kInput, s.input);
        s.context->setTensorAddress(kOutput, s.output);
    }

    myDeviceBytes = plan.size() + kSlots * (inCount + outCount) * sizeof(float) +
                    kSlots * myEngine->getDeviceMemorySizeV2();
    return true;
}

bool
TensorRTBackend::enqueue(int slot, cudaStream_t stream)
{
    Slot& s = mySlots[slot];

    CudaStatus st;
    CUDA_CHECK(st, cudaEventRecord(s.start, stream));
    const bool ok = s.context->enqueueV3(stream);
    CUDA_CHECK(st, cudaEventRecord(s.stop, stream));
    s.recorded = true;

    if (!ok)
        myError = "TensorRT refused to enqueue the inference.";
    else if (!st.ok())
        myError = cudaGetErrorString(st.code);

    return ok && st.ok();
}

bool
TensorRTBackend::complete(int slot)
{
    Slot& s = mySlots[slot];
    if (!s.recorded || cudaEventQuery(s.stop) != cudaSuccess)
        return false;

    cudaEventElapsedTime(&myInferenceMs, s.start, s.stop);
    return true;
}

}
