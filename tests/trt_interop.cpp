#include "td_runtime.h"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <memory>
#include <vector>

using namespace nvinfer1;

namespace {

class Logger : public ILogger
{
    void log(Severity s, const char* msg) noexcept override
    {
        if (s <= Severity::kWARNING)
            std::printf("[trt] %s\n", msg);
    }
};

Logger gLogger;

template <typename T>
using Owned = std::unique_ptr<T>;

}

int
main()
{
    if (!depthify::useTouchDesignerRuntime())
    {
        std::fprintf(stderr, "TensorRT runtime not found in %s\n", TD_BIN_DIR);
        return 1;
    }

    std::printf("cudart %d, TensorRT %d\n", CUDART_VERSION, getInferLibVersion());

    Owned<IBuilder> builder(createInferBuilder(gLogger));
    Owned<INetworkDefinition> net(builder->createNetworkV2(0));

    const int n = 16;
    ITensor* in = net->addInput("in", DataType::kFLOAT, Dims4{1, 1, 4, 4});
    IActivationLayer* relu = net->addActivation(*in, ActivationType::kRELU);
    relu->getOutput(0)->setName("out");
    net->markOutput(*relu->getOutput(0));

    Owned<IBuilderConfig> config(builder->createBuilderConfig());
    Owned<IHostMemory> plan(builder->buildSerializedNetwork(*net, *config));
    if (!plan)
    {
        std::fprintf(stderr, "engine build failed\n");
        return 1;
    }

    Owned<IRuntime> runtime(createInferRuntime(gLogger));
    Owned<ICudaEngine> engine(runtime->deserializeCudaEngine(plan->data(), plan->size()));
    Owned<IExecutionContext> ctx(engine->createExecutionContext());

    void* dIn = nullptr;
    void* dOut = nullptr;
    cudaStream_t stream = nullptr;
    cudaMalloc(&dIn, n * sizeof(float));
    cudaMalloc(&dOut, n * sizeof(float));
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    std::vector<float> host(n);
    for (int i = 0; i < n; ++i)
        host[i] = float(i - n / 2);
    cudaMemcpyAsync(dIn, host.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream);

    ctx->setTensorAddress("in", dIn);
    ctx->setTensorAddress("out", dOut);
    if (!ctx->enqueueV3(stream))
    {
        std::fprintf(stderr, "enqueueV3 failed\n");
        return 1;
    }

    std::vector<float> back(n);
    cudaMemcpyAsync(back.data(), dOut, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaError_t err = cudaStreamSynchronize(stream);

    int rc = 0;
    if (err != cudaSuccess)
    {
        std::fprintf(stderr, "cuda error: %s\n", cudaGetErrorString(err));
        rc = 1;
    }
    else
    {
        for (int i = 0; i < n; ++i)
        {
            const float want = host[i] > 0.0f ? host[i] : 0.0f;
            if (back[i] != want)
            {
                std::fprintf(stderr, "mismatch at %d: got %f want %f\n", i, back[i], want);
                rc = 1;
                break;
            }
        }
    }

    std::printf("trt interop %s\n", rc ? "failed" : "ok");

    cudaFree(dIn);
    cudaFree(dOut);
    cudaStreamDestroy(stream);
    return rc;
}
