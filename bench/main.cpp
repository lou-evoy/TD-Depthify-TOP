#include "tensorrt.h"
#include "td_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {

std::vector<uint8_t>
readFile(const char* path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        return {};
    const size_t n = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), n);
    return buf;
}

float
percentile(std::vector<float>& v, float p)
{
    std::sort(v.begin(), v.end());
    return v[size_t(p * (v.size() - 1))];
}

}

int
main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: bench <model.onnx> [resolution] [iterations]\n");
        return 1;
    }
    const int res = argc > 2 ? std::atoi(argv[2]) : 504;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 200;

    if (!depthify::useTouchDesignerRuntime())
    {
        std::fprintf(stderr, "TensorRT runtime not found in %s\n", TD_BIN_DIR);
        return 1;
    }

    std::vector<uint8_t> onnx = readFile(argv[1]);
    if (onnx.empty())
    {
        std::fprintf(stderr, "could not read %s\n", argv[1]);
        return 1;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s  sm_%d%d\n", prop.name, prop.major, prop.minor);
    std::printf("onnx %s  %.1f MB\n", argv[1], onnx.size() / 1e6);

    depthify::TensorRTBackend backend;
    backend.load(onnx.data(), onnx.size());

    const auto t0 = std::chrono::steady_clock::now();
    const depthify::EngineKey key{"da3-small", res, res, depthify::Precision::FP16};
    if (!backend.buildOrLoadEngine(key))
    {
        std::fprintf(stderr, "engine build failed: %s\n", backend.lastError());
        for (const auto& line : backend.log())
            std::fprintf(stderr, "  [trt] %s\n", line.c_str());
        return 1;
    }
    const double buildSec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("engine built in %.1f s\n", buildSec);

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    for (int i = 0; i < 20; ++i)
        backend.enqueue(stream);
    cudaStreamSynchronize(stream);

    std::vector<float> ms;
    ms.reserve(iters);
    for (int i = 0; i < iters; ++i)
    {
        backend.enqueue(stream);
        cudaStreamSynchronize(stream);
        ms.push_back(backend.lastInferenceMs());
    }

    std::printf("%dx%d fp16  p50 %.2f ms  p90 %.2f ms  p99 %.2f ms\n",
                res, res, percentile(ms, 0.50f), percentile(ms, 0.90f), percentile(ms, 0.99f));

    size_t freeB = 0;
    size_t totalB = 0;
    cudaMemGetInfo(&freeB, &totalB);
    std::printf("vram in use %zu MB\n", (totalB - freeB) >> 20);

    cudaStreamDestroy(stream);
    return 0;
}
