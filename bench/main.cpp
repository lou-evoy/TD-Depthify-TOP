#include "kernels.h"
#include "tensorrt.h"
#include "td_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Image
{
    unsigned int w = 0;
    unsigned int h = 0;
    std::vector<uint8_t> rgba;
};

std::vector<uint8_t>
readFile(const char* path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        return {};
    const size_t n = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(n));
    return buf;
}

Image
readImage(const char* path)
{
    const std::vector<uint8_t> raw = readFile(path);
    Image img;
    if (raw.size() < 8)
        return img;
    img.w = *reinterpret_cast<const unsigned int*>(raw.data());
    img.h = *reinterpret_cast<const unsigned int*>(raw.data() + 4);
    if (raw.size() < 8 + size_t(img.w) * img.h * 4)
        return {};
    img.rgba.assign(raw.begin() + 8, raw.end());
    return img;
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
    if (argc < 4)
    {
        std::fprintf(stderr, "usage: bench <model.onnx> <input.rgba> <output.f32> [res] [iters]\n");
        return 1;
    }
    const int res = argc > 4 ? std::atoi(argv[4]) : 504;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 100;
    const bool guided = argc > 6 ? std::atoi(argv[6]) != 0 : false;

    if (!depthify::useTouchDesignerRuntime())
    {
        std::fprintf(stderr, "TensorRT runtime not found in %s\n", TD_BIN_DIR);
        return 1;
    }

    const std::vector<uint8_t> onnx = readFile(argv[1]);
    const Image img = readImage(argv[2]);
    if (onnx.empty() || img.rgba.empty())
    {
        std::fprintf(stderr, "could not read inputs\n");
        return 1;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s  sm_%d%d\n", prop.name, prop.major, prop.minor);
    std::printf("input %ux%u  onnx %.1f MB\n", img.w, img.h, onnx.size() / 1e6);

    depthify::TensorRTBackend backend;
    backend.load(onnx.data(), onnx.size());

    // cache key must follow the model, not the harness, or engines collide
    std::string id = argv[1];
    id = id.substr(id.find_last_of("/\\") + 1);
    id = id.substr(0, id.find('.'));

    const auto t0 = std::chrono::steady_clock::now();
    backend.buildOrLoadEngine({id.c_str(), res, res, depthify::Precision::FP16});
    while (backend.building())
        std::this_thread::sleep_for(std::chrono::milliseconds(200));

    if (!backend.publish())
    {
        std::fprintf(stderr, "engine: %s\n", backend.lastError());
        for (const auto& l : backend.log())
            std::fprintf(stderr, "  [trt] %s\n", l.c_str());
        return 1;
    }
    std::printf("engine ready in %.1f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<uchar4>();
    cudaArray_t srcArray = nullptr;
    cudaMallocArray(&srcArray, &fmt, img.w, img.h);
    cudaMemcpy2DToArray(srcArray, 0, 0, img.rgba.data(), size_t(img.w) * 4,
                        size_t(img.w) * 4, img.h, cudaMemcpyHostToDevice);

    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = srcArray;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    cudaTextureObject_t tex = 0;
    cudaCreateTextureObject(&tex, &rd, &td, nullptr);

    cudaChannelFormatDesc dstFmt = cudaCreateChannelDesc<float>();
    cudaArray_t dstArray = nullptr;
    cudaMallocArray(&dstArray, &dstFmt, img.w, img.h, cudaArraySurfaceLoadStore);
    rd.res.array.array = dstArray;
    cudaSurfaceObject_t surf = 0;
    cudaCreateSurfaceObject(&surf, &rd);

    float2* range = nullptr;
    cudaMalloc(&range, sizeof(float2));

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    const depthify::Letterbox box = depthify::letterbox(int(img.w), int(img.h), res, res);

    auto frame = [&]() {
        depthify::preprocess(tex, backend.inputBinding(0), res, res, box, false, stream);
        backend.enqueue(0, stream);
        depthify::reduceRange(backend.outputBinding(0), res, res, box, range, stream);
        depthify::postprocess(backend.outputBinding(0), res, res, surf,
                              int(img.w), int(img.h), box, range, false, false, 0, tex, guided, stream);
    };

    for (int i = 0; i < 10; ++i)
        frame();
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess)
    {
        std::fprintf(stderr, "pipeline failed: %s\n", cudaGetErrorString(err));
        return 1;
    }

    std::vector<float> infer;
    std::vector<float> wall;
    infer.reserve(iters);
    wall.reserve(iters);
    for (int i = 0; i < iters; ++i)
    {
        const auto s = std::chrono::steady_clock::now();
        frame();
        cudaStreamSynchronize(stream);
        wall.push_back(float(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - s).count()));
        backend.complete(0);
        infer.push_back(backend.lastInferenceMs());
    }

    std::printf("%dx%d fp16 guided=%d  infer p50 %.2f  p90 %.2f  |  full frame p50 %.2f  p90 %.2f  p99 %.2f ms\n",
                res, res, int(guided), percentile(infer, 0.50f), percentile(infer, 0.90f),
                percentile(wall, 0.50f), percentile(wall, 0.90f), percentile(wall, 0.99f));

    std::vector<float> out(size_t(img.w) * img.h);
    cudaMemcpy2DFromArray(out.data(), size_t(img.w) * sizeof(float), dstArray, 0, 0,
                          size_t(img.w) * sizeof(float), img.h, cudaMemcpyDeviceToHost);

    std::ofstream f(argv[3], std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&img.w), 4);
    f.write(reinterpret_cast<const char*>(&img.h), 4);
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size() * 4));

    size_t freeB = 0;
    size_t totalB = 0;
    cudaMemGetInfo(&freeB, &totalB);
    std::printf("vram in use %zu MB\n", (totalB - freeB) >> 20);

    cudaDestroyTextureObject(tex);
    cudaDestroySurfaceObject(surf);
    cudaFreeArray(srcArray);
    cudaFreeArray(dstArray);
    cudaFree(range);
    cudaStreamDestroy(stream);
    return 0;
}
