#include "passthrough.h"

#include <cstdio>
#include <cstring>
#include <vector>

int
main()
{
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess)
    {
        std::fprintf(stderr, "no cuda device\n");
        return 1;
    }
    std::printf("%s  sm_%d%d  %zu MB\n", prop.name, prop.major, prop.minor,
                prop.totalGlobalMem >> 20);

    const int w = 1920;
    const int h = 1080;
    const size_t pitch = w * sizeof(uchar4);

    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<uchar4>();
    cudaArray_t src = nullptr;
    cudaArray_t dst = nullptr;
    cudaMallocArray(&src, &fmt, w, h, cudaArraySurfaceLoadStore);
    cudaMallocArray(&dst, &fmt, w, h, cudaArraySurfaceLoadStore);

    std::vector<uchar4> in(size_t(w) * h);
    for (size_t i = 0; i < in.size(); ++i)
        in[i] = make_uchar4(i & 0xff, (i >> 8) & 0xff, (i >> 16) & 0xff, 0xff);
    cudaMemcpy2DToArray(src, 0, 0, in.data(), pitch, pitch, h, cudaMemcpyHostToDevice);

    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t srcSurf = 0;
    cudaSurfaceObject_t dstSurf = 0;
    rd.res.array.array = src;
    cudaCreateSurfaceObject(&srcSurf, &rd);
    rd.res.array.array = dst;
    cudaCreateSurfaceObject(&dstSurf, &rd);

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    cudaError_t err = depthify::passthrough(srcSurf, dstSurf, w, h, sizeof(uchar4), stream);
    if (err == cudaSuccess)
        err = cudaStreamSynchronize(stream);

    int rc = 1;
    if (err != cudaSuccess)
    {
        std::fprintf(stderr, "passthrough failed: %s\n", cudaGetErrorString(err));
    }
    else
    {
        std::vector<uchar4> out(in.size());
        cudaMemcpy2DFromArray(out.data(), pitch, dst, 0, 0, pitch, h, cudaMemcpyDeviceToHost);
        const bool same = std::memcmp(in.data(), out.data(), in.size() * sizeof(uchar4)) == 0;
        std::printf("passthrough %s\n", same ? "ok" : "mismatch");
        rc = same ? 0 : 1;
    }

    cudaDestroySurfaceObject(srcSurf);
    cudaDestroySurfaceObject(dstSurf);
    cudaStreamDestroy(stream);
    cudaFreeArray(src);
    cudaFreeArray(dst);
    return rc;
}
