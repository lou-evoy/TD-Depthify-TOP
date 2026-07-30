#include "kernels.h"

namespace {

__constant__ float kMean[3] = {0.485f, 0.456f, 0.406f};
__constant__ float kStd[3] = {0.229f, 0.224f, 0.225f};

__global__ void
preprocessKernel(cudaTextureObject_t src, float* dst, int w, int h,
                 depthify::Letterbox box, bool bgra)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    const float u = (x + 0.5f - box.offsetX) * box.scaleX;
    const float v = (y + 0.5f - box.offsetY) * box.scaleY;
    const int plane = w * h;
    const int idx = y * w + x;

    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f)
    {
        dst[idx] = 0.0f;
        dst[idx + plane] = 0.0f;
        dst[idx + 2 * plane] = 0.0f;
        return;
    }

    float4 c = tex2D<float4>(src, u, v);
    const float r = bgra ? c.z : c.x;
    const float b = bgra ? c.x : c.z;

    dst[idx] = (r - kMean[0]) / kStd[0];
    dst[idx + plane] = (c.y - kMean[1]) / kStd[1];
    dst[idx + 2 * plane] = (b - kMean[2]) / kStd[2];
}

__global__ void
reduceKernel(const float* depth, int w, int h, depthify::Letterbox box, unsigned int* range)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    const float u = (x + 0.5f - box.offsetX) * box.scaleX;
    const float v = (y + 0.5f - box.offsetY) * box.scaleY;
    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f)
        return;

    // model output is exp(), strictly positive, so ieee bit order matches float order
    const unsigned int bits = __float_as_uint(depth[y * w + x]);
    atomicMin(&range[0], bits);
    atomicMax(&range[1], bits);
}

__global__ void
finalizeKernel(unsigned int* range)
{
    const float lo = __uint_as_float(range[0]);
    const float hi = __uint_as_float(range[1]);
    reinterpret_cast<float*>(range)[0] = lo;
    reinterpret_cast<float*>(range)[1] = hi > lo ? hi : lo + 1.0f;
}

__global__ void
resetKernel(unsigned int* range)
{
    range[0] = 0xFFFFFFFFu;
    range[1] = 0u;
}

__device__ float
sampleDepth(const float* depth, int w, int h, float fx, float fy)
{
    fx = fminf(fmaxf(fx - 0.5f, 0.0f), w - 1.0f);
    fy = fminf(fmaxf(fy - 0.5f, 0.0f), h - 1.0f);

    const int x0 = int(fx);
    const int y0 = int(fy);
    const int x1 = min(x0 + 1, w - 1);
    const int y1 = min(y0 + 1, h - 1);
    const float ax = fx - x0;
    const float ay = fy - y0;

    const float p00 = depth[y0 * w + x0];
    const float p10 = depth[y0 * w + x1];
    const float p01 = depth[y1 * w + x0];
    const float p11 = depth[y1 * w + x1];

    return (p00 * (1.0f - ax) + p10 * ax) * (1.0f - ay) +
           (p01 * (1.0f - ax) + p11 * ax) * ay;
}

template <bool Rgba>
__global__ void
postprocessKernel(const float* depth, int dw, int dh, cudaSurfaceObject_t dst,
                  int w, int h, depthify::Letterbox box, const float2* range, bool invert)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    const float fx = box.offsetX + ((x + 0.5f) / w) / box.scaleX;
    const float fy = box.offsetY + ((y + 0.5f) / h) / box.scaleY;

    const float2 r = *range;
    float t = (sampleDepth(depth, dw, dh, fx, fy) - r.x) / (r.y - r.x);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    if (invert)
        t = 1.0f - t;

    if constexpr (Rgba)
        surf2Dwrite(make_float4(t, t, t, 1.0f), dst, x * (int)sizeof(float4), y);
    else
        surf2Dwrite(t, dst, x * (int)sizeof(float), y);
}

dim3
grid(int w, int h, dim3 block)
{
    return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
}

}

namespace depthify {

Letterbox
letterbox(int srcW, int srcH, int dstW, int dstH)
{
    const float s = fminf(float(dstW) / srcW, float(dstH) / srcH);
    const float contentW = srcW * s;
    const float contentH = srcH * s;

    Letterbox box;
    box.scaleX = 1.0f / contentW;
    box.scaleY = 1.0f / contentH;
    box.offsetX = (dstW - contentW) * 0.5f;
    box.offsetY = (dstH - contentH) * 0.5f;
    return box;
}

cudaError_t
preprocess(cudaTextureObject_t src, float* dst, int dstW, int dstH,
           const Letterbox& box, bool bgra, cudaStream_t stream)
{
    const dim3 block(16, 16);
    preprocessKernel<<<grid(dstW, dstH, block), block, 0, stream>>>(
        src, dst, dstW, dstH, box, bgra);
    return cudaGetLastError();
}

cudaError_t
reduceRange(const float* depth, int w, int h, const Letterbox& box,
            float2* range, cudaStream_t stream)
{
    unsigned int* bits = reinterpret_cast<unsigned int*>(range);
    resetKernel<<<1, 1, 0, stream>>>(bits);

    const dim3 block(16, 16);
    reduceKernel<<<grid(w, h, block), block, 0, stream>>>(depth, w, h, box, bits);
    finalizeKernel<<<1, 1, 0, stream>>>(bits);
    return cudaGetLastError();
}

cudaError_t
postprocess(const float* depth, int depthW, int depthH, cudaSurfaceObject_t dst,
            int dstW, int dstH, const Letterbox& box, const float2* range, bool invert,
            bool rgba, cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 g = grid(dstW, dstH, block);

    if (rgba)
        postprocessKernel<true><<<g, block, 0, stream>>>(
            depth, depthW, depthH, dst, dstW, dstH, box, range, invert);
    else
        postprocessKernel<false><<<g, block, 0, stream>>>(
            depth, depthW, depthH, dst, dstW, dstH, box, range, invert);

    return cudaGetLastError();
}

}
