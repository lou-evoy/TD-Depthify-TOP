#include "kernels.h"

namespace {

struct Content
{
    int x0;
    int y0;
    int x1;
    int y1;
};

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
sampleDepth(const float* depth, int w, int h, float fx, float fy, int bx0, int by0,
            int bx1, int by1)
{
    fx = fminf(fmaxf(fx - 0.5f, float(bx0)), float(bx1));
    fy = fminf(fmaxf(fy - 0.5f, float(by0)), float(by1));

    const int x0 = int(fx);
    const int y0 = int(fy);
    const int x1 = min(x0 + 1, bx1);
    const int y1 = min(y0 + 1, by1);
    const float ax = fx - x0;
    const float ay = fy - y0;

    const float p00 = depth[y0 * w + x0];
    const float p10 = depth[y0 * w + x1];
    const float p01 = depth[y1 * w + x0];
    const float p11 = depth[y1 * w + x1];

    return (p00 * (1.0f - ax) + p10 * ax) * (1.0f - ay) +
           (p01 * (1.0f - ax) + p11 * ax) * ay;
}

__constant__ float3 kTurbo[9] = {
    {0.190f, 0.072f, 0.232f}, {0.246f, 0.402f, 0.898f}, {0.125f, 0.669f, 0.965f},
    {0.094f, 0.858f, 0.735f}, {0.386f, 0.980f, 0.406f}, {0.741f, 0.966f, 0.204f},
    {0.965f, 0.780f, 0.176f}, {0.968f, 0.454f, 0.110f}, {0.706f, 0.016f, 0.150f}};

__constant__ float3 kViridis[9] = {
    {0.267f, 0.005f, 0.329f}, {0.283f, 0.141f, 0.458f}, {0.254f, 0.265f, 0.530f},
    {0.207f, 0.372f, 0.553f}, {0.164f, 0.471f, 0.558f}, {0.128f, 0.567f, 0.551f},
    {0.135f, 0.659f, 0.518f}, {0.478f, 0.821f, 0.318f}, {0.993f, 0.906f, 0.144f}};

__constant__ float3 kMagma[9] = {
    {0.001f, 0.000f, 0.014f}, {0.106f, 0.068f, 0.255f}, {0.288f, 0.101f, 0.427f},
    {0.472f, 0.140f, 0.458f}, {0.665f, 0.184f, 0.419f}, {0.855f, 0.271f, 0.331f},
    {0.971f, 0.470f, 0.294f}, {0.996f, 0.712f, 0.442f}, {0.987f, 0.991f, 0.750f}};

__device__ float3
ramp(const float3* stops, float t)
{
    const float u = fminf(fmaxf(t, 0.0f), 1.0f) * 8.0f;
    const int i = min(int(u), 7);
    const float f = u - i;
    const float3 a = stops[i];
    const float3 b = stops[i + 1];
    return make_float3(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.z + (b.z - a.z) * f);
}

__device__ float3
colorize(int map, float t)
{
    switch (map)
    {
        case 1: return ramp(kTurbo, t);
        case 2: return ramp(kViridis, t);
        case 3: return ramp(kMagma, t);
        default: return make_float3(t, t, t);
    }
}

__device__ float
luminance(cudaTextureObject_t guide, float u, float v)
{
    const float4 c = tex2D<float4>(guide, u, v);
    return 0.299f * c.x + 0.587f * c.y + 0.114f * c.z;
}

// joint bilateral upsample: the depth field is 5x smaller than the output, so steer the
// interpolation with the input's own edges instead of blurring across them
__device__ float
guidedDepth(const float* depth, int dw, int dh, float fx, float fy,
            cudaTextureObject_t guide, float centre, depthify::Letterbox box, Content bound)
{
    const int x0 = int(floorf(fx - 0.5f));
    const int y0 = int(floorf(fy - 0.5f));

    float sum = 0.0f;
    float weight = 0.0f;

    for (int j = -1; j <= 2; ++j)
    {
        for (int i = -1; i <= 2; ++i)
        {
            const int nx = min(max(x0 + i, bound.x0), bound.x1);
            const int ny = min(max(y0 + j, bound.y0), bound.y1);

            const float du = nx + 0.5f - fx;
            const float dv = ny + 0.5f - fy;
            const float spatial = __expf(-(du * du + dv * dv) * 0.25f);

            const float lu = (nx + 0.5f - box.offsetX) * box.scaleX;
            const float lv = (ny + 0.5f - box.offsetY) * box.scaleY;
            const float dl = luminance(guide, lu, lv) - centre;
            const float range = __expf(-(dl * dl) * 50.0f);

            const float wgt = spatial * range;
            sum += depth[ny * dw + nx] * wgt;
            weight += wgt;
        }
    }

    return weight > 0.0f ? sum / weight
                         : depth[min(max(y0, bound.y0), bound.y1) * dw +
                                 min(max(x0, bound.x0), bound.x1)];
}

template <bool Rgba>
__global__ void
postprocessKernel(const float* depth, int dw, int dh, cudaSurfaceObject_t dst,
                  int w, int h, depthify::Letterbox box, const float2* range, bool invert,
                  int map, cudaTextureObject_t guide, bool guided, Content bound,
                  float spanX, float spanY)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    const float fx = box.offsetX + (x + 0.5f) * spanX;
    const float fy = box.offsetY + (y + 0.5f) * spanY;

    const float d = guided
                        ? guidedDepth(depth, dw, dh, fx, fy, guide,
                                      luminance(guide, (x + 0.5f) / w, (y + 0.5f) / h), box,
                                      bound)
                        : sampleDepth(depth, dw, dh, fx, fy, bound.x0, bound.y0, bound.x1,
                                      bound.y1);

    const float2 r = *range;
    float t = (d - r.x) / fmaxf(r.y - r.x, 1e-6f);
    t = fminf(fmaxf(t, 0.0f), 1.0f);

    // the model outputs true depth but every depth visualisation convention shows near bright
    if (!invert)
        t = 1.0f - t;

    if constexpr (Rgba)
    {
        const float3 c = colorize(map, t);
        surf2Dwrite(make_float4(c.x, c.y, c.z, 1.0f), dst, x * (int)sizeof(float4), y);
    }
    else
    {
        surf2Dwrite(t, dst, x * (int)sizeof(float), y);
    }
}

__global__ void
smoothKernel(const float2* current, float2* ema, float alpha, int seeded)
{
    const float2 c = *current;
    if (!seeded)
    {
        *ema = c;
        return;
    }
    ema->x += (c.x - ema->x) * alpha;
    ema->y += (c.y - ema->y) * alpha;
}

__global__ void
blendKernel(const float* current, float* history, int count, float keep, int seeded)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const float c = current[i];
    const float prev = history[i];

    // blending a moving subject with its own past is a feedback trail, so only smooth
    // pixels that barely moved and let real change through untouched
    const float k = fabsf(c - prev) > 0.02f * fmaxf(fabsf(c), 1e-3f) ? 0.0f : keep;
    history[i] = seeded ? prev * k + c * (1.0f - k) : c;
}

__global__ void
setRangeKernel(float2* range, float lo, float hi)
{
    range->x = lo;
    range->y = hi > lo ? hi : lo + 1e-6f;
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
            bool rgba, int colormap, cudaTextureObject_t guide, bool guided,
            cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 g = grid(dstW, dstH, block);

    // the model predicts depth for the letterbox bars too; sampling must never reach in
    const float contentW = 1.0f / box.scaleX;
    const float contentH = 1.0f / box.scaleY;
    Content bound;
    bound.x0 = max(int(ceilf(box.offsetX)), 0);
    bound.y0 = max(int(ceilf(box.offsetY)), 0);
    bound.x1 = max(min(int(floorf(box.offsetX + contentW)) - 1, depthW - 1), bound.x0);
    bound.y1 = max(min(int(floorf(box.offsetY + contentH)) - 1, depthH - 1), bound.y0);

    const float spanX = contentW / dstW;
    const float spanY = contentH / dstH;

    if (rgba)
        postprocessKernel<true><<<g, block, 0, stream>>>(
            depth, depthW, depthH, dst, dstW, dstH, box, range, invert, colormap, guide,
            guided, bound, spanX, spanY);
    else
        postprocessKernel<false><<<g, block, 0, stream>>>(
            depth, depthW, depthH, dst, dstW, dstH, box, range, invert, colormap, guide,
            guided, bound, spanX, spanY);

    return cudaGetLastError();
}

cudaError_t
smoothRange(const float2* current, float2* ema, float alpha, bool seeded, cudaStream_t stream)
{
    smoothKernel<<<1, 1, 0, stream>>>(current, ema, alpha, seeded ? 1 : 0);
    return cudaGetLastError();
}

cudaError_t
blendDepth(const float* current, float* history, int count, float keep, bool seeded,
           cudaStream_t stream)
{
    const int block = 256;
    blendKernel<<<(count + block - 1) / block, block, 0, stream>>>(
        current, history, count, keep, seeded ? 1 : 0);
    return cudaGetLastError();
}

cudaError_t
setRange(float2* range, float near, float far, cudaStream_t stream)
{
    setRangeKernel<<<1, 1, 0, stream>>>(range, near, far);
    return cudaGetLastError();
}

}
