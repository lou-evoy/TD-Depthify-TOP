#pragma once

#include <cuda_runtime.h>

namespace depthify {

struct Letterbox
{
    float scaleX;
    float scaleY;
    float offsetX;
    float offsetY;
};

Letterbox letterbox(int srcW, int srcH, int dstW, int dstH);

cudaError_t preprocess(cudaTextureObject_t src, float* dst, int dstW, int dstH,
                       const Letterbox& box, bool bgra, cudaStream_t stream);

cudaError_t reduceRange(const float* depth, int w, int h, const Letterbox& box,
                        float2* range, cudaStream_t stream);

cudaError_t smoothRange(const float2* current, float2* ema, float alpha, bool seeded,
                        cudaStream_t stream);

cudaError_t setRange(float2* range, float near, float far, cudaStream_t stream);

cudaError_t blendDepth(const float* current, float* history, int count, float keep,
                       bool seeded, cudaStream_t stream);

cudaError_t postprocess(const float* depth, int depthW, int depthH,
                        cudaSurfaceObject_t dst, int dstW, int dstH,
                        const Letterbox& box, const float2* range, bool invert, bool rgba,
                        int colormap, cudaTextureObject_t guide, bool guided,
                        cudaStream_t stream);

}
