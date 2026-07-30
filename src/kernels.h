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

cudaError_t postprocess(const float* depth, int depthW, int depthH,
                        cudaSurfaceObject_t dst, int dstW, int dstH,
                        const Letterbox& box, const float2* range, bool invert, bool rgba,
                        cudaStream_t stream);

}
