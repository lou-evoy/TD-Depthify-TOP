#pragma once

#include <cuda_runtime.h>

namespace depthify {

cudaError_t passthrough(cudaSurfaceObject_t src, cudaSurfaceObject_t dst,
                        int w, int h, int pixelBytes, cudaStream_t stream);

}
