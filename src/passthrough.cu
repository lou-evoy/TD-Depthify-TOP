#include "passthrough.h"

namespace {

template <typename T>
__global__ void copyKernel(cudaSurfaceObject_t src, cudaSurfaceObject_t dst, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;

    T v;
    surf2Dread(&v, src, x * (int)sizeof(T), y);
    surf2Dwrite(v, dst, x * (int)sizeof(T), y);
}

}

namespace depthify {

cudaError_t passthrough(cudaSurfaceObject_t src, cudaSurfaceObject_t dst,
                        int w, int h, int pixelBytes, cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

    switch (pixelBytes)
    {
        case 1:  copyKernel<uchar1><<<grid, block, 0, stream>>>(src, dst, w, h); break;
        case 2:  copyKernel<ushort1><<<grid, block, 0, stream>>>(src, dst, w, h); break;
        case 4:  copyKernel<uchar4><<<grid, block, 0, stream>>>(src, dst, w, h); break;
        case 8:  copyKernel<ushort4><<<grid, block, 0, stream>>>(src, dst, w, h); break;
        case 16: copyKernel<float4><<<grid, block, 0, stream>>>(src, dst, w, h); break;
        default: return cudaErrorInvalidValue;
    }

    return cudaGetLastError();
}

}
