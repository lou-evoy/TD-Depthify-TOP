#pragma once

#include <cuda_runtime.h>

namespace depthify {

struct CudaStatus
{
    cudaError_t code = cudaSuccess;
    const char* call = nullptr;

    void record(cudaError_t e, const char* c)
    {
        if (e != cudaSuccess && code == cudaSuccess)
        {
            code = e;
            call = c;
        }
    }

    void clear()
    {
        code = cudaSuccess;
        call = nullptr;
    }

    bool ok() const { return code == cudaSuccess; }
};

}

#define CUDA_CHECK(st, expr) (st).record((expr), #expr)
