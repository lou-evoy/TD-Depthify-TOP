#pragma once

#include "TOP_CPlusPlusBase.h"
#include "cuda_check.h"

#include <string>

namespace depthify {

class DepthifyTOP : public TD::TOP_CPlusPlusBase
{
public:
    DepthifyTOP(const TD::OP_NodeInfo* info, TD::TOP_Context* context);
    ~DepthifyTOP() override;

    void execute(TD::TOP_Output* output, const TD::OP_Inputs* inputs, void* reserved) override;
    void getErrorString(TD::OP_String* error, void* reserved) override;

private:
    void cook(TD::TOP_Output* output, const TD::OP_Inputs* inputs);

    TD::TOP_Context* myContext;
    cudaStream_t myStream = nullptr;
    cudaSurfaceObject_t myInSurface = 0;
    cudaSurfaceObject_t myOutSurface = 0;
    CudaStatus myStatus;
    std::string myError;
};

}
