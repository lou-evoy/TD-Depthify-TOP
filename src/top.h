#pragma once

#include "TOP_CPlusPlusBase.h"
#include "cuda_check.h"
#include "kernels.h"
#include "tensorrt.h"

#include <string>

namespace depthify {

class DepthifyTOP : public TD::TOP_CPlusPlusBase
{
public:
    DepthifyTOP(const TD::OP_NodeInfo* info, TD::TOP_Context* context);
    ~DepthifyTOP() override;

    void getGeneralInfo(TD::TOP_GeneralInfo*, const TD::OP_Inputs*, void*) override;
    void execute(TD::TOP_Output* output, const TD::OP_Inputs* inputs, void* reserved) override;
    void setupParameters(TD::OP_ParameterManager* manager, void* reserved) override;
    void buildDynamicMenu(const TD::OP_Inputs* inputs, TD::OP_BuildDynamicMenuInfo* info,
                          void* reserved) override;

    int32_t getNumInfoCHOPChans(void* reserved) override;
    void getInfoCHOPChan(int32_t index, TD::OP_InfoCHOPChan* chan, void* reserved) override;
    bool getInfoDATSize(TD::OP_InfoDATSize* size, void* reserved) override;
    void getInfoDATEntries(int32_t index, int32_t nEntries, TD::OP_InfoDATEntries* entries,
                           void* reserved) override;
    void getErrorString(TD::OP_String* error, void* reserved) override;
    void getWarningString(TD::OP_String* warning, void* reserved) override;

private:
    void cook(TD::TOP_Output* output, const TD::OP_Inputs* inputs);
    bool ensureEngine(int variant);
    void passthrough(const TD::OP_CUDAArrayInfo* in, const TD::OP_CUDAArrayInfo* out,
                     const TD::OP_TextureDesc& desc);

    TD::TOP_Context* myContext;
    cudaStream_t myStream = nullptr;
    cudaSurfaceObject_t myInSurface = 0;
    cudaSurfaceObject_t myOutSurface = 0;
    cudaTextureObject_t myInTexture = 0;
    cudaArray_t myBoundInput = nullptr;

    TensorRTBackend myBackend;
    int myVariant = -1;
    int myResolution = 0;
    bool myEngineReady = false;
    float2* myRange = nullptr;

    CudaStatus myStatus;
    std::string myError;
    std::string myWarning;
};

}
