#pragma once

#include "TOP_CPlusPlusBase.h"
#include "cuda_check.h"
#include "kernels.h"
#include "tensorrt.h"

#include <string>

namespace depthify {

// single source of truth for the plugin version; keep the numeric parts in sync with
// customOPInfo.major/minorVersion in depthify.cpp
constexpr const char* kVersion = "0.8.0";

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
    void getInfoPopupString(TD::OP_String* info, void* reserved) override;

private:
    void cook(TD::TOP_Output* output, const TD::OP_Inputs* inputs);
    bool ensureEngine(int variant);

    TD::TOP_Context* myContext;
    cudaStream_t myStream = nullptr;

    TensorRTBackend myBackend;
    int myVariant = -1;
    int myResolution = 0;
    bool myEngineReady = false;
    float2* myRange = nullptr;
    float2* mySmoothed = nullptr;
    bool mySeeded = false;

    float* myHistory = nullptr;
    int myHistoryCount = 0;
    bool myHistorySeeded = false;

    int myNextSlot = 0;
    int myOldest = -1;
    int myInFlight = 0;
    int myLatency = 0;
    int myResultSlot = 0;
    bool myHasResult = false;

    CudaStatus myStatus;
    std::string myError;
    std::string myWarning;
};

}
