#include "top.h"

using namespace TD;

extern "C" {

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;

    info->customOPInfo.opType->setString("Depthify");
    info->customOPInfo.opLabel->setString("Depthify");
    info->customOPInfo.opIcon->setString("DPT");
    info->customOPInfo.authorName->setString("lou-evoy");
    info->customOPInfo.authorEmail->setString("louevoy117@gmail.com");
    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 1;
    info->customOPInfo.majorVersion = 0;
    // bump whenever parameters change or saved projects keep stale parameter state
    // (keep in sync with kVersion in top.h)
    info->customOPInfo.minorVersion = 8;
}

DLLEXPORT TOP_CPlusPlusBase*
CreateTOPInstance(const OP_NodeInfo* info, TOP_Context* context)
{
    return new depthify::DepthifyTOP(info, context);
}

DLLEXPORT void
DestroyTOPInstance(TOP_CPlusPlusBase* instance, TOP_Context*)
{
    delete static_cast<depthify::DepthifyTOP*>(instance);
}

}
