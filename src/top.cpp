#include "top.h"
#include "passthrough.h"

using namespace TD;

namespace {

int
pixelBytes(OP_PixelFormat f)
{
    switch (f)
    {
        case OP_PixelFormat::Mono8Fixed:
        case OP_PixelFormat::A8Fixed:
            return 1;

        case OP_PixelFormat::Mono16Fixed:
        case OP_PixelFormat::Mono16Float:
        case OP_PixelFormat::A16Fixed:
        case OP_PixelFormat::A16Float:
        case OP_PixelFormat::RG8Fixed:
        case OP_PixelFormat::MonoA8Fixed:
            return 2;

        case OP_PixelFormat::BGRA8Fixed:
        case OP_PixelFormat::RGBA8Fixed:
        case OP_PixelFormat::Mono32Float:
        case OP_PixelFormat::A32Float:
        case OP_PixelFormat::RG16Fixed:
        case OP_PixelFormat::RG16Float:
        case OP_PixelFormat::MonoA16Fixed:
        case OP_PixelFormat::MonoA16Float:
        case OP_PixelFormat::RGB10A2Fixed:
        case OP_PixelFormat::RGB11Float:
            return 4;

        case OP_PixelFormat::RGBA16Fixed:
        case OP_PixelFormat::RGBA16Float:
        case OP_PixelFormat::RG32Float:
        case OP_PixelFormat::MonoA32Float:
            return 8;

        case OP_PixelFormat::RGBA32Float:
            return 16;

        default:
            return 0;
    }
}

void
bindSurface(depthify::CudaStatus& st, cudaSurfaceObject_t* surface, cudaArray_t array)
{
    if (*surface)
    {
        cudaResourceDesc desc;
        if (cudaGetSurfaceObjectResourceDesc(&desc, *surface) == cudaSuccess &&
            desc.resType == cudaResourceTypeArray && desc.res.array.array == array)
            return;

        CUDA_CHECK(st, cudaDestroySurfaceObject(*surface));
        *surface = 0;
    }

    cudaResourceDesc desc{};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;
    CUDA_CHECK(st, cudaCreateSurfaceObject(surface, &desc));
}

}

namespace depthify {

DepthifyTOP::DepthifyTOP(const OP_NodeInfo*, TOP_Context* context) :
    myContext(context)
{
    CUDA_CHECK(myStatus, cudaStreamCreateWithFlags(&myStream, cudaStreamNonBlocking));
}

DepthifyTOP::~DepthifyTOP()
{
    if (myInSurface)
        cudaDestroySurfaceObject(myInSurface);
    if (myOutSurface)
        cudaDestroySurfaceObject(myOutSurface);
    if (myStream)
        cudaStreamDestroy(myStream);
}

void
DepthifyTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void* reserved)
{
    try
    {
        cook(output, inputs);
    }
    catch (...)
    {
        myError = "Unhandled internal error, output is disabled.";
    }
}

void
DepthifyTOP::cook(TOP_Output* output, const OP_Inputs* inputs)
{
    myError.clear();

    if (!myStatus.ok())
    {
        myError = std::string("CUDA error in ") + myStatus.call + ": " + cudaGetErrorString(myStatus.code);
        return;
    }

    if (inputs->getNumInputs() < 1)
    {
        myError = "Connect a TOP to the input.";
        return;
    }

    const OP_TOPInput* in = inputs->getInputTOP(0);
    const OP_TextureDesc& desc = in->textureDesc;

    if (!desc.width || !desc.height)
        return;

    if (desc.texDim != OP_TexDim::e2D)
    {
        myError = "Input must be a 2D texture.";
        return;
    }

    const int bytes = pixelBytes(desc.pixelFormat);
    if (!bytes)
    {
        myError = "Input pixel format is not supported.";
        return;
    }

    OP_CUDAAcquireInfo acquire;
    acquire.stream = myStream;
    const OP_CUDAArrayInfo* inArray = in->getCUDAArray(acquire, nullptr);
    if (!inArray)
        return;

    TOP_CUDAOutputInfo outInfo;
    outInfo.textureDesc = desc;
    outInfo.stream = myStream;
    const OP_CUDAArrayInfo* outArray = output->createCUDAArray(outInfo, nullptr);
    if (!outArray)
        return;

    if (!myContext->beginCUDAOperations(nullptr))
        return;

    bindSurface(myStatus, &myInSurface, inArray->cudaArray);
    bindSurface(myStatus, &myOutSurface, outArray->cudaArray);

    if (myStatus.ok())
        CUDA_CHECK(myStatus, passthrough(myInSurface, myOutSurface,
                                         desc.width, desc.height, bytes, myStream));

    myContext->endCUDAOperations(nullptr);

    if (!myStatus.ok())
        myError = std::string("CUDA error in ") + myStatus.call + ": " + cudaGetErrorString(myStatus.code);
}

void
DepthifyTOP::getErrorString(OP_String* error, void*)
{
    if (!myError.empty())
        error->setString(myError.c_str());
}

}
