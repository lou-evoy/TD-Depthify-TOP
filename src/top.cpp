#include "top.h"
#include "passthrough.h"
#include "registry.h"
#include "weights.h"

#include <algorithm>
#include <cstring>
#include <vector>

using namespace TD;

namespace {

// slow enough that the mapping stops pumping, fast enough to follow a cut within a second
constexpr float kRangeAlpha = 0.05f;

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

bool
isFloat(OP_PixelFormat f)
{
    switch (f)
    {
        case OP_PixelFormat::RGBA16Float:
        case OP_PixelFormat::RGBA32Float:
        case OP_PixelFormat::Mono16Float:
        case OP_PixelFormat::Mono32Float:
        case OP_PixelFormat::RG16Float:
        case OP_PixelFormat::RG32Float:
        case OP_PixelFormat::A16Float:
        case OP_PixelFormat::A32Float:
        case OP_PixelFormat::MonoA16Float:
        case OP_PixelFormat::MonoA32Float:
        case OP_PixelFormat::RGB11Float:
            return true;
        default:
            return false;
    }
}

// touchdesigner pools its textures, so a recycled cudaArray address can match a surface
// whose backing resource is already gone; these are cheap enough to rebuild every cook
cudaSurfaceObject_t
makeSurface(depthify::CudaStatus& st, cudaArray_t array)
{
    cudaResourceDesc desc{};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;

    cudaSurfaceObject_t surface = 0;
    CUDA_CHECK(st, cudaCreateSurfaceObject(&surface, &desc));
    return surface;
}

cudaTextureObject_t
makeTexture(depthify::CudaStatus& st, cudaArray_t array, bool floatFormat)
{
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = array;

    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = floatFormat ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;

    cudaTextureObject_t texture = 0;
    CUDA_CHECK(st, cudaCreateTextureObject(&texture, &rd, &td, nullptr));
    return texture;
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
    if (myRange)
        cudaFree(myRange);
    if (mySmoothed)
        cudaFree(mySmoothed);
    if (myHistory)
        cudaFree(myHistory);
    if (myStream)
        cudaStreamDestroy(myStream);
}

void
DepthifyTOP::getGeneralInfo(TOP_GeneralInfo* info, const OP_Inputs* inputs, void*)
{
    info->cookEveryFrameIfAsked = true;
    // keep the Version field read-only (runs even when execute early-returns)
    if (inputs)
        inputs->enablePar("Version", false);
}

void
DepthifyTOP::setupParameters(OP_ParameterManager* manager, void*)
{
    {
        OP_NumericParameter np("Active");
        np.label = "Active";
        np.page = "Depth";
        np.defaultValues[0] = 1.0;
        manager->appendToggle(np);
    }
    {
        const int n = modelCount();
        std::vector<const char*> names(n);
        std::vector<const char*> labels(n);
        for (int i = 0; i < n; ++i)
        {
            names[i] = models()[i].menuName;
            labels[i] = models()[i].menuLabel;
        }

        OP_StringParameter sp("Model");
        sp.label = "Model";
        sp.page = "Depth";
        sp.defaultValue = names[0];
        manager->appendMenu(sp, n, names.data(), labels.data());
    }
    {
        OP_StringParameter sp("Resolution");
        sp.label = "Resolution";
        sp.page = "Depth";
        sp.defaultValue = "504";
        manager->appendDynamicStringMenu(sp);
    }
    {
        OP_StringParameter sp("Normalize");
        sp.label = "Normalize";
        sp.page = "Output";
        sp.defaultValue = "auto";
        const char* names[] = {"auto", "fixed"};
        const char* labels[] = {"Auto", "Fixed Range"};
        manager->appendMenu(sp, 2, names, labels);
    }
    {
        OP_NumericParameter np("Temporal");
        np.label = "Temporal";
        np.page = "Output";
        np.defaultValues[0] = 0.0;
        np.minValues[0] = 0.0;
        np.maxValues[0] = 0.95;
        np.clampMins[0] = true;
        np.clampMaxes[0] = true;
        np.minSliders[0] = 0.0;
        np.maxSliders[0] = 0.95;
        manager->appendFloat(np);
    }
    {
        OP_NumericParameter np("Range");
        np.label = "Near Far";
        np.page = "Output";
        np.defaultValues[0] = 0.0;
        np.defaultValues[1] = 10.0;
        np.minSliders[0] = 0.0;
        np.maxSliders[0] = 50.0;
        np.minSliders[1] = 0.0;
        np.maxSliders[1] = 50.0;
        manager->appendFloat(np, 2);
    }
    {
        OP_NumericParameter np("Guidedupsample");
        np.label = "Guided Upsample";
        np.page = "Output";
        manager->appendToggle(np);
    }
    {
        OP_NumericParameter np("Invert");
        np.label = "Invert";
        np.page = "Output";
        manager->appendToggle(np);
    }
    {
        OP_StringParameter sp("Colormap");
        sp.label = "Colormap";
        sp.page = "Output";
        sp.defaultValue = "none";
        const char* names[] = {"none", "turbo", "viridis", "magma"};
        const char* labels[] = {"None", "Turbo", "Viridis", "Magma"};
        manager->appendMenu(sp, 4, names, labels);
    }
    {
        OP_StringParameter sp("Timing");
        sp.label = "Timing";
        sp.page = "Depth";
        sp.defaultValue = "async";
        const char* names[] = {"async", "sync"};
        const char* labels[] = {"Async", "Sync"};
        manager->appendMenu(sp, 2, names, labels);
    }
    // read-only build version on its own tab, matching the other nodes in the family
    {
        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page = "Version";
        sp.defaultValue = kVersion;
        manager->appendString(sp);
    }
}

void
DepthifyTOP::buildDynamicMenu(const OP_Inputs* inputs, OP_BuildDynamicMenuInfo* info, void*)
{
    if (_stricmp(info->name, "Resolution"))
        return;

    const int model = std::min(inputs->getParInt("Model"), modelCount() - 1);
    for (int i = 0; i < variantCount(); ++i)
    {
        if (variants()[i].model != model)
            continue;

        char text[16];
        std::snprintf(text, sizeof(text), "%d", variants()[i].resolution);
        info->addMenuEntry(text, text);
    }
}

bool
DepthifyTOP::ensureEngine(int variant)
{
    if (myVariant != variant)
    {
        const Variant& v = variants()[variant];
        const Blob blob = weights(v.resource);
        if (!blob.valid())
        {
            myError = "The embedded model is missing from this build.";
            return false;
        }

        myBackend.load(blob.data, blob.bytes);
        myBackend.buildOrLoadEngine(
            {models()[v.model].id, v.resolution, v.resolution, Precision::FP16});

        myVariant = variant;
        myResolution = v.resolution;
        myEngineReady = false;
        // depth scale differs per model, so carried-over smoothing state would be wrong
        mySeeded = false;
        myHistorySeeded = false;
        myHasResult = false;
        myInFlight = 0;
        myOldest = -1;
        myNextSlot = 0;
    }

    if (!myEngineReady && myBackend.publish())
    {
        myEngineReady = true;

        const int count = myResolution * myResolution;
        if (count != myHistoryCount)
        {
            if (myHistory)
                cudaFree(myHistory);
            myHistory = nullptr;
            myHistoryCount =
                cudaMalloc(&myHistory, size_t(count) * sizeof(float)) == cudaSuccess ? count : 0;
        }
    }

    if (myBackend.failed())
        myError = myBackend.lastError();
    else if (myBackend.building())
        myWarning = "Building the engine for this model, output is passing through.";

    return myEngineReady;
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
    myWarning.clear();
    // a failure on one cook must not disable the node forever
    myStatus.clear();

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

    const bool active = inputs->getParInt("Active") != 0;
    const bool invert = inputs->getParInt("Invert") != 0;
    const int colormap = inputs->getParInt("Colormap");
    const bool fixedRange = inputs->getParInt("Normalize") != 0;
    const bool sync = inputs->getParInt("Timing") != 0;
    const float temporal = float(inputs->getParDouble("Temporal"));
    const bool guided = inputs->getParInt("Guidedupsample") != 0;
    const bool rgba = colormap > 0;

    double nearPlane = 0.0;
    double farPlane = 0.0;
    inputs->getParDouble2("Range", nearPlane, farPlane);
    const int model = std::min(inputs->getParInt("Model"), modelCount() - 1);
    const char* wanted = inputs->getParString("Resolution");
    const int variant = selectVariant(model, wanted ? std::atoi(wanted) : 504);
    const int resolution = variants()[variant].resolution;

    OP_CUDAAcquireInfo acquire;
    acquire.stream = myStream;
    const OP_CUDAArrayInfo* inArray = in->getCUDAArray(acquire, nullptr);
    if (!inArray)
        return;

    TOP_CUDAOutputInfo outInfo;
    outInfo.textureDesc = desc;
    outInfo.stream = myStream;
    if (active)
        outInfo.textureDesc.pixelFormat =
            rgba ? OP_PixelFormat::RGBA32Float : OP_PixelFormat::Mono32Float;

    const OP_CUDAArrayInfo* outArray = output->createCUDAArray(outInfo, nullptr);
    if (!outArray)
        return;

    if (!myContext->beginCUDAOperations(nullptr))
        return;

    // engine load allocates device memory and creates events, which are only valid
    // against the context touchdesigner makes current inside this window
    if (!myRange)
    {
        CUDA_CHECK(myStatus, cudaMalloc(&myRange, sizeof(float2)));
        CUDA_CHECK(myStatus, cudaMalloc(&mySmoothed, sizeof(float2)));
    }

    const bool ready = active && myStatus.ok() && ensureEngine(variant);

    const cudaSurfaceObject_t outSurface = makeSurface(myStatus, outArray->cudaArray);

    if (!ready)
    {
        const cudaSurfaceObject_t inSurface = makeSurface(myStatus, inArray->cudaArray);
        if (myStatus.ok())
            CUDA_CHECK(myStatus, depthify::passthrough(inSurface, outSurface, desc.width,
                                                       desc.height,
                                                       pixelBytes(desc.pixelFormat), myStream));
        cudaDestroySurfaceObject(inSurface);
    }
    else
    {
        const cudaTextureObject_t inTexture =
            makeTexture(myStatus, inArray->cudaArray, isFloat(desc.pixelFormat));

        const Letterbox box =
            letterbox(int(desc.width), int(desc.height), resolution, resolution);
        const bool bgra = desc.pixelFormat == OP_PixelFormat::BGRA8Fixed;

        if (myStatus.ok())
        {
            if (myInFlight < kSlots)
            {
                CUDA_CHECK(myStatus, preprocess(inTexture, myBackend.inputBinding(myNextSlot),
                                                resolution, resolution, box, bgra, myStream));
                if (!myBackend.enqueue(myNextSlot, myStream))
                    myError = myBackend.lastError();

                if (myOldest < 0)
                    myOldest = myNextSlot;
                myNextSlot = (myNextSlot + 1) % kSlots;
                ++myInFlight;
            }

            // the first frame has nothing to present, and sync mode wants this frame's depth
            if (sync || !myHasResult)
                CUDA_CHECK(myStatus, cudaStreamSynchronize(myStream));

            // never wait otherwise: if nothing has landed, re-present the last depth field
            int retired = -1;
            while (myInFlight > 0 && myBackend.complete(myOldest))
            {
                retired = myOldest;
                myOldest = (myOldest + 1) % kSlots;
                --myInFlight;
            }
            myLatency = myInFlight;

            if (retired >= 0)
            {
                myResultSlot = retired;
                myHasResult = true;
            }

            const float* field = myBackend.outputBinding(myResultSlot);
            if (temporal > 0.0f && myHistoryCount)
            {
                if (retired >= 0)
                {
                    CUDA_CHECK(myStatus, blendDepth(field, myHistory, myHistoryCount, temporal,
                                                    myHistorySeeded, myStream));
                    myHistorySeeded = true;
                }
                field = myHistory;
            }
            else
            {
                myHistorySeeded = false;
            }

            if (fixedRange)
            {
                CUDA_CHECK(myStatus, setRange(mySmoothed, float(nearPlane), float(farPlane),
                                              myStream));
            }
            else
            {
                CUDA_CHECK(myStatus,
                           reduceRange(field, resolution, resolution, box, myRange, myStream));
                CUDA_CHECK(myStatus,
                           smoothRange(myRange, mySmoothed, kRangeAlpha, mySeeded, myStream));
                mySeeded = true;
            }

            CUDA_CHECK(myStatus, postprocess(field, resolution, resolution, outSurface,
                                             int(desc.width), int(desc.height), box,
                                             mySmoothed, invert, rgba, colormap, inTexture,
                                             guided, myStream));
        }

        cudaDestroyTextureObject(inTexture);
    }

    cudaDestroySurfaceObject(outSurface);
    myContext->endCUDAOperations(nullptr);

    if (!myStatus.ok())
        myError = std::string("CUDA error in ") + myStatus.call + ": " +
                  cudaGetErrorString(myStatus.code);
}

int32_t
DepthifyTOP::getNumInfoCHOPChans(void*)
{
    return 6;
}

void
DepthifyTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*)
{
    switch (index)
    {
        case 0:
            chan->name->setString("infer_ms");
            chan->value = myBackend.lastInferenceMs();
            return;
        case 1:
            chan->name->setString("latency_frames");
            chan->value = float(myLatency);
            return;
        case 2:
            chan->name->setString("engine_ready");
            chan->value = myEngineReady ? 1.0f : 0.0f;
            return;
        case 3:
            chan->name->setString("building");
            chan->value = myBackend.building() ? 1.0f : 0.0f;
            return;
        case 4:
            chan->name->setString("vram_mb");
            chan->value = float(myBackend.deviceBytes() >> 20);
            return;
        default:
            chan->name->setString("resolution");
            chan->value = float(myResolution);
            return;
    }
}

bool
DepthifyTOP::getInfoDATSize(OP_InfoDATSize* size, void*)
{
    size->rows = 3;
    size->cols = 2;
    size->byColumn = false;
    return true;
}

void
DepthifyTOP::getInfoDATEntries(int32_t index, int32_t, OP_InfoDATEntries* entries, void*)
{
    char value[512];

    const Model& m = models()[variants()[myVariant < 0 ? 0 : myVariant].model];

    switch (index)
    {
        case 0:
            entries->values[0]->setString("model");
            entries->values[1]->setString(m.displayName);
            return;
        case 1:
            entries->values[0]->setString("license");
            entries->values[1]->setString(m.license);
            return;
        default:
            entries->values[0]->setString("last_error");
            std::snprintf(value, sizeof(value), "%s", myError.empty() ? "none" : myError.c_str());
            entries->values[1]->setString(value);
            return;
    }
}

void
DepthifyTOP::getInfoPopupString(OP_String* info, void*)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "Depthify v%s", kVersion);
    info->setString(buf);
}

void
DepthifyTOP::getErrorString(OP_String* error, void*)
{
    if (!myError.empty())
        error->setString(myError.c_str());
}

void
DepthifyTOP::getWarningString(OP_String* warning, void*)
{
    if (!myWarning.empty())
        warning->setString(myWarning.c_str());
}

}
