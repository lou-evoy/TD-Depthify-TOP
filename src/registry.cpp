#include "registry.h"
#include "weights.h"

namespace depthify {

namespace {

enum Index
{
#ifdef DEPTHIFY_HAS_TIER1
    kDa3Small,
#endif
#ifdef DEPTHIFY_HAS_TIER2
    kDa3Base,
#endif
#ifdef DEPTHIFY_HAS_TIER3
    kDa3MonoLarge,
#endif
};

constexpr Model kModels[] = {
#ifdef DEPTHIFY_HAS_TIER1
    {"da3-small", "da3small", "DA3 Small", "DA3-SMALL", "Apache-2.0",
     "https://huggingface.co/depth-anything/DA3-SMALL"},
#endif
#ifdef DEPTHIFY_HAS_TIER2
    {"da3-base", "da3base", "DA3 Base", "DA3-BASE", "Apache-2.0",
     "https://huggingface.co/depth-anything/DA3-BASE"},
#endif
#ifdef DEPTHIFY_HAS_TIER3
    {"da3mono-large", "da3monolarge", "DA3 Mono Large", "DA3MONO-LARGE", "Apache-2.0",
     "https://huggingface.co/depth-anything/DA3MONO-LARGE"},
#endif
};

constexpr Variant kVariants[] = {
#ifdef DEPTHIFY_HAS_TIER1
    {kDa3Small, 252, DEPTHIFY_RES_DA3_SMALL_252},
    {kDa3Small, 504, DEPTHIFY_RES_DA3_SMALL_504},
#endif
#ifdef DEPTHIFY_HAS_TIER2
    {kDa3Base, 252, DEPTHIFY_RES_DA3_BASE_252},
    {kDa3Base, 504, DEPTHIFY_RES_DA3_BASE_504},
#endif
#ifdef DEPTHIFY_HAS_TIER3
    {kDa3MonoLarge, 252, DEPTHIFY_RES_DA3MONO_LARGE_252},
    {kDa3MonoLarge, 504, DEPTHIFY_RES_DA3MONO_LARGE_504},
#endif
};

constexpr bool
attributed()
{
    for (const Model& m : kModels)
        if (!m.license || !m.license[0] || !m.source || !m.source[0])
            return false;
    return true;
}

constexpr bool
tiled()
{
    for (const Variant& v : kVariants)
        if (v.resolution % 14)
            return false;
    return true;
}

static_assert(sizeof(kModels) > 0, "at least one DEPTHIFY_EMBED_TIER option must be ON");
static_assert(attributed(), "every registered model needs a license and a source url");
static_assert(tiled(), "dinov2 patch embedding requires resolutions divisible by 14");

}

const Model*
models()
{
    return kModels;
}

int
modelCount()
{
    return int(sizeof(kModels) / sizeof(kModels[0]));
}

const Variant*
variants()
{
    return kVariants;
}

int
variantCount()
{
    return int(sizeof(kVariants) / sizeof(kVariants[0]));
}

int
selectVariant(int model, int resolution)
{
    int best = -1;
    int bestDelta = 0;

    for (int i = 0; i < variantCount(); ++i)
    {
        if (kVariants[i].model != model)
            continue;

        const int delta = kVariants[i].resolution > resolution
                              ? kVariants[i].resolution - resolution
                              : resolution - kVariants[i].resolution;
        if (best < 0 || delta < bestDelta)
        {
            best = i;
            bestDelta = delta;
        }
    }

    return best < 0 ? 0 : best;
}

}
