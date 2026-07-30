#include "registry.h"
#include "weights.h"

namespace depthify {

namespace {

constexpr Model kModels[] = {
#ifdef DEPTHIFY_HAS_TIER1
    {"da3-small", "da3small", "DA3 Small", "DA3-SMALL", "Apache-2.0",
     "https://huggingface.co/depth-anything/DA3-SMALL", DEPTHIFY_RES_DA3_SMALL, 504},
#endif
#ifdef DEPTHIFY_HAS_TIER2
    {"da3-base", "da3base", "DA3 Base", "DA3-BASE", "Apache-2.0",
     "https://huggingface.co/depth-anything/DA3-BASE", DEPTHIFY_RES_DA3_BASE, 504},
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

static_assert(sizeof(kModels) > 0, "at least one DEPTHIFY_EMBED_TIER option must be ON");
static_assert(attributed(), "every registered model needs a license and a source url");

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

}
