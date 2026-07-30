#pragma once

#include <cstddef>
#include <cstdint>

#define DEPTHIFY_RES_DA3_SMALL 101
#define DEPTHIFY_RES_DA3_BASE 102
#define DEPTHIFY_RES_DA3MONO_LARGE 103
#define DEPTHIFY_RES_DA3METRIC_LARGE 104

namespace depthify {

struct Blob
{
    const uint8_t* data = nullptr;
    size_t bytes = 0;

    bool valid() const { return data && bytes; }
};

// weights are RCDATA in this module's image, so they are mapped rather than copied
Blob weights(int resourceId);

}
