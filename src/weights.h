#pragma once

#include <cstddef>
#include <cstdint>

#define DEPTHIFY_RES_DA3_SMALL_252 101
#define DEPTHIFY_RES_DA3_SMALL_504 102
#define DEPTHIFY_RES_DA3_BASE_252 111
#define DEPTHIFY_RES_DA3_BASE_504 112
#define DEPTHIFY_RES_DA3MONO_LARGE_252 121
#define DEPTHIFY_RES_DA3MONO_LARGE_504 122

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
