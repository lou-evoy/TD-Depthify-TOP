#include "weights.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace depthify {

Blob
weights(int resourceId)
{
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&weights), &self))
        return {};

    HRSRC found = FindResourceW(self, MAKEINTRESOURCEW(resourceId),
                                reinterpret_cast<LPCWSTR>(RT_RCDATA));
    if (!found)
        return {};

    HGLOBAL loaded = LoadResource(self, found);
    if (!loaded)
        return {};

    Blob blob;
    blob.data = static_cast<const uint8_t*>(LockResource(loaded));
    blob.bytes = SizeofResource(self, found);
    return blob;
}

}
