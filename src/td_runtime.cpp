#include "td_runtime.h"

#include <filesystem>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace depthify {

bool
useTouchDesignerRuntime()
{
    std::filesystem::path bin(TD_BIN_DIR);
    bin.make_preferred();
    if (!std::filesystem::exists(bin / "nvinfer_10.dll"))
        return false;

    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    return AddDllDirectory(bin.wstring().c_str()) != nullptr;
}

}
