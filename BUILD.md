# Build

## Verified toolchain

| Component | Version used |
|---|---|
| TouchDesigner | 2025.32050, API `TOPCPlusPlusAPIVersion = 12` |
| CUDA Toolkit | 13.3.33 |
| MSVC | 14.51.36231 (VS 18.6.2, `cl` 19.51.36246) |
| Windows SDK | 10.0.26100.0 |
| CMake | 4.3.3 |
| GPU | RTX 5060 Laptop, sm_120, driver 595.71 |

CUDA 13.3 accepts MSVC 19.51 without `-allow-unsupported-compiler`. If a future toolkit
rejects the host compiler, configure with `-DDEPTHIFY_ALLOW_UNSUPPORTED_COMPILER=ON` or pin
an older toolset via `-T version=14.44`.

## CUDA runtime major version

TouchDesigner bundles `cudart64_12.dll` (CUDA 12.8) but depthify builds against CUDA 13.3 and
links `CUDA::cudart_static`. `cudaArray_t` and `cudaStream_t` are driver-level handles, so
they cross the runtime major boundary; static linkage keeps a second `cudart64_*.dll` out of
TouchDesigner's process. Verify with `dumpbin /dependents depthify.dll` — no `cudart` entry
should appear.

## TensorRT

TouchDesigner 2025.32050 ships the complete TensorRT 10.9.0 stack in `TouchDesigner/bin/`:
`nvinfer_10.dll`, `nvinfer_builder_resource_10.dll`, `nvonnxparser_10.dll`,
`nvinfer_plugin_10.dll`, and the lean and dispatch runtimes. `getInferLibVersion()` returns
`100900`, matching the 10.9.0.34 SDK exactly. depthify redistributes none of it.

Only headers and import libraries are needed at build time. Extract just those from
`TensorRT-10.9.0.34.Windows.win10.cuda-12.8.zip` (6.4 MB of the 1.76 GB archive) and point
`DEPTHIFY_TENSORRT_ROOT` at the result:

```bash
cmake -S . -B build -DDEPTHIFY_TENSORRT_ROOT=C:/SDK/TensorRT-10.9.0.34
```

Do not use the TensorRT Enterprise builds. They are covered by NVIDIA AI Enterprise, which
requires a paid per-GPU entitlement to redistribute, and TouchDesigner ships no `nvinfer_11`
runtime to link against anyway.

### DLL resolution outside TouchDesigner

TouchDesigner's `bin/` is the host executable directory, so the plugin resolves the TensorRT
DLLs with no help. `bench.exe` and the tests have no such host and `bin/` is not on `PATH`,
so TensorRT is **delay-loaded** (`/DELAYLOAD:nvinfer_10.dll`, `/DELAYLOAD:nvonnxparser_10.dll`)
and `depthify::useTouchDesignerRuntime()` calls `AddDllDirectory` before the first TensorRT
symbol is touched. Linking the import libraries normally would bind them at process start,
before `main` can extend the search path.

### CUDA 12 / CUDA 13 interop

TensorRT 10.9 is a CUDA 12.8 build; depthify statically links cudart 13.3. `tests/trt_interop.cpp`
verifies the combination end to end: device memory from `cudaMalloc` and a stream from
`cudaStreamCreateWithFlags`, both cudart 13.3, driving `IExecutionContext::enqueueV3`. Run it
after any toolkit or TouchDesigner upgrade:

```bash
ctest --test-dir build -C Release --output-on-failure
```

## Commands

From an *x64 Native Tools Command Prompt* (matches the other nodes in the family):

```bash
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build --target install_to_td
```

The Visual Studio generator works too if you prefer an IDE build:
`cmake -S . -B build -G "Visual Studio 18 2026" -A x64`, then
`cmake --build build --config Release --target install_to_td`.

`install_to_td` copies `depthify.dll` to `%USERPROFILE%/Documents/Derivative/Plugins/`.

`TD_SDK_DIR` defaults to
`C:/Program Files/Derivative/TouchDesigner/Samples/CPlusPlus/CudaTOP` and must contain
`TOP_CPlusPlusBase.h`. Those headers are Derivative-licensed and are not vendored into this
repository.

## Targets

| Target | Output |
|---|---|
| `depthify_core` | static library, layers 2-6, no TouchDesigner headers |
| `depthify` | `depthify.dll`, TouchDesigner operator shell |
| `bench` | `bench.exe`, harness over `depthify_core` |

## Model export

Not yet implemented. See milestone 3.
