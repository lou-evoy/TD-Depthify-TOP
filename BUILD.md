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

TouchDesigner ships TensorRT 10.9.0 in `TouchDesigner/bin/` (`nvinfer_10.dll`,
`nvinfer_builder_resource_10.dll`, `nvinfer_plugin_10.dll`, plus the lean and dispatch
runtimes). That directory is the host executable directory, so the plugin resolves them with
no redistribution. Only headers and `nvinfer_10.lib` are needed at build time; install the
TensorRT 10.9 SDK for CUDA 12.x and point `DEPTHIFY_TENSORRT_ROOT` at it.

`bench.exe` has no TouchDesigner host, so it calls `AddDllDirectory` on
`C:/Program Files/Derivative/TouchDesigner/bin` at startup.

## Commands

```bash
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
```

```bash
cmake --build build --config Release
```

```bash
cmake --build build --config Release --target install_to_td
```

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
