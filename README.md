# Depthify TOP — real-time monocular depth for TouchDesigner (TensorRT)

A custom TOP that runs Depth Anything V3 on the input texture every frame and outputs a
normalised depth field — TensorRT inference, GPU-resident end to end. Near is 0, far is 1
(Invert to flip); output is Mono 32-bit float, or RGBA through the built-in colormaps.
Windows x64, NVIDIA only.

## Demo

<!-- screenshots / GIFs / video go here -->
*Coming soon.*

## Why this one

- **GPU-resident.** The input texture goes straight into TensorRT and the depth comes back
  as a texture — no CPU readback anywhere in the loop.
- **Doesn't stall.** Inference is pipelined across frames (async by default, sync mode
  available), and engines build in the background on first use while the input passes
  through; built engines are cached on disk, so later loads take under half a second.
- **Self-contained.** The models are embedded in the plugin and the TensorRT runtime ships
  inside TouchDesigner itself — nothing to install.
- **Production controls:** auto or fixed depth normalisation, temporal smoothing,
  edge-aware guided upsampling, colormaps, and an Info CHOP with inference time and
  pipeline latency.

## Models

Measured at fp16 on an RTX 5060 Laptop (sm_120):

| Model | Params | Resolution | Engine | Inference | Licence |
|---|---|---|---|---|---|
| DA3-SMALL | 34.3M | 252 | 98 MB | 3.30 ms | Apache-2.0 |
| DA3-SMALL | 34.3M | 504 | 67 MB | 5.09 ms | Apache-2.0 |
| DA3-BASE | 120M | 252 | 215 MB | 8.71 ms | Apache-2.0 |
| DA3-BASE | 120M | 504 | 208 MB | 11.69 ms | Apache-2.0 |
| DA3MONO-LARGE | 350M | 252 | 681 MB | 14.73 ms | Apache-2.0 |
| DA3MONO-LARGE | 350M | 504 | 649 MB | 32.28 ms | Apache-2.0 |

Each resolution is a separate embedded ONNX, because the export bakes its shape into the
graph. `DEPTHIFY_EMBED_TIER3=OFF` drops DA3MONO-LARGE and 1.3 GB from the plugin. Engines
are cached under `%LOCALAPPDATA%/depthify/engines`.

## Getting the node

The compiled plugin isn't distributed in this repo. Precompiled builds will be available to
supporters on **Patreon** *(link coming soon)*. If you'd rather compile it yourself, read on.

## Build it yourself

**Prerequisites**

- TouchDesigner 2025.32050+
- CUDA Toolkit 13.x
- Visual Studio 2022 or 2026 (MSVC, *Desktop development with C++*)
- CMake ≥ 3.24
- TensorRT 10.9 SDK — headers and import libraries only (see [BUILD.md](BUILD.md))
- The exported fp16 ONNX models in `models/` (not committed; see `tools/`)

**Build (Release)**

From an *x64 Native Tools Command Prompt* (so `cl` and `nvcc` are on `PATH`):

```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release ^
      -DDEPTHIFY_TENSORRT_ROOT="C:/SDK/TensorRT-10.9.0.34"
cmake --build build --target install_to_td
```

`install_to_td` copies `depthify.dll` to `%USERPROFILE%\Documents\Derivative\Plugins\`.
Restart TouchDesigner and add the node from **OP Create → TOP → "Depthify"**.

Toolchain details, TensorRT licensing/delay-loading, and the CUDA 12/13 interop notes live
in [BUILD.md](BUILD.md).

## License

Plugin source: see LICENSE. Embedded model weights are Apache-2.0 or MIT and are listed with
their attribution in THIRD_PARTY_NOTICES.md.
