# depthify

Real-time monocular depth estimation as a TouchDesigner TOP. TensorRT inference on the input
texture, GPU-resident end to end. Windows x64, NVIDIA only.

Operator type `depthify`, label `Depthify`, family TOP. One input, one output.

## Status

Milestone 1. Runs DA3-SMALL or DA3-BASE on the input texture and outputs a normalised depth
field, GPU resident end to end. Execution is synchronous, so the first cook after a model
change blocks while the engine builds. Async is milestone 2.

## Models

Measured at 504x504 fp16 on an RTX 5060 Laptop, sm_120.

| Model | Params | Resolution | Engine | Inference | Licence |
|---|---|---|---|---|---|
| DA3-SMALL | 34.3M | 252 | 98 MB | 3.30 ms | Apache-2.0 |
| DA3-SMALL | 34.3M | 504 | 67 MB | 5.09 ms | Apache-2.0 |
| DA3-BASE | 120M | 252 | 215 MB | 8.71 ms | Apache-2.0 |
| DA3-BASE | 120M | 504 | 208 MB | 11.69 ms | Apache-2.0 |
| DA3MONO-LARGE | 350M | 504 | 680 MB | 32.28 ms | Apache-2.0 |

DA3MONO-LARGE cannot sustain 60fps on this hardware. Async execution keeps the network at
rate but the depth field itself updates at roughly 30Hz. Turn `DEPTHIFY_EMBED_TIER3=OFF` to
drop it and 671MB from the plugin.

Each resolution is a separate embedded ONNX, because the export bakes its shape into the
graph. Halving the resolution quarters the patch count but only cuts inference by a third:
the decoder does not shrink with the token count and small shapes underuse the GPU.

Depth increases with distance: near is 0, far is 1. Use Invert to flip that.

Engines are built on first use and cached under `%LOCALAPPDATA%/depthify/engines`. That build
takes 9 to 12 minutes; subsequent loads take under half a second.

## Requirements

- Windows 10/11 x64
- NVIDIA GPU, Turing (sm_75) or newer
- TouchDesigner 2025.32050 or newer

## Install

Copy `depthify.dll` to `%USERPROFILE%/Documents/Derivative/Plugins/` or the project-local
`Plugins/` folder, then restart TouchDesigner.

See [BUILD.md](BUILD.md) to build from source.

## License

Plugin source: see LICENSE. Embedded model weights are Apache-2.0 or MIT and are listed with
their attribution in THIRD_PARTY_NOTICES.md.
