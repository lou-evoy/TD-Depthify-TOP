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

| Model | Params | ONNX | Engine | Inference | Licence |
|---|---|---|---|---|---|
| DA3-SMALL | 34.3M | 51.8 MB | 67 MB | 5.09 ms | Apache-2.0 |
| DA3-BASE | 120M | 199.4 MB | 208 MB | 11.69 ms | Apache-2.0 |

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
