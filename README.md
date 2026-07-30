# depthify

Real-time monocular depth estimation as a TouchDesigner TOP. TensorRT inference on the input
texture, GPU-resident end to end. Windows x64, NVIDIA only.

Operator type `depthify`, label `Depthify`, family TOP. One input, one output.

## Status

Milestone 0. The operator loads in TouchDesigner 2025.30000 and passes its input texture
through unmodified via CUDA surface objects. No inference yet.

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
