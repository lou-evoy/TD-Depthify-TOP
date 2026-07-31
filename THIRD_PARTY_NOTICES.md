# Third party notices

depthify embeds the model weights listed below. Each is redistributed under a permissive
licence that allows commercial use. Weights are converted to fp16 ONNX by
`tools/export_onnx.py`; the parameters are unchanged from the published checkpoints.

## Embedded models

### DA3-SMALL

- Source: https://huggingface.co/depth-anything/DA3-SMALL
- Licence: Apache-2.0
- Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
- Build option: `DEPTHIFY_EMBED_TIER1`

### DA3-BASE

- Source: https://huggingface.co/depth-anything/DA3-BASE
- Licence: Apache-2.0
- Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
- Build option: `DEPTHIFY_EMBED_TIER2`

### DA3MONO-LARGE

- Source: https://huggingface.co/depth-anything/DA3MONO-LARGE
- Licence: Apache-2.0
- Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
- Build option: `DEPTHIFY_EMBED_TIER3`

All are from the Depth Anything 3 release. The model cards request the following citation:

```
@article{depthanything3,
  title={Depth Anything 3: Recovering the visual space from any views},
  author={Haotong Lin and Sili Chen and Jun Hao Liew and Donny Y. Chen and Zhenyu Li
          and Guang Shi and Jiashi Feng and Bingyi Kang},
  journal={arXiv preprint},
  year={2025}
}
```

Apache-2.0 licence text: https://www.apache.org/licenses/LICENSE-2.0

## Excluded models

These Depth Anything 3 variants are licensed CC BY-NC 4.0 and must never be embedded, as
depthify is distributed commercially. Verified against the repository metadata on
2026-07-30.

| Model | Licence |
|---|---|
| DA3-LARGE | CC BY-NC 4.0 |
| DA3-LARGE-1.1 | CC BY-NC 4.0 |
| DA3-GIANT-1.1 | CC BY-NC 4.0 |
| DA3NESTED-GIANT-LARGE-1.1 | CC BY-NC 4.0 |
| Depth Anything V2 Base / Large / Giant | CC BY-NC 4.0 |
| Ultralytics YOLO26-depth | AGPL-3.0 unless enterprise licensed |

The licence split follows model size but is not monotonic in it: DA3MONO-LARGE and
DA3METRIC-LARGE are Apache-2.0 while DA3-LARGE is not. Check the model card of any variant
before adding it, and do not infer a weight licence from the repository's code licence.

## Build and runtime dependencies

Neither is redistributed with depthify.

- **TensorRT 10.9.0**, NVIDIA. The plugin links the runtime that ships inside
  TouchDesigner's `bin` directory. Headers and import libraries are used at build time only.
- **CUDA Toolkit 13.3**, NVIDIA. `cudart` is statically linked under the terms of the CUDA
  Toolkit EULA, which permits redistribution of the runtime in linked form.

TouchDesigner SDK headers (`TOP_CPlusPlusBase.h`, `CPlusPlus_Common.h`) are owned by
Derivative Inc. and are read from a local TouchDesigner installation at build time. They are
not vendored into this repository.

## Developer tooling

`tools/export_onnx.py` imports `depth_anything_3` (Apache-2.0, ByteDance Ltd.) along with
PyTorch, ONNX and ONNX Runtime. None of these are dependencies of the plugin or of
`bench.exe`; they run only when regenerating the embedded ONNX files.
