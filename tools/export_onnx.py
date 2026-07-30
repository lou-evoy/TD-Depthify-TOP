"""Developer tooling. Exports an embedded model to fp16 ONNX. Never runs at plugin runtime."""

import argparse
import pathlib
import sys

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnxconverter_common import float16
from PIL import Image

PATCH = 14
MAX_PATCHES = 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODELS = {
    "da3-small": ("depth-anything/DA3-SMALL", "apache-2.0"),
    "da3-base": ("depth-anything/DA3-BASE", "apache-2.0"),
    "da3mono-large": ("depth-anything/DA3MONO-LARGE", "apache-2.0"),
    "da3metric-large": ("depth-anything/DA3METRIC-LARGE", "apache-2.0"),
}


def rope_forward(self, tokens, pos):
    cos, sin = self._compute_frequency_components(
        tokens.size(-1) // 2, MAX_PATCHES, tokens.device, tokens.dtype)
    vertical, horizontal = tokens.chunk(2, dim=-1)
    return torch.cat((self._apply_1d_rope(vertical, pos[..., 0], cos, sin),
                      self._apply_1d_rope(horizontal, pos[..., 1], cos, sin)), dim=-1)


def positions(self, batch_size, height, width, device):
    y = torch.arange(height, device=device)
    x = torch.arange(width, device=device)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
    return grid.view(1, height * width, 2).expand(batch_size, -1, -1).clone()


class Mono(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.unsqueeze(1))["depth"][:, 0]


def target_shape(w, h, res):
    scale = res / float(max(w, h))
    return (max(PATCH, round(h * scale / PATCH) * PATCH),
            max(PATCH, round(w * scale / PATCH) * PATCH))


def load_fixture(path, hw):
    img = Image.open(path).convert("RGB").resize((hw[1], hw[0]), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None]


def pearson(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--out", default="models")
    ap.add_argument("--res", type=int, default=504)
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--min-corr", type=float, default=0.999)
    args = ap.parse_args()

    repo, license_id = MODELS[args.model]
    from depth_anything_3.api import DepthAnything3

    net = DepthAnything3.from_pretrained(repo).eval().model
    wrapper = Mono(net).eval()

    # rope keys a python dict on the patch grid size and sizes its frequency table from
    # positions.max(), both of which need concrete ints once shapes are dynamic
    from depth_anything_3.model.dinov2.layers.rope import (
        PositionGetter, RotaryPositionEmbedding2D)
    PositionGetter.__call__ = positions
    RotaryPositionEmbedding2D.forward = rope_forward

    hw = target_shape(args.res, args.res, args.res)
    sample = torch.zeros(1, 3, hw[0], hw[1])

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp32 = out / f"{args.model}.{args.res}.fp32.onnx"

    # static: da3 does its shape arithmetic with python ints, so tracing bakes the grid into
    # rope's position table and the view that merges the batch and view axes
    torch.onnx.export(
        wrapper,
        sample,
        str(fp32),
        input_names=["image"],
        output_names=["depth"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )

    model = onnx.load(str(fp32))
    onnx.checker.check_model(model)
    traced_casts = {n.name for n in model.graph.node if n.op_type == "Cast"}
    half = float16.convert_float_to_float16(model, keep_io_types=True)

    # the converter leaves casts from the traced graph untouched, stranding fp32 tensors among
    # fp16 ones; casts it inserted itself feed ops like Resize that require fp32 by spec
    graph_outputs = {o.name for o in half.graph.output}
    for n in half.graph.node:
        if n.op_type != "Cast" or n.name not in traced_casts or n.output[0] in graph_outputs:
            continue
        for a in n.attribute:
            if a.name == "to" and a.i == onnx.TensorProto.FLOAT:
                a.i = onnx.TensorProto.FLOAT16

    del half.graph.value_info[:]
    half = onnx.shape_inference.infer_shapes(half)
    fp16_path = out / f"{args.model}.{args.res}.fp16.onnx"
    onnx.save(half, str(fp16_path))

    print(f"{args.model}  {license_id}  {fp16_path}  {fp16_path.stat().st_size / 1e6:.1f} MB")

    if not args.fixtures:
        return 0

    import onnxruntime as ort

    sess = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    paths = sorted(p for p in pathlib.Path(args.fixtures).iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:8]

    worst = 1.0
    for p in paths:
        x = load_fixture(p, hw).astype(np.float32)
        with torch.inference_mode():
            ref = wrapper(torch.from_numpy(x)).numpy()
        got = sess.run(["depth"], {"image": x})[0]
        if not np.isfinite(got).all():
            print(f"FAIL {p.name}: non-finite output")
            return 1
        c = pearson(ref, got)
        err = float(np.abs(ref - got).max())
        worst = min(worst, c)
        print(f"  {p.name:34s} {hw[1]}x{hw[0]}  corr {c:.6f}  maxabs {err:.5f}")

    print(f"worst correlation {worst:.6f} (threshold {args.min_corr})")
    return 0 if worst >= args.min_corr else 1


if __name__ == "__main__":
    sys.exit(main())
