"""Developer tooling. Compares an exported onnx against a fresh torch reference.

Must run in its own process: torch.onnx.export leaves the traced module in a state where
later forward passes return garbage, which silently corrupts an in-process reference.
"""

import argparse
import pathlib
import sys

import numpy as np
import onnxruntime as ort
import torch

from export_onnx import MODELS, Mono, load_fixture, pearson


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("onnx")
    ap.add_argument("--fixtures", default="tests/fixtures")
    ap.add_argument("--res", type=int, default=504)
    ap.add_argument("--min-corr", type=float, default=0.999)
    args = ap.parse_args()

    from depth_anything_3.api import DepthAnything3

    net = DepthAnything3.from_pretrained(MODELS[args.model][0]).eval().model
    wrapper = Mono(net).eval()

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    hw = (args.res, args.res)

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
        worst = min(worst, c)
        print(f"  {p.name:34s} corr {c:.6f}  maxabs {float(np.abs(ref - got).max()):.5f}")

    print(f"worst correlation {worst:.6f} (threshold {args.min_corr})")
    return 0 if worst >= args.min_corr else 1


if __name__ == "__main__":
    sys.exit(main())
