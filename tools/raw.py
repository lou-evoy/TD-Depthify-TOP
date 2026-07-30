"""Developer tooling. Converts fixtures to the flat rgba the bench reads, and its depth back to png."""

import struct
import sys

import numpy as np
from PIL import Image


def encode(src, dst):
    img = Image.open(src).convert("RGBA")
    with open(dst, "wb") as f:
        f.write(struct.pack("<II", img.width, img.height))
        f.write(np.asarray(img, dtype=np.uint8).tobytes())
    print(f"{src} -> {dst}  {img.width}x{img.height}")


def decode(src, dst):
    with open(src, "rb") as f:
        w, h = struct.unpack("<II", f.read(8))
        d = np.frombuffer(f.read(w * h * 4), dtype=np.float32).reshape(h, w)
    print(f"{src}  {w}x{h}  min {d.min():.4f}  max {d.max():.4f}  finite {np.isfinite(d).all()}")
    Image.fromarray((np.clip(d, 0, 1) * 255).astype(np.uint8)).save(dst)


if __name__ == "__main__":
    {"encode": encode, "decode": decode}[sys.argv[1]](sys.argv[2], sys.argv[3])
