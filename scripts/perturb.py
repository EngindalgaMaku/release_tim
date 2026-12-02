"""
perturb.py -- controlled, deterministic image perturbations for the G2 synthetic-shift experiment family
=======================================================================================================
Design: raporlar/PIPELINE_SPEC.md par. 6c. Applied to the decoded uint8 RGB image right after reading, identically
in both pipelines (cascade_core.read_image -> CHW torch, run_cascade_ad_stage2.read_rgb -> HWC numpy).

Codes ("<kind>:<level>"):
  gain:k     exposure gain, x * k, clipped to [0, 255]
  gamma:g    255 * (x / 255) ** g
  blur:s     Gaussian blur, sigma = s pixels (kernel 2*ceil(3s)+1), reflect padding
  noise:s    additive Gaussian noise, sigma = s/255 of full range, seed = crc32(file name) (reproducible)
  none       identity
All outputs are rounded and clipped back to uint8.
"""
import math
import os
import zlib

import numpy as np
import torch
import torch.nn.functional as F

CONDITIONS = ["gain:0.6", "gain:0.8", "gain:1.25", "gain:1.5", "gamma:0.7", "gamma:1.4", "blur:1", "blur:2", "noise:5"]


def tag(code):
    """Folder-safe tag, e.g. 'gain:0.6' -> 'gain0.6'."""
    return code.replace(":", "")


def _gauss_kernel(sigma, device):
    r = int(math.ceil(3 * sigma)); x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2); return k / k.sum()


def apply_chw(x_u8, code, path=""):
    """x_u8: (3,H,W) uint8 torch tensor (any device). Returns the same type/shape."""
    if not code or code == "none":
        return x_u8
    kind, val = code.split(":"); v = float(val)
    x = x_u8.float()
    if kind == "gain":
        y = x * v
    elif kind == "gamma":
        y = 255.0 * (x / 255.0) ** v
    elif kind == "blur":
        k = _gauss_kernel(v, x.device); r = (len(k) - 1) // 2
        y = x.unsqueeze(0)
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
        y = y[0]
    elif kind == "noise":
        g = torch.Generator(device="cpu").manual_seed(zlib.crc32(os.path.basename(str(path)).encode()) & 0x7FFFFFFF)
        n = torch.randn(x.shape, generator=g) * v
        y = x + n.to(x.device)
    else:
        raise ValueError(f"unknown perturbation: {code}")
    return y.round().clamp(0, 255).to(torch.uint8)


def apply_hwc(img_u8, code, path=""):
    """img_u8: (H,W,3) uint8 numpy array (RGB). Same operation as apply_chw."""
    if not code or code == "none":
        return img_u8
    t = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1)
    return apply_chw(t, code, path).permute(1, 2, 0).contiguous().numpy()


if __name__ == "__main__":   # self-test: both entry points give identical results
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    for c in CONDITIONS:
        a = apply_hwc(img, c, "x.png")
        b = apply_chw(torch.from_numpy(img).permute(2, 0, 1), c, "x.png").permute(1, 2, 0).numpy()
        assert a.dtype == np.uint8 and a.shape == img.shape and (a == b).all(), c
        print(f"{c:<10} mean {img.mean():6.1f} -> {a.mean():6.1f}   max|diff| vs original {np.abs(a.astype(int) - img).max():3d}")
    print("perturb self-test OK")
