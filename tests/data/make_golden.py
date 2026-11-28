"""Regenerate golden_residual_64.npz: residuals computed by the AUTHORS' code (original/).

Run once in the PyTorch 1.7 environment from the repository root:
    python tests/data/make_golden.py
The tests then compare shared/ and pidm/ against these numbers without needing original/ or the data.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "original/Diffusion-based-Fluid-Super-resolution")
sys.argv = sys.argv[:1]
from runners.rs256_guided_diffusion import voriticity_residual  # noqa: E402  (authors' spelling)

data = np.load("data/kf_2d_re1000_64_40seed.npy", mmap_mode="r")
windows = np.stack([np.asarray(data[37, i:i + 3]) for i in (0, 100, 200)]).astype(np.float32)
mean_sq = [voriticity_residual(torch.from_numpy(w[None]).double(), calc_grad=False).item() for w in windows]
grad, _ = voriticity_residual(torch.from_numpy(windows).double())
np.savez_compressed("tests/data/golden_residual_64.npz", windows=windows,
                    mean_sq_residual=np.array(mean_sq), grad_batch=grad.numpy().astype(np.float32))
print("saved", windows.shape, mean_sq)
