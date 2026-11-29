"""PyTorch side of the data pipeline: normalization and the training dataset of 3-frame windows.

Loading, splitting and windowing are in shared/data.py (NumPy) so that original/ and pidm/ see
exactly the same samples; this module only wraps them for PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from shared import data as sdata


@dataclass
class Normalizer:
    """x_normalized = (w - mean) / std with global scalars computed on the training trajectories.

    The network works on normalized fields; the PDE residual needs physical units (`denormalize`).
    """
    mean: float
    std: float

    @classmethod
    def from_trajectories(cls, train, frame_stride: int = 1) -> "Normalizer":
        return cls(*sdata.normalization_stats(train, frame_stride))

    def normalize(self, w):
        return (w - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean


class WindowDataset(Dataset):
    """All 3-frame windows of the given trajectories, normalized, as float32 tensors (3, n, n)."""

    def __init__(self, trajectories, normalizer: Normalizer, in_memory: bool = True):
        # 64x64: the 36 training trajectories take ~190 MB, so loading them is faster than a memmap
        self.traj = np.asarray(trajectories, dtype=np.float32) if in_memory else trajectories
        self.normalizer = normalizer

    def __len__(self):
        return sdata.num_windows(self.traj)

    def __getitem__(self, i):
        return torch.from_numpy(self.normalizer.normalize(sdata.window(self.traj, i)))
