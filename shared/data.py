"""Kolmogorov-flow dataset: loading, train/test split, 3-frame windows, normalization.

Data layout (paper, Implementation section): 40 trajectories x 320 frames on a 256x256 grid,
dt = 1/32 s, stored as one float32 array of shape (40, 320, n, n). The first 36 trajectories are
the training set, the last 4 the test set. Each sample is a window of three consecutive vorticity
frames [w_{t-1}, w_t, w_{t+1}], used as the three input channels of the network.

The window ordering (trajectory-major, frame-minor) is the same as in the authors' code, so sample
index i refers to the same window in original/ and pidm/.
"""
from __future__ import annotations

import numpy as np

N_TEST_TRAJECTORIES = 4      # the last 4 of the 40 trajectories form the test set
WINDOW = 3                   # frames per sample


def load_trajectories(path: str, mmap: bool = True) -> np.ndarray:
    """Load the (n_traj, n_frames, n, n) vorticity array; memory-mapped by default (the 256 file is 3.4 GB)."""
    return np.load(path, mmap_mode="r" if mmap else None)


def split(trajectories: np.ndarray, n_test: int = N_TEST_TRAJECTORIES):
    """Split along the trajectory axis: (train, test) = (all but the last n_test, the last n_test)."""
    return trajectories[:-n_test], trajectories[-n_test:]


def num_windows(trajectories: np.ndarray) -> int:
    """Number of 3-frame windows: (frames - 2) per trajectory."""
    n_traj, n_frames = trajectories.shape[:2]
    return n_traj * (n_frames - WINDOW + 1)


def window(trajectories: np.ndarray, index: int) -> np.ndarray:
    """The index-th 3-frame window, shape (3, n, n), ordered trajectory by trajectory."""
    per_traj = trajectories.shape[1] - WINDOW + 1
    traj, frame = divmod(index, per_traj)
    return np.asarray(trajectories[traj, frame:frame + WINDOW], dtype=np.float32)


def windows(trajectories: np.ndarray, indices=None) -> np.ndarray:
    """Stack several windows into an array of shape (len(indices), 3, n, n); all windows if indices is None."""
    if indices is None:
        indices = range(num_windows(trajectories))
    return np.stack([window(trajectories, i) for i in indices])


def normalization_stats(train: np.ndarray, frame_stride: int = 1):
    """Global mean and standard deviation of the training trajectories (scalars), as in the authors' code.

    frame_stride > 1 estimates the statistics from every k-th frame, which is much faster on the
    memory-mapped 256x256 file and changes the values only in the 4th significant digit.
    """
    sub = np.asarray(train[:, ::frame_stride], dtype=np.float64)
    return float(sub.mean()), float(sub.std())
