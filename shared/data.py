"""Kolmogorov-flow dataset: loading, train/test split, 3-frame windows, normalization.

Data layout (paper, Implementation section): 40 trajectories x 320 frames on a 256x256 grid,
dt = 1/32 s. The first 36 trajectories are the training set, the last 4 the test set.
Each sample is three consecutive vorticity frames [w_{t-1}, w_t, w_{t+1}] used as channels.
"""
