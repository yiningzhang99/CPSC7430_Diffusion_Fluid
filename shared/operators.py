"""Observation operators: how a low-fidelity input y = A(x) is produced from a high-res field x.

Covers the paper's tasks (uniform downsampling 4x / 8x, sparse random measurements) plus the
inverse "lifting" used to feed the model (nearest-neighbour fill / upsampling, periodic bicubic),
and periodic Gaussian smoothing. The same operators are used for SDEdit inputs, for the
measurement-consistency guidance, and for the bicubic / nearest baselines.
"""
