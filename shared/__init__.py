"""Code shared by the original implementation (original/) and ours (pidm/).

Everything that must be *identical* on both sides so that comparisons are fair lives here:
data loading and splits, the observation operators that create low-resolution / sparse inputs,
and the evaluation metrics (including an independent NumPy implementation of the PDE residual).

Compatibility rule: this package depends only on NumPy and Matplotlib and must keep running on
Python 3.8 / NumPy 1.22 (the PyTorch 1.7 environment used for original/) as well as on the
PyTorch 2.x environment used for pidm/. Do not import torch here.
"""
