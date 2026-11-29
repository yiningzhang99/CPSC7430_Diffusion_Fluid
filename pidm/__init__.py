"""Our re-implementation of the physics-informed diffusion model (Shu, Li & Barati Farimani, 2023).

Modules
-------
unet       UNet noise predictor, adapted from the DDIM code base (attribution in the file);
           parameter names match the authors' checkpoints so their weights can be loaded.
ema        Exponential moving average of weights (with warm-up).
data       Normalization and the PyTorch dataset of 3-frame windows (wraps shared/data.py).
physics    Differentiable (PyTorch) vorticity residual and its gradient, used for guidance.
diffusion  Noise schedule, forward noising q(x_t | x_0), training losses (incl. condition dropout).
sampling   DDIM updates and the SDEdit-style reconstruction loop (paper Algorithm 2).
guidance   Classifier-free physics guidance, residual-gradient guidance (Eq. 9 and an x0-based
           variant) and measurement consistency.
train      Training loop.
config     Typed configuration loaded from YAML files in configs/.
"""
