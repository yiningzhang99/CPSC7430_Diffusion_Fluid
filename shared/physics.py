"""Reference (NumPy) implementation of the 2D Kolmogorov-flow vorticity residual.

    dw/dt + u . grad(w) = (1/Re) lap(w) - 4 cos(4 y) - 0.1 w,   Re = 1000, periodic on (0, 2pi)^2

Spatial derivatives are spectral, dw/dt is a central difference over the three frames (dt = 1/32).
This is the independent "judge": both original/ and pidm/ residuals are tested against it, and the
paper's equation loss (Eq. 12) used for evaluation is computed from it.
"""
