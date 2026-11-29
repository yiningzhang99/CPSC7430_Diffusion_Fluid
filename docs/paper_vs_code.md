# The paper vs. the authors' code

What the paper (arXiv 2211.14680v2) states, what the authors' code (`original/`) actually does, and
what our re-implementation (`pidm/`) does. Section, equation and table numbers refer to the paper.

## Method

| Topic | Paper | Authors' code | `pidm/` |
|---|---|---|---|
| Base model | DDPM training objective (Eq. 2), DDIM sampling with σ = 0 (Alg. 2) | Same; linear β ∈ [1e-4, 0.02], T = 1000, ε-prediction | Same |
| Reconstruction | Noise the low-fidelity guide to level t ∈ [0, T/2] (Eq. 4), run the reverse chain, repeat K times feeding the output back as the guide (Alg. 2) | Same; the noise level and the number of steps are multiplied by 0.7 at each outer iteration | Same, with the decay schedule exposed as a parameter |
| Sparse inputs | Nearest-neighbour padding, then iterative reconstruction | Inputs are precomputed `.npz` files, already padded | Built from the observation operators in `shared/operators.py` |
| PDE residual | Vorticity form (Eq. 10), Re = 1000, f = −4cos(4y) − 0.1ω; spectral spatial derivatives, central difference in time over 3 frames, Δt = 1/32 | Same | Same; checked against the NumPy reference in `shared/physics.py` |
| Where the residual is evaluated | On the noisy x_t for both the learned conditioning (Eq. 6, Alg. 2 lines 6–7) and the direct gradient guidance (Eq. 9 uses c = ∂r_τi/∂x_τi) | On x_t | Paper mode: on x_t. Improvement: on the Tweedie estimate x̂₀ |
| Learned guidance (conditioning) | "An extra module which encodes the PDE residual gradient"; no further detail | c → 1×1 conv → 3×3 circular conv, concatenated with the `conv_in` features, fused by a 1×1 conv | Same architecture, so the authors' checkpoint loads |
| Scale of the condition c | c = ∂r/∂x | Gradient of the residual averaged over the *batch*, so each sample's c is divided by the batch size B (B = 32 in training, 20 in the sampling configs, 1 in our local runs): at sampling the model sees a condition 32/B times larger than in training | Per-sample gradient (`pidm/physics.py`); when the authors' conditional checkpoint is used, c is divided by 32 so it matches their training |
| Condition dropout p_u | Not stated | 0.1 | 0.1 (configurable) |
| CFG weight w (Alg. 2 line 8) | Formula given, value not stated | 0 in the provided configs | Configurable |
| Learned guidance at sampling | Alg. 2: only the CFG combination ε̃ | Additionally subtracts c from x at every step, i.e. learned *and* linear guidance (λ = 1 in normalized units) | Both terms are separate switches; paper mode reproduces the code |
| Network | UNet with self-attention only at the bottleneck | ch 64, ch_mult [1,1,1,2], 1 res block per level, attention only in the mid block, circular padding, GroupNorm(8) | Same |
| Training hyper-parameters | Not stated | batch 32, Adam lr 2e-4, grad clip 1.0, EMA 0.9999, dropout 0.1; loss is the *sum* of squared errors | Same defaults; EMA with warm-up |
| Normalization | Not stated | Global mean / std of the training trajectories | Same |

## Experimental settings

- **Tasks** (Results): 4× (64→256) and 8× (32→256) uniform downsampling; 5% and 1.5625% random collocation points.
- **All Table 1 diffusion numbers use the model with learned guidance** ("for all the experiments (except the ablation for different guidance methods), we use the same diffusion model (with learned guidance)").
- **"S" in the Implementation section is the starting noise level, not the number of steps** (our inference):
  the text gives S = 320 for 8×, but Table 3 reaches the Table 1 value (L2 1.30) after 32 steps. Both fit t = 320 sampled with a stride of 10.
  Likewise 4× and 5% use t = 160, 114, 80 for K = 3, i.e. about 16, 11 and 8 steps.
- **Gaussian smoothing** with σ = 5 is applied to the inputs of the 8× and 1.5625% tasks. Table 2 shows that it is used for the diffusion model too. In the code this is `torchvision.transforms.GaussianBlur(kernel_size=k, sigma=k)` with periodic padding, k = 5 or 7 depending on the config: the kernel is truncated to a k × k window, so with σ = k it is close to a k × k box average and much weaker than an untruncated Gaussian with σ = 5 grid points. `shared.operators.truncated_gaussian_smooth` reproduces the code's filter; `gaussian_smooth` is the untruncated one.

## Results relevant for our plan

- Table 1 (L2 / equation loss, diffusion vs. bicubic): 4× 0.5622 / 0.2178 vs. 1.3355 / 10.6639; 8× 1.3035 / 0.2039 vs. 2.5179 / 20.0008.
- **Table 3: physics guidance (learned or linear) leaves the final L2 essentially unchanged** (0.93 / 0.93 / 0.93; 1.30 / 1.26 / 1.26).
  It only lowers the equation loss. Improving pointwise accuracy therefore needs something else, e.g. measurement consistency.
- The authors name the lack of an L_p reconstruction term as the main limitation (Conclusion).

### Our reproduction of Table 1 (authors' conditional checkpoint, our sampler, 40 evenly spaced test windows)

Command: `python scripts/reconstruct.py --task 8x` (t0 = 320, 32 steps) or `--task 4x --t0 160 --steps 16 --outer 3`, plus `--down`.
First, a check: on test window 0, with the settings of our phase-1 run, our sampler gives L2 1.89–1.91 (3 seeds) and the authors' code gives 1.900. The implementation therefore matches theirs.

| Task / low-res input | Bicubic L2 / eq. loss | Diffusion L2 / eq. loss |
|---|---|---|
| Paper, 4× | 1.3355 / 10.66 | 0.5622 / 0.2178 |
| 4×, every 4th point | **1.3444** / 9.03 | 1.3220 / 0.272 |
| 4×, 4 × 4 average | 0.5164 / 3.05 | **0.5704 / 0.189** |
| Paper, 8× | 2.5179 / 20.0 | 1.3035 / 0.2039 |
| 8×, every 8th point (+ 5 × 5 blur) | **2.5421** / 13.9 | 2.4467 / 0.225 |
| 8×, 8 × 8 average | 1.1372 / 2.51 | **1.2882 / 0.188** |

The equation loss of the ground truth on these windows is 0.77.

- **The paper's bicubic numbers match point-subsampled inputs, and its diffusion numbers match average-pooled inputs.**
- **With the same input for both methods, diffusion is not better than bicubic in L2.** It is about the same with point sampling and slightly worse with average pooling. Diffusion's clear gain is the equation loss, which ends up close to (in fact below) the ground truth.
- **The official input file does not settle this.** `kmflow_sampled_data_irregnew.npz` (downloaded from figshare in a browser) contains only the 1.5625% sparse task: `idx_lst` has 1024 random grid points per trajectory, the same for all frames, and `u3232` is the truth at those points filled by nearest neighbour. 97% of its pixels agree with `shared.operators.nearest_fill`; the remaining 3% are probably due to how ties are broken. The inputs of the uniform 4× and 8× tasks were not released, so the input mismatch above remains our hypothesis.

## Metrics

- L2 (Eq. 11) is the per-sample RMSE over grid points.
- The equation loss (Eq. 12) is the mean squared residual divided by the mean squared vorticity.
  The "residual" printed by the authors' runner is **not** normalized, so its values are not comparable with Table 1.
