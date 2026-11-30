# Physics-informed Diffusion for Flow Reconstruction: a readable re-implementation

CPSC 7430 final project. We re-implement Shu, Li & Barati Farimani, *A Physics-informed Diffusion
Model for High-fidelity Flow Field Reconstruction* (J. Comput. Phys. 2023,
[arXiv 2211.14680](https://arxiv.org/abs/2211.14680)).

**The idea.** A diffusion model learns what realistic turbulence looks like from high-resolution
simulations only. To sharpen a low-resolution field, we add some noise to it and let the model
remove the noise again. The model fills in realistic small-scale detail. Along the way, the
fluid equation (Navier–Stokes) can steer the result toward physically consistent flow.

> **Status (work in progress).**
> - Done: running the authors' code ([`original/`](original/README.md)). Our model, sampler and
>   physics guidance in `pidm/` load the authors' trained weights and give the same results as their code.
> - Our own 64×64 models are trained (about 1.5 h each on a laptop GPU) and reconstruct well.
> - Measurement consistency (our improvement B) makes diffusion beat bicubic in L2.
> - Three tutorial notebooks walk through the whole method ([`notebooks/`](notebooks/)).
> - Next: polishing, and experiments at 256×256 with the authors' weights.

## How it works

Notation: `a_t` is the noise schedule (`alpha_bar_t`, going from 1 at step 0 to almost 0 at step
1000), `eps` is Gaussian noise. The residual `r` measures how much a field violates the vorticity
equation `dw/dt + u·grad(w) = lap(w)/Re + forcing`.

**Training** (learn to remove noise; `scripts/train.py` → `pidm/train.py`):

```
high-res sample (3 consecutive snapshots)
   │  pick a random noise level t in 0..999 and add noise:
   │      x_t = sqrt(a_t) * x + sqrt(1 - a_t) * eps
   ▼
noisy sample x_t ──(physics-conditioned model only)──► gradient of the residual r(x_t)²  = condition c
   │                                                    (left out 10% of the time)
   ▼
UNet predicts the noise:  eps_pred = UNet(x_t, t, c)
   │
   ▼
loss = | eps − eps_pred |²  →  update the weights, keep a smoothed (EMA) copy for sampling
```

**Reconstruction** (`scripts/reconstruct.py`; its header explains every step):

```
low-res input ─► upscale to 256×256 by repeating values ─► add noise up to a middle level t0 (e.g. 320)
   │
   ▼  repeat for t = t0, t0−10, …, 0
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ residual gradient c of the current field     (how it breaks physics)    │
   │ eps_pred = UNet(x_t, t, c)                   (predict the noise)        │
   │ x0_hat = (x_t − sqrt(1 − a_t)·eps_pred) / sqrt(a_t)   (best clean guess)│
   │ x_next = sqrt(a_next)·x0_hat + sqrt(1 − a_next)·eps_pred   (DDIM step)  │
   │ x_next = x_next − λ·c                        (nudge toward the physics) │
   └─────────────────────────────────────────────────────────────────────────┘
   ▼
high-res reconstruction ─► compare with the truth: L2 error and equation loss
```

## What differs from the paper and the authors' code

The model, noise schedule, sampler and physics equation are the same, so the authors' trained
weights work unchanged. Our tests confirm that we get the same outputs as their code.

- **Simpler code.** The authors have two near-copies of the code (training / inference) and two
  UNet classes. We have one package, one UNet with an on/off switch for the physics condition,
  and one sampling loop into which the guidance methods plug.
- **Tested.** Every part is checked against exact solutions and against the authors' functions (`pytest`).
- **Physics gradient no longer depends on the batch size.** The authors average over the batch,
  so the guidance strength changed with batch size (32 in training, 20 at test time). We compute it per sample.
- **Consistent noise level.** The authors add noise for step 319 but start denoising at step 310;
  we start at the step we noised to. Their behaviour is still available as an option.
- **Smoothing as actually used.** The paper says "Gaussian, σ = 5"; the code uses a small 5×5 or
  7×7 blur. We provide both and say which one each result uses.
- **Small fixes.** An exact Laplacian in the residual. Periodic padding everywhere, including the last layer. Normalization computed from the data: the statistics file shipped with the weights does not match it.
- **Finding.** Our numbers match both columns of the paper's Table 1, but only if the bicubic baseline gets
  point-sampled inputs and the diffusion model gets block-averaged inputs. With the same input,
  diffusion is about as accurate as bicubic in L2; its clear advantage is physical consistency.
  Details: [docs/paper_vs_code.md](docs/paper_vs_code.md).

## Improvements on top of the paper

| Improvement | Why | Status |
|---|---|---|
| EMA with warm-up | Without it, the averaged weights of a short training run are still close to random | done |
| Physics guidance on the clean estimate `x0_hat` instead of the noisy `x_t` | The residual means little on a noisy field | implemented, experiment next |
| Measurement consistency: keep the reconstruction close to the input (`pidm/measurement.py`, `--mc`) | Physics guidance alone does not lower the L2 error (paper Table 3) | done: diffusion now beats bicubic in L2 (below) |
| Low-res → high-res bridge instead of noise → data | Start from the input itself | stretch goal |

**First results with our own 64×64 model** (4× super-resolution, 64 → 16 → 64, 40 test windows,
conditional model, t0 = 320). L2: lower is better. Equation loss: the true field scores 3.0.

| Method | L2 (every 4th point kept) | eq. loss | L2 (4×4 blocks averaged) | eq. loss |
|---|---|---|---|---|
| bicubic | 3.38 | 10.7 | 1.84 | 1.54 |
| diffusion, paper's guidance | 3.49 | 1.10 | 2.20 | 0.63 |
| + measurement consistency | **2.65** | 9.06 | **1.72** | 1.40 |

The paper's method gives physically consistent but less accurate fields; measurement consistency
fixes the accuracy, and the physics guidance keeps the equation loss below bicubic. Reproduce with
`python scripts/reconstruct.py --ckpt runs/km64_cond/ckpt.pt --task 4x --mc 1 --mc-stop 100 [--down avg]`.

## Repository layout

| Folder | Contents |
|---|---|
| [`original/`](original/README.md) | The authors' code with minimal fixes, plus our phase-1 log and results (PyTorch 1.7) |
| `pidm/` | Our re-implementation (PyTorch 2.x) |
| `shared/` | Used by both sides for fair comparison: data, downsampling, metrics, a NumPy reference residual |
| [`notebooks/`](notebooks/) | Guided tutorials, best read in order (outputs included, so they can be read on GitHub):<br>[01 data, physics and noise](notebooks/01_data_and_diffusion.ipynb) · [02 training the diffusion model](notebooks/02_train_diffusion.ipynb) · [03 reconstruction](notebooks/03_reconstruction.ipynb) |
| `scripts/`, `configs/` | Command-line entry points and their settings |
| `tests/` | `pytest` tests |
| `docs/` | Notes, e.g. [paper vs. code](docs/paper_vs_code.md) |

## Setup and quick start

```bash
conda env create -f environment.yml && conda activate pidm2 && pip install -e .
pytest                                                   # run all tests
python scripts/reconstruct.py --task 8x --n-windows 40   # 8x super-resolution with the authors' weights
python scripts/train.py configs/km64_uncond.yml          # train our own 64x64 model (~1.5 h on an RTX 2060)
jupyter lab notebooks/                                   # the tutorials (02 and 03 need the trained models in runs/)
```

Data goes into `data/` (not in git):

| File | Where to get it |
|---|---|
| `kf_2d_re1000_256_40seed.npy` (3.4 GB, required) | [figshare](https://figshare.com/ndownloader/files/39181919) |
| `kmflow_sampled_data_irregnew.npz` (6.7 GB, official sparse inputs) | [figshare](https://figshare.com/ndownloader/files/39214622) (download in a browser) |
| `kf_2d_re1000_64_40seed.npy` (64×64 version) | `python original/scripts/downsample_kf.py` |

The authors' trained weights are expected in `original/Diffusion-based-Fluid-Super-resolution/pretrained_weights/`
(see [original/README.md](original/README.md)).
