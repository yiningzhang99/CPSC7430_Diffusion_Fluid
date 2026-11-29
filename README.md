# Physics-informed Diffusion for Flow Field Reconstruction — a readable re-implementation

CPSC 7430 final project (Option 2). We re-implement Shu, Li & Barati Farimani,
"A Physics-informed Diffusion Model for High-fidelity Flow Field Reconstruction"
(*J. Comput. Phys.* 2023, [arXiv 2211.14680](https://arxiv.org/abs/2211.14680)).

A diffusion model is trained only on high-resolution 2D turbulence (Kolmogorov flow, Re = 1000).
At test time, a low-resolution or sparsely measured field is partially noised and then denoised
(SDEdit-style), optionally guided by the residual of the Navier–Stokes equations.

> **Status: work in progress.** Phase 1 (running the authors' code) is done, see
> [`original/`](original/README.md). In `pidm/`, the model, sampling and physics guidance are done
> and reproduce the authors' code with their released weights; training is being written.

## Repository layout

| Folder | What it contains | Environment |
|---|---|---|
| [`original/`](original/README.md) | The authors' code with the minimal fixes needed to run it, phase-1 scripts, results and a [step-by-step log](original/REPRO_LOG.md) | PyTorch 1.7 |
| `pidm/` | **Our re-implementation**: UNet, diffusion training, DDIM / SDEdit sampling, physics guidance, measurement consistency | PyTorch 2.x |
| `shared/` | Code both sides use so comparisons are fair: data loading, observation operators (downsampling, sparse sampling), metrics and an independent NumPy PDE residual | NumPy only |
| `scripts/` | Command-line entry points, e.g. [`reconstruct.py`](scripts/reconstruct.py) (Table 1; its docstring has a flow chart of the whole pipeline) | PyTorch 2.x |
| `tests/` | `pytest`: every component is checked against exact solutions and against the authors' code | both |
| `docs/` | Notes, e.g. [differences between the paper and the authors' code](docs/paper_vs_code.md) | |
| `data/` | Dataset and generated inputs (not in git) | |

Planned: `notebooks/` (guided tutorials), `configs/`, `results/`.

## Setup

```bash
conda env create -f environment.yml
conda activate pidm2
pip install -e .
```

Data (into `data/`, not in git):

| File | Source | Used for |
|---|---|---|
| `kf_2d_re1000_256_40seed.npy` (3.4 GB) | [figshare](https://figshare.com/ndownloader/files/39181919) | everything |
| `kmflow_sampled_data_irregnew.npz` (6.7 GB) | [figshare](https://figshare.com/ndownloader/files/39214622), browser only | official 1.5625% sparse inputs |
| `kf_2d_re1000_64_40seed.npy` | `python original/scripts/downsample_kf.py ...` (4 x 4 average) | 64 x 64 experiments |

Quick start (after the setup above):

```bash
pytest                                              # all tests
python scripts/reconstruct.py --task 8x --n-windows 40   # super-resolution with the authors' weights
```
