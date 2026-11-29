"""Super-resolution of Kolmogorov-flow test windows with our sampler (pidm/), as in paper Table 1.

Example (paper 8x setting with the authors' conditional checkpoint):
    python scripts/reconstruct.py --task 8x --t0 320 --steps 32 --smooth 5 --n-windows 40

For every run it reports, on the same test windows, the L2 error (Eq. 11) and the equation loss
(Eq. 12) of the ground truth, the lifted input, bicubic interpolation and the diffusion output,
and saves them to <out>/metrics.json together with a comparison figure.

Low-fidelity input: keep every f-th grid point of the 256x256 truth ("uniform downsampling",
or --down avg for f x f average pooling), lift back by nearest-neighbour repetition, optionally
blur with the authors' k x k Gaussian.

Flow (file that implements each step on the right):

    data/kf_2d_re1000_256_40seed.npy
        |  split 36 train / 4 test trajectories, cut 3-frame windows       shared/data.py
        v
    truth windows (N, 3, 256, 256) --------------------------------------------+
        |  subsample / avg_pool by f, nearest_upsample, optional blur          |  shared/operators.py
        v                                                                      |
    low-fidelity guide ---> bicubic baseline                                   |
        |  normalize with train mean/std                                       |  pidm/data.py
        v                                                                      |
    +-- Algorithm 2 (repeat K times) ------------------------------------+     |  pidm/sampling.py
    |  add noise up to t0                     q_sample                   |     |  pidm/diffusion.py
    |  for t = t0 ... 0 (DDIM):                                          |     |
    |     c   = residual gradient of x_t      PhysicsGradient            |     |  pidm/guidance.py, pidm/physics.py
    |     eps = UNet(x_t, t, c)               cfg_eps                    |     |  pidm/unet.py (authors' weights)
    |     x   = DDIM step(x_t, eps)                                      |     |
    |     x   = x - lam * c                   residual_descent (Eq. 9)   |     |
    +--------------------------------------------------------------------+     |
        |  denormalize                                                         |
        v                                                                      v
    reconstruction ------------> L2 (Eq. 11), equation loss (Eq. 12) <---- truth   shared/metrics.py
        v
    <out>/metrics.json, comparison.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from pidm import guidance, sampling  # noqa: E402
from pidm.data import Normalizer  # noqa: E402
from pidm.diffusion import Diffusion  # noqa: E402
from pidm.unet import load_authors_checkpoint  # noqa: E402
from shared import data, metrics, operators  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "original" / "Diffusion-based-Fluid-Super-resolution" / "pretrained_weights"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "kf_2d_re1000_256_40seed.npy"))
    p.add_argument("--task", choices=["4x", "8x"], default="8x")
    p.add_argument("--model", choices=["conditional", "unconditional"], default="conditional",
                   help="the paper uses the conditional (learned-guidance) model for Table 1")
    p.add_argument("--guidance", choices=["authors", "learned", "none", "x0"], default="authors",
                   help="authors: learned guidance + Eq. 9 step with lambda=1 (their code); "
                        "learned: condition only; none: no physics; x0: learned + gradient step on x0_hat")
    p.add_argument("--lam", type=float, default=1.0, help="step size of the gradient term")
    p.add_argument("--cfg-w", type=float, default=0.0, help="classifier-free guidance weight w")
    p.add_argument("--batch-scale", type=float, default=32.0,
                   help="divide the residual gradient by this (authors' training batch size, see pidm/physics.py)")
    p.add_argument("--t0", type=int, default=320)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--outer", type=int, default=1, help="K outer iterations of Algorithm 2")
    p.add_argument("--down", choices=["subsample", "avg"], default="subsample",
                   help="how the low-res field is made: every f-th point (paper) or f x f average pooling")
    p.add_argument("--smooth", type=int, default=0, help="k x k Gaussian blur of the input (0 = none)")
    p.add_argument("--noise-level", choices=["first_step", "authors"], default="first_step")
    p.add_argument("--n-windows", type=int, default=40, help="test windows, evenly spaced over the 4 test trajectories")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    return p.parse_args()


def summarize(name, pred, truth):
    l2 = metrics.l2_error(pred, truth).mean(axis=-1)            # mean over the 3 frames
    eq = metrics.equation_loss(pred, truth)
    return {"method": name, "l2": float(l2.mean()), "equation_loss": float(eq.mean()),
            "l2_per_window": l2.tolist(), "equation_loss_per_window": eq.tolist()}


def main():
    a = parse_args()
    f = {"4x": 4, "8x": 8}[a.task]
    out = Path(a.out or ROOT / "results" / f"recons256_{a.task}_{a.model}_{a.guidance}_t{a.t0}_s{a.steps}_k{a.outer}")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    traj = data.load_trajectories(a.data)
    train, test = data.split(traj)
    normalizer = Normalizer.from_trajectories(train, frame_stride=8)
    idx = np.linspace(0, data.num_windows(test) - 1, a.n_windows).astype(int)
    truth = data.windows(test, idx).astype(np.float64)                  # (N, 3, 256, 256)

    low = operators.subsample(truth, f) if a.down == "subsample" else operators.avg_pool(truth, f)
    lifted = operators.nearest_upsample(low, f)
    if a.smooth:
        lifted = operators.truncated_gaussian_smooth(lifted, a.smooth)
    bicubic = operators.bicubic_upsample(low, f)

    ckpt = WEIGHTS / ("conditional_ckpt_new.pth" if a.model == "conditional" else "baseline_ckpt.pth")
    model = load_authors_checkpoint(str(ckpt), conditional=a.model == "conditional").to(device).eval()
    diffusion = Diffusion(device=device)
    cond = guidance.PhysicsGradient(normalizer, batch_scale=a.batch_scale)

    if a.model == "unconditional" or a.guidance == "none":
        predict = sampling.model_eps(model)          # a conditional model without c = its unconditional mode
    else:
        predict = guidance.cfg_eps(model, cond, w=a.cfg_w)
    post = {"authors": guidance.residual_descent(cond, a.lam),
            "x0": guidance.x0_residual_descent(diffusion, cond, a.lam)}.get(a.guidance)

    recon, t_start = [], time.time()
    for s in range(0, len(idx), a.batch):
        x_guide = torch.from_numpy(normalizer.normalize(lifted[s:s + a.batch])).float().to(device)
        x = sampling.reconstruct(diffusion, x_guide, predict, t0=a.t0, n_steps=a.steps, n_outer=a.outer,
                                 post_step=post, noise_level=a.noise_level)
        recon.append(normalizer.denormalize(x.double().cpu().numpy()))
        print(f"  {min(s + a.batch, len(idx))}/{len(idx)} windows, {time.time() - t_start:.0f}s", flush=True)
    recon = np.concatenate(recon)

    rows = [summarize("ground truth", truth, truth), summarize("input (lifted)", lifted, truth),
            summarize("bicubic", bicubic, truth), summarize("diffusion (ours)", recon, truth)]
    print(f"\n{'method':<18}{'L2':>10}{'eq. loss':>12}")
    for r in rows:
        print(f"{r['method']:<18}{r['l2']:>10.4f}{r['equation_loss']:>12.4f}")
    (out / "metrics.json").write_text(json.dumps({"args": vars(a), "window_indices": idx.tolist(),
                                                  "normalizer": vars(normalizer), "results": rows}, indent=1))
    np.save(out / "recon_first4.npy", recon[:4].astype(np.float32))

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for axi, (name, field) in zip(ax, [("truth", truth), ("input", lifted), ("bicubic", bicubic), ("diffusion", recon)]):
        axi.imshow(field[0, 1].T, origin="lower", cmap="twilight", vmin=truth[0, 1].min(), vmax=truth[0, 1].max())
        axi.set_title(name)
        axi.axis("off")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
