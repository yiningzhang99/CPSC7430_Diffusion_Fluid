"""Turn low-resolution flow fields back into high-resolution ones with a diffusion model (paper Table 1).

Examples:
    # the paper's 8x task (256 -> 32 -> 256) with the authors' trained network
    python scripts/reconstruct.py --task 8x --t0 320 --steps 32 --smooth 5 --n-windows 40
    # 4x task (64 -> 16 -> 64) with our own model trained by scripts/train.py
    python scripts/reconstruct.py --ckpt runs/km64_cond/ckpt.pt --task 4x

Whole process, step by step (the file doing the work is in brackets):

 1. LOAD DATA                                                             [shared/data.py]
    Read the vorticity simulations (256x256, or 64x64 for our own models). Keep the last 4 of 40
    simulations for testing.
    One sample = 3 consecutive snapshots (the PDE needs a time derivative).

 2. MAKE THE LOW-RESOLUTION INPUT                                         [shared/operators.py]
    Keep every 8th grid point (or average 8x8 blocks), then blow it back up to full size by
    repeating each value. Also compute plain bicubic interpolation as the baseline to beat.

 3. SCALE TO THE NETWORK'S RANGE                                          [pidm/data.py]
    x = (w - mean) / std, with mean and std of the training data.

 4. ADD NOISE (partially)                                                 [pidm/diffusion.py]
    Pretend the blurry input is a clean image and add Gaussian noise up to step t0 (e.g. 320 of 1000):
        x_t0 = sqrt(a_t0) * x_input + sqrt(1 - a_t0) * noise          a_t = alpha_bar_t (noise schedule)
    Small details are drowned in noise, large structures survive.

 5. REMOVE THE NOISE, ONE STEP AT A TIME (DDIM sampling)                  [pidm/sampling.py]
    For t = t0, t0-10, ..., 0:
      a) PHYSICS RESIDUAL: how badly x_t breaks the vorticity equation,   [pidm/physics.py]
         r = dw/dt + u.grad(w) - lap(w)/Re - forcing
      b) GRADIENT of mean(r^2) w.r.t. x_t: the direction that breaks the  [pidm/guidance.py]
         physics most. It is the condition c.
      c) PREDICT THE NOISE with the UNet, which also sees c:               [pidm/unet.py]
         eps = UNet(x_t, t, c)
      d) DENOISE: estimate the clean field, then step to the next, less noisy level:
         x0_hat = (x_t - sqrt(1 - a_t) * eps) / sqrt(a_t)
         x_next = sqrt(a_next) * x0_hat + sqrt(1 - a_next) * eps
      e) PHYSICS CORRECTION: x_next = x_next - lam * c (move against the gradient, paper Eq. 9)
      f) optional, our improvement B (--mc): MEASUREMENT CONSISTENCY        [pidm/measurement.py]
         correct x0_hat so that its low-res version equals the input again
    Optionally repeat steps 4-5 K times, feeding the output back in (paper Algorithm 2).

 6. SCALE BACK AND SCORE                                                  [shared/metrics.py]
    w = x * std + mean. Compare with the true field:
      L2 error      = root-mean-square difference per snapshot (paper Eq. 11; lower is better)
      equation loss = mean r^2 / mean w^2 (paper Eq. 12). The true field itself is not 0, so it
                      is printed too as the reference.
    Results go to <out>/metrics.json and <out>/comparison.png.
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

from pidm import guidance, measurement, sampling  # noqa: E402
from pidm.data import Normalizer  # noqa: E402
from pidm.diffusion import Diffusion  # noqa: E402
from pidm.train import load_trained_model  # noqa: E402
from pidm.unet import load_authors_checkpoint  # noqa: E402
from shared import data, metrics, operators  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "original" / "Diffusion-based-Fluid-Super-resolution" / "pretrained_weights"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=None,
                   help="our own checkpoint from scripts/train.py (e.g. runs/km64_cond/ckpt.pt). "
                        "Replaces --model; data, resolution and normalization come from its config")
    p.add_argument("--data", default=None, help="trajectories .npy (default: 256 data, or the checkpoint's data)")
    p.add_argument("--task", choices=["4x", "8x"], default="8x")
    p.add_argument("--model", choices=["conditional", "unconditional"], default="conditional",
                   help="which of the authors' networks to use; the paper uses the conditional one for Table 1")
    p.add_argument("--guidance", choices=["authors", "learned", "none", "x0"], default="authors",
                   help="authors: learned guidance + Eq. 9 step with lambda=1 (their code); "
                        "learned: condition only; none: no physics; x0: learned + gradient step on x0_hat")
    p.add_argument("--lam", type=float, default=1.0, help="step size of the gradient term")
    p.add_argument("--cfg-w", type=float, default=0.0, help="classifier-free guidance weight w")
    p.add_argument("--mc", type=float, default=0.0,
                   help="measurement consistency strength (improvement B, pidm/measurement.py); 0 = off, 1 = full")
    p.add_argument("--mc-stop", type=int, default=0,
                   help="no measurement consistency in the last steps (t < mc-stop), to let the model smooth")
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    if a.ckpt:      # our own model: it carries its config and normalization
        model, normalizer, cfg = load_trained_model(a.ckpt, device=device)
        data_path = Path(a.data or cfg.data.path)
        conditional, model_name = cfg.model.conditional, Path(a.ckpt).parent.name
    else:           # the authors' 256x256 network
        ckpt = WEIGHTS / ("conditional_ckpt_new.pth" if a.model == "conditional" else "baseline_ckpt.pth")
        model = load_authors_checkpoint(str(ckpt), conditional=a.model == "conditional").to(device).eval()
        data_path = Path(a.data or ROOT / "data" / "kf_2d_re1000_256_40seed.npy")
        conditional, model_name, normalizer = a.model == "conditional", a.model, None
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    traj = data.load_trajectories(str(data_path))
    train, test = data.split(traj)
    if normalizer is None:
        normalizer = Normalizer.from_trajectories(train, frame_stride=8)
    idx = np.linspace(0, data.num_windows(test) - 1, a.n_windows).astype(int)
    truth = data.windows(test, idx).astype(np.float64)                  # (N, 3, n, n)
    res = truth.shape[-1]
    out = Path(a.out or ROOT / "results" /
               f"recons{res}_{a.task}_{a.down}_{model_name}_{a.guidance}_mc{a.mc:g}-{a.mc_stop}_t{a.t0}_s{a.steps}_k{a.outer}")
    out.mkdir(parents=True, exist_ok=True)

    low = operators.subsample(truth, f) if a.down == "subsample" else operators.avg_pool(truth, f)
    lifted = operators.nearest_upsample(low, f)
    if a.smooth:
        lifted = operators.truncated_gaussian_smooth(lifted, a.smooth)
    bicubic = operators.bicubic_upsample(low, f)

    diffusion = Diffusion(device=device)
    cond = guidance.PhysicsGradient(normalizer, batch_scale=a.batch_scale)

    if not conditional or a.guidance == "none":
        predict = sampling.model_eps(model)          # a conditional model without c = its unconditional mode
    else:
        predict = guidance.cfg_eps(model, cond, w=a.cfg_w)
    physics_step = {"authors": guidance.residual_descent(cond, a.lam),
                    "x0": guidance.x0_residual_descent(diffusion, cond, a.lam)}.get(a.guidance)
    obs = measurement.Observation(a.down, f)

    recon, t_start = [], time.time()
    for s in range(0, len(idx), a.batch):
        to_gpu = lambda arr: torch.from_numpy(normalizer.normalize(arr[s:s + a.batch])).float().to(device)  # noqa: E731
        x_guide = to_gpu(lifted)
        steps = [physics_step] if physics_step else []
        if a.mc:
            steps.append(measurement.measurement_consistency(diffusion, obs, to_gpu(low), a.mc, a.mc_stop))
        post = guidance.chain(*steps) if steps else None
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
