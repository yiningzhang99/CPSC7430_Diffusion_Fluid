"""Training loop for the diffusion model (unconditional, or physics-conditioned).

One training step (paper Eq. 2, see pidm/diffusion.py):
    1. take a batch of clean, normalized 3-frame windows x0
    2. pick a random noise level t per sample and add noise:  x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps
    3. conditional model only: c = residual gradient of x_t (dropped for 10% of the batches)
    4. loss = | eps - UNet(x_t, t, c) |^2,  Adam step with gradient clipping
    5. update the EMA copy of the weights (used for sampling)

Robust to interruptions: <out_dir>/ckpt.pt is rewritten atomically every `ckpt_every` steps and on
Ctrl-C, and running the same command again resumes from it.

Output in <out_dir>:  config.yaml, ckpt.pt, log.csv (step, loss, seconds), samples_<step>.png
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402  (no pyplot: importing this module must not change the backend)
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from shared import data as sdata  # noqa: E402
from shared import metrics  # noqa: E402

from . import sampling  # noqa: E402
from .config import Config, ModelConfig, from_dict  # noqa: E402
from .data import Normalizer, WindowDataset  # noqa: E402
from .diffusion import Diffusion  # noqa: E402
from .ema import EMA  # noqa: E402
from .guidance import PhysicsGradient  # noqa: E402
from .unet import UNet  # noqa: E402


def build_model(m: ModelConfig) -> UNet:
    return UNet(resolution=m.resolution, ch=m.ch, ch_mult=tuple(m.ch_mult), num_res_blocks=m.num_res_blocks,
                attn_resolutions=tuple(m.attn_resolutions), dropout=m.dropout, conditional=m.conditional)


def save_checkpoint(path: Path, **state) -> None:
    """Write to a temporary file first, so a crash during saving never corrupts the last checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_trained_model(ckpt_path: str, ema: bool = True, device="cpu"):
    """Load a model trained with this module. Returns (model in eval mode, normalizer, config)."""
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = from_dict(state["config"])
    model = build_model(cfg.model).to(device)
    model.load_state_dict(state["model"])
    if ema:
        e = EMA(model)
        e.load_state_dict(state["ema"])
        e.copy_to(model)
    return model.eval(), Normalizer(**state["normalizer"]), cfg


def infinite_batches(loader):
    while True:
        yield from loader


@torch.no_grad()
def save_samples(model, diffusion, normalizer, path, n=4, n_steps=50, seed=0):
    """Generate n windows from pure noise with the EMA model; plot their middle frame.

    The title shows the equation loss of the samples (their PDE residual relative to their own
    vorticity), a quick check that the model produces physically plausible flow.
    """
    res = model.resolution
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    x = sampling.sample(diffusion, (n, 3, res, res), sampling.model_eps(model), n_steps=n_steps,
                        device=device, generator=g)
    w = normalizer.denormalize(x.double().cpu().numpy())
    eq = metrics.equation_loss(w, w).mean()
    fig = Figure(figsize=(3 * n, 3.2))
    ax = fig.subplots(1, n)
    for i in range(n):
        ax[i].imshow(w[i, 1].T, origin="lower", cmap="twilight")
        ax[i].axis("off")
    fig.suptitle(f"{path.stem}   equation loss {eq:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return eq


def train(cfg: Config, device: str | None = None) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tc = cfg.train
    out = Path(tc.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    torch.backends.cudnn.benchmark = True

    # data: first 36 trajectories, normalized with their own mean / std
    train_traj, _ = sdata.split(sdata.load_trajectories(cfg.data.path))
    normalizer = Normalizer.from_trajectories(train_traj, cfg.data.stats_frame_stride)
    loader = DataLoader(WindowDataset(train_traj, normalizer), batch_size=tc.batch_size,
                        shuffle=True, drop_last=True, num_workers=0, pin_memory=device == "cuda")
    print(f"{len(loader.dataset)} training windows, normalizer {normalizer}")

    model = build_model(cfg.model).to(device)
    ema = EMA(model, mu=tc.ema_mu)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr)
    diffusion = Diffusion(cfg.diffusion.num_steps, cfg.diffusion.beta_start, cfg.diffusion.beta_end, device)
    condition_fn = PhysicsGradient(normalizer, tc.batch_scale) if cfg.model.conditional else None
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{'conditional' if cfg.model.conditional else 'unconditional'}, device {device}")

    step, seconds_before, ckpt_path = 0, 0.0, out / "ckpt.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        step, seconds_before = state["step"], state.get("seconds", 0.0)
        torch.set_rng_state(state["rng_cpu"].cpu())      # map_location moved it to the GPU
        print(f"resumed from step {step}")

    def checkpoint():
        save_checkpoint(ckpt_path, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        step=step, config=cfg.to_dict(), normalizer=vars(normalizer),
                        rng_cpu=torch.get_rng_state(), seconds=seconds_before + time.time() - t_start)

    log_file = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_file)
    if step == 0:
        log.writerow(["step", "loss", "seconds"])
    batches, losses, t_start = infinite_batches(loader), [], time.time()
    model.train()
    try:
        while step < tc.n_steps:
            x0 = next(batches).to(device, non_blocking=True)
            loss = diffusion.training_loss(model, x0, condition_fn, tc.p_uncond)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            ema.update(model)
            step += 1
            losses.append(loss.item())

            if step % tc.log_every == 0:
                elapsed = seconds_before + time.time() - t_start   # total training time, across resumes
                log.writerow([step, f"{np.mean(losses):.4f}", f"{elapsed:.0f}"])
                log_file.flush()
                print(f"step {step:6d}  loss {np.mean(losses):9.2f}  {elapsed / 60:6.1f} min", flush=True)
                losses = []
            if step % tc.ckpt_every == 0 or step == tc.n_steps:
                checkpoint()
            if step % tc.sample_every == 0 or step == tc.n_steps:
                eq = save_samples(ema.averaged_model(model), diffusion, normalizer, out / f"samples_{step:06d}.png")
                print(f"  saved samples, equation loss {eq:.2f}")
    except KeyboardInterrupt:
        print(f"interrupted at step {step}, saving checkpoint")
        checkpoint()
    finally:
        log_file.close()
    return ckpt_path
