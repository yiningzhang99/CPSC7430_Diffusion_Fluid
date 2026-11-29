"""Train a diffusion model from a YAML config (see configs/ and pidm/train.py).

    python scripts/train.py configs/km64_uncond.yml
    python scripts/train.py configs/km64_cond.yml --n-steps 500 --out-dir runs/test   # quick test

Running the same command again resumes from <out_dir>/ckpt.pt.
"""
import argparse

from pidm.config import load_config
from pidm.train import train

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("config")
p.add_argument("--n-steps", type=int, help="override train.n_steps")
p.add_argument("--out-dir", help="override train.out_dir")
a = p.parse_args()
cfg = load_config(a.config)
if a.n_steps:
    cfg.train.n_steps = a.n_steps
if a.out_dir:
    cfg.train.out_dir = a.out_dir
train(cfg)
