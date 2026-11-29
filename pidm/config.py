"""Training configuration: plain dataclasses, filled from a YAML file in configs/.

Every field has a default, so a YAML file only lists what differs. Defaults follow the authors'
training setup (batch 32, Adam 2e-4, gradient clipping 1.0, dropout 0.1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import List

import yaml


@dataclass
class DataConfig:
    path: str = "data/kf_2d_re1000_64_40seed.npy"   # (40, 320, n, n) vorticity trajectories
    stats_frame_stride: int = 1                      # use every k-th frame for mean / std (speed on 256)


@dataclass
class ModelConfig:
    resolution: int = 64
    ch: int = 64                                     # channels at the finest level
    ch_mult: List[int] = field(default_factory=lambda: [1, 1, 2])   # 64 -> 32 -> 16
    num_res_blocks: int = 1
    attn_resolutions: List[int] = field(default_factory=list)       # self-attention only in the middle
    dropout: float = 0.1
    conditional: bool = False                        # True: physics-conditioned model (learned guidance)


@dataclass
class DiffusionConfig:
    num_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02


@dataclass
class TrainConfig:
    out_dir: str = "runs/km64_uncond"
    n_steps: int = 20000
    batch_size: int = 32
    lr: float = 2e-4
    grad_clip: float = 1.0
    ema_mu: float = 0.9999
    p_uncond: float = 0.1                            # condition dropout (conditional model only)
    batch_scale: float = 32.0                        # residual gradient / (std * batch_scale), see pidm/physics.py
    seed: int = 0
    log_every: int = 100                             # write the average loss to log.csv
    sample_every: int = 2000                         # save a few EMA samples as a picture
    ckpt_every: int = 1000                           # overwrite <out_dir>/ckpt.pt (training resumes from it)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _fill(cls, values: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def from_dict(d: dict) -> Config:
    sections = {"data": DataConfig, "model": ModelConfig, "diffusion": DiffusionConfig, "train": TrainConfig}
    unknown = set(d) - set(sections)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return Config(**{name: _fill(cls, d.get(name) or {}) for name, cls in sections.items()})


def load_config(path: str) -> Config:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})
