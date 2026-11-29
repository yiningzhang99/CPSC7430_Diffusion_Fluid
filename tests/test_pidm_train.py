"""Tests for pidm/config.py and pidm/train.py on a tiny synthetic dataset (CPU, a few seconds)."""
import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pidm.config import from_dict  # noqa: E402
from pidm.train import load_trained_model, train  # noqa: E402


def tiny_config(tmp_path, conditional, n_steps):
    path = tmp_path / "traj.npy"
    if not path.exists():
        np.save(path, np.random.default_rng(0).normal(size=(6, 5, 16, 16)).astype(np.float32))
    return from_dict({
        "data": {"path": str(path)},
        "model": {"resolution": 16, "ch": 16, "ch_mult": [1, 2], "conditional": conditional},
        "train": {"out_dir": str(tmp_path / "run"), "n_steps": n_steps, "batch_size": 2,
                  "log_every": 1, "ckpt_every": 2, "sample_every": 100},
    })


def test_unknown_config_key_is_rejected():
    with pytest.raises(ValueError):
        from_dict({"train": {"n_step": 10}})


@pytest.mark.parametrize("conditional", [False, True])
def test_train_resume_and_load(tmp_path, conditional):
    train(tiny_config(tmp_path, conditional, n_steps=2), device="cpu")
    ckpt = train(tiny_config(tmp_path, conditional, n_steps=4), device="cpu")     # resumes at step 2
    with open(tmp_path / "run" / "log.csv") as f:
        steps = [int(r["step"]) for r in csv.DictReader(f)]
    assert steps == [1, 2, 3, 4]
    assert torch.load(ckpt, weights_only=False)["step"] == 4

    model, normalizer, cfg = load_trained_model(str(ckpt))
    assert model.conditional == conditional and cfg.model.resolution == 16
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 16, 16), torch.zeros(1))
    assert out.shape == (1, 3, 16, 16) and torch.isfinite(out).all()
