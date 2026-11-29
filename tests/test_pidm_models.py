"""Tests for pidm/unet.py and pidm/ema.py.

The UNet must be a drop-in replacement for the authors' networks: same parameter names and the
same outputs. We import their model definitions from original/ (they also run on PyTorch 2),
initialize them randomly, copy the weights into ours and compare outputs. No data or checkpoint
is needed; the test with the released checkpoint runs only if it is present locally.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from pidm.ema import EMA  # noqa: E402
from pidm.unet import UNet, load_authors_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AUTHORS_MODELS = ROOT / "original" / "Diffusion-based-Fluid-Super-resolution" / "models" / "diffusion_new.py"
AUTHORS_CKPT = ROOT / "original" / "Diffusion-based-Fluid-Super-resolution" / "pretrained_weights" / "conditional_ckpt_new.pth"

SMALL = dict(resolution=32, ch=32, ch_mult=(1, 2), num_res_blocks=1, attn_resolutions=(16,))


def authors_module():
    spec = importlib.util.spec_from_file_location("authors_diffusion_new", AUTHORS_MODELS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def authors_config(resolution, ch, ch_mult, num_res_blocks, attn_resolutions):
    model = SimpleNamespace(ch=ch, out_ch=3, ch_mult=list(ch_mult), num_res_blocks=num_res_blocks,
                            attn_resolutions=list(attn_resolutions), dropout=0.0, in_channels=3,
                            resamp_with_conv=True, type="simple", conv_out_padding="circular")
    return SimpleNamespace(model=model, data=SimpleNamespace(image_size=resolution),
                           diffusion=SimpleNamespace(num_diffusion_timesteps=1000))


@pytest.mark.parametrize("conditional", [False, True])
def test_unet_matches_authors_network(conditional):
    torch.manual_seed(0)
    mod = authors_module()
    cls = mod.ConditionalModel if conditional else mod.Model
    # float32: the authors' time embedding is hard-coded to float32. Our attention uses a fused
    # kernel, so outputs agree to float32 round-off rather than bit for bit.
    theirs = cls(authors_config(**SMALL)).eval()
    ours = UNet(conditional=conditional, **SMALL).eval()
    ours.load_state_dict(theirs.state_dict())          # strict: every parameter name must match
    tol = dict(rtol=1e-4, atol=1e-5)

    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([10.0, 700.0])
    with torch.no_grad():
        if conditional:
            c = torch.randn_like(x)
            torch.testing.assert_close(ours(x, t, c), theirs(x, t, c), **tol)
            torch.testing.assert_close(ours(x, t), theirs(x, t), **tol)   # condition dropped
        else:
            torch.testing.assert_close(ours(x, t), theirs(x, t), **tol)


def test_unet_default_size_matches_released_architecture():
    theirs = authors_module().ConditionalModel(authors_config(256, 64, (1, 1, 1, 2), 1, (16,)))
    ours = UNet(conditional=True)
    assert {k: v.shape for k, v in ours.state_dict().items()} == {k: v.shape for k, v in theirs.state_dict().items()}


@pytest.mark.skipif(not AUTHORS_CKPT.exists(), reason="authors' checkpoint not downloaded")
def test_released_conditional_checkpoint_loads():
    model = load_authors_checkpoint(str(AUTHORS_CKPT), conditional=True)
    assert model.conditional


def test_unconditional_unet_rejects_condition():
    model = UNet(**SMALL)
    x = torch.randn(1, 3, 32, 32)
    with pytest.raises(ValueError):
        model(x, torch.zeros(1), torch.zeros_like(x))


def test_ema_warmup_tracks_short_training():
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    ema = EMA(model, mu=0.9999)
    with torch.no_grad():
        model.weight.fill_(1.0)
    for _ in range(1000):
        ema.update(model)
    # without warm-up the shadow would be 1 - 0.9999^1000 = 0.095; with it, it has caught up
    assert ema.shadow["weight"].item() > 0.99
    assert EMA(model, mu=0.9999, warmup=False).decay() == 0.9999


def test_ema_loads_authors_state():
    model = torch.nn.Linear(2, 2)
    ema = EMA(model)
    authors_state = {k: torch.full_like(v, 3.0) for k, v in model.named_parameters()}
    ema.load_state_dict(authors_state)
    averaged = ema.averaged_model(model)
    assert torch.all(averaged.weight == 3.0) and not torch.all(model.weight == 3.0)
