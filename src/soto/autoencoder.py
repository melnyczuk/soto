"""Autoencoders trained on your own footage, after Terence Broad's
Autoencoding Blade Runner: a network learns to squeeze the clip's frames
through a bottleneck and rebuild them, and only what it learned to keep
comes out the other side. `soto autoencode` trains one; `degrade`'s `ae`
stage runs footage through it.

Two shapes of bottleneck:

- `dense` (Broad's): the whole frame becomes one vector of `latent`
  numbers. The decoder has to rebuild the entire picture from that, so it
  falls back on what it has seen most: the composition holds, detail and
  anything rare goes.
- `conv`: a grid of `latent`-channel cells, each covering 2^depth pixels
  square. Structure stays in place; what each cell can hold is what goes.

Both are VAEs (`kl` weights the pull of the latent towards a unit
Gaussian; 0 makes a plain autoencoder). Training loss is L1 on pixels plus
an L1 on image gradients, so edges count as well as colour.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHS = ("dense", "conv")


def _block_down(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())


def _block_up(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(i, o, 3, 1, 1),
                         nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())


class FootageVAE(nn.Module):
    def __init__(self, width: int, height: int, arch: str = "dense", latent: int = 256, depth: int = 5,
                 base: int = 32):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}")
        m = 2**depth
        if width % m or height % m:
            raise ValueError(f"size must be a multiple of {m}")
        self.cfg = {"width": width, "height": height, "arch": arch, "latent": latent, "depth": depth, "base": base}
        chans = [min(base * 2**i, 512) for i in range(depth + 1)]
        self.enc = nn.Sequential(nn.Conv2d(3, chans[0], 3, 1, 1), nn.SiLU(),
                                 *[_block_down(chans[i], chans[i + 1]) for i in range(depth)])
        self.dec = nn.Sequential(*[_block_up(chans[i + 1], chans[i]) for i in reversed(range(depth))],
                                 nn.Conv2d(chans[0], 3, 3, 1, 1))
        self.grid = (chans[-1], height // m, width // m)
        flat = chans[-1] * (height // m) * (width // m)
        if arch == "dense":
            self.to_z = nn.Linear(flat, 2 * latent)
            self.from_z = nn.Linear(latent, flat)
        else:
            self.to_z = nn.Conv2d(chans[-1], 2 * latent, 1)
            self.from_z = nn.Conv2d(latent, chans[-1], 1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x * 2 - 1)
        if self.cfg["arch"] == "dense":
            h = h.flatten(1)
        mu, logvar = self.to_z(h).chunk(2, 1)
        return mu, logvar.clamp(-20, 10)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_z(z)
        if self.cfg["arch"] == "dense":
            h = h.reshape(-1, *self.grid)
        return (self.dec(h) + 1) / 2

    def forward(self, x: torch.Tensor, temperature: float = 1.0, generator=None):
        mu, logvar = self.encode(x)
        eps = torch.randn(mu.shape, generator=generator).to(mu.device) if temperature else 0
        z = mu + eps * torch.exp(0.5 * logvar) * temperature
        return self.decode(z), mu, logvar


def working_size(src_w: int, src_h: int, long_side: int, multiple: int) -> tuple[int, int]:
    s = long_side / max(src_w, src_h)
    w = max(multiple, round(src_w * s / multiple) * multiple)
    h = max(multiple, round(src_h * s / multiple) * multiple)
    return w, h


def _grad_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dx = lambda t: t[..., :, 1:] - t[..., :, :-1]  # noqa: E731
    dy = lambda t: t[..., 1:, :] - t[..., :-1, :]  # noqa: E731
    return (dx(a) - dx(b)).abs().mean() + (dy(a) - dy(b)).abs().mean()


def train(frames: np.ndarray, out: Path, *, arch: str, latent: int, depth: int, base: int, steps: int,
          batch: int, lr: float, kl: float, flip: bool, dev: torch.device, preview_every: int = 0,
          on_preview=None, seed: int = 0) -> dict:
    """frames: (N, H, W, 3) uint8 at the working size. Saves to `out` as it
    goes (every 500 steps and at the end) and returns the final losses."""
    torch.manual_seed(seed)
    random.seed(seed)
    n, h, w = frames.shape[:3]
    model = FootageVAE(w, h, arch, latent, depth, base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)) * 0.9 + 0.1))
    data = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    from tqdm import tqdm

    bar = tqdm(range(steps), desc="training", unit="step", dynamic_ncols=True)
    stats = {}
    t0 = time.perf_counter()
    for step in bar:
        idx = torch.randint(0, n, (min(batch, n),))
        x = data[idx].to(dev).float() / 255
        if flip and random.random() < 0.5:
            x = x.flip(-1)
        y, mu, logvar = model(x)
        rec = (y - x).abs().mean() + _grad_l1(y, x)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = rec + kl * kld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        stats = {"rec": round(rec.item(), 4), "kl": round(kld.item(), 4)}
        bar.set_postfix(stats)
        if (step + 1) % 500 == 0 or step + 1 == steps:
            save(model, out, steps=step + 1, kl=kl, stats=stats, seconds=round(time.perf_counter() - t0))
        if preview_every and on_preview and (step + 1) % preview_every == 0:
            model.eval()
            with torch.no_grad():
                on_preview(step + 1, model)
            model.train()
    return stats


def save(model: FootageVAE, path: Path, **info) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "info": info}, tmp)
    tmp.replace(path)


def load(path: Path, dev: torch.device) -> FootageVAE:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = FootageVAE(**ck["cfg"])
    model.load_state_dict(ck["state"])
    return model.eval().to(dev)
