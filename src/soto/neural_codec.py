"""Learned image codecs from CompressAI, forward pass only, for `degrade`'s
`nic` stage.

These are the pretrained models of CompressAI's zoo (Ballé et al. 2018's
factorized prior and scale hyperprior, Minnen et al. 2018's mean-scale
hyperprior), rebuilt here in plain torch rather than taken from the
`compressai` package: that pins numpy<2 and pulls in torch-geometric,
pandas and matplotlib, and soto only needs the part of each model that turns
a picture into what the decoder would show. No bitstream is written. In eval
mode CompressAI's entropy models only round the latent (around its learned
medians or the hyperprior's predicted means), and the entropy coding that
follows is lossless, so rounding here gives the same reconstruction as a
real encode and decode at that quality.

`step` widens the rounding past what the model was trained for: latents are
rounded to multiples of `step` instead of 1, which is coarser than quality 1.

Architectures and weights: CompressAI (https://github.com/InterDigitalInc/CompressAI),
BSD 3-Clause Clear License, Copyright (c) 2021-2022 InterDigital Communications, Inc.
Weights are fetched from CompressAI's own S3 bucket on first use.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from soto import config

_ROOT = "https://compressai.s3.amazonaws.com/models/v1"

# (architecture, metric) -> quality -> file name, from compressai/zoo/image.py.
WEIGHTS: dict[tuple[str, str], dict[int, str]] = {
    ("bmshj2018-factorized", "mse"): {
        1: "bmshj2018-factorized-prior-1-446d5c7f", 2: "bmshj2018-factorized-prior-2-87279a02",
        3: "bmshj2018-factorized-prior-3-5c6f152b", 4: "bmshj2018-factorized-prior-4-1ed4405a",
        5: "bmshj2018-factorized-prior-5-866ba797", 6: "bmshj2018-factorized-prior-6-9b02ea3a",
        7: "bmshj2018-factorized-prior-7-6dfd6734", 8: "bmshj2018-factorized-prior-8-5232faa3",
    },
    ("bmshj2018-factorized", "ms-ssim"): {
        1: "bmshj2018-factorized-ms-ssim-1-9781d705", 2: "bmshj2018-factorized-ms-ssim-2-4a584386",
        3: "bmshj2018-factorized-ms-ssim-3-5352f123", 4: "bmshj2018-factorized-ms-ssim-4-4f91b847",
        5: "bmshj2018-factorized-ms-ssim-5-b3a88897", 6: "bmshj2018-factorized-ms-ssim-6-ee028763",
        7: "bmshj2018-factorized-ms-ssim-7-8c265a29", 8: "bmshj2018-factorized-ms-ssim-8-8811bd14",
    },
    ("bmshj2018-hyperprior", "mse"): {
        1: "bmshj2018-hyperprior-1-7eb97409", 2: "bmshj2018-hyperprior-2-93677231",
        3: "bmshj2018-hyperprior-3-6d87be32", 4: "bmshj2018-hyperprior-4-de1b779c",
        5: "bmshj2018-hyperprior-5-f8b614e1", 6: "bmshj2018-hyperprior-6-1ab9c41e",
        7: "bmshj2018-hyperprior-7-3804dcbd", 8: "bmshj2018-hyperprior-8-a583f0cf",
    },
    ("bmshj2018-hyperprior", "ms-ssim"): {
        1: "bmshj2018-hyperprior-ms-ssim-1-5cf249be", 2: "bmshj2018-hyperprior-ms-ssim-2-1ff60d1f",
        3: "bmshj2018-hyperprior-ms-ssim-3-92dd7878", 4: "bmshj2018-hyperprior-ms-ssim-4-4377354e",
        5: "bmshj2018-hyperprior-ms-ssim-5-c34afc8d", 6: "bmshj2018-hyperprior-ms-ssim-6-3a6d8229",
        7: "bmshj2018-hyperprior-ms-ssim-7-8747d3bc", 8: "bmshj2018-hyperprior-ms-ssim-8-cc15b5f3",
    },
    ("mbt2018-mean", "mse"): {
        1: "mbt2018-mean-1-e522738d", 2: "mbt2018-mean-2-e54a039d", 3: "mbt2018-mean-3-723404a8",
        4: "mbt2018-mean-4-6dba02a3", 5: "mbt2018-mean-5-d504e8eb", 6: "mbt2018-mean-6-a19628ab",
        7: "mbt2018-mean-7-d5d441d1", 8: "mbt2018-mean-8-8089ae3e",
    },
    ("mbt2018-mean", "ms-ssim"): {
        1: "mbt2018-mean-ms-ssim-1-5bf9c0b6", 2: "mbt2018-mean-ms-ssim-2-e2a1bf3f",
        3: "mbt2018-mean-ms-ssim-3-640ce819", 4: "mbt2018-mean-ms-ssim-4-12626c13",
        5: "mbt2018-mean-ms-ssim-5-1be7f059", 6: "mbt2018-mean-ms-ssim-6-b83bf379",
        7: "mbt2018-mean-ms-ssim-7-ddf9644c", 8: "mbt2018-mean-ms-ssim-8-0cc7b94f",
    },
}
ARCHITECTURES = sorted({a for a, _ in WEIGHTS})
METRICS = ("mse", "ms-ssim")
# Every model downsamples by 2 four times in g_a (and twice more in h_a).
_MULTIPLE = 64


def _channels(arch: str, quality: int) -> tuple[int, int]:
    """(N, M) per compressai/zoo/image.py's cfgs."""
    big_from = 5 if arch == "mbt2018-mean" else 6
    return (192, 320) if quality >= big_from else (128, 192)


def _conv(i: int, o: int, k: int = 5, s: int = 2) -> nn.Conv2d:
    return nn.Conv2d(i, o, k, stride=s, padding=k // 2)


def _deconv(i: int, o: int, k: int = 5, s: int = 2) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(i, o, k, stride=s, output_padding=s - 1, padding=k // 2)


class _GDN(nn.Module):
    """Generalized divisive normalization, with CompressAI's non-negative
    reparametrization of beta and gamma (stored as sqrt(v + pedestal))."""

    def __init__(self, c: int, inverse: bool = False):
        super().__init__()
        self.inverse = inverse
        self.beta = nn.Parameter(torch.ones(c))
        self.gamma = nn.Parameter(torch.eye(c))
        # CompressAI keeps these as buffers under *_reparam; they're loaded
        # and ignored, since they're constants.
        self.beta_reparam = nn.Module()
        self.gamma_reparam = nn.Module()
        self.beta_reparam.register_buffer("pedestal", torch.tensor([2.0**-36]))
        self.gamma_reparam.register_buffer("pedestal", torch.tensor([2.0**-36]))

    @staticmethod
    def _nonneg(x: torch.Tensor, minimum: float) -> torch.Tensor:
        pedestal = 2.0**-36
        bound = (minimum + pedestal) ** 0.5
        return torch.clamp(x, min=bound) ** 2 - pedestal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        beta = self._nonneg(self.beta, 1e-6)
        gamma = self._nonneg(self.gamma, 0.0).reshape(c, c, 1, 1)
        norm = F.conv2d(x * x, gamma, beta)
        return x * (torch.sqrt(norm) if self.inverse else torch.rsqrt(norm))


class _Bottleneck(nn.Module):
    """Only the learned medians of CompressAI's EntropyBottleneck matter for
    reconstruction; the rest of its state dict is loaded and ignored."""

    def __init__(self, c: int):
        super().__init__()
        self.register_buffer("quantiles", torch.zeros(c, 1, 3))

    def medians(self) -> torch.Tensor:
        return self.quantiles[:, 0, 1].reshape(1, -1, 1, 1)


class NeuralCodec(nn.Module):
    def __init__(self, arch: str, quality: int):
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown nic model {arch!r}: {ARCHITECTURES}")
        self.arch = arch
        n, m = _channels(arch, quality)
        self.g_a = nn.Sequential(_conv(3, n), _GDN(n), _conv(n, n), _GDN(n), _conv(n, n), _GDN(n), _conv(n, m))
        self.g_s = nn.Sequential(_deconv(m, n), _GDN(n, True), _deconv(n, n), _GDN(n, True),
                                 _deconv(n, n), _GDN(n, True), _deconv(n, 3))
        if arch == "mbt2018-mean":
            act = nn.LeakyReLU
            self.h_a = nn.Sequential(_conv(m, n, 3, 1), act(), _conv(n, n), act(), _conv(n, n))
            self.h_s = nn.Sequential(_deconv(n, m), act(), _deconv(m, m * 3 // 2), act(),
                                     _conv(m * 3 // 2, m * 2, 3, 1))
        # Over z for the hyperpriors (N channels), y for the factorized prior (M).
        self.entropy_bottleneck = _Bottleneck(m if arch == "bmshj2018-factorized" else n)

    def load(self, state: dict) -> None:
        own = self.state_dict()
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        missing = [k for k in own if k not in state]
        if missing:
            raise RuntimeError(f"nic weights are missing {missing[:5]}")
        self.load_state_dict({k: state[k] for k in own})

    @staticmethod
    def _round(x: torch.Tensor, around: torch.Tensor | float, step: float) -> torch.Tensor:
        return torch.round((x - around) / step) * step + around

    def forward(self, x: torch.Tensor, step: float = 1.0) -> torch.Tensor:
        """x: (B, 3, H, W) in [0, 1], H and W multiples of 64."""
        y = self.g_a(x)
        if self.arch == "bmshj2018-factorized":
            y_hat = self._round(y, self.entropy_bottleneck.medians(), step)
        elif self.arch == "bmshj2018-hyperprior":
            # The Gaussian conditional has zero means: y is just rounded.
            y_hat = self._round(y, 0.0, step)
        else:
            z = self.h_a(y)
            z_hat = self._round(z, self.entropy_bottleneck.medians(), 1.0)
            _scales, means = self.h_s(z_hat).chunk(2, 1)
            y_hat = self._round(y, means, step)
        return self.g_s(y_hat).clamp(0, 1)


def load(arch: str, quality: int, metric: str, device: torch.device) -> NeuralCodec:
    key = (arch, metric)
    if key not in WEIGHTS:
        raise ValueError(f"no nic weights for {arch} / {metric}; models {ARCHITECTURES}, metrics {list(METRICS)}")
    if quality not in WEIGHTS[key]:
        raise ValueError(f"nic quality must be 1-8, not {quality}")
    name = WEIGHTS[key][quality]
    path = config.NIC_DIR / f"{name}.pth.tar"
    if not path.is_file():
        config.NIC_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {name} (CompressAI, BSD-3-Clause-Clear)...")
        torch.hub.download_url_to_file(f"{_ROOT}/{name}.pth.tar", str(path), progress=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    model = NeuralCodec(arch, quality)
    model.load(state)
    return model.eval().to(device)


def pad_to(x: torch.Tensor, multiple: int = _MULTIPLE) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph, pw = -h % multiple, -w % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, (h, w)
