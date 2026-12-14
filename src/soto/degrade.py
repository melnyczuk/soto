"""`soto degrade`: footage worn down by models, as a chain of stages.

Every stage is a model's own round trip: an autoencoder trained on your
footage (`soto autoencode`), a pretrained VAE, a learned image codec, or a
super-resolution model. What survives is what the architecture can carry
through its bottleneck; what comes back is what it learned to put there.

Each stage is a spec, `KIND[:VALUE,key=value,...]`, where a bare VALUE sets
the kind's main parameter. Every stage takes `n`, how many times it's
applied back to back (generations), and the whole chain can be run again
over its own output (`--repeat`):

    ae:fire,n=10                 the `fire` autoencoder, 10 round trips
    vae:wan,n=8                  Wan 2.1's video VAE, 8 round trips
    nic:mbt2018-mean,q=1,n=5     a learned image codec at its lowest bitrate
    upscale:x4plus,order=downup  shrink, then Real-ESRGAN invents it back

Frames stay uint8 (H, W, 3) at the clip's size between stages.
"""

from __future__ import annotations

import itertools
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Frames = Iterator[np.ndarray]


@dataclass
class Context:
    fps: float
    width: int
    height: int
    seed: int
    tmp: Path
    _device: object = None

    @property
    def device(self):
        if self._device is None:
            from soto import device

            self._device = device.pick()
        return self._device


# --- spec parsing ----------------------------------------------------------


@dataclass
class Kind:
    main: str | None  # the parameter a bare value sets
    defaults: dict
    help: str
    make: Callable[[dict], Stage] = field(repr=False, default=None)


def _value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse(spec: str) -> Stage:
    kind_name, _, rest = spec.strip().partition(":")
    kind = KINDS.get(kind_name)
    if kind is None:
        raise ValueError(f"unknown stage {kind_name!r} in {spec!r}: one of {', '.join(KINDS)}")
    params = dict(kind.defaults)
    params.setdefault("n", 1)
    for token in filter(None, (t.strip() for t in rest.split(","))):
        key, eq, val = token.partition("=")
        if not eq:
            if kind.main is None:
                raise ValueError(f"{kind_name} takes no bare value: {token!r} in {spec!r}")
            key, val = kind.main, token
        if key not in params:
            raise ValueError(f"{kind_name} has no {key!r} (in {spec!r}): it takes {', '.join(params)}")
        params[key] = _value(val)
    if not isinstance(params["n"], int) or params["n"] < 1:
        raise ValueError(f"n must be a whole number of generations, 1 or more (in {spec!r})")
    stage = kind.make(params)
    stage.spec = spec.strip()
    stage.kind = kind_name
    stage.validate()
    return stage


class Stage:
    spec = ""
    kind = ""

    def __init__(self, params: dict):
        self.p = params
        self.n: int = params["n"]

    def validate(self) -> None:
        pass

    def apply(self, frames: Frames, ctx: Context) -> Frames:
        raise NotImplementedError

    def settings(self) -> dict:
        return {"stage": self.kind, "spec": self.spec, **self.p}


class _FrameStage(Stage):
    """A stage that works on one frame at a time: all `n` generations of a
    frame are done before the next frame comes in."""

    def setup(self, ctx: Context) -> None:
        pass

    def once(self, frame: np.ndarray, generation: int, ctx: Context) -> np.ndarray:
        raise NotImplementedError

    def apply(self, frames: Frames, ctx: Context) -> Frames:
        self.setup(ctx)
        for frame in frames:
            for g in range(self.n):
                frame = self.once(frame, g, ctx)
            yield frame


# --- resizing ---------------------------------------------------------------

_FILTERS = ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")


def _filter(name: str):
    from PIL import Image

    if name not in _FILTERS:
        raise ValueError(f"filter must be one of {', '.join(_FILTERS)}, not {name!r}")
    return getattr(Image.Resampling, name.upper())


def _resize(frame: np.ndarray, w: int, h: int, flt: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize((w, h), _filter(flt)))


# --- autoencoders trained on the footage ----------------------------------


class Autoencoder(Stage):
    """Runs frames through an autoencoder from `soto autoencode`, at the size
    it was trained at, `n` times, and back to the clip's size. `temp` 0
    decodes the latent's mean; above 0 it samples around it, that much
    of the learned spread, seeded."""

    def validate(self) -> None:
        if self.p["model"] is None:
            raise ValueError("ae needs a model: ae:NAME, trained with `soto autoencode CLIP --name NAME`")
        if float(self.p["temp"]) < 0:
            raise ValueError("ae temp is 0 or more")

    def apply(self, frames: Frames, ctx: Context) -> Frames:
        import torch

        from soto import autoencoder, config

        name = str(self.p["model"])
        path = config.AE_DIR / f"{name}.pt"
        if not path.is_file():
            path = Path(name).expanduser()
        if not path.is_file():
            raise ValueError(f"ae {name!r}: no {config.AE_DIR / (name + '.pt')}; train one with `soto autoencode`")
        model = autoencoder.load(path, ctx.device)
        w, h = model.cfg["width"], model.cfg["height"]
        temp = float(self.p["temp"])
        gen = torch.Generator().manual_seed(ctx.seed)
        batch = max(1, int(self.p["batch"]))
        it = iter(frames)
        while chunk := list(itertools.islice(it, batch)):
            small = np.stack([_resize(f, w, h, "box") for f in chunk])
            x = torch.from_numpy(small).to(ctx.device).permute(0, 3, 1, 2).float() / 255
            with torch.inference_mode():
                for _ in range(self.n):
                    x = model(x, temperature=temp, generator=gen)[0].clamp(0, 1)
            out = (x * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            yield from (_resize(f, ctx.width, ctx.height, str(self.p["up"])) for f in out)


# --- learned upscalers -----------------------------------------------------


class Upscale(_FrameStage):
    """A super-resolution model (Real-ESRGAN by default) and a plain resize,
    either way round: `order=updown` makes the picture bigger with the model
    and shrinks it back; `downup` shrinks it first and lets the model
    invent its way back up."""

    def validate(self) -> None:
        if self.p["order"] not in ("updown", "downup"):
            raise ValueError("upscale order is updown or downup")
        _filter(self.p["down"])

    def setup(self, ctx: Context) -> None:
        import torch
        from spandrel import ModelLoader

        from soto import config

        name = str(self.p["model"])
        if name in config.UPSCALERS:
            url = config.UPSCALERS[name]
            path = config.UPSCALE_DIR / url.rsplit("/", 1)[1]
            if not path.is_file():
                config.UPSCALE_DIR.mkdir(parents=True, exist_ok=True)
                print(f"  downloading {path.name}...")
                torch.hub.download_url_to_file(url, str(path), progress=False)
        else:
            path = Path(name).expanduser()
            if not path.is_file():
                raise ValueError(f"upscale model {name!r}: not one of {', '.join(config.UPSCALERS)} or a file")
        desc = ModelLoader().load_from_file(str(path))
        self.scale = desc.scale
        self.half = ctx.device.type == "cuda" and desc.supports_half
        self.model = desc.model.eval().to(ctx.device)
        if self.half:
            self.model = self.model.half()

    def _run(self, frame: np.ndarray, ctx: Context) -> np.ndarray:
        import torch

        x = torch.from_numpy(frame).to(ctx.device).permute(2, 0, 1)[None].float() / 255
        if self.half:
            x = x.half()
        tile, s = int(self.p["tile"]), self.scale
        _, _, h, w = x.shape
        with torch.inference_mode():
            if not tile or (h <= tile and w <= tile):
                y = self.model(x)
            else:
                pad = 16
                y = torch.zeros(1, 3, h * s, w * s, device=x.device, dtype=x.dtype)
                for top in range(0, h, tile):
                    for left in range(0, w, tile):
                        t0, l0 = max(top - pad, 0), max(left - pad, 0)
                        t1, l1 = min(top + tile + pad, h), min(left + tile + pad, w)
                        out = self.model(x[:, :, t0:t1, l0:l1])
                        bt, bl = min(top + tile, h), min(left + tile, w)
                        y[:, :, top * s:bt * s, left * s:bl * s] = out[
                            :, :, (top - t0) * s:(bt - t0) * s, (left - l0) * s:(bl - l0) * s]
        return (y[0].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    def once(self, frame: np.ndarray, generation: int, ctx: Context) -> np.ndarray:
        w, h, s = ctx.width, ctx.height, self.scale
        if self.p["order"] == "updown":
            return _resize(self._run(frame, ctx), w, h, self.p["down"])
        small = _resize(frame, max(1, round(w / s)), max(1, round(h / s)), self.p["down"])
        big = self._run(small, ctx)
        return big if big.shape[:2] == (h, w) else _resize(big, w, h, "lanczos")


# --- learned image codecs --------------------------------------------------


class Nic(Stage):
    """A learned image codec (CompressAI's pretrained models): what its
    decoder shows after the encoder's latent is rounded, `n` times."""

    def validate(self) -> None:
        from soto import neural_codec

        if self.p["model"] not in neural_codec.ARCHITECTURES:
            raise ValueError(f"nic model must be one of {', '.join(neural_codec.ARCHITECTURES)}")
        if self.p["metric"] not in neural_codec.METRICS:
            raise ValueError(f"nic metric must be one of {', '.join(neural_codec.METRICS)}")
        if not (isinstance(self.p["q"], int) and 1 <= self.p["q"] <= 8):
            raise ValueError("nic q is 1-8 (1 is the lowest bitrate)")
        if float(self.p["step"]) <= 0:
            raise ValueError("nic step must be above 0")

    def apply(self, frames: Frames, ctx: Context) -> Frames:
        import torch

        from soto import neural_codec

        model = neural_codec.load(self.p["model"], self.p["q"], self.p["metric"], ctx.device)
        step = float(self.p["step"])
        batch = max(1, int(self.p["batch"]))
        it = iter(frames)
        while chunk := list(itertools.islice(it, batch)):
            x = torch.from_numpy(np.stack(chunk)).to(ctx.device).permute(0, 3, 1, 2).float() / 255
            x, (h, w) = neural_codec.pad_to(x)
            with torch.inference_mode():
                for _ in range(self.n):
                    x = neural_codec.pad_to(model(x, step)[:, :, :h, :w])[0]
            out = (x[:, :, :h, :w] * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            yield from out


# --- VAEs ------------------------------------------------------------------


class Vae(Stage):
    """Encodes to a VAE's latent and decodes again, `n` times, through
    ComfyUI (which soto already drives for VACE). Wan's VAE is a video VAE:
    it compresses time 4x as well as space 8x, so it's fed `window` frames at
    a time (1 + a multiple of 4). Image VAEs take `window` frames as a batch.
    `quant` rounds the latent to multiples of that step; `noise` adds
    Gaussian noise to it, as a fraction of the latent's own spread."""

    def validate(self) -> None:
        if self.p["quant"] < 0 or self.p["noise"] < 0:
            raise ValueError("vae quant and noise are 0 or more")

    def _load(self):
        from soto import comfy_engine, config

        name = str(self.p["model"])
        path = config.VAE_DIR / config.DEGRADE_VAES[name] if name in config.DEGRADE_VAES else Path(name).expanduser()
        if not path.is_file():
            hint = " (run `soto setup`" + (" --flux" if name == "flux" else "") + ")" if name in config.DEGRADE_VAES else ""
            raise ValueError(f"vae {name!r}: no file at {path}{hint}")
        return comfy_engine.load_vae(path)

    def apply(self, frames: Frames, ctx: Context) -> Frames:
        import torch

        vae = self._load()
        temporal = getattr(vae, "latent_dim", 2) == 3
        window = int(self.p["window"]) if self.p["window"] else (33 if temporal else 8)
        if temporal and (window - 1) % 4:
            raise ValueError(f"vae window must be 1 + a multiple of 4 for a video VAE, not {window}")
        quant, noise = float(self.p["quant"]), float(self.p["noise"])
        gen = torch.Generator().manual_seed(ctx.seed)
        it = iter(frames)
        while chunk := list(itertools.islice(it, window)):
            t = len(chunk)
            if temporal and (t - 1) % 4:
                chunk += [chunk[-1]] * (4 - (t - 1) % 4)
            x = torch.from_numpy(np.stack(chunk)).float() / 255
            h, w = x.shape[1:3]
            ph, pw = -h % 16, -w % 16
            if ph or pw:
                x = torch.nn.functional.pad(x.permute(0, 3, 1, 2), (0, pw, 0, ph), mode="replicate").permute(0, 2, 3, 1)
            with torch.inference_mode():
                for _ in range(self.n):
                    latent = vae.encode(x)
                    if quant:
                        latent = torch.round(latent / quant) * quant
                    if noise:
                        eps = torch.randn(latent.shape, generator=gen).to(latent.device, latent.dtype)
                        latent = latent + eps * latent.float().std().to(latent.dtype) * noise
                    x = vae.decode(latent).reshape(-1, *x.shape[1:])[:len(chunk)].float().cpu()
            yield from (x[:t, :h, :w].clamp(0, 1) * 255).round().byte().numpy()


# --- the kinds -------------------------------------------------------------

KINDS: dict[str, Kind] = {
    "ae": Kind("model", {"model": None, "temp": 0.0, "batch": 8, "up": "bicubic"},
               "an autoencoder trained on footage with `soto autoencode`: model (its name or a path), "
               "temp (latent sampling, 0 = the mean), up (filter back to the clip's size)"),
    "upscale": Kind("model", {"model": "x4plus", "order": "updown", "down": "box", "tile": 512},
                    "super-resolution and back: model (x4plus, x2plus, general, anime, or a path), "
                    "order (updown, downup), down filter, tile (px, 0 = whole frame)"),
    "nic": Kind("model", {"model": "mbt2018-mean", "q": 1, "metric": "mse", "step": 1.0, "batch": 4},
                "learned image codec: model (bmshj2018-factorized, bmshj2018-hyperprior, mbt2018-mean), "
                "q (1-8), metric (mse, ms-ssim), step (latent rounding step; >1 is below the lowest bitrate)"),
    "vae": Kind("model", {"model": "wan", "window": 0, "quant": 0.0, "noise": 0.0},
                "VAE round trip via ComfyUI: model (wan, flux, or a path), window (frames per call; "
                "wan 33, image VAEs 8), quant (latent rounding step), noise (latent noise, x its spread)"),
}
for _name, _cls in (("ae", Autoencoder), ("vae", Vae), ("nic", Nic), ("upscale", Upscale)):
    KINDS[_name].make = _cls


def stages_help() -> str:
    return "\n".join(f"  {name}: {kind.help}; n (generations)" for name, kind in KINDS.items())


# --- running a chain -------------------------------------------------------


def read(path: Path, fps: float, start: float | None = None, duration: float | None = None,
         size: tuple[int, int] | None = None) -> Frames:
    """Every frame of `path` (or the stretch from `start`, `duration` long),
    as constant-rate uint8 RGB."""
    if size is None:
        from soto import video

        size = video.frame_size(path)
    w, h = size
    cmd = ["ffmpeg", "-loglevel", "error", *(["-ss", f"{start}"] if start else []), "-i", str(path),
           *(["-t", f"{duration}"] if duration else []), "-vf", f"fps={fps}", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3
    try:
        while len(raw := proc.stdout.read(n)) == n:
            yield np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()


def chain(frames: Frames, stages: list[Stage], ctx: Context) -> Frames:
    for stage in stages:
        frames = stage.apply(frames, ctx)
    return frames


def counted(frames: Iterable[np.ndarray], total: int | None, label: str) -> Frames:
    from tqdm import tqdm

    yield from tqdm(frames, total=total, desc=label, unit="f", dynamic_ncols=True, leave=False)


def write_lossless(frames: Frames, path: Path, fps: float) -> int:
    from soto import video

    return video.write_lossless(frames, fps, path)


def finish(lossless: Path, output: Path, fps: float, audio_from: Path | None, start: float | None,
           duration: float | None) -> None:
    """`lossless` (FFV1) as `output`, in the codec its suffix calls for
    (.mov ProRes 422 HQ, .mkv FFV1, else H.264), with `audio_from`'s audio."""
    from soto import video

    suffix = output.suffix.lower()
    vcodec = ["-c:v", "copy"] if suffix == ".mkv" else video._PRORES if suffix == ".mov" else video._H264
    acodec = ["-c:a", "pcm_s16le"] if suffix == ".mov" else ["-c:a", "aac"] if suffix == ".mp4" else ["-c:a", "copy"]
    audio = []
    if audio_from is not None:
        audio = [*(["-ss", f"{start}"] if start else []), *(["-t", f"{duration}"] if duration else []),
                 "-i", str(audio_from)]
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(lossless), *audio, "-map", "0:v",
           *(["-map", "1:a?", *acodec, "-shortest"] if audio else []), *vcodec, str(output)]
    subprocess.run(cmd, check=True)


def kept_path(output: Path, cycle: int) -> Path:
    return output.with_name(f"{output.stem}.r{cycle:03d}{output.suffix}")


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="soto-degrade-"))


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
