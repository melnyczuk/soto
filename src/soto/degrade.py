"""`soto degrade`: computational generation loss, as a chain of stages.

Each stage is a spec, `KIND[:VALUE,key=value,...]`, where a bare VALUE sets
the kind's main parameter. Every stage takes `n`, how many times it's applied
back to back (generations), and the whole chain can be run again over its
own output (`--repeat`):

    codec:h264,crf=45,n=50       re-encode 50 times through x264
    jpeg:q=8,n=100,shift=3       JPEG 100 times, the 8x8 grid moving each time
    resample:0.25,n=10           down to a quarter and back, 10 times
    upscale:x4plus               Real-ESRGAN up 4x, then back down
    nic:mbt2018-mean,q=1,n=5     a learned image codec at its lowest bitrate
    vae:wan,n=8                  Wan 2.1's video VAE, encode-decode 8 times

Frames stay uint8 (H, W, 3) at the clip's size between stages, and flow
through the chain one at a time where a stage allows it (codec and vae
stages need a run of frames: the whole clip, or a window).
"""

from __future__ import annotations

import io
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


# --- moving the block grid -------------------------------------------------

_PAD = 16


def _shifted(frame: np.ndarray, offset: int) -> np.ndarray:
    """`frame` padded by reflection and cropped so its content sits `offset`
    pixels (0-15) further from the top left than it would: a block codec's
    8x8 or 16x16 grid then falls somewhere else on the picture."""
    p = np.pad(frame, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode="reflect")
    h, w = frame.shape[:2]
    return np.ascontiguousarray(p[_PAD - offset:_PAD - offset + h + _PAD, _PAD - offset:_PAD - offset + w + _PAD])


def _unshifted(frame: np.ndarray, offset: int, h: int, w: int) -> np.ndarray:
    return np.ascontiguousarray(frame[offset:offset + h, offset:offset + w])


def _offset(shift: int, generation: int) -> int | None:
    return (generation * shift) % _PAD if shift else None


# --- ffmpeg codecs ---------------------------------------------------------

# name -> encoder args, which quality options it takes (and the ffmpeg flag
# for each), the default quality, and the pixel format it's fed.
_CODECS: dict[str, dict] = {
    "h264": {"enc": ["-c:v", "libx264"], "crf": "-crf", "q": "-qp", "default": ("crf", 40), "preset": True},
    "hevc": {"enc": ["-c:v", "libx265", "-x265-params", "log-level=error"], "crf": "-crf", "q": "-qp",
             "default": ("crf", 40), "preset": True},
    "vp9": {"enc": ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1"],
            "crf": "-crf", "default": ("crf", 55)},
    "av1": {"enc": ["-c:v", "libsvtav1", "-preset", "10"], "crf": "-crf", "default": ("crf", 55)},
    "mpeg1": {"enc": ["-c:v", "mpeg1video"], "q": "-q:v", "default": ("q", 20)},
    "mpeg2": {"enc": ["-c:v", "mpeg2video"], "q": "-q:v", "default": ("q", 20)},
    "mpeg4": {"enc": ["-c:v", "mpeg4"], "q": "-q:v", "default": ("q", 20)},
    "msmpeg4": {"enc": ["-c:v", "msmpeg4"], "q": "-q:v", "default": ("q", 20)},
    "mjpeg": {"enc": ["-c:v", "mjpeg"], "q": "-q:v", "default": ("q", 20), "pix": "yuvj420p"},
    "cinepak": {"enc": ["-c:v", "cinepak"], "default": None, "pix": "rgb24", "multiple": 4},
    "msvideo1": {"enc": ["-c:v", "msvideo1"], "default": None, "pix": "rgb555le", "multiple": 4},
}


class Codec(Stage):
    """Encodes the whole clip with an ffmpeg codec and decodes it again, `n`
    times. One compressed file is on disk at a time."""

    def validate(self) -> None:
        c = self.p["codec"]
        if c not in _CODECS:
            raise ValueError(f"codec must be one of {', '.join(_CODECS)}, not {c!r}")
        spec = _CODECS[c]
        for key in ("crf", "q"):
            if self.p[key] is not None and key not in spec:
                takes = [k for k in ("crf", "q") if k in spec] + ["b"]
                raise ValueError(f"{c} has no {key}: it takes {', '.join(takes) if spec['default'] else 'b'}")
        if self.p["preset"] is not None and not spec.get("preset"):
            raise ValueError(f"{c} has no preset")

    def _args(self) -> list[str]:
        p, spec = self.p, _CODECS[self.p["codec"]]
        args = list(spec["enc"])
        if spec.get("preset"):
            args += ["-preset", str(p["preset"] or "veryfast")]
        if p["b"] is not None:
            args += ["-b:v", str(p["b"])]
        elif p["q"] is not None:
            args += [spec["q"], str(p["q"])]
        elif p["crf"] is not None or spec["default"]:
            key, default = ("crf", p["crf"]) if p["crf"] is not None else spec["default"]
            args += [spec[key], str(default)]
            if self.p["codec"] == "vp9":
                args += ["-b:v", "0"]
        if p["g"] is not None:
            args += ["-g", str(p["g"])]
        if p["bf"] is not None:
            args += ["-bf", str(p["bf"])]
        args += ["-pix_fmt", str(p["pix"] or spec.get("pix", "yuv420p"))]
        return args

    def _size(self, ctx: Context, offset: int | None) -> tuple[int, int]:
        """The encoded frame's (width, height): shifted frames carry a
        margin, and every codec needs even sizes, some multiples of 4."""
        m = _CODECS[self.p["codec"]].get("multiple", 2)
        extra = _PAD if offset is not None else 0
        return -(-(ctx.width + extra) // m) * m, -(-(ctx.height + extra) // m) * m

    def _prep(self, frame: np.ndarray, ctx: Context, offset: int | None) -> np.ndarray:
        if offset is not None:
            frame = _shifted(frame, offset)
        w, h = self._size(ctx, offset)
        if frame.shape[:2] != (h, w):
            frame = np.pad(frame, ((0, h - frame.shape[0]), (0, w - frame.shape[1]), (0, 0)), mode="edge")
        return frame

    def _encode(self, frames: Frames, path: Path, ctx: Context, offset: int | None) -> int:
        w, h = self._size(ctx, offset)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", f"{ctx.fps}", "-i", "-", *self._args(), "-an", "-f", "nut", str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = 0
        try:
            for frame in frames:
                proc.stdin.write(self._prep(frame, ctx, offset).tobytes())
                n += 1
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg couldn't encode with {self.spec!r} (is its encoder in your ffmpeg?)")
        return n

    def _decode(self, path: Path, ctx: Context, offset: int | None, count: int) -> Frames:
        w, h = self._size(ctx, offset)
        cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-vsync", "0",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        size = w * h * 3
        n = 0
        try:
            while n < count and len(raw := proc.stdout.read(size)) == size:
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                yield _unshifted(frame, offset or 0, ctx.height, ctx.width)
                n += 1
        finally:
            proc.kill()
            proc.wait()
            proc.stdout.close()
        if n < count:
            raise RuntimeError(f"{self.spec!r}: decoded {n} frames of {count}")

    def apply(self, frames: Frames, ctx: Context) -> Frames:
        files = [ctx.tmp / f"codec-{id(self)}-{i}.nut" for i in (0, 1)]
        count = 0
        for g in range(self.n):
            offset = _offset(self.p["shift"], g)
            count = self._encode(frames, files[g % 2], ctx, offset)
            frames = self._decode(files[g % 2], ctx, offset, count)
        return frames


# --- image codecs, per frame -----------------------------------------------


class _PillowCodec(_FrameStage):
    format = ""

    def _save(self, image, buf) -> None:
        raise NotImplementedError

    def once(self, frame: np.ndarray, generation: int, ctx: Context) -> np.ndarray:
        from PIL import Image

        offset = _offset(self.p.get("shift", 0), generation)
        src = _shifted(frame, offset) if offset is not None else frame
        buf = io.BytesIO()
        self._save(Image.fromarray(src), buf)
        out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        return _unshifted(out, offset, ctx.height, ctx.width) if offset is not None else out


class Jpeg(_PillowCodec):
    def validate(self) -> None:
        if not 1 <= self.p["q"] <= 100:
            raise ValueError("jpeg q is 1-100")
        if self.p["sub"] not in (0, 1, 2):
            raise ValueError("jpeg sub is 0 (4:4:4), 1 (4:2:2) or 2 (4:2:0)")

    def _save(self, image, buf) -> None:
        image.save(buf, "JPEG", quality=int(self.p["q"]), subsampling=int(self.p["sub"]))


class Webp(_PillowCodec):
    def validate(self) -> None:
        if not 0 <= self.p["q"] <= 100:
            raise ValueError("webp q is 0-100")

    def _save(self, image, buf) -> None:
        image.save(buf, "WEBP", quality=int(self.p["q"]), method=int(self.p["method"]))


# --- resampling ------------------------------------------------------------

_FILTERS = ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")


def _filter(name: str):
    from PIL import Image

    if name not in _FILTERS:
        raise ValueError(f"filter must be one of {', '.join(_FILTERS)}, not {name!r}")
    return getattr(Image.Resampling, name.upper())


def _resize(frame: np.ndarray, w: int, h: int, flt: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize((w, h), _filter(flt)))


class Resample(_FrameStage):
    def validate(self) -> None:
        if not 0 < float(self.p["scale"]) < 1:
            raise ValueError("resample's scale is between 0 and 1: how small it goes before coming back")
        _filter(self.p["down"])
        _filter(self.p["up"])

    def once(self, frame: np.ndarray, generation: int, ctx: Context) -> np.ndarray:
        s = float(self.p["scale"])
        w, h = max(1, round(ctx.width * s)), max(1, round(ctx.height * s))
        return _resize(_resize(frame, w, h, self.p["down"]), ctx.width, ctx.height, self.p["up"])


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

_SHIFT = "shift: move the block grid this many px each generation (0 = still)"

KINDS: dict[str, Kind] = {
    "codec": Kind("codec", {"codec": "h264", "crf": None, "q": None, "b": None, "preset": None, "g": None,
                            "bf": None, "pix": None, "shift": 0},
                  f"ffmpeg re-encode: codec ({', '.join(_CODECS)}), crf or q or b (bitrate, e.g. 200k), "
                  f"preset (x264/x265), g (keyframe interval), bf (B-frames), pix (pixel format), {_SHIFT}"),
    "jpeg": Kind("q", {"q": 10, "sub": 2, "shift": 0},
                 f"JPEG per frame: q (1-100), sub (chroma subsampling 0/1/2), {_SHIFT}"),
    "webp": Kind("q", {"q": 10, "method": 4, "shift": 0}, f"lossy WebP per frame: q (0-100), method (0-6), {_SHIFT}"),
    "resample": Kind("scale", {"scale": 0.5, "down": "box", "up": "bicubic"},
                     f"down to scale and back up: down and up filters ({', '.join(_FILTERS)})"),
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
for _name, _cls in (("codec", Codec), ("jpeg", Jpeg), ("webp", Webp), ("resample", Resample),
                    ("upscale", Upscale), ("nic", Nic), ("vae", Vae)):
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
