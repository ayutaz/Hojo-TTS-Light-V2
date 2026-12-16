# Portions of this file (the single-utterance VAE posterior-mean encoding and the ECAPA
# embedding call, including the eval()-mode guard) are adapted from CuteTTS-jp
# (src/cutetts/training/latents.py ``encode_waveform`` and
# src/cutetts/training/speaker_cache.py ``embed_waveform``),
# Copyright 2026 ayutaz, licensed under the Apache License, Version 2.0.
# The preprocessing itself follows upstream Hojo-TTS-Light V2
# (model/tts/core/modeling.py ``_encode_wav_batch`` / ``_encode_speaker_embeddings``,
# Copyright 2026 OPPO and Fudan University, Apache-2.0).
"""Feature stage: Audio VAE latents and ECAPA speaker embeddings.

For every alive item this stage stores

* ``item.latent``: float32 ``[ceil(n / 1920), 64]``, the **unscaled** posterior mean
  ``encoder(wav)["mu"]`` of the Hojo AudioVAE at 24 kHz (12.5 Hz frames). The
  ``speech_scaling_factor`` / ``speech_bias_factor`` of ``latent_stats.json`` are *not*
  applied here; the model applies them in its forward pass.
* ``item.speaker_embedding``: float32 ``[256]``, the L2-normalised ``["embedding"]`` of
  ``FbankECAPAEncoder`` on the 16 kHz reference (first 8 s, repeated past 2 s), exactly
  as ``OnlineWavTtsModel._encode_speaker_embeddings`` prepares it.

Batching
--------
The VAE encoder is strictly causal (left-padded convolutions whose strided windows never
reach past their own frame), so right-padding utterances inside a batch leaves the first
``ceil(n / 1920)`` frames of each one unchanged up to fp32 accumulation noise (checked by
the tests). Utterances are therefore sorted by length and packed into batches limited by
``batch_size`` and ``max_batch_seconds`` (padded seconds).

The ECAPA encoder has instance normalisation over time and attentive statistics pooling,
so zero padding *does* change the embedding. Only references of exactly equal length are
stacked (in practice: everything cropped to 8 s); all others run one by one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torchaudio.functional as AF

from hojo_jp.data.pipeline.types import Item

__all__ = [
    "FRAME_RATE",
    "HF_REPO_ID",
    "LATENT_DIM",
    "PREPROCESSING_VERSION",
    "SPEAKER_EMBEDDING_DIM",
    "SPEAKER_REF_MAX_SECONDS",
    "SPEAKER_REF_MIN_SECONDS",
    "SPEAKER_SAMPLE_RATE",
    "VAE_HOP_LENGTH",
    "VAE_SAMPLE_RATE",
    "FeatureStage",
    "FeaturesConfig",
    "default_weights_dir",
    "embed_speakers",
    "encode_latents",
    "load_audio_vae",
    "load_speaker_encoder",
    "plan_vae_batches",
    "prepare_speaker_waveform",
    "resolve_device",
    "weights_fingerprint",
]

logger = logging.getLogger(__name__)

HF_REPO_ID = "HojoAI/Hojo-TTS-Light-V2"
VAE_SAMPLE_RATE = 24000
VAE_HOP_LENGTH = 1920
FRAME_RATE = 12.5
LATENT_DIM = 64
SPEAKER_SAMPLE_RATE = 16000
SPEAKER_EMBEDDING_DIM = 256
# Same values as modeling._SPEAKER_REF_MAX_SECONDS / _SPEAKER_REF_MIN_SECONDS (tested).
SPEAKER_REF_MAX_SECONDS = 8.0
SPEAKER_REF_MIN_SECONDS = 2.0
# Bump when anything that changes the stored numbers changes.
PREPROCESSING_VERSION = (
    "hojo-features-v1:vae=raw-mu@24k-rightpad1920;ecapa=resample16k-crop8s-repeat2s;fp32"
)

_DEVICES = ("auto", "cpu", "cuda", "mps")
# Extra 24 kHz samples kept past the 8 s crop before resampling, so that the sinc
# resampler (width ~10 input samples for 24k->16k) sees the same neighbourhood as a
# resample of the whole utterance.
_RESAMPLE_MARGIN = 480
_HASH_CHUNK = 1 << 20


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


@dataclass
class FeaturesConfig:
    """Settings of the feature stage (YAML section ``features``).

    ``vae_dir`` / ``speaker_dir``: directories with ``config.json`` + ``model.safetensors``
    (``cuda/audio_vae`` and ``cuda/speaker_encoder`` of the HF snapshot). ``None`` looks
    them up in the local Hugging Face cache (never downloads).
    ``max_batch_seconds`` bounds the padded audio seconds of one VAE batch.
    ``speaker_batch_size`` bounds stacks of equal-length ECAPA references.
    ``autocast`` uses bf16 autocast on CUDA only (default fp32).
    """

    enabled: bool = True
    vae_dir: str | None = None
    speaker_dir: str | None = None
    device: str = "auto"
    batch_size: int = 16
    max_batch_seconds: float = 120.0
    speaker_batch_size: int = 16
    autocast: bool = False

    def __post_init__(self) -> None:
        if self.device not in _DEVICES:
            raise ValueError(f"features.device must be one of {_DEVICES}, got {self.device!r}")
        if int(self.batch_size) < 1:
            raise ValueError("features.batch_size must be >= 1")
        if int(self.speaker_batch_size) < 1:
            raise ValueError("features.speaker_batch_size must be >= 1")
        if not float(self.max_batch_seconds) > 0:
            raise ValueError("features.max_batch_seconds must be > 0")
        self.enabled = bool(self.enabled)
        self.autocast = bool(self.autocast)
        self.batch_size = int(self.batch_size)
        self.speaker_batch_size = int(self.speaker_batch_size)
        self.max_batch_seconds = float(self.max_batch_seconds)
        self.vae_dir = None if self.vae_dir is None else str(self.vae_dir)
        self.speaker_dir = None if self.speaker_dir is None else str(self.speaker_dir)

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> FeaturesConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown features config keys: {unknown}")
        return cls(**dict(d))


def resolve_device(name: str) -> torch.device:
    """``auto`` -> ``cuda`` when available, else ``cpu`` (MPS only when asked for)."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name in ("cpu", "cuda", "mps"):
        return torch.device(name)
    raise ValueError(f"unknown device {name!r}; expected one of {_DEVICES}")


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------


def default_weights_dir(component: str) -> Path | None:
    """Directory ``cuda/<component>`` of the cached HF snapshot, or ``None`` (no download)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover - huggingface_hub is a core dependency
        return None
    hit = try_to_load_from_cache(HF_REPO_ID, f"cuda/{component}/model.safetensors")
    if isinstance(hit, str):
        return Path(hit).parent
    return None


def weights_fingerprint(dir: str | Path) -> str:
    """sha256 hex digest of ``<dir>/model.safetensors`` (read in 1 MiB chunks)."""
    path = Path(dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"no model.safetensors under {dir}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_component_config(dir: Path, component: str) -> dict[str, Any]:
    config_path = dir / "config.json"
    weights_path = dir / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"{component} requires config.json and model.safetensors in {dir}")
    with config_path.open(encoding="utf-8") as fh:
        config = dict(json.load(fh))
    if config.pop("component", None) != component:
        raise ValueError(f"{config_path} does not declare component={component!r}")
    return config


def _load_strict(module: torch.nn.Module, dir: Path, name: str) -> None:
    from safetensors.torch import load_file

    missing, unexpected = module.load_state_dict(load_file(str(dir / "model.safetensors")))
    if missing or unexpected:  # pragma: no cover - load_state_dict(strict=True) raises first
        raise RuntimeError(f"{name} did not load strictly: {missing=} {unexpected=}")


def _freeze(module: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    module = module.to(device=device, dtype=torch.float32).eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def load_audio_vae(dir: str | Path, device: torch.device | str = "cpu") -> torch.nn.Module:
    """Build ``AudioVAE`` from ``config.json`` (minus ``component``) and load weights strictly
    (same as ``modeling._load_hojo_audio_vae``). Returned in eval mode, fp32."""
    from model.audio_codec.model.audio_vae import AudioVAE

    path = Path(dir)
    vae = AudioVAE(**_read_component_config(path, "audio_vae"))
    _load_strict(vae, path, "AudioVAE")
    return _freeze(vae, torch.device(device))


def load_speaker_encoder(dir: str | Path, device: torch.device | str = "cpu") -> torch.nn.Module:
    """Build ``FbankECAPAEncoder`` like ``modeling._load_hojo_speaker_encoder``."""
    from model.audio_codec.model.speaker_encoder import FbankECAPAEncoder

    path = Path(dir)
    enc = FbankECAPAEncoder(**_read_component_config(path, "speaker_encoder"))
    _load_strict(enc, path, "FbankECAPAEncoder")
    return _freeze(enc, torch.device(device))


# ---------------------------------------------------------------------------
# VAE latents
# ---------------------------------------------------------------------------


def _module_device(module: torch.nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def plan_vae_batches(
    lengths: Sequence[int], batch_size: int, max_batch_samples: int
) -> list[list[int]]:
    """Group indices longest-first into batches of at most ``batch_size`` items whose
    padded size ``len(batch) * longest`` stays within ``max_batch_samples`` (a single item
    longer than the limit forms its own batch)."""
    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    batches: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in order:
        n = int(lengths[i])
        if current and (
            len(current) >= batch_size or (len(current) + 1) * longest > max_batch_samples
        ):
            batches.append(current)
            current = []
        if not current:
            longest = n
        current.append(i)
    if current:
        batches.append(current)
    return batches


def encode_latents(
    vae: torch.nn.Module,
    waves: Sequence[torch.Tensor],
    hop_length: int | None = None,
) -> list[torch.Tensor]:
    """Encode 24 kHz mono waves (1-D tensors) in one batch -> list of float32 CPU
    ``[ceil(n / hop), 64]`` raw posterior means.

    Each wave is right-padded with zeros to a multiple of ``hop`` and the batch to the
    longest one; frames past each utterance's own length are dropped.
    """
    if not waves:
        return []
    vae_hop: Any = getattr(vae, "hop_length", VAE_HOP_LENGTH)
    hop = int(hop_length or vae_hop)
    encoder = cast(torch.nn.Module, getattr(vae, "encoder", vae))
    device = _module_device(encoder)
    frames = [max(1, math.ceil(int(w.numel()) / hop)) for w in waves]
    total = max(frames) * hop
    batch = torch.zeros(len(waves), 1, total, dtype=torch.float32, device=device)
    for i, w in enumerate(waves):
        flat = w.reshape(-1)
        batch[i, 0, : flat.numel()] = flat.to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        mu = encoder(batch)["mu"]  # [B, 64, frames]
    if mu.dim() != 3 or mu.shape[1] != LATENT_DIM:
        raise RuntimeError(f"unexpected VAE mu shape {tuple(mu.shape)}")
    mu = mu.transpose(1, 2).float().cpu()
    return [mu[i, : frames[i]].contiguous() for i in range(len(waves))]


# ---------------------------------------------------------------------------
# ECAPA speaker embeddings
# ---------------------------------------------------------------------------


def _repeat_past_min_seconds(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    # Same as modeling._repeat_past_min_seconds.
    threshold = int(SPEAKER_REF_MIN_SECONDS * sample_rate)
    if waveform.numel() == 0:
        raise ValueError("Reference audio is empty.")
    if waveform.shape[-1] < threshold:
        repeats = math.ceil((threshold + 1) / waveform.shape[-1])
        waveform = waveform.repeat(repeats)
    return waveform


def prepare_speaker_waveform(
    wave: torch.Tensor,
    sample_rate: int = VAE_SAMPLE_RATE,
    target_rate: int = SPEAKER_SAMPLE_RATE,
) -> torch.Tensor:
    """Official ECAPA reference preprocessing: resample to 16 kHz with
    ``torchaudio.functional.resample``, keep the first 8 s, repeat until longer than 2 s.

    Only the first ``8 s + margin`` of the input is resampled; this equals resampling the
    whole utterance and cropping afterwards (tested to 1e-6).
    """
    flat = wave.reshape(-1).float()
    max_out = int(SPEAKER_REF_MAX_SECONDS * target_rate)
    if sample_rate != target_rate:
        keep = int(math.ceil(SPEAKER_REF_MAX_SECONDS * sample_rate)) + _RESAMPLE_MARGIN
        flat = AF.resample(flat[:keep], int(sample_rate), int(target_rate))
    return _repeat_past_min_seconds(flat[:max_out], target_rate)


def embed_speakers(
    speaker_encoder: torch.nn.Module,
    waves: Sequence[torch.Tensor],
    batch_size: int = 1,
) -> list[torch.Tensor]:
    """Embed prepared 16 kHz references -> list of float32 CPU ``[256]`` (L2-normalised).

    References are stacked only with others of exactly the same length (padding would
    change instance norm / attentive pooling); output order follows ``waves``.
    """
    if getattr(speaker_encoder, "training", False):
        raise ValueError("speaker_encoder must be in eval() mode (BatchNorm running stats).")
    sample_rate = int(getattr(speaker_encoder, "sample_rate", SPEAKER_SAMPLE_RATE))
    device = _module_device(speaker_encoder)
    groups: dict[int, list[int]] = defaultdict(list)
    for i, w in enumerate(waves):
        groups[int(w.numel())].append(i)
    out: list[torch.Tensor | None] = [None] * len(waves)
    for idxs in groups.values():
        for start in range(0, len(idxs), max(1, batch_size)):
            chunk = idxs[start : start + max(1, batch_size)]
            x = torch.stack([waves[i].reshape(-1) for i in chunk]).to(
                device=device, dtype=torch.float32
            )
            with torch.inference_mode():
                emb = speaker_encoder(x, sample_rate)["embedding"]
            if emb.dim() != 2 or emb.shape[-1] != SPEAKER_EMBEDDING_DIM:
                raise RuntimeError(f"unexpected speaker embedding shape {tuple(emb.shape)}")
            emb = emb.float().cpu()
            for j, i in enumerate(chunk):
                out[i] = emb[j].contiguous()
    return [cast(torch.Tensor, e) for e in out]


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------


def _is_out_of_memory(exc: BaseException) -> bool:
    """CUDA / cuDNN allocation failures (``torch.OutOfMemoryError`` or the message)."""
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cudnn_status_alloc_failed" in text


class FeatureStage:
    """Pipeline stage that fills ``item.latent`` and ``item.speaker_embedding``.

    Models are loaded from ``config.vae_dir`` / ``config.speaker_dir`` (or the HF cache)
    unless injected via ``vae=`` / ``speaker_encoder=`` (tests use tiny random models).
    ``timings`` accumulates wall seconds ``vae`` / ``ecapa`` and the ``audio_seconds``
    processed; ``provenance`` describes the weights and preprocessing for meta.json.
    """

    name = "features"

    def __init__(
        self,
        config: FeaturesConfig,
        *,
        vae: torch.nn.Module | None = None,
        speaker_encoder: torch.nn.Module | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.timings: dict[str, float] = {"vae": 0.0, "ecapa": 0.0, "audio_seconds": 0.0}
        self._provenance: dict[str, Any] | None = None
        self._vae_dir: Path | None = None
        self._speaker_dir: Path | None = None
        self._vae: torch.nn.Module | None = vae
        self._spk: torch.nn.Module | None = speaker_encoder
        self._vae_cap_samples: int | None = None
        self._hop = VAE_HOP_LENGTH
        self._vae_sr = VAE_SAMPLE_RATE
        if not config.enabled:
            return
        if self._vae is None:
            self._vae_dir = self._resolve_dir(config.vae_dir, "audio_vae")
            self._vae = load_audio_vae(self._vae_dir, self.device)
        elif config.vae_dir is not None:
            self._vae_dir = Path(config.vae_dir)
        if self._spk is None:
            self._speaker_dir = self._resolve_dir(config.speaker_dir, "speaker_encoder")
            self._spk = load_speaker_encoder(self._speaker_dir, self.device)
        elif config.speaker_dir is not None:
            self._speaker_dir = Path(config.speaker_dir)
        self._vae = self._vae.to(self.device).eval()
        self._spk = self._spk.to(self.device).eval()
        self._hop = int(getattr(self._vae, "hop_length", VAE_HOP_LENGTH))
        self._vae_sr = int(getattr(self._vae, "sample_rate", VAE_SAMPLE_RATE))
        if self.config.autocast and self.device.type != "cuda":
            logger.warning("features.autocast is only used on CUDA; running fp32")

    @staticmethod
    def _resolve_dir(configured: str | None, component: str) -> Path:
        if configured is not None:
            return Path(configured)
        found = default_weights_dir(component)
        if found is None:
            raise FileNotFoundError(
                f"features: no {component} weights; set features."
                f"{'vae_dir' if component == 'audio_vae' else 'speaker_dir'} or download "
                f"{HF_REPO_ID} into the Hugging Face cache"
            )
        return found

    # -- provenance ---------------------------------------------------------

    @property
    def provenance(self) -> dict[str, Any]:
        if self._provenance is None:
            self._provenance = {
                "vae_sha256": weights_fingerprint(self._vae_dir) if self._vae_dir else None,
                "speaker_encoder_sha256": (
                    weights_fingerprint(self._speaker_dir) if self._speaker_dir else None
                ),
                "vae_dir": str(self._vae_dir) if self._vae_dir else None,
                "speaker_dir": str(self._speaker_dir) if self._speaker_dir else None,
                "latent_dim": LATENT_DIM,
                "frame_rate": FRAME_RATE,
                "hop": VAE_HOP_LENGTH,
                "sample_rate": VAE_SAMPLE_RATE,
                "speaker_sample_rate": SPEAKER_SAMPLE_RATE,
                "speaker_embedding_dim": SPEAKER_EMBEDDING_DIM,
                "speaker_ref_max_seconds": SPEAKER_REF_MAX_SECONDS,
                "speaker_ref_min_seconds": SPEAKER_REF_MIN_SECONDS,
                "latent_scaling": "none (raw posterior mean)",
                "preprocessing_version": PREPROCESSING_VERSION,
                "torch_version": torch.__version__,
            }
        return dict(self._provenance)

    # -- processing ---------------------------------------------------------

    @contextmanager
    def _timed(self, key: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.timings[key] = self.timings.get(key, 0.0) + time.perf_counter() - start

    def _autocast(self) -> Any:
        if self.config.autocast and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    @property
    def vae_batch_cap_seconds(self) -> float | None:
        """Padded seconds per VAE batch learned from out-of-memory errors (None = no cap)."""
        if self._vae_cap_samples is None:
            return None
        return self._vae_cap_samples / self._vae_sr

    def _padded_samples(self, waves: list[torch.Tensor], batch: list[int]) -> int:
        frames = max(max(1, math.ceil(int(waves[i].numel()) / self._hop)) for i in batch)
        return len(batch) * frames * self._hop

    def _encode_vae(self, waves: list[torch.Tensor]) -> list[torch.Tensor | None]:
        assert self._vae is not None
        out: list[torch.Tensor | None] = [None] * len(waves)
        max_samples = int(self.config.max_batch_seconds * self._vae_sr)
        if self._vae_cap_samples is not None:
            max_samples = min(max_samples, self._vae_cap_samples)
        plan = plan_vae_batches(
            [int(w.numel()) for w in waves], self.config.batch_size, max_samples
        )
        for batch in plan:
            self._encode_vae_batch(waves, batch, out)
        return out

    def _encode_vae_batch(
        self, waves: list[torch.Tensor], batch: list[int], out: list[torch.Tensor | None]
    ) -> None:
        """Encode one planned batch. Out of memory: halve the batch (recursively) and cap
        later batches at half the padded size that failed. Other errors: one by one.

        The 2026-12-16 Vast run logged "VAE batch of 32 failed" with
        ``max_batch_seconds: 600``: the encoder keeps about 85 MB of activations per padded
        second (128 channels at 24 kHz, measured on CPU), so 600 s needs ~50 GB on a 24 GB
        GPU. The exception text is now logged so the cause is visible.
        """
        assert self._vae is not None
        padded = self._padded_samples(waves, batch)
        cap = self._vae_cap_samples
        if len(batch) > 1 and cap is not None and padded > cap:
            half = len(batch) // 2
            self._encode_vae_batch(waves, batch[:half], out)
            self._encode_vae_batch(waves, batch[half:], out)
            return
        try:
            with self._autocast():
                latents = encode_latents(self._vae, [waves[i] for i in batch], self._hop)
        except RuntimeError as exc:
            if len(batch) == 1:
                raise
            reason = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:300]}"
            if _is_out_of_memory(exc):
                del exc
                self._vae_cap_samples = max(1, padded // 2)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.warning(
                    "features: VAE batch of %d (%.1f padded s) ran out of memory (%s); "
                    "splitting it and capping VAE batches at %.1f padded s",
                    len(batch),
                    padded / self._vae_sr,
                    reason,
                    self._vae_cap_samples / self._vae_sr,
                )
                half = len(batch) // 2
                self._encode_vae_batch(waves, batch[:half], out)
                self._encode_vae_batch(waves, batch[half:], out)
                return
            logger.warning(
                "features: VAE batch of %d (%.1f padded s) failed (%s); retrying one by one",
                len(batch),
                padded / self._vae_sr,
                reason,
            )
            latents = []
            for i in batch:
                with self._autocast():
                    latents.extend(encode_latents(self._vae, [waves[i]], self._hop))
        for i, lat in zip(batch, latents, strict=True):
            out[i] = lat

    def process(self, items: Sequence[Item]) -> None:
        if not self.config.enabled or not items:
            return
        assert self._spk is not None
        live: list[Item] = []
        waves: list[torch.Tensor] = []
        for item in items:
            audio = np.asarray(item.audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                item.reject(self.name, "empty_audio")
                continue
            if not np.isfinite(audio).all():
                item.reject(self.name, "nonfinite_audio")
                continue
            wav = torch.from_numpy(audio.copy())
            if int(item.sample_rate) != self._vae_sr:
                wav = AF.resample(wav.to(self.device), int(item.sample_rate), self._vae_sr).cpu()
            live.append(item)
            waves.append(wav)
        if not live:
            return
        self.timings["audio_seconds"] += sum(int(w.numel()) for w in waves) / self._vae_sr

        with self._timed("vae"):
            latents = self._encode_vae(waves)
        with self._timed("ecapa"):
            refs = [prepare_speaker_waveform(w.to(self.device), self._vae_sr) for w in waves]
            with self._autocast():
                embs = embed_speakers(self._spk, refs, self.config.speaker_batch_size)

        for item, lat_t, emb_t in zip(live, latents, embs, strict=True):
            assert lat_t is not None
            lat = lat_t.numpy().astype(np.float32, copy=False)
            emb = emb_t.numpy().astype(np.float32, copy=False)
            if not np.isfinite(lat).all():
                item.reject(self.name, "nonfinite_latent", frames=int(lat.shape[0]))
                continue
            if not np.isfinite(emb).all():
                item.reject(self.name, "nonfinite_speaker_embedding")
                continue
            item.latent = lat
            item.speaker_embedding = emb
            item.set_metric(self.name, "latent_frames", int(lat.shape[0]))
            item.set_metric(self.name, "latent_std", float(lat.std()))
            item.set_metric(self.name, "speaker_embedding_norm", float(np.linalg.norm(emb)))
            item.accept(self.name, frames=int(lat.shape[0]))

    def close(self) -> None:
        """Drop model references (frees GPU memory)."""
        self._vae = None
        self._spk = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
