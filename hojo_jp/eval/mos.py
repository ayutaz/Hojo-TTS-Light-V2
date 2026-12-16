"""Automatic MOS (naturalness / quality) predictors: UTMOS22, UTMOSv2 and DNSMOS.

These predictors are **auxiliary** metrics. UTMOS-style MOS prediction has been
reported not to capture accent (pitch-accent) errors and to be biased towards the
mean F0 of the voice, so the scores must not be used to judge Japanese accent or
reading correctness; use CER / Kana-CER and the F0 metrics (``hojo_jp.eval.acoustic``)
for that, and listening tests for final claims.

Every backend imports its heavy dependency (torch, onnxruntime, utmosv2) lazily
inside the constructor, so importing this module is cheap and never downloads
anything. Backends:

``utmos22``
    ``torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)``.
    Needs network on first use, or the torch hub cache
    (``~/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0`` and
    ``checkpoints/utmos22_strong_step7459_v1.pt``). Resamples to 16 kHz internally.
``utmosv2``
    The ``utmosv2`` package (``pip install git+https://github.com/sarulab-speech/UTMOSv2``);
    ``utmosv2.create_model(pretrained=True)`` downloads its weights on first use.
``dnsmos``
    Microsoft DNS-Challenge DNSMOS P.835 ONNX model (``DNSMOS/sig_bak_ovr.onnx``; path
    required) and optionally the P.808 model (``DNSMOS/model_v8.onnx``). Mirrors
    ``DNSMOS/dnsmos_local.py``: 16 kHz, 9.01 s windows with 1 s hop, short clips are
    repeated, polynomial calibration of the raw SIG/BAK/OVRL outputs, clip score = mean
    over windows. Runs with onnxruntime (a core dependency).
"""

from __future__ import annotations

import functools
import os
import tempfile
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from hojo_jp.eval.audio import resample, to_mono

__all__ = [
    "DNSMOSPredictor",
    "MOSBackendUnavailable",
    "MOSPredictor",
    "UTMOS22Predictor",
    "UTMOSv2Predictor",
    "available_mos_predictors",
    "dnsmos_polyfit",
    "dnsmos_segments",
    "load_mos_predictor",
    "predict_mos",
    "register_mos_predictor",
]


class MOSBackendUnavailable(RuntimeError):
    """A MOS backend cannot be used here (package, weights or network missing)."""


@runtime_checkable
class MOSPredictor(Protocol):
    """Predicts a MOS-like score for one waveform.

    ``predict`` returns either a single score or a dict of named sub-scores
    (e.g. DNSMOS ``{"sig", "bak", "ovrl"}``). MOS predictors are auxiliary metrics:
    they do not detect Japanese accent errors and are biased towards mean F0.
    """

    name: str

    def predict(self, wav: np.ndarray, sr: int) -> float | dict[str, float]: ...


def predict_mos(predictor: MOSPredictor, wav: np.ndarray, sr: int) -> dict[str, float]:
    """Run ``predictor`` and always return ``{name: float}`` (a scalar becomes ``{"mos": x}``)."""
    out = predictor.predict(wav, sr)
    if isinstance(out, Mapping):
        return {str(k): float(v) for k, v in out.items()}
    return {"mos": float(out)}


def _prepare(wav: np.ndarray) -> np.ndarray:
    arr = to_mono(np.asarray(wav, dtype=np.float32))
    if arr.size == 0:
        raise ValueError("cannot predict MOS for empty audio")
    return np.ascontiguousarray(arr, dtype=np.float32)


# --------------------------------------------------------------------------- UTMOS22


class UTMOS22Predictor:
    """UTMOS22 strong learner via tarepan/SpeechMOS (torch.hub). Auxiliary metric.

    Args:
        device: torch device for inference (default ``"cpu"``).
        repo: torch.hub repo spec, or a local directory when ``source="local"``.
        source: ``"github"`` (default; uses the hub cache when present) or ``"local"``.
        model: an already-built model ``(wave[B, T], sr) -> scores[B]`` (tests / reuse).
    """

    name = "utmos22"

    def __init__(
        self,
        device: str = "cpu",
        repo: str = "tarepan/SpeechMOS:v1.2.0",
        source: str = "github",
        model: Any | None = None,
    ) -> None:
        self.device = device
        if model is None:
            try:
                import torch

                model = torch.hub.load(
                    repo, "utmos22_strong", source=source, trust_repo=True, verbose=False
                )
            except Exception as exc:  # network / cache / hub errors
                raise MOSBackendUnavailable(
                    f"could not load UTMOS22 from torch.hub ({repo!r}, tarepan/SpeechMOS): {exc}. "
                    "It needs network access on first use or a populated torch hub cache "
                    "(~/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0 and "
                    "checkpoints/utmos22_strong_step7459_v1.pt)."
                ) from exc
        if hasattr(model, "to"):
            model = model.to(device)
        if hasattr(model, "eval"):
            model = model.eval()
        self.model = model

    def predict(self, wav: np.ndarray, sr: int) -> float:
        import torch

        arr = _prepare(wav)
        wave = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            score = self.model(wave, int(sr))
        return float(torch.as_tensor(score).reshape(-1)[0].item())


# --------------------------------------------------------------------------- UTMOSv2


class UTMOSv2Predictor:
    """UTMOSv2 (sarulab-speech/UTMOSv2) via the ``utmosv2`` package. Auxiliary metric.

    The package API changed between versions: ``predict(data=tensor, sr=sr)`` is tried
    first, then ``predict(input_path=<temp wav>)``.

    Args:
        model: an already-built UTMOSv2 model (tests / reuse).
        create_kwargs: extra keyword arguments for ``utmosv2.create_model``.
    """

    name = "utmosv2"

    def __init__(self, model: Any | None = None, **create_kwargs: Any) -> None:
        if model is None:
            try:
                import utmosv2
            except ImportError as exc:
                raise MOSBackendUnavailable(
                    "the 'utmosv2' package is not installed "
                    "(pip install git+https://github.com/sarulab-speech/UTMOSv2)"
                ) from exc
            try:
                model = utmosv2.create_model(pretrained=True, **create_kwargs)
            except Exception as exc:
                raise MOSBackendUnavailable(
                    f"utmosv2.create_model(pretrained=True) failed: {exc} "
                    "(weights are downloaded on first use)"
                ) from exc
        self.model = model

    def predict(self, wav: np.ndarray, sr: int) -> float:
        import torch

        arr = _prepare(wav)
        try:
            out = self.model.predict(data=torch.from_numpy(arr), sr=int(sr))
        except TypeError:
            out = self._predict_from_file(arr, int(sr))
        return _first_float(out)

    def _predict_from_file(self, arr: np.ndarray, sr: int) -> Any:
        import soundfile as sf

        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(path, arr, sr)
            try:
                return self.model.predict(input_path=path)
            except TypeError as exc:
                raise MOSBackendUnavailable(
                    f"unsupported utmosv2 predict() API: {exc}; expected "
                    "predict(data=..., sr=...) or predict(input_path=...)"
                ) from exc
        finally:
            Path(path).unlink(missing_ok=True)


def _first_float(out: Any) -> float:
    if isinstance(out, (list, tuple)):
        out = out[0]
        if isinstance(out, Mapping):
            out = out.get("predicted_mos", next(iter(out.values())))
    if hasattr(out, "reshape"):
        return float(
            np.asarray(out.detach().cpu() if hasattr(out, "detach") else out).reshape(-1)[0]
        )
    return float(out)


# --------------------------------------------------------------------------- DNSMOS

DNSMOS_SR = 16000
DNSMOS_INPUT_LENGTH_S = 9.01

# Coefficients from DNS-Challenge DNSMOS/dnsmos_local.py (np.poly1d, highest degree first).
_POLY_P835 = {
    "sig": (-0.08397278, 1.22083953, 0.0052439),
    "bak": (-0.13166888, 1.60915514, -0.39604546),
    "ovr": (-0.06766283, 1.11546468, 0.04602535),
}
_POLY_P835_PERSONALIZED = {
    "sig": (-0.01019296, 0.02751166, 1.19576786, -0.24348726),
    "bak": (-0.04976499, 0.44276479, -0.1644611, 0.96883132),
    "ovr": (-0.00533021, 0.005101, 1.18058466, -0.11236046),
}


def dnsmos_polyfit(
    sig: float, bak: float, ovr: float, *, personalized: bool = False
) -> tuple[float, float, float]:
    """Calibrate raw DNSMOS P.835 outputs exactly as ``ComputeScore.get_polyfit_val``."""
    coef = _POLY_P835_PERSONALIZED if personalized else _POLY_P835
    return (
        float(np.polyval(coef["sig"], sig)),
        float(np.polyval(coef["bak"], bak)),
        float(np.polyval(coef["ovr"], ovr)),
    )


def dnsmos_segments(audio: np.ndarray, sr: int = DNSMOS_SR) -> list[np.ndarray]:
    """Cut 16 kHz audio into the 9.01 s / 1 s-hop windows used by dnsmos_local.py.

    Clips shorter than 9.01 s are doubled (``np.append(audio, audio)``) until long enough.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("cannot score empty audio")
    len_samples = int(DNSMOS_INPUT_LENGTH_S * sr)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)
    num_hops = int(np.floor(len(audio) / sr) - DNSMOS_INPUT_LENGTH_S) + 1
    segs: list[np.ndarray] = []
    for idx in range(num_hops):
        seg = audio[int(idx * sr) : int((idx + DNSMOS_INPUT_LENGTH_S) * sr)]
        if len(seg) < len_samples:
            continue
        segs.append(np.ascontiguousarray(seg, dtype=np.float32))
    return segs


@functools.lru_cache(maxsize=4)
def _p808_mel_transform(sr: int) -> Any:
    import torchaudio

    with warnings.catch_warnings():
        # 120 Slaney mels on 161 FFT bins leaves some filters empty (librosa warns too).
        warnings.simplefilter("ignore", UserWarning)
        return torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=321,
            hop_length=160,
            n_mels=120,
            power=2.0,
            center=True,
            pad_mode="constant",
            norm="slaney",
            mel_scale="slaney",
        )


def _p808_melspec(audio: np.ndarray, sr: int = DNSMOS_SR) -> np.ndarray:
    """``audio_melspec`` of dnsmos_local.py, re-implemented with torchaudio.

    librosa.feature.melspectrogram(n_fft=321, hop_length=160, n_mels=120; Hann window,
    center=True with zero padding, Slaney mel filters, power 2), then
    ``(power_to_db(S, ref=max, top_db=80) + 40) / 40``; returns (frames, n_mels).
    """
    import torch

    spec = _p808_mel_transform(sr)(
        torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    ).numpy()
    spec = spec.astype(np.float64)
    amin = 1e-10
    db = 10.0 * np.log10(np.maximum(amin, spec))
    db -= 10.0 * np.log10(max(amin, float(spec.max())))
    db = np.maximum(db, db.max() - 80.0)
    return ((db + 40.0) / 40.0).T.astype(np.float32)


class DNSMOSPredictor:
    """DNSMOS P.835 (SIG / BAK / OVRL) and optional P.808 with onnxruntime. Auxiliary metric.

    Returns ``{"sig", "bak", "ovrl"}`` (calibrated, averaged over windows) plus ``"p808"``
    when ``p808_model_path`` is given. The P.808 mel features are a torchaudio
    re-implementation of the librosa features of the reference script (not bit-exact).

    Args:
        primary_model_path: path to ``DNSMOS/sig_bak_ovr.onnx`` (``pDNSMOS/...`` with
            ``personalized=True``).
        p808_model_path: optional path to ``DNSMOS/model_v8.onnx``.
        personalized: use the personalized-DNSMOS calibration polynomials.
        providers: onnxruntime execution providers (default: CPU).
    """

    name = "dnsmos"

    def __init__(
        self,
        primary_model_path: str | os.PathLike[str],
        p808_model_path: str | os.PathLike[str] | None = None,
        personalized: bool = False,
        providers: list[str] | None = None,
    ) -> None:
        paths = [Path(primary_model_path)]
        if p808_model_path is not None:
            paths.append(Path(p808_model_path))
        for p in paths:
            if not p.is_file():
                raise MOSBackendUnavailable(
                    f"DNSMOS model not found: {p}. Download DNSMOS/sig_bak_ovr.onnx "
                    "(and optionally DNSMOS/model_v8.onnx) from "
                    "https://github.com/microsoft/DNS-Challenge and pass their paths."
                )
        import onnxruntime as ort

        provs = providers or ["CPUExecutionProvider"]
        self.personalized = personalized
        self.session = ort.InferenceSession(str(paths[0]), providers=provs)
        self.p808_session = (
            ort.InferenceSession(str(paths[1]), providers=provs) if len(paths) > 1 else None
        )

    def predict(self, wav: np.ndarray, sr: int) -> dict[str, float]:
        arr = _prepare(wav)
        if sr != DNSMOS_SR:
            arr = resample(arr, int(sr), DNSMOS_SR)
        sig_l: list[float] = []
        bak_l: list[float] = []
        ovr_l: list[float] = []
        p808_l: list[float] = []
        for seg in dnsmos_segments(arr):
            raw = np.asarray(self.session.run(None, {"input_1": seg[np.newaxis, :]})[0])
            sig_raw, bak_raw, ovr_raw = (float(v) for v in raw.reshape(-1)[:3])
            sig, bak, ovr = dnsmos_polyfit(
                sig_raw, bak_raw, ovr_raw, personalized=self.personalized
            )
            sig_l.append(sig)
            bak_l.append(bak)
            ovr_l.append(ovr)
            if self.p808_session is not None:
                feat = _p808_melspec(seg[:-160])[np.newaxis, :, :]
                p808 = np.asarray(self.p808_session.run(None, {"input_1": feat})[0])
                p808_l.append(float(p808.reshape(-1)[0]))
        out = {
            "sig": float(np.mean(sig_l)),
            "bak": float(np.mean(bak_l)),
            "ovrl": float(np.mean(ovr_l)),
        }
        if self.p808_session is not None:
            out["p808"] = float(np.mean(p808_l))
        return out


# --------------------------------------------------------------------------- registry

_REGISTRY: dict[str, Callable[..., MOSPredictor]] = {
    "utmos22": UTMOS22Predictor,
    "utmosv2": UTMOSv2Predictor,
    "dnsmos": DNSMOSPredictor,
}


def register_mos_predictor(
    name: str, factory: Callable[..., MOSPredictor], *, overwrite: bool = False
) -> None:
    """Register a factory under ``name`` (``ValueError`` if taken unless ``overwrite``)."""
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"MOS predictor {name!r} is already registered")
    _REGISTRY[name] = factory


def available_mos_predictors() -> list[str]:
    """Registered backend names (availability of weights is checked only on load)."""
    return sorted(_REGISTRY)


def load_mos_predictor(name: str, **options: Any) -> MOSPredictor:
    """Build the predictor ``name`` with backend-specific ``options``.

    Raises ``ValueError`` for an unknown name and ``MOSBackendUnavailable`` when the
    backend's package / weights are missing.
    """
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown MOS predictor {name!r}; available: {', '.join(available_mos_predictors())}"
        ) from None
    return factory(**options)
