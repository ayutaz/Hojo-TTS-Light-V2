"""Speaker similarity (SIM) between generated and reference speech.

SIM is the cosine similarity of speaker embeddings. The primary backend is ``wavlm_ecapa``,
the WavLM-large + ECAPA-TDNN verifier used by Seed-TTS-eval (``cal_sim.sh``), so numbers are
comparable with published zero-shot TTS results. Other backends are secondary references.

Every backend is optional and imported lazily inside its factory; nothing here downloads
weights at import time. Use :func:`pairwise_similarity` to compute the same-speaker
(real vs. real, upper bound) and different-speaker (lower bound) anchors with the same
embedder as the system scores.

Backends (``load_speaker_embedder(name, **options)``):

* ``wavlm_ecapa`` (primary SIM) - needs a UniSpeech checkout
  (``unispeech_dir``; https://github.com/microsoft/UniSpeech, not vendored here), the
  fine-tuned checkpoint ``wavlm_large_finetune.pth`` (``checkpoint``), plus the ``s3prl``
  hub entry ``wavlm_large`` which ``ECAPA_TDNN`` fetches through ``torch.hub`` when
  ``config_path=None``.
* ``campplus`` - 3D-Speaker CAM++ through ``modelscope`` (optional).
* ``wavlm_xvector`` - ``transformers`` ``WavLMForXVector`` (``microsoft/wavlm-base-plus-sv``).
* ``speechbrain_ecapa`` - SpeechBrain ``spkrec-ecapa-voxceleb`` (optional).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeAlias, runtime_checkable

import numpy as np
import soundfile as sf

from hojo_jp.eval.audio import resample

__all__ = [
    "SpeakerEmbedder",
    "available_speaker_embedders",
    "cosine_similarity",
    "load_speaker_embedder",
    "pairwise_similarity",
    "register_speaker_embedder",
    "speaker_similarity",
    "WavLMEcapaEmbedder",
    "CAMPPlusEmbedder",
    "WavLMXVectorEmbedder",
    "SpeechBrainEcapaEmbedder",
]

SIM_SAMPLE_RATE = 16000


@runtime_checkable
class SpeakerEmbedder(Protocol):
    """Anything that maps one utterance to a fixed-size speaker embedding.

    ``embed`` receives the waveform at its original sample rate; implementations resample
    to ``sample_rate`` themselves.
    """

    name: str
    sample_rate: int

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray: ...


# --------------------------------------------------------------------------- core math


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings (any shape; flattened, e.g. ``(1, D)`` -> ``(D,)``).

    Raises ``ValueError`` for mismatched sizes, non-finite values or a zero vector
    (a zero embedding means the embedder failed; we never silently return 0.0).
    """
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError(f"embedding shape mismatch: {x.shape} vs {y.shape}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("embeddings must be finite (got NaN/inf)")
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        raise ValueError("cannot compute cosine similarity with a zero vector")
    return float(np.clip(np.dot(x, y) / (nx * ny), -1.0, 1.0))


def _first_channel(wav: np.ndarray) -> np.ndarray:
    """Seed-TTS-eval keeps the first channel (no down-mix). Returns float32 (n,)."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {arr.shape}")
    # (frames, channels) from soundfile vs (channels, frames) torch-style.
    return arr[:, 0] if arr.shape[0] >= arr.shape[1] else arr[0]


def _check_audio(wav: np.ndarray, what: str) -> np.ndarray:
    arr = _first_channel(wav)
    if arr.size == 0:
        raise ValueError(f"{what} audio is empty")
    return arr


def _prepare(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """First channel, full length, band-limited resample (torchaudio, same as ``Resample``)."""
    return resample(_check_audio(wav, "input"), int(sr), int(target_sr))


def speaker_similarity(
    embedder: SpeakerEmbedder,
    gen_wav: np.ndarray,
    gen_sr: int,
    ref_wav: np.ndarray,
    ref_sr: int,
) -> float:
    """Cosine similarity of the speaker embeddings of a generated and a reference utterance."""
    gen = _check_audio(gen_wav, "generated")
    ref = _check_audio(ref_wav, "reference")
    return cosine_similarity(embedder.embed(gen, int(gen_sr)), embedder.embed(ref, int(ref_sr)))


PathLike: TypeAlias = str | Path
ArrayPair: TypeAlias = tuple[np.ndarray, int, np.ndarray, int]
PathPair: TypeAlias = tuple[PathLike, PathLike]
Pair: TypeAlias = ArrayPair | PathPair


def _read_first_channel(path: PathLike) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.asarray(data[:, 0], dtype=np.float32), int(sr)


def pairwise_similarity(embedder: SpeakerEmbedder, pairs: Iterable[Pair]) -> list[float]:
    """SIM for each pair, e.g. real-vs-real same speaker (upper bound) or cross-speaker (lower).

    Each pair is either ``(wav_a, sr_a, wav_b, sr_b)`` or ``(path_a, path_b)``. Embeddings are
    cached per file path (resolved) and per array object, so an utterance shared by several
    pairs is embedded once.
    """
    cache: dict[Any, tuple[Any, np.ndarray]] = {}

    def emb_path(p: PathLike) -> np.ndarray:
        key = ("path", str(Path(p).resolve()))
        if key not in cache:
            wav, sr = _read_first_channel(p)
            cache[key] = (None, embedder.embed(_check_audio(wav, str(p)), sr))
        return cache[key][1]

    def emb_array(wav: np.ndarray, sr: int) -> np.ndarray:
        key = ("array", id(wav), int(sr))
        if key not in cache:
            # keep a reference so id() cannot be reused while the cache lives
            cache[key] = (wav, embedder.embed(_check_audio(wav, "input"), int(sr)))
        return cache[key][1]

    scores: list[float] = []
    for i, pair in enumerate(pairs):
        items: Sequence[Any] = tuple(pair)
        if len(items) == 2 and all(isinstance(x, (str, Path)) for x in items):
            ea, eb = emb_path(items[0]), emb_path(items[1])
        elif len(items) == 4:
            ea, eb = emb_array(items[0], items[1]), emb_array(items[2], items[3])
        else:
            raise ValueError(
                f"pair #{i} must be (wav_a, sr_a, wav_b, sr_b) or (path_a, path_b), got {len(items)} items"
            )
        scores.append(cosine_similarity(ea, eb))
    return scores


# --------------------------------------------------------------------------- backends


def _torch_device(device: str | None) -> str:
    if device:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class WavLMEcapaEmbedder:
    """Seed-TTS-eval SIM: UniSpeech ``ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large")``.

    Mirrors ``thirdparty/UniSpeech/downstreams/speaker_verification/verification.py`` as called
    by Seed-TTS-eval ``cal_sim.sh``: first channel, ``torchaudio`` resample to 16 kHz, the whole
    utterance (``start=0, end=-1``), ``model(wav[None])`` and cosine of the two outputs. The
    checkpoint is loaded with ``torch.load(...)["model"]`` and ``strict=False``, as upstream.

    Requirements:

    * ``unispeech_dir``: a UniSpeech checkout (repo root, or its
      ``downstreams/speaker_verification`` directory). Not vendored in this repository.
    * ``checkpoint``: ``wavlm_large_finetune.pth`` (link in the Seed-TTS-eval README).
    * ``s3prl``: with ``config_path=None`` the model calls
      ``torch.hub.load("s3prl/s3prl", "wavlm_large")``, which needs the ``s3prl`` package /
      hub repo and downloads the WavLM-large upstream weights on first use.
    """

    name = "wavlm_ecapa"
    sample_rate = SIM_SAMPLE_RATE

    def __init__(
        self,
        unispeech_dir: PathLike | None = None,
        checkpoint: PathLike | None = None,
        device: str | None = None,
    ) -> None:
        if unispeech_dir is None or checkpoint is None:
            raise ValueError(
                "wavlm_ecapa needs unispeech_dir=<UniSpeech checkout> and "
                "checkpoint=<wavlm_large_finetune.pth> (see Seed-TTS-eval README)"
            )
        sv_dir = self._find_sv_dir(Path(unispeech_dir))
        ckpt = Path(checkpoint)
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"checkpoint not found: {ckpt} (expected wavlm_large_finetune.pth from the "
                "Seed-TTS-eval README)"
            )
        ecapa_mod = self._import_ecapa(sv_dir)

        import torch

        try:
            model = ecapa_mod.ECAPA_TDNN_SMALL(
                feat_dim=1024, feat_type="wavlm_large", config_path=None
            )
        except Exception as exc:  # torch.hub / s3prl failures come in many types
            raise RuntimeError(
                "building ECAPA_TDNN_SMALL(feat_type='wavlm_large') failed; it calls "
                "torch.hub.load('s3prl/s3prl', 'wavlm_large'), which needs the s3prl package "
                f"and network access (or a populated torch hub cache): {exc}"
            ) from exc
        state = torch.load(str(ckpt), map_location="cpu")
        model.load_state_dict(state["model"], strict=False)
        self.device = _torch_device(device)
        self.model = model.to(self.device).eval()

    @staticmethod
    def _find_sv_dir(root: Path) -> Path:
        for cand in (root / "downstreams" / "speaker_verification", root):
            if (cand / "models").is_dir():
                return cand
        raise FileNotFoundError(
            f"UniSpeech speaker_verification code not found under {root} "
            "(expected <unispeech_dir>/downstreams/speaker_verification/models/ecapa_tdnn.py)"
        )

    @staticmethod
    def _import_ecapa(sv_dir: Path) -> Any:
        src = sv_dir / "models" / "ecapa_tdnn.py"
        if not src.is_file():
            raise FileNotFoundError(f"missing {src} in the UniSpeech speaker_verification checkout")
        # Load the file directly (no sys.path change: its "models" package name would clash).
        try:
            spec = importlib.util.spec_from_file_location("_unispeech_ecapa_tdnn", src)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except ImportError as exc:
            raise ImportError(
                f"cannot import UniSpeech ECAPA_TDNN from {src}: {exc}. It needs torch, "
                "torchaudio and (for feat_type='wavlm_large') the s3prl hub entry."
            ) from exc
        return module

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        import torch

        x = torch.from_numpy(_prepare(wav, sr, self.sample_rate)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x)
        return np.asarray(out.squeeze(0).float().cpu().numpy(), dtype=np.float32)


class CAMPPlusEmbedder:
    """3D-Speaker CAM++ through ``modelscope`` (optional; reported alongside the main SIM).

    Needs ``pip install modelscope`` and downloads ``model_id`` from ModelScope on first use.
    """

    name = "campplus"
    sample_rate = SIM_SAMPLE_RATE

    def __init__(
        self,
        model_id: str = "iic/speech_campplus_sv_zh-cn_16k-common",
        model_revision: str | None = "v1.0.0",
        device: str | None = None,
    ) -> None:
        try:
            from modelscope.pipelines import pipeline
        except ImportError as exc:
            raise ImportError(
                "campplus needs the optional 'modelscope' package (pip install modelscope); "
                "3D-Speaker CAM++ weights are fetched from ModelScope"
            ) from exc
        self.device = _torch_device(device)
        self.pipe = pipeline(
            task="speaker-verification",
            model=model_id,
            model_revision=model_revision,
            device=self.device,
        )

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        import torch

        x = torch.from_numpy(_prepare(wav, sr, self.sample_rate)).unsqueeze(0)
        with torch.no_grad():
            out = self.pipe.model(x)
        return np.asarray(out.reshape(-1).float().cpu().numpy(), dtype=np.float32)


class WavLMXVectorEmbedder:
    """``transformers`` ``WavLMForXVector`` (default ``microsoft/wavlm-base-plus-sv``).

    Lightweight alternative; values are not comparable with Seed-TTS-eval SIM.
    """

    name = "wavlm_xvector"
    sample_rate = SIM_SAMPLE_RATE

    def __init__(
        self, model_id: str = "microsoft/wavlm-base-plus-sv", device: str | None = None
    ) -> None:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        try:
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
            model = WavLMForXVector.from_pretrained(model_id)
        except OSError as exc:
            raise OSError(
                f"cannot load {model_id!r} (default microsoft/wavlm-base-plus-sv, ~380 MB); "
                "download it once with HF_HUB_OFFLINE unset, or pass a local directory: "
                f"{exc}"
            ) from exc
        self.device = _torch_device(device)
        self.model = model.to(self.device).eval()

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        import torch

        x = _prepare(wav, sr, self.sample_rate)
        inputs = self.feature_extractor(x, sampling_rate=self.sample_rate, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs).embeddings
        return np.asarray(out.squeeze(0).float().cpu().numpy(), dtype=np.float32)


class SpeechBrainEcapaEmbedder:
    """SpeechBrain ECAPA-TDNN (``speechbrain/spkrec-ecapa-voxceleb``; optional)."""

    name = "speechbrain_ecapa"
    sample_rate = SIM_SAMPLE_RATE

    def __init__(
        self,
        model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
        savedir: PathLike | None = None,
        device: str | None = None,
    ) -> None:
        try:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:  # speechbrain < 1.0
                from speechbrain.pretrained import EncoderClassifier  # type: ignore[no-redef,unused-ignore]
        except ImportError as exc:
            raise ImportError(
                "speechbrain_ecapa needs the optional 'speechbrain' package (pip install speechbrain)"
            ) from exc
        self.device = _torch_device(device)
        self.model = EncoderClassifier.from_hparams(
            source=model_id,
            savedir=None if savedir is None else str(savedir),
            run_opts={"device": self.device},
        )

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        import torch

        x = torch.from_numpy(_prepare(wav, sr, self.sample_rate)).unsqueeze(0)
        with torch.no_grad():
            out = self.model.encode_batch(x)
        return np.asarray(out.reshape(-1).float().cpu().numpy(), dtype=np.float32)


# --------------------------------------------------------------------------- registry

EmbedderFactory = Callable[..., SpeakerEmbedder]

_REGISTRY: dict[str, EmbedderFactory] = {
    "wavlm_ecapa": WavLMEcapaEmbedder,
    "campplus": CAMPPlusEmbedder,
    "wavlm_xvector": WavLMXVectorEmbedder,
    "speechbrain_ecapa": SpeechBrainEcapaEmbedder,
}


def register_speaker_embedder(
    name: str, factory: EmbedderFactory, *, overwrite: bool = False
) -> None:
    """Add a backend; ``factory(**options)`` must return a :class:`SpeakerEmbedder`."""
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"speaker embedder {name!r} is already registered")
    _REGISTRY[name] = factory


def available_speaker_embedders() -> list[str]:
    return sorted(_REGISTRY)


def load_speaker_embedder(name: str, **options: Any) -> SpeakerEmbedder:
    """Instantiate a registered backend (see the module docstring for options/requirements)."""
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown speaker embedder {name!r}; available: {', '.join(available_speaker_embedders())}"
        ) from None
    return factory(**options)
