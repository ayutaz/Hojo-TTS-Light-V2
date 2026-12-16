"""ASR text-agreement stage: transcribe each clip and compare it with its text (reading CER).

For every live item the stage resamples ``item.audio`` to 16 kHz (``item.audio`` itself is
not changed), transcribes it in length-sorted batches with an :class:`AsrBackend`, stores
the transcript in ``item.asr_text`` and computes two character error rates:

* ``asr.cer_reading``: both texts converted to their reading (hiragana) with
  ``reading_fn`` and normalized by :func:`normalize_reading`. Spelling differences
  (``何も`` vs ``なにも``, katakana vs hiragana) do not count. Homophone errors become
  invisible, so the raw CER is always stored next to it.
* ``asr.cer_raw``: the texts as written, normalized by :func:`normalize_raw`.

``asr.cer`` / ``asr.cer_basis`` is the value used for the decision: the reading CER when
both readings exist (threshold ``max_cer``), else the raw CER (``max_raw_cer``) when
``without_reading="raw"``, else nothing is judged (``without_reading="skip"``, basis
``"none"``). ``asr.text_source`` and ``detail["comparison"]`` tell whether the reference
text is a script (``text_vs_asr``) or itself an ASR transcript (``asr_vs_asr``: then the
CER measures agreement between two recognizers, not transcript correctness).

Normalization (aligned with CuteTTS-jp ``scripts/evaluate_japanese_cer.py`` ``normalize``
and ``cutetts.training.yomi.reading_form``): NFKC, punctuation / spaces removed, the long
vowel mark ``ー`` removed, katakana -> hiragana for readings. Differences: every Unicode
punctuation / symbol character is removed here (CuteTTS-jp removes a fixed list, so ``♪``
``☆`` ``【】`` etc. would count as errors there).

Rejections: ``too_long_for_asr`` (longer than ``max_seconds``; Whisper sees 30 s),
``empty_audio``, ``asr_failed`` (the backend raised for this clip), ``empty_reference``
(nothing left of the text after normalization), ``asr_mismatch`` (CER above threshold).

Default threshold ``max_cer = 0.20`` (reading CER): CuteTTS-jp measured kotoba-whisper on
*human* recordings at 5.59% reading CER (10.4% raw) on average. 0.20 is ~3.5x that mean,
so it keeps ordinary recognition noise (short lines have a coarse CER: one error in a
5-kana line is already 0.20, which is kept) and removes clips whose audio and text
disagree. ``max_raw_cer = 0.30`` keeps the same ~2x ratio between raw and reading CER that
CuteTTS-jp observed (10.4% vs 5.59%). Both are starting points: tune them on the
``asr.cer_*`` distribution of real shards.

Language (``config.language``, default ``ja``): the reading CER above is Japanese only.
For ``en`` / ``zh`` (replay data, ``docs/datasets/replay-en-zh.md``) the stage never builds
the Japanese analyzer and judges a light, language-appropriate agreement instead:
``en`` = word error rate on lower-cased words without punctuation (``asr.wer``, basis
``wer``), ``zh`` = character error rate on characters without punctuation (``asr.cer_raw``, basis
``raw``). ``zh_to_simplified`` (default false) converts both sides to simplified first
(needs ``zhconv``); left off, a transcript in traditional characters disagrees with the
recognizer's simplified output and is dropped, which is the intent for the replay data
(the training text should be simplified Mandarin). Both use the
threshold ``max_raw_cer``. The recognizer gets ``language`` too (Whisper's generate), so a
multilingual model must be configured (``model_id``); the Japanese-only default
kotoba-whisper is refused for ``en`` / ``zh``. An item whose ``meta["language"]`` (set by
the text stage) differs from ``config.language`` is rejected (``language_mismatch``).
To use the source transcripts as they are, disable the stage (``enabled: false``).

Backends are chosen by ``config.backend`` from :data:`BACKENDS` (``register_backend`` adds
more, e.g. faster-whisper or ReazonSpeech). The default ``transformers_whisper`` with
``kotoba-tech/kotoba-whisper-v2.0`` is what CuteTTS-jp used (fp16 on CUDA, fp32 on CPU).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .lang import (
    DEFAULT_LANGUAGE,
    item_language,
    normalize_en_words,
    normalize_language,
    normalize_zh_chars,
    wer,
)
from .text import (
    ANALYZER_KINDS,
    LONG_VOWEL,
    Analyzer,
    analyzer_reading_fn,
    build_analyzer,
    strip_symbols,
    to_hiragana,
)
from .types import Item

__all__ = [
    "ASR_SAMPLE_RATE",
    "BACKENDS",
    "DEFAULT_MAX_CER",
    "DEFAULT_MAX_RAW_CER",
    "DEFAULT_MODEL_ID",
    "AsrBackend",
    "AsrConfig",
    "AsrStage",
    "TransformersWhisperBackend",
    "build_backend",
    "cer",
    "levenshtein",
    "normalize_raw",
    "normalize_reading",
    "register_backend",
    "resample_to_16k",
    "resolve_device",
    "resolve_dtype",
]

ASR_SAMPLE_RATE = 16_000
DEFAULT_MODEL_ID = "kotoba-tech/kotoba-whisper-v2.0"
DEFAULT_MAX_CER = 0.20
DEFAULT_MAX_RAW_CER = 0.30
WITHOUT_READING_MODES = ("raw", "skip")


# -- normalization / CER ---------------------------------------------------------------


def normalize_raw(text: str) -> str:
    """Text as written, for the raw CER: NFKC, symbols / spaces removed, ``ー`` removed."""
    return strip_symbols(text).replace(LONG_VOWEL, "")


def normalize_reading(reading: str) -> str:
    """Reading for the reading CER: like :func:`normalize_raw`, plus katakana -> hiragana."""
    return to_hiragana(normalize_raw(reading))


def levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Edit distance (insert / delete / substitute = 1). O(len(a) * len(b)), pure Python."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float | None:
    """``levenshtein / len(reference)`` on already-normalized strings; ``None`` if empty."""
    if not reference:
        return None
    return levenshtein(reference, hypothesis) / len(reference)


# -- backends --------------------------------------------------------------------------


@runtime_checkable
class AsrBackend(Protocol):
    """Speech recognizer: 16 kHz float32 mono clips -> one transcript per clip."""

    def transcribe(self, batch: Sequence[np.ndarray]) -> list[str]: ...


def resolve_device(device: str) -> str:
    """``"auto"`` -> ``"cuda"`` when available, else ``"cpu"`` (MPS only when asked)."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(dtype: str, device: str) -> Any:
    """``"auto"`` -> fp16 on CUDA, fp32 elsewhere; or ``float16`` / ``bfloat16`` / ``float32``."""
    import torch

    if dtype == "auto":
        return torch.float16 if str(device).startswith("cuda") else torch.float32
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in table:
        raise ValueError(f"unsupported dtype {dtype!r}; expected auto or one of {sorted(table)}")
    return table[dtype]


class TransformersWhisperBackend:
    """Whisper through ``transformers`` (``AutoModelForSpeechSeq2Seq``), Japanese transcribe.

    Works with ``kotoba-tech/kotoba-whisper-v2.0`` (default, distil large-v3, 128 mel) and
    ``openai/whisper-*``. Clips are padded to 30 s by the feature extractor (short-form
    decoding); longer clips must be rejected before (the stage does).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 16,
        *,
        max_new_tokens: int = 256,
        num_beams: int = 1,
        language: str = "ja",
        task: str = "transcribe",
        local_files_only: bool = False,
        attn_implementation: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id = model_id
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self.batch_size = int(batch_size)
        self.generate_kwargs: dict[str, Any] = {
            "language": language,
            "task": task,
            "max_new_tokens": int(max_new_tokens),
            "num_beams": int(num_beams),
        }
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        model_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "local_files_only": local_files_only,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **model_kwargs)
        self.model.to(self.device).eval()
        self._torch = torch
        # Log-mel features on the GPU too (the Whisper feature extractor computes its STFT
        # with torch on ``device``); falls back to CPU if the processor has no such argument.
        self._feature_device: str | None = None

    def transcribe(self, batch: Sequence[np.ndarray]) -> list[str]:
        out: list[str] = []
        for start in range(0, len(batch), self.batch_size):
            chunk = [
                np.asarray(a, dtype=np.float32) for a in batch[start : start + self.batch_size]
            ]
            features = self._features(chunk)
            inputs = features.input_features.to(self.device, self.dtype)
            with self._torch.inference_mode():
                ids = self.model.generate(inputs, **self.generate_kwargs)
            texts = self.processor.batch_decode(ids, skip_special_tokens=True)
            out.extend(str(t).strip() for t in texts)
        return out

    def _features(self, chunk: list[np.ndarray]) -> Any:
        kwargs: dict[str, Any] = {"sampling_rate": ASR_SAMPLE_RATE, "return_tensors": "pt"}
        if str(self.device).startswith("cuda") and self._feature_device != "cpu":
            try:
                return self.processor(chunk, device=str(self.device), **kwargs)
            except TypeError:
                self._feature_device = "cpu"
        return self.processor(chunk, **kwargs)


def _transformers_whisper_factory(cfg: AsrConfig) -> AsrBackend:
    options: dict[str, Any] = {"language": cfg.language, **dict(cfg.backend_options)}
    return TransformersWhisperBackend(
        cfg.model_id,
        device=cfg.device,
        dtype=cfg.dtype,
        batch_size=cfg.batch_size,
        max_new_tokens=cfg.max_new_tokens,
        num_beams=cfg.num_beams,
        **options,
    )


#: ``config.backend`` -> factory(config). Add engines with :func:`register_backend`.
BACKENDS: dict[str, Callable[[AsrConfig], AsrBackend]] = {
    "transformers_whisper": _transformers_whisper_factory,
}


def register_backend(name: str, factory: Callable[[AsrConfig], AsrBackend]) -> None:
    """Register (or replace) a backend factory under ``name``."""
    BACKENDS[name] = factory


def build_backend(cfg: AsrConfig) -> AsrBackend:
    try:
        factory = BACKENDS[cfg.backend]
    except KeyError:
        raise ValueError(
            f"unknown ASR backend {cfg.backend!r}; registered: {sorted(BACKENDS)}"
        ) from None
    return factory(cfg)


def resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono float32 at ``sample_rate`` -> float32 at 16 kHz (torchaudio sinc resampling)."""
    x = np.asarray(audio, dtype=np.float32)
    if sample_rate == ASR_SAMPLE_RATE:
        return x
    import torch
    import torchaudio

    y = torchaudio.functional.resample(torch.from_numpy(x), int(sample_rate), ASR_SAMPLE_RATE)
    return y.numpy().astype(np.float32, copy=False)


# -- config / stage ----------------------------------------------------------------------


@dataclass
class AsrConfig:
    """``asr`` section of the pipeline YAML."""

    enabled: bool = True
    backend: str = "transformers_whisper"
    model_id: str = DEFAULT_MODEL_ID
    device: str = "auto"
    dtype: str = "auto"
    batch_size: int = 16
    max_new_tokens: int = 256
    num_beams: int = 1
    backend_options: dict[str, Any] = field(default_factory=dict)
    #: Analyzer for the default ``reading_fn`` (same choices as ``text.analyzer``).
    analyzer: str = "auto"
    max_seconds: float = 30.0
    max_cer: float = DEFAULT_MAX_CER
    max_raw_cer: float = DEFAULT_MAX_RAW_CER
    #: When a reading is missing: judge by the raw CER ("raw") or do not judge ("skip").
    without_reading: str = "raw"
    #: ``ja`` (reading CER) / ``en`` (WER) / ``zh`` (CER without punctuation).
    language: str = DEFAULT_LANGUAGE
    #: ``zh`` only: compare in simplified characters (needs ``zhconv``).
    zh_to_simplified: bool = False

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.language = normalize_language(self.language)
        if self.language != DEFAULT_LANGUAGE and self.model_id == DEFAULT_MODEL_ID:
            raise ValueError(
                f"asr.language={self.language!r} needs a multilingual model_id "
                f"({DEFAULT_MODEL_ID} is Japanese only), e.g. openai/whisper-large-v3-turbo"
            )
        self.batch_size = int(self.batch_size)
        self.max_new_tokens = int(self.max_new_tokens)
        self.num_beams = int(self.num_beams)
        self.max_seconds = float(self.max_seconds)
        self.max_cer = float(self.max_cer)
        self.max_raw_cer = float(self.max_raw_cer)
        self.backend_options = dict(self.backend_options or {})
        if self.batch_size < 1 or self.max_new_tokens < 1 or self.num_beams < 1:
            raise ValueError("asr.batch_size, max_new_tokens and num_beams must be >= 1")
        if self.max_seconds <= 0 or self.max_cer < 0 or self.max_raw_cer < 0:
            raise ValueError("asr.max_seconds must be > 0 and CER thresholds >= 0")
        if self.without_reading not in WITHOUT_READING_MODES:
            raise ValueError(
                f"asr.without_reading must be one of {WITHOUT_READING_MODES}, "
                f"got {self.without_reading!r}"
            )
        if self.analyzer not in ANALYZER_KINDS:
            raise ValueError(f"asr.analyzer must be one of {ANALYZER_KINDS}, got {self.analyzer!r}")

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> AsrConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown asr config keys: {unknown}; known: {sorted(known)}")
        return cls(**dict(d))


class AsrStage:
    """See the module docstring. ``name = "asr"``.

    ``backend`` defaults to ``build_backend(config)`` (built on first use, so constructing
    the stage loads no model). ``reading_fn`` defaults to the analyzer
    ``config.analyzer`` (the same default as :class:`~hojo_jp.data.pipeline.text.TextStage`);
    it is applied to both the item text and the transcript so both sides use one rule.

    ``timings`` accumulates seconds per phase (``resample``, ``asr``, ``score``);
    ``audio_seconds`` the audio sent to the recognizer, so ``timings["asr"] /
    audio_seconds`` is the real-time factor.
    """

    name = "asr"

    def __init__(
        self,
        config: AsrConfig | Mapping[str, Any],
        *,
        backend: AsrBackend | None = None,
        reading_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self.config = config if isinstance(config, AsrConfig) else AsrConfig.from_mapping(config)
        self._backend = backend
        self._reading_fn = reading_fn
        self._analyzer: Analyzer | None = None
        self.timings: dict[str, float] = {"resample": 0.0, "asr": 0.0, "score": 0.0}
        self.audio_seconds = 0.0

    @property
    def backend(self) -> AsrBackend:
        if self._backend is None:
            self._backend = build_backend(self.config)
        return self._backend

    @property
    def reading_fn(self) -> Callable[[str], str | None]:
        if self._reading_fn is None:
            self._analyzer = build_analyzer(self.config.analyzer)
            self._reading_fn = analyzer_reading_fn(self._analyzer)
        return self._reading_fn

    @property
    def analyzer_name(self) -> str:
        if self._analyzer is not None:
            return self._analyzer.name
        return "custom"

    def process(self, items: Sequence[Item]) -> None:
        cfg = self.config
        if not cfg.enabled or not items:
            return
        todo: list[tuple[Item, np.ndarray]] = []
        t0 = time.perf_counter()
        for item in items:
            lang = item_language(item.meta)
            if lang != cfg.language:
                item.reject(self.name, "language_mismatch", language=lang, expected=cfg.language)
                continue
            duration = item.duration
            if duration > cfg.max_seconds:
                item.reject(self.name, "too_long_for_asr", duration=duration, limit=cfg.max_seconds)
                continue
            if item.audio.size == 0 or duration <= 0:
                item.reject(self.name, "empty_audio")
                continue
            todo.append((item, resample_to_16k(item.audio, item.sample_rate)))
        self.timings["resample"] += time.perf_counter() - t0
        if not todo:
            return

        todo.sort(key=lambda p: p[1].shape[0], reverse=True)
        backend = self.backend
        bs = cfg.batch_size
        for start in range(0, len(todo), bs):
            chunk = todo[start : start + bs]
            texts = self._transcribe(backend, [a for _, a in chunk])
            self.audio_seconds += sum(a.shape[0] for _, a in chunk) / ASR_SAMPLE_RATE
            t1 = time.perf_counter()
            for (item, _), text in zip(chunk, texts, strict=True):
                if isinstance(text, BaseException):
                    item.reject(self.name, "asr_failed", error=f"{type(text).__name__}: {text}")
                    continue
                self._score(item, text)
            self.timings["score"] += time.perf_counter() - t1

    def _transcribe(
        self, backend: AsrBackend, batch: list[np.ndarray]
    ) -> list[str | BaseException]:
        """Transcribe a batch; when it fails, retry clip by clip so one bad clip is isolated."""
        t0 = time.perf_counter()
        try:
            texts = list(backend.transcribe(batch))
            if len(texts) != len(batch):
                raise RuntimeError(f"backend returned {len(texts)} texts for {len(batch)} clips")
            return [str(t) for t in texts]
        except Exception as batch_exc:
            if len(batch) == 1:
                return [batch_exc]
            out: list[str | BaseException] = []
            for audio in batch:
                try:
                    out.append(str(backend.transcribe([audio])[0]))
                except Exception as exc:
                    out.append(exc)
            return out
        finally:
            self.timings["asr"] += time.perf_counter() - t0

    def _score(self, item: Item, asr_text: str) -> None:
        cfg = self.config
        item.asr_text = asr_text
        comparison = "asr_vs_asr" if item.text_source == "asr" else "text_vs_asr"
        item.set_metric(self.name, "text_source", item.text_source)
        item.set_metric(self.name, "comparison", comparison)
        if cfg.language != DEFAULT_LANGUAGE:
            self._score_foreign(item, asr_text, comparison)
            return

        reading_fn = self.reading_fn
        item.set_metric(self.name, "analyzer", self.analyzer_name)
        ref_raw, hyp_raw = normalize_raw(item.text), normalize_raw(asr_text)
        cer_raw = cer(ref_raw, hyp_raw)
        ref_reading = reading_fn(item.text)
        hyp_reading = reading_fn(asr_text) if ref_reading is not None else None
        cer_reading: float | None = None
        if ref_reading is not None and hyp_reading is not None:
            ref_r, hyp_r = normalize_reading(ref_reading), normalize_reading(hyp_reading)
            cer_reading = cer(ref_r, hyp_r)
            if cer_reading is not None:
                item.set_metric(self.name, "cer_reading", cer_reading)
                item.set_metric(self.name, "ref_len_reading", len(ref_r))
        if cer_raw is not None:
            item.set_metric(self.name, "cer_raw", cer_raw)
            item.set_metric(self.name, "ref_len_raw", len(ref_raw))
        if cer_raw is None and cer_reading is None:
            item.reject(self.name, "empty_reference", asr_text=asr_text)
            return

        if cer_reading is not None:
            basis, value, limit = "reading", cer_reading, cfg.max_cer
        elif cfg.without_reading == "raw" and cer_raw is not None:
            basis, value, limit = "raw", cer_raw, cfg.max_raw_cer
        else:
            basis, value, limit = "none", None, None
        item.set_metric(self.name, "cer_basis", basis)
        detail: dict[str, Any] = {
            "text_source": item.text_source,
            "comparison": comparison,
            "basis": basis,
            "asr_text": asr_text,
        }
        if value is None or limit is None:
            item.accept(self.name, judged=False, **detail)
            return
        item.set_metric(self.name, "cer", value)
        detail.update(cer=value, limit=limit)
        if value > limit:
            item.reject(self.name, "asr_mismatch", **detail)
        else:
            item.accept(self.name, judged=True, **detail)

    def _score_foreign(self, item: Item, asr_text: str, comparison: str) -> None:
        """``en``: WER on words; ``zh``: CER on characters (module doc). No reading."""
        cfg = self.config
        item.set_metric(self.name, "analyzer", "none")
        value: float | None
        if cfg.language == "en":
            ref_w, hyp_w = normalize_en_words(item.text), normalize_en_words(asr_text)
            value = wer(ref_w, hyp_w)
            basis, ref_len = "wer", len(ref_w)
            if value is not None:
                item.set_metric(self.name, "wer", value)
        else:
            simp = cfg.zh_to_simplified
            ref_c = normalize_zh_chars(item.text, to_simplified=simp)
            hyp_c = normalize_zh_chars(asr_text, to_simplified=simp)
            value = cer(ref_c, hyp_c)
            basis, ref_len = "raw", len(ref_c)
            if value is not None:
                item.set_metric(self.name, "cer_raw", value)
        if value is None:
            item.reject(self.name, "empty_reference", asr_text=asr_text)
            return
        item.set_metric(self.name, "ref_len_raw", ref_len)
        item.set_metric(self.name, "cer_basis", basis)
        item.set_metric(self.name, "cer", value)
        detail: dict[str, Any] = {
            "text_source": item.text_source,
            "comparison": comparison,
            "basis": basis,
            "language": cfg.language,
            "asr_text": asr_text,
            "cer": value,
            "limit": cfg.max_raw_cer,
        }
        if value > cfg.max_raw_cer:
            item.reject(self.name, "asr_mismatch", **detail)
        else:
            item.accept(self.name, judged=True, **detail)
