"""ASR for the RL reward (kept separate from the evaluation ASR on purpose).

The in-training evaluation (``ReadingCerEvalHook``) transcribes with kotoba-whisper-v2.0 and the
standard evaluation (``configs/eval/standard_vast.yaml``) with whisper-large-v3. Optimising the
policy against the same model that scores it invites reward hacking (paper sec. 3.4 of
docs/research/paper-hojo-tts-light-v2.md), so the reward defaults to a third model,
``large-v3-turbo`` through faster-whisper (in the ``eval`` extra), and refuses the evaluation
models unless ``allow_eval_model: true``.

Backends (``asr: {backend: ..., ...}`` in the loss kwargs):

* ``faster_whisper`` (default): CTranslate2, fp16 on CUDA, greedy, one clip at a time, with
  word timestamps (``end_s`` = end of the last word, used for ``t_end``).
* ``hf_whisper``: transformers ``generate`` in batches (faster, no timestamps: ``t_end`` falls
  back to the energy end). Use it when CTranslate2 cannot see the GPU.
* ``callable``: ``fn(wav, sr, key) -> str | (str, end_s)`` (tests).

Decoding follows the evaluation protocol: ``language="ja"``, temperature 0, no previous-text
conditioning, no initial prompt, no VAD (trailing silence must reach the reward).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

ASR_SAMPLE_RATE = 16_000

#: model ids that the evaluation uses (a reward ASR equal to these needs allow_eval_model)
EVAL_MODELS = frozenset(
    {
        "kotoba-whisper-v2.0",
        "kotoba-tech/kotoba-whisper-v2.0",
        "kotoba-tech/kotoba-whisper-v2.0-faster",
        "large",
        "large-v3",
        "whisper-large-v3",
        "Systran/faster-whisper-large-v3",
        "openai/whisper-large-v3",
    }
)
FASTER_WHISPER_ALIASES = {"whisper-large-v3-turbo": "large-v3-turbo"}
HF_ALIASES = {
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
    "whisper-large-v3-turbo": "openai/whisper-large-v3-turbo",
}


@dataclass(frozen=True)
class AsrResult:
    text: str
    end_s: float | None = None  # end of the last recognised word (None: no timestamps)


class RewardAsr(Protocol):
    def transcribe(
        self, wavs: Sequence[np.ndarray], sr: int, keys: Sequence[str]
    ) -> list[AsrResult]: ...

    def describe(self) -> dict[str, Any]: ...


def to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr == ASR_SAMPLE_RATE or x.size == 0:
        return x
    import torch
    import torchaudio.functional as AF

    y = AF.resample(torch.from_numpy(x).unsqueeze(0), sr, ASR_SAMPLE_RATE)
    return y.squeeze(0).numpy().astype(np.float32)


class FasterWhisperRewardAsr:
    name = "faster_whisper"

    def __init__(
        self,
        model: str = "large-v3-turbo",
        *,
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 1,
        word_timestamps: bool = True,
        language: str = "ja",
    ) -> None:
        self.model_id = FASTER_WHISPER_ALIASES.get(model, model)
        self.device = device
        self.compute_type = compute_type
        self.beam_size = int(beam_size)
        self.word_timestamps = bool(word_timestamps)
        self.language = language
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_id, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(
        self, wavs: Sequence[np.ndarray], sr: int, keys: Sequence[str]
    ) -> list[AsrResult]:
        model = self._load()
        out: list[AsrResult] = []
        for wav in wavs:
            audio = to_16k(wav, sr)
            if audio.size < ASR_SAMPLE_RATE // 10:
                out.append(AsrResult("", None))
                continue
            segments, _info = model.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                beam_size=self.beam_size,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=None,
                without_timestamps=not self.word_timestamps,
                word_timestamps=self.word_timestamps,
                vad_filter=False,
            )
            segs = list(segments)
            text = "".join(s.text for s in segs).strip()
            end: float | None = None
            if self.word_timestamps:
                words = [w for s in segs for w in (s.words or []) if str(w.word).strip()]
                end = float(words[-1].end) if words else None
            out.append(AsrResult(text, end))
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.model_id,
            "device": self.device,
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "word_timestamps": self.word_timestamps,
            "language": self.language,
        }


class HfWhisperRewardAsr:
    """transformers Whisper, batched greedy decoding (no timestamps)."""

    name = "hf_whisper"

    def __init__(
        self,
        model: str = "openai/whisper-large-v3-turbo",
        *,
        device: str = "cuda",
        dtype: str = "float16",
        batch_size: int = 32,
        max_new_tokens: int = 128,
        language: str = "ja",
    ) -> None:
        self.model_id = HF_ALIASES.get(model, model)
        self.device = device
        self.dtype = dtype
        self.batch_size = max(1, int(batch_size))
        self.max_new_tokens = int(max_new_tokens)
        self.language = language
        self._model: Any = None
        self._processor: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        dt = torch.float16 if self.dtype in ("float16", "fp16") else torch.float32
        if not str(self.device).startswith("cuda"):
            dt = torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(self.model_id, torch_dtype=dt)
            .to(self.device)
            .eval()
        )

    def transcribe(
        self, wavs: Sequence[np.ndarray], sr: int, keys: Sequence[str]
    ) -> list[AsrResult]:
        import torch

        self._load()
        audio = [to_16k(w, sr) for w in wavs]
        out: list[AsrResult] = []
        for i in range(0, len(audio), self.batch_size):
            chunk = [
                a if a.size else np.zeros(1600, np.float32) for a in audio[i : i + self.batch_size]
            ]
            feats = self._processor(chunk, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
            inputs = feats.input_features.to(self._model.device, self._model.dtype)
            with torch.inference_mode():
                ids = self._model.generate(
                    inputs,
                    language=self.language,
                    task="transcribe",
                    max_new_tokens=self.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                )
            texts = self._processor.batch_decode(ids, skip_special_tokens=True)
            out.extend(AsrResult(str(t).strip(), None) for t in texts)
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "language": self.language,
        }


class CallableRewardAsr:
    """``fn(wav, sr, key) -> str | (str, end_s)`` (tests and custom scorers)."""

    name = "callable"

    def __init__(self, fn: Callable[[np.ndarray, int, str], Any]) -> None:
        self.fn = fn

    def transcribe(
        self, wavs: Sequence[np.ndarray], sr: int, keys: Sequence[str]
    ) -> list[AsrResult]:
        out = []
        for wav, key in zip(wavs, keys, strict=True):
            r = self.fn(wav, sr, key)
            if isinstance(r, AsrResult):
                out.append(r)
            elif isinstance(r, tuple):
                out.append(AsrResult(str(r[0]), None if r[1] is None else float(r[1])))
            else:
                out.append(AsrResult(str(r), None))
        return out

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "fn": getattr(self.fn, "__name__", repr(self.fn))}


def build_reward_asr(spec: Mapping[str, Any] | RewardAsr | None) -> RewardAsr:
    """``{"backend": faster_whisper | hf_whisper | callable, ...}`` or a ready object."""
    if spec is None:
        spec = {"backend": "faster_whisper"}
    if not isinstance(spec, Mapping):
        return spec
    opts = dict(spec)
    backend = str(opts.pop("backend", "faster_whisper"))
    allow_eval = bool(opts.pop("allow_eval_model", False))
    model = str(opts.get("model", ""))
    if model in EVAL_MODELS and not allow_eval:
        raise ValueError(
            f"reward ASR {model!r} is an evaluation model; use another model (reward hacking) "
            "or set allow_eval_model: true"
        )
    if backend == "faster_whisper":
        return FasterWhisperRewardAsr(**opts)
    if backend == "hf_whisper":
        return HfWhisperRewardAsr(**opts)
    if backend == "callable":
        from hojo_jp.train.registry import import_object

        fn = opts.pop("fn")
        return CallableRewardAsr(import_object(fn) if isinstance(fn, str) else fn)
    raise KeyError(f"unknown reward ASR backend {backend!r}")


__all__ = [
    "AsrResult",
    "CallableRewardAsr",
    "FasterWhisperRewardAsr",
    "HfWhisperRewardAsr",
    "RewardAsr",
    "build_reward_asr",
    "to_16k",
]
