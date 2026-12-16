"""Concrete ASR backends. All heavy imports happen on first use."""

from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np

from ..audio import resample, save_audio
from .base import ASR_SAMPLE_RATE

_WHISPER_CHUNK_S = 30.0


def _to16k(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    return resample(np.asarray(wav, dtype=np.float32), sample_rate, ASR_SAMPLE_RATE)


def _auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # pragma: no cover - torch is a core dependency
        pass
    return "cpu"


class _Base:
    name = "base"

    def __init__(self, *, model: str, preset: str | None = None, language: str = "ja") -> None:
        self.model_id = model
        self.preset = preset
        self.language = language
        self._model: Any = None

    def _settings(self) -> dict[str, Any]:
        return {}

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.model_id,
            "preset": self.preset,
            "language": self.language,
            **self._settings(),
        }


class HFWhisperASR(_Base):
    """transformers ``AutoModelForSpeechSeq2Seq`` (Whisper family, kotoba-whisper, kana-whisper).

    Greedy ``generate`` (no sampling, no temperature fallback, no prompt). Audio longer than
    30 s uses transformers' sequential long-form decoding.
    """

    name = "hf_whisper"

    def __init__(
        self,
        *,
        model: str,
        preset: str | None = None,
        language: str = "ja",
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 128,
        num_beams: int = 1,
    ) -> None:
        super().__init__(model=model, preset=preset, language=language)
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

    def _settings(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "dtype": self.dtype,
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "temperature": 0.0,
            "initial_prompt": None,
        }

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        device = _auto_device() if self.device == "auto" else self.device
        if self.dtype == "auto":
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
        else:
            dtype = getattr(torch, self.dtype)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(self.model_id, torch_dtype=dtype)
            .to(device)
            .eval()
        )
        self._device, self._dtype = device, dtype
        self.device, self.dtype = device, str(dtype).replace("torch.", "")

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        import torch

        if self._model is None:
            self._load()
        audio = _to16k(wav, sample_rate)
        long_form = len(audio) > _WHISPER_CHUNK_S * ASR_SAMPLE_RATE
        if long_form:
            feats = self._processor(
                audio,
                sampling_rate=ASR_SAMPLE_RATE,
                return_tensors="pt",
                truncation=False,
                padding="longest",
                return_attention_mask=True,
            )
        else:
            feats = self._processor(audio, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
        inputs = feats.input_features.to(self._device, self._dtype)
        kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": False,
        }
        if long_form:
            kwargs["attention_mask"] = feats.attention_mask.to(self._device)
            kwargs["return_timestamps"] = True
            kwargs["condition_on_prev_tokens"] = False
        with torch.inference_mode():
            ids = self._model.generate(inputs, **kwargs)
        return str(self._processor.batch_decode(ids, skip_special_tokens=True)[0]).strip()


class FasterWhisperASR(_Base):
    """CTranslate2 Whisper (GPU fp16 / CPU int8)."""

    name = "faster_whisper"

    def __init__(
        self,
        *,
        model: str,
        preset: str | None = None,
        language: str = "ja",
        device: str = "auto",
        compute_type: str = "default",
        beam_size: int = 1,
    ) -> None:
        super().__init__(model=model, preset=preset, language=language)
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size

    def _settings(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "initial_prompt": None,
            "vad_filter": False,
        }

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_id, device=self.device, compute_type=self.compute_type
            )
        segments, _info = self._model.transcribe(
            _to16k(wav, sample_rate),
            language=self.language,
            task="transcribe",
            beam_size=self.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=None,
            without_timestamps=True,
            vad_filter=False,
        )
        return "".join(seg.text for seg in segments).strip()


class MLXWhisperASR(_Base):
    """Apple-silicon Whisper via ``mlx-whisper`` (Mac sanity checks)."""

    name = "mlx_whisper"

    def __init__(
        self,
        *,
        model: str,
        preset: str | None = None,
        language: str = "ja",
        fp16: bool = True,
    ) -> None:
        super().__init__(model=model, preset=preset, language=language)
        self.fp16 = fp16

    def _settings(self) -> dict[str, Any]:
        return {
            "fp16": self.fp16,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "initial_prompt": None,
        }

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        import mlx_whisper

        result = mlx_whisper.transcribe(
            _to16k(wav, sample_rate),
            path_or_hf_repo=self.model_id,
            language=self.language,
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=None,
            fp16=self.fp16,
            verbose=None,
        )
        return str(result.get("text", "")).strip()


class NemoASR(_Base):
    """NVIDIA NeMo models (parakeet-tdt_ctc-0.6b-ja, reazonspeech-nemo-v2). Optional;
    non-autoregressive, used as the secondary ASR for hallucination checks."""

    name = "nemo"

    def __init__(
        self, *, model: str, preset: str | None = None, language: str = "ja", device: str = "auto"
    ) -> None:
        super().__init__(model=model, preset=preset, language=language)
        self.device = device

    def _settings(self) -> dict[str, Any]:
        return {"device": self.device}

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        if self._model is None:
            from nemo.collections.asr.models import ASRModel

            model = ASRModel.from_pretrained(self.model_id)
            device = _auto_device() if self.device == "auto" else self.device
            self._model = model.to(device).eval()
        out = self._model.transcribe([_to16k(wav, sample_rate)], batch_size=1, verbose=False)
        first = out[0] if isinstance(out, list) else out[0][0]
        return str(getattr(first, "text", first)).strip()


class ParakeetMLXASR(_Base):
    """parakeet-tdt_ctc-0.6b-ja on Apple silicon via ``parakeet-mlx`` (optional)."""

    name = "parakeet_mlx"

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        if self._model is None:
            from parakeet_mlx import from_pretrained

            self._model = from_pretrained(self.model_id)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            save_audio(path, _to16k(wav, sample_rate), ASR_SAMPLE_RATE)
            result = self._model.transcribe(path)
        finally:
            os.unlink(path)
        return str(getattr(result, "text", result)).strip()
