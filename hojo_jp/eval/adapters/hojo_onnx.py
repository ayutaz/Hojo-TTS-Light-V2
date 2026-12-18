"""Official CPU / ONNX Runtime path of Hojo-TTS-Light V2 wrapped as a Synthesizer.

Mirrors ``onnx/infer.py``: the published HF package is loaded on CPU in fp32 with
``model.hf_load.load_model_from_hf`` (reference VAE / ECAPA / stop head stay in PyTorch),
and ``onnx/cpu/engine.StreamingEngine`` runs DiT / streaming VAE / Qwen prefill + decode with
the ORT graphs under ``<model_dir>/onnx``. Each 80 ms frame is yielded as one chunk.

Process-wide side effects (inherited from the upstream code):

* ``$HF_MODEL`` is set to ``model_dir`` (the ORT sessions are opened lazily from it), so
  only one ``hojo_onnx`` model directory can be used per process.
* The ``onnx/`` directory is put on ``sys.path`` (upstream imports ``cpu.*``).
* ORT uses 4 intra-op threads (hard-coded upstream); ``num_threads`` only sets torch's.

The published ONNX graphs bake in the released weights, so a training checkpoint cannot
be evaluated here; export it to a new package (``model_dir``) or use ``hojo_torch``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..chunking import (
    DEFAULT_CLAUSE_GAP_S,
    DEFAULT_SENTENCE_GAP_S,
    AutoChunkConfig,
    ChunkConfig,
    make_chunk_config,
)
from ..quiet_stop import QuietStopConfig, make_quiet_stop_config, quiet_stop
from . import _common

ONNX_FILES = (
    "hojo_dit_frame_cached_1.onnx",
    "audio_vae_decode_chunk.onnx",
    "hojo_qwen_prefill.onnx",
)


class HojoOnnxSynthesizer:
    """Callable synthesizer; see the module docstring. Build it with :func:`create`."""

    def __init__(
        self,
        *,
        model: Any,
        engine: Any,
        model_dir: Path,
        reference_audio: str | None,
        seed: int | None,
        qwen_decode: str,
        generation: dict[str, Any],
        backends: dict[str, bool],
        chunking: ChunkConfig | AutoChunkConfig | None = None,
        ref_denoise: bool = False,
        quiet_stop: QuietStopConfig | None = None,
    ) -> None:
        self.model = model
        self.engine = engine
        self.model_dir = model_dir
        self.reference_audio = reference_audio
        self.seed = seed
        self.qwen_decode = qwen_decode
        self.generation = generation
        self.backends = backends
        self.chunking = chunking  # None: no chunked synthesis (the original behaviour)
        self.ref_denoise = bool(ref_denoise)  # 参照音声の雑音除去（_common.prepare_reference）
        self.quiet_stop = quiet_stop  # None: 無音による打ち切りなし（hojo_jp.eval.quiet_stop）
        self.device = "cpu"
        wav_encoder = getattr(model, "wav_encoder", None)
        self.sample_rate = int(getattr(wav_encoder, "sample_rate", _common.SAMPLE_RATE))
        self.last_metrics: dict[str, Any] = {}

    @property
    def info(self) -> dict[str, Any]:
        out = {
            "adapter": "hojo_onnx",
            "model_dir": str(self.model_dir),
            "device": self.device,
            "qwen_decode": self.qwen_decode,
            "seed": self.seed,
            **{f"onnx_{k}": v for k, v in self.backends.items()},
            **self.generation,
            "ref_denoise": self.ref_denoise,
            "quiet_stop": self.quiet_stop is not None,
        }
        if self.quiet_stop is not None:
            out.update(self.quiet_stop.describe())
        if self.chunking is not None:
            out.update(self.chunking.describe())
        return out

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray | Iterator[np.ndarray]:
        ref = _common.resolve_reference(reference_audio, self.reference_audio)
        # 分割合成でも、全部の塊がこの（前処理した）参照を使う
        ref = _common.prepare_reference(ref, denoise=self.ref_denoise)
        use_seed = self.seed if seed is None else seed
        self.last_metrics = {}
        if self.chunking is not None:
            return self._chunked(text, ref, use_seed)
        return self._dispatch(text, ref, use_seed)

    def _dispatch(self, text: str, ref: str, seed: int | None) -> Iterator[np.ndarray]:
        stream = self._stream(text, ref, seed)
        if self.quiet_stop is None:
            return stream
        return quiet_stop(stream, self.quiet_stop, self.last_metrics)

    def _chunked(self, text: str, ref: str, seed: int | None) -> np.ndarray:
        """分割合成: 塊ごとに同じ経路で合成し、``last_metrics`` は塊ごとのものをまとめる。"""
        from ..chunking import synthesize_in_chunks
        from ..synth import collect_audio

        assert self.chunking is not None

        def one(chunk_text: str, chunk_seed: int | None) -> tuple[np.ndarray, int, dict[str, Any]]:
            self.last_metrics = {}
            wav = collect_audio(self._dispatch(chunk_text, ref, chunk_seed))
            return wav, self.sample_rate, dict(self.last_metrics)

        wav, _, info = synthesize_in_chunks(one, text, seed, self.chunking)
        self.last_metrics = info
        return wav

    def _stream(self, text: str, ref: str, seed: int | None) -> Iterator[np.ndarray]:
        import torch

        with torch.inference_mode():
            stream = self.engine.generate_stream(
                text,
                ref,
                seed=seed,
                metrics=self.last_metrics,
                qwen_decode=self.qwen_decode,
                **self.generation,
            )
            try:
                for chunk in stream:
                    yield np.asarray(
                        chunk.waveform.detach().reshape(-1).cpu().numpy(), dtype=np.float32
                    )
            finally:
                stream.close()


def create(
    model_dir: str | None = None,
    reference_audio: str | None = None,
    seed: int | None = 42,
    diffusion_steps: int = 1,
    qwen_decode: str = "static",
    onnx_dit: bool = True,
    onnx_vae: bool = True,
    onnx_qwen: bool = True,
    onnx_prefill: bool = True,
    stop_threshold: float = 0.3,
    max_decode_length: int = 750,
    min_decode_length: int = 1,
    max_audio_seconds: float = 300.0,
    n_samples: int = 1,
    feedback: str = "first",
    feedback_ema: float = 0.0,
    num_threads: int | None = None,
    repo_root: str | None = None,
    chunk_max_chars: int | str | None = None,
    chunk_sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S,
    chunk_clause_gap_s: float = DEFAULT_CLAUSE_GAP_S,
    chunk_clause_end: str = "none",
    chunk_text_format: str = "auto",
    chunk_split_words: bool = False,
    ref_denoise: bool = False,
    quiet_stop: bool | dict[str, Any] | None = None,
) -> HojoOnnxSynthesizer:
    """Load Hojo-TTS-Light V2 for the CPU / ONNX Runtime path and return a Synthesizer.

    Args:
        model_dir: published HF package dir with ``onnx/`` (``None`` -> ``$HOJO_MODEL_DIR`` or
            the local HF cache snapshot; never downloads).
        reference_audio: default voice-clone reference (a call may override it).
        seed: default seed (a call may override it).
        diffusion_steps: must be 1 (the published DiT graph is 1-step only).
        qwen_decode: ``static`` (upstream default) or ``dynamic``.
        onnx_dit / onnx_vae / onnx_qwen / onnx_prefill: use the ORT graph (True) or fall back
            to PyTorch for that stage (upstream ``ONNX_*`` switches).
        stop_threshold .. feedback_ema: upstream AR options (``onnx/infer.py`` defaults).
        num_threads: ``torch.set_num_threads`` (process-wide) when given.
        repo_root: checkout holding the upstream ``model/`` / ``utils/`` / ``onnx/`` code.
        chunk_max_chars: 分割合成（既定 ``None`` = 無効）。この文字数を超える入力を文末と句の
            切れ目で分け、塊ごとに同じ参照音声で合成して無音を挟んでつなぐ
            （:mod:`hojo_jp.eval.chunking`）。有効なときは 1 つの配列を返す（ストリームにしない）。
        （``"auto"`` なら入力の言語で設定を選ぶ。日本語 40 字・中国語 10 字・英語 30 字、EXP-013）
        chunk_sentence_gap_s / chunk_clause_gap_s: 文 / 句の切れ目に挟む無音（秒）。
        chunk_clause_end: 句の切れ目で切った塊の末尾。``none``（既定）/ ``period`` / ``keep``。
        chunk_text_format: ``auto``（既定。D 案の記号で判定）/ ``D`` / ``raw``。
        chunk_split_words: 生テキストで、句の切れ目が無く上限を超える句を単語の切れ目でも
            分ける（英語の長い句。既定 ``False``）。
        ref_denoise: 参照音声に雑音除去（noisereduce の定常雑音モード、EXP-009）をかけてから
            使う（既定 ``False``）。背景雑音のある未知の録音を参照にするときは有効にする。結果は
            ``~/.cache/hojo_jp/ref_denoise``（``$HOJO_JP_REF_DENOISE_CACHE``）に残す。
        quiet_stop: 無音による打ち切り（既定 ``None`` = 無効、``True`` = 既定値、dict = 設定）。
            生成した音が静かなまま続いたら、停止ヘッドを待たずに止める
            （:mod:`hojo_jp.eval.quiet_stop`）。
    """
    _common.check_choice("diffusion_steps", int(diffusion_steps), (1,))
    chunking = make_chunk_config(
        chunk_max_chars,
        sentence_gap_s=chunk_sentence_gap_s,
        clause_gap_s=chunk_clause_gap_s,
        clause_end=chunk_clause_end,
        text_format=chunk_text_format,
        split_words=chunk_split_words,
    )
    _common.check_choice("qwen_decode", qwen_decode, ("static", "dynamic"))
    _common.check_choice("feedback", feedback, ("first", "mean"))
    if onnx_prefill and qwen_decode == "dynamic":
        raise ValueError("onnx_prefill requires qwen_decode='static'")
    if ref_denoise:
        _common.require_noisereduce()
    resolved_dir = _common.resolve_model_dir(model_dir)
    if reference_audio is not None:
        reference_audio = _common.resolve_reference(reference_audio, None)
    _common.check_hf_package(resolved_dir)
    backends = {"dit": onnx_dit, "vae": onnx_vae, "qwen": onnx_qwen, "prefill": onnx_prefill}
    if any(backends.values()):
        onnx_dir = resolved_dir / "onnx"
        missing = [name for name in ONNX_FILES if not (onnx_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"ORT graphs missing under {onnx_dir}: {missing}")
    root = _common.repo_root(repo_root)
    _common.ensure_sys_path(root, root / "onnx")
    os.environ["HF_MODEL"] = str(resolved_dir)

    import torch

    if num_threads:
        torch.set_num_threads(int(num_threads))
    model = _common.load_hf_model(resolved_dir, diffusion_steps=1, device="cpu")
    model.to(device=torch.device("cpu"), dtype=torch.float32).eval()
    flags = {f"ONNX_{name.upper()}": "1" if on else "0" for name, on in backends.items()}
    # With onnx_dit=False upstream would torch.compile the DiT (needs inductor deps): keep eager.
    flags["CPU_COMPILE_DIT"] = "0"
    with _common.temporary_env(flags):
        from cpu.engine import StreamingEngine

        engine = StreamingEngine(
            model, diffusion_steps=1, cfg_strength=0.0, sway_coefficient=0.0, dit_mode="cached"
        )
    generation = {
        "stop_threshold": float(stop_threshold),
        "max_decode_length": int(max_decode_length),
        "min_decode_length": int(min_decode_length),
        "max_audio_seconds": float(max_audio_seconds),
        "n_samples": int(n_samples),
        "feedback": feedback,
        "feedback_ema": float(feedback_ema),
    }
    return HojoOnnxSynthesizer(
        model=model,
        engine=engine,
        model_dir=resolved_dir,
        reference_audio=reference_audio,
        seed=seed,
        qwen_decode=qwen_decode,
        generation=generation,
        backends=backends,
        chunking=chunking,
        ref_denoise=bool(ref_denoise),
        quiet_stop=make_quiet_stop_config(quiet_stop),
    )


__all__ = ["HojoOnnxSynthesizer", "create"]
