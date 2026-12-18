"""Official PyTorch inference path of Hojo-TTS-Light V2 wrapped as a Synthesizer.

The published V2 package (``config.json``, ``tokenizer/``, ``cuda/{llm,dit,audio_vae,...}``)
is loaded with ``model.hf_load.load_model_from_hf`` (the loader used by ``infer.py``).
``model/api.py`` (``Hojo``) cannot read this layout, so it is not used.

Backends (``backend=``):

* ``"stream"``  - ``utils.infer_qwtts_stream.generate_stream``: plain PyTorch AR loop with the
  streaming causal VAE decoder. Works on CPU / MPS / CUDA and yields one PCM chunk per
  80 ms frame, so First Audio Latency is measurable.
* ``"offline"`` - ``utils.infer_qwtts_rvq.generate_voice_clone`` + full VAE decode. Returns
  one array (first audio == whole call).
* ``"engine"``  - CUDA: ``model.engine.StreamingEngine`` (CUDA Graphs, bf16 LM; the
  ``infer.py`` path). CPU: ``onnx/cpu/engine.StreamingEngine`` with every ONNX backend off
  (pure torch, ``diffusion_steps=1`` only).
* ``"auto"``    - ``engine`` on CUDA, ``stream`` elsewhere.

A model being trained is evaluated with the same factory: ``checkpoint=`` points at a
training checkpoint (``checkpoint_*.pt`` file or a directory holding them, loaded with the
upstream finetune loader, or a ``.safetensors`` state dict) applied on top of ``model_dir``.

Hojo-TTS-Light V2 is voice-clone only, so a reference audio is required (factory default
or per call). ``reference_text`` is accepted and ignored (the model does not use it).
"""

from __future__ import annotations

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

BACKENDS = ("auto", "stream", "offline", "engine")
DEVICES = ("auto", "cpu", "mps", "cuda")
DTYPES = (None, "float32", "bfloat16", "float16")


class HojoTorchSynthesizer:
    """Callable synthesizer; see the module docstring. Build it with :func:`create`."""

    def __init__(
        self,
        *,
        model: Any,
        model_dir: Path,
        device: str,
        backend: str,
        diffusion_steps: int,
        reference_audio: str | None,
        seed: int | None,
        generation: dict[str, Any],
        checkpoint: str | None,
        engine: Any = None,
        chunking: ChunkConfig | AutoChunkConfig | None = None,
        ref_denoise: bool = False,
        quiet_stop: QuietStopConfig | None = None,
    ) -> None:
        self.model = model
        self.model_dir = model_dir
        self.device = device
        self.backend = backend
        self.diffusion_steps = diffusion_steps
        self.reference_audio = reference_audio
        self.seed = seed
        self.generation = generation
        self.checkpoint = checkpoint
        self.engine = engine
        self.chunking = chunking  # None: no chunked synthesis (the original behaviour)
        self.ref_denoise = bool(ref_denoise)  # 参照音声の雑音除去（_common.prepare_reference）
        self.quiet_stop = quiet_stop  # None: 無音による打ち切りなし（hojo_jp.eval.quiet_stop）
        wav_encoder = getattr(model, "wav_encoder", None)
        self.sample_rate = int(getattr(wav_encoder, "sample_rate", _common.SAMPLE_RATE))
        self.last_metrics: dict[str, Any] = {}

    @property
    def info(self) -> dict[str, Any]:
        """Settings worth recording next to the evaluation results."""
        out = {
            "adapter": "hojo_torch",
            "model_dir": str(self.model_dir),
            "checkpoint": self.checkpoint,
            "device": self.device,
            "backend": self.backend,
            "diffusion_steps": self.diffusion_steps,
            "seed": self.seed,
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

    def _dispatch(self, text: str, ref: str, seed: int | None) -> np.ndarray | Iterator[np.ndarray]:
        if self.backend == "offline":
            return self._offline(text, ref, seed)
        stream = (
            self._engine(text, ref, seed)
            if self.backend == "engine"
            else self._stream(text, ref, seed)
        )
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

    # -- backends --------------------------------------------------------------------------

    def _sampling(self) -> dict[str, Any]:
        return {
            "cfg_strength": 0.0,  # distilled guidance is bound by load_model_from_hf
            "sway_coefficient": 0.0,
            "diffusion_steps": self.diffusion_steps,
            **self.generation,
        }

    def _offline(self, text: str, ref: str, seed: int | None) -> np.ndarray:
        import torch
        import utils.infer_qwtts_rvq as offline
        import utils.infer_qwtts_stream as baseline

        if seed is not None:
            torch.manual_seed(seed)
        with torch.inference_mode():
            latents, reason = offline.generate_voice_clone(
                self.model, text, ref, **self._sampling()
            )
            with baseline._vae_fp32():
                wav = offline._decode_latents(self.model, latents)
        self.last_metrics = {"frames": int(latents.shape[0]), "stop_reason": reason}
        return np.asarray(wav.reshape(-1).numpy(), dtype=np.float32)

    def _stream(self, text: str, ref: str, seed: int | None) -> Iterator[np.ndarray]:
        import utils.infer_qwtts_stream as streaming

        metrics = self.last_metrics
        stream = streaming.generate_stream(
            self.model, text, ref, seed=seed, metrics=metrics, **self._sampling()
        )
        try:
            for chunk in stream:
                yield np.asarray(chunk.waveform.reshape(-1).numpy(), dtype=np.float32)
        finally:
            stream.close()

    def _engine(self, text: str, ref: str, seed: int | None) -> Iterator[np.ndarray]:
        import torch

        metrics = self.last_metrics
        qwen_decode = "graph" if self.device == "cuda" else "static"
        with torch.inference_mode():
            stream = self.engine.generate_stream(
                text, ref, seed=seed, metrics=metrics, qwen_decode=qwen_decode, **self.generation
            )
            try:
                for chunk in stream:
                    yield np.asarray(
                        chunk.waveform.detach().reshape(-1).cpu().numpy(), dtype=np.float32
                    )
            finally:
                stream.close()


def _resolve_device(device: str) -> str:
    import torch

    if device != "auto":
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("device='mps' requested but MPS is not available")
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _apply_checkpoint(model: Any, checkpoint: Path) -> None:
    """Load trainable weights of a training checkpoint on top of the HF package."""
    if checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = {_common.strip_prefixes(k): v for k, v in load_file(str(checkpoint)).items()}
        result = model.load_state_dict(state, strict=False)
        unexpected = list(getattr(result, "unexpected_keys", []))
        if len(unexpected) == len(state):
            raise ValueError(f"no tensor of {checkpoint} matches the model")
        print(
            f"[hojo_torch] applied {len(state) - len(unexpected)}/{len(state)} tensors from "
            f"{checkpoint}",
            flush=True,
        )
        return
    import utils.infer_qwtts_rvq as offline

    resolved = offline._resolve_checkpoint_path(str(checkpoint))
    if resolved is None:
        raise FileNotFoundError(f"no checkpoint_*.pt under {checkpoint}")
    offline._apply_finetune_checkpoint(model, resolved)


def create(
    model_dir: str | None = None,
    checkpoint: str | None = None,
    device: str = "auto",
    reference_audio: str | None = None,
    seed: int | None = 42,
    backend: str = "auto",
    diffusion_steps: int = 1,
    dtype: str | None = None,
    stop_threshold: float = 0.3,
    max_decode_length: int = 750,
    min_decode_length: int = 1,
    max_audio_seconds: float = 300.0,
    n_samples: int = 1,
    feedback: str = "first",
    feedback_ema: float = 0.0,
    num_threads: int | None = None,
    compile_dit: bool = False,
    repo_root: str | None = None,
    chunk_max_chars: int | str | None = None,
    chunk_sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S,
    chunk_clause_gap_s: float = DEFAULT_CLAUSE_GAP_S,
    chunk_clause_end: str = "none",
    chunk_text_format: str = "auto",
    chunk_split_words: bool = False,
    ref_denoise: bool = False,
    quiet_stop: bool | dict[str, Any] | None = None,
) -> HojoTorchSynthesizer:
    """Load Hojo-TTS-Light V2 (PyTorch) and return a Synthesizer.

    Args:
        model_dir: published HF package dir. ``None`` -> ``$HOJO_MODEL_DIR`` or the local HF
            cache snapshot of ``HojoAI/Hojo-TTS-Light-V2`` (never downloads).
        checkpoint: optional training checkpoint applied on top of ``model_dir``.
        device: ``auto`` (cuda > mps > cpu), ``cpu``, ``mps`` or ``cuda``.
        reference_audio: default voice-clone reference (a call may override it).
        seed: default seed (a call may override it; ``None`` leaves the RNG alone).
        backend: ``auto`` / ``stream`` / ``offline`` / ``engine`` (module docstring).
        diffusion_steps: DiT steps of the distilled head (1, 2 or 4; ``engine`` on CPU: 1).
        dtype: ``None`` -> CUDA engine: bf16 LM + fp32 acoustic modules (as ``infer.py``),
            otherwise fp32. Or force ``float32`` / ``bfloat16`` / ``float16`` for the model.
        stop_threshold .. feedback_ema: upstream AR options (``infer.py`` defaults).
        num_threads: ``torch.set_num_threads`` (process-wide) when given.
        compile_dit: ``engine`` on CPU only: ``torch.compile`` the DiT sampler (upstream
            ``CPU_COMPILE_DIT``; needs a working inductor toolchain, off by default).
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
            （:mod:`hojo_jp.eval.quiet_stop`）。``stream`` / ``engine`` のときだけ働く。
    """
    _common.check_choice("backend", backend, BACKENDS)
    quiet_cfg = make_quiet_stop_config(quiet_stop)
    chunking = make_chunk_config(
        chunk_max_chars,
        sentence_gap_s=chunk_sentence_gap_s,
        clause_gap_s=chunk_clause_gap_s,
        clause_end=chunk_clause_end,
        text_format=chunk_text_format,
        split_words=chunk_split_words,
    )
    _common.check_choice("device", device, DEVICES)
    _common.check_choice("dtype", dtype, DTYPES)
    _common.check_choice("diffusion_steps", int(diffusion_steps), (1, 2, 4))
    _common.check_choice("feedback", feedback, ("first", "mean"))
    if ref_denoise:
        _common.require_noisereduce()
    resolved_dir = _common.resolve_model_dir(model_dir)
    ckpt_path = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if ckpt_path is not None and not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    if reference_audio is not None:
        reference_audio = _common.resolve_reference(reference_audio, None)
    _common.check_hf_package(resolved_dir)
    root = _common.repo_root(repo_root)
    _common.ensure_sys_path(root)

    import torch

    if num_threads:
        torch.set_num_threads(int(num_threads))
    dev = _resolve_device(device)
    chosen_backend = backend if backend != "auto" else ("engine" if dev == "cuda" else "stream")
    if chosen_backend == "engine" and dev == "mps":
        raise ValueError("backend='engine' supports cuda and cpu only; use 'stream' on mps")
    if chosen_backend == "engine" and dev == "cpu" and int(diffusion_steps) != 1:
        raise ValueError("backend='engine' on cpu supports diffusion_steps=1 only")

    model = _common.load_hf_model(resolved_dir, diffusion_steps=diffusion_steps, device="cpu")
    if ckpt_path is not None:
        _apply_checkpoint(model, ckpt_path)
    if dtype is None and dev == "cuda":
        model.to(device=torch.device("cuda"), dtype=torch.bfloat16)
        for module in (model.wav_encoder, model.speaker_encoder, model.audio_diffusion_head):
            module.float()
    else:
        model.to(device=torch.device(dev), dtype=getattr(torch, dtype or "float32"))
    model.eval()

    generation = {
        "stop_threshold": float(stop_threshold),
        "max_decode_length": int(max_decode_length),
        "min_decode_length": int(min_decode_length),
        "max_audio_seconds": float(max_audio_seconds),
        "n_samples": int(n_samples),
        "feedback": feedback,
        "feedback_ema": float(feedback_ema),
    }
    engine = None
    if chosen_backend == "engine":
        sampling = {
            "diffusion_steps": int(diffusion_steps),
            "cfg_strength": 0.0,
            "sway_coefficient": 0.0,
        }
        if dev == "cuda":
            from model.engine import StreamingEngine

            engine = StreamingEngine(model, dit_mode="cached", **sampling)
        else:
            _common.ensure_sys_path(root, root / "onnx")
            off = {k: "0" for k in ("ONNX_DIT", "ONNX_VAE", "ONNX_QWEN", "ONNX_PREFILL")}
            off["CPU_COMPILE_DIT"] = "1" if compile_dit else "0"
            with _common.temporary_env(off):
                from cpu.engine import StreamingEngine as CpuStreamingEngine

                engine = CpuStreamingEngine(model, dit_mode="cached", **sampling)
    return HojoTorchSynthesizer(
        model=model,
        model_dir=resolved_dir,
        device=dev,
        backend=chosen_backend,
        diffusion_steps=int(diffusion_steps),
        reference_audio=reference_audio,
        seed=seed,
        generation=generation,
        checkpoint=str(ckpt_path) if ckpt_path is not None else None,
        engine=engine,
        chunking=chunking,
        ref_denoise=bool(ref_denoise),
        quiet_stop=quiet_cfg,
    )


__all__ = ["BACKENDS", "HojoTorchSynthesizer", "create"]
