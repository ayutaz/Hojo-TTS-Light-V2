"""In-training evaluation: synthesize the eval set with the model being trained -> ASR -> CER.

Config (``eval.hooks``)::

    - target: hojo_jp.train.tts_eval:ReadingCerEvalHook
      kwargs:
        eval_set: data/eval/hojo_ja_cat_v1_D.json
        conditions: [{name: D, input: synth_text}, {name: raw, input: text}]
        reference_audio: /workspace/ref_ja_tsukuyomi.wav
        asr: {backend: hf_whisper, model: kotoba-whisper-v2.0, device: cuda, max_new_tokens: 128}
        quick_per_category: 5     # usual eval: 5 sentences per category (30 per condition)
        full_every: 5000          # every N steps and at the end: the whole set
        chunk_max_chars: null     # 分割合成（既定は無効）。例 40: 40 字を超える入力を文・句で分ける

Memory (RTX 4090 24 GB, training peaks at 18-21 GB):

* The model is **not** loaded a second time. The hook runs the trainer's own model (already
  in ``eval()`` mode under ``no_grad``) through the upstream closed-loop AR
  (``utils.infer_qwtts_rvq.generate_voice_clone``). Inference adds only the KV cache of one
  sentence (a few MB) and the VAE decode of one sentence. Gradients are already freed
  (``zero_grad(set_to_none=True)``) and the training activations are gone at a step boundary,
  so the caching allocator reuses that memory.
* The ASR (kotoba-whisper-v2.0, 756M params, fp16 ~1.5 GB) lives on the CPU between evals and
  is moved to the GPU only while transcribing (``asr_offload: true``), so the training peak is
  unchanged. Moving 1.5 GB costs ~0.3 s per eval. ``asr.device: cpu`` keeps it on the CPU
  (slow: ~1-2 s per sentence).
* A separate eval process would need another ~2 GB of model weights + CUDA context (~0.5 GB)
  for the whole run, and would read the checkpoint from disk (1.9 GB every 500 steps).

The distilled DiT needs ``distilled_cfg_strength`` at sampling time (``model/hf_load.py`` binds
it with ``functools.partial``). The training model does not have that binding (training binds
``cfg_strength=0, dt=0`` to ``_predict`` instead), so the hook binds the package's guidance on
``head.sample`` for the duration of the eval and removes it afterwards. ``sample`` passes
``dt`` / ``cfg_strength`` explicitly, which overrides the training-time partial of ``_predict``.

Outputs:

* ``<run>/eval_reading.jsonl``: one line per (step, condition) with the summary.
* ``<run>/eval/step-XXXXXXXX/rows_<condition>.jsonl``: per-sentence rows (text, hypothesis,
  CER, stop reason, duration).
* ``<run>/eval/step-XXXXXXXX/audio/<condition>/<id>.wav``: the first ``save_audio`` sentences.
* Trainer log (``metrics.jsonl``, ``kind: eval``): ``eval/<condition>/cer_reading`` etc.

Chunked synthesis (``chunk_max_chars``, off by default): an input longer than
``chunk_max_chars`` characters is split at sentence ends and then at pauses
(:mod:`hojo_jp.eval.chunking`), every chunk is synthesized with the same reference audio
(seed: :func:`hojo_jp.eval.chunking.chunk_seed`) and the audio is joined with silence. The row
then also has ``n_chunks``, ``chunk_stop_fail`` and ``chunks`` (per-chunk text / stop reason).
With ``chunk_max_chars: null`` nothing changes. 使い方: docs/evaluation/chunked-synthesis.md
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch import nn

from hojo_jp.eval.chunking import (
    DEFAULT_CLAUSE_GAP_S,
    DEFAULT_SENTENCE_GAP_S,
    ChunkConfig,
    make_chunk_config,
    synthesize_in_chunks,
)
from hojo_jp.train.hooks import EvalContext
from hojo_jp.train.registry import import_object

#: (model, text, reference_audio, seed, ctx) -> (wav float32 1-D, sample_rate, info)
SynthesizeFn = Callable[
    [nn.Module, str, str, int, EvalContext], tuple[np.ndarray, int, dict[str, Any]]
]

DEFAULT_CONDITIONS: tuple[dict[str, str], ...] = (
    {"name": "D", "input": "synth_text"},  # the training input format (ADR-002)
    {"name": "raw", "input": "text"},  # the original sentence
)
SUMMARY_KEYS = ("cer_reading", "cer", "cer_numeric")


@dataclass(frozen=True)
class Condition:
    name: str
    input: str = "synth_text"  # item field fed to the model: synth_text | text | reading
    eval_set: str | None = None  # another eval set for this condition (default: the hook's)

    def __post_init__(self) -> None:
        if self.input not in ("synth_text", "text", "reading"):
            raise ValueError(f"condition {self.name}: input must be synth_text|text|reading")
        if not self.name or "/" in self.name:
            raise ValueError(f"bad condition name {self.name!r}")


# --------------------------------------------------------------------------- synthesis


@contextlib.contextmanager
def bind_inference_sampling(model: nn.Module, guidance: float | None = None) -> Iterator[float]:
    """Bind the distilled guidance to ``audio_diffusion_head.sample`` and use the eager sampler.

    Restores the head and the sampler mode afterwards (training does not use ``sample``).
    """
    import functools

    from hojo_jp.export._upstream import ensure_repo_on_path

    ensure_repo_on_path()
    from model.modeling.sampling import get_sampler_compile_mode, set_sampler_compile_mode

    head: Any = model.audio_diffusion_head
    if guidance is None:
        guidance = package_guidance(getattr(model, "hojo_package_dir", None))
    saved_sample = head.__dict__.get("sample")
    saved_mode = get_sampler_compile_mode()
    head.sample = functools.partial(
        type(head).sample.__get__(head), distilled_cfg_strength=guidance
    )
    set_sampler_compile_mode("eager")
    try:
        yield float(guidance)
    finally:
        set_sampler_compile_mode(saved_mode)
        if saved_sample is None:
            head.__dict__.pop("sample", None)
        else:
            head.sample = saved_sample


def package_guidance(package_dir: str | None, default: float = 2.0) -> float:
    """``inference_defaults.cfg_strength`` of the HF package (``model/hf_load.py`` default 2.0)."""
    if not package_dir:
        return default
    path = Path(package_dir) / "config.json"
    if not path.is_file():
        return default
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return float((cfg.get("inference_defaults") or {}).get("cfg_strength", default))


class HojoArSynthesizer:
    """Closed-loop AR of the upstream offline path on the model being trained."""

    def __init__(
        self,
        *,
        diffusion_steps: int = 1,
        stop_threshold: float = 0.3,
        max_audio_seconds: float = 20.0,
        max_decode_length: int = 750,
        quiet: bool = True,
        chunk_max_chars: int | None = None,
        chunk_sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S,
        chunk_clause_gap_s: float = DEFAULT_CLAUSE_GAP_S,
        chunk_clause_end: str = "none",
        chunk_text_format: str = "auto",
    ) -> None:
        self.diffusion_steps = int(diffusion_steps)
        self.stop_threshold = float(stop_threshold)
        self.max_audio_seconds = float(max_audio_seconds)
        self.max_decode_length = int(max_decode_length)
        self.quiet = quiet
        #: ``None``: no chunking (one call per sentence, the original behaviour).
        self.chunking: ChunkConfig | None = make_chunk_config(
            chunk_max_chars,
            sentence_gap_s=chunk_sentence_gap_s,
            clause_gap_s=chunk_clause_gap_s,
            clause_end=chunk_clause_end,
            text_format=chunk_text_format,
        )

    def __call__(
        self, model: nn.Module, text: str, reference_audio: str, seed: int, ctx: EvalContext
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        if self.chunking is None:
            return self._synthesize_one(model, text, reference_audio, seed, ctx)
        return ChunkedSynthesizer(self._synthesize_one, self.chunking)(
            model, text, reference_audio, seed, ctx
        )

    def _synthesize_one(
        self, model: nn.Module, text: str, reference_audio: str, seed: int, ctx: EvalContext
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        from hojo_jp.export._upstream import ensure_repo_on_path

        ensure_repo_on_path()
        import utils.infer_qwtts_rvq as offline

        torch.manual_seed(seed)
        if ctx.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        quiet: Any = (
            _silenced() if self.quiet else contextlib.nullcontext()
        )  # tqdm bar + status lines per sentence
        # fp32 like the published inference: under the training bf16 autocast the reference
        # mel's cuFFT fails ("cuFFT doesn't support tensor of type: BFloat16", 2026-12-16).
        with quiet, torch.autocast(device_type=ctx.device.type, enabled=False):
            latents, reason = offline.generate_voice_clone(
                model,
                text,
                reference_audio,
                cfg_strength=0.0,
                diffusion_steps=self.diffusion_steps,
                max_decode_length=self.max_decode_length,
                stop_threshold=self.stop_threshold,
                max_audio_seconds=self.max_audio_seconds,
            )
        with torch.autocast(device_type=ctx.device.type, enabled=False):
            wav = offline._decode_latents(model, latents)
        sr = int(getattr(getattr(model, "wav_encoder", None), "sample_rate", 24000))
        info = {"frames": int(latents.shape[0]), "stop_reason": str(reason)}
        return np.asarray(wav.reshape(-1).numpy(), dtype=np.float32), sr, info


class ChunkedSynthesizer:
    """Chunked synthesis around any :data:`SynthesizeFn` (see :mod:`hojo_jp.eval.chunking`).

    Every chunk gets the same model, reference audio and context; the seed of chunk ``k`` is
    :func:`hojo_jp.eval.chunking.chunk_seed` (chunk 0 keeps the sentence's seed).
    """

    def __init__(self, inner: SynthesizeFn, config: ChunkConfig) -> None:
        self.inner = inner
        self.config = config

    def __call__(
        self, model: nn.Module, text: str, reference_audio: str, seed: int, ctx: EvalContext
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        def one(chunk_text: str, chunk_seed: int | None) -> tuple[np.ndarray, int, dict[str, Any]]:
            use = seed if chunk_seed is None else chunk_seed
            return self.inner(model, chunk_text, reference_audio, use, ctx)

        return synthesize_in_chunks(one, text, seed, self.config)


@contextlib.contextmanager
def _silenced() -> Iterator[None]:
    sink = io.StringIO()
    with contextlib.redirect_stderr(sink), contextlib.redirect_stdout(sink):
        yield


# --------------------------------------------------------------------------- ASR


class AsrRunner:
    """ASR with optional GPU residency only during the eval, and batched Whisper decoding."""

    def __init__(self, spec: Mapping[str, Any] | Any, *, offload: bool, batch_size: int) -> None:
        if isinstance(spec, Mapping):
            from hojo_jp.eval.asr import load_asr

            self.backend: Any = load_asr(spec)
        else:
            self.backend = spec
        self.offload = offload
        self.batch_size = max(1, int(batch_size))

    def describe(self) -> dict[str, Any]:
        desc = getattr(self.backend, "describe", None)
        return dict(desc()) if callable(desc) else {"backend": type(self.backend).__name__}

    def _is_hf(self) -> bool:
        from hojo_jp.eval.asr import HFWhisperASR

        return isinstance(self.backend, HFWhisperASR)

    @contextlib.contextmanager
    def on_device(self) -> Iterator[None]:
        b = self.backend
        if not self._is_hf():
            yield
            return
        if b._model is None:
            b._load()  # to its configured device (cuda by default)
        target = str(b._device)
        if target.startswith("cuda") and next(b._model.parameters()).device.type != "cuda":
            b._model.to(target)
        try:
            yield
        finally:
            if self.offload and target.startswith("cuda"):
                b._model.to("cpu")
                torch.cuda.empty_cache()

    def transcribe(self, wavs: Sequence[np.ndarray], sr: int, keys: Sequence[str]) -> list[str]:
        if not self._is_hf():
            return [self.backend.transcribe(w, sr, key=k) for w, k in zip(wavs, keys, strict=True)]
        out: list[str] = []
        for i in range(0, len(wavs), self.batch_size):
            out.extend(self._hf_batch(list(wavs[i : i + self.batch_size]), sr, keys[i:]))
        return out

    def _hf_batch(self, wavs: list[np.ndarray], sr: int, keys: Sequence[str]) -> list[str]:
        from hojo_jp.eval.asr.backends import _WHISPER_CHUNK_S, _to16k
        from hojo_jp.eval.asr.base import ASR_SAMPLE_RATE

        b = self.backend
        audio = [_to16k(w, sr) for w in wavs]
        if any(len(a) > _WHISPER_CHUNK_S * ASR_SAMPLE_RATE for a in audio):
            # long-form needs the sequential path of the backend
            return [b.transcribe(w, sr, key=k) for w, k in zip(wavs, keys, strict=False)]
        feats = b._processor(audio, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
        inputs = feats.input_features.to(b._device, b._dtype)
        with torch.inference_mode():
            ids = b._model.generate(
                inputs,
                language=b.language,
                task="transcribe",
                max_new_tokens=b.max_new_tokens,
                num_beams=b.num_beams,
                do_sample=False,
            )
        return [str(t).strip() for t in b._processor.batch_decode(ids, skip_special_tokens=True)]


# --------------------------------------------------------------------------- hook


class ReadingCerEvalHook:
    """Reading CER of the eval set under several input conditions (see module docstring)."""

    def __init__(
        self,
        eval_set: str,
        *,
        conditions: Sequence[Mapping[str, Any]] | None = None,
        reference_audio: str | None = None,
        asr: Mapping[str, Any] | Any = None,
        asr_offload: bool = True,
        asr_batch_size: int = 16,
        reading_converter: str | None = "pyopenjtalk_cutetts",
        diffusion_steps: int = 1,
        stop_threshold: float = 0.3,
        max_audio_seconds: float = 20.0,
        seed: int = 42,
        quick_per_category: int | None = None,
        full_every: int = 0,
        limit: int | None = None,
        save_audio: int = 4,
        log_file: str = "eval_reading.jsonl",
        synthesizer: str | SynthesizeFn | None = None,
        synthesizer_kwargs: Mapping[str, Any] | None = None,
        guidance: float | None = None,
        bind_sampling: bool = True,
        chunk_max_chars: int | None = None,
        chunk_sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S,
        chunk_clause_gap_s: float = DEFAULT_CLAUSE_GAP_S,
        chunk_clause_end: str = "none",
        chunk_text_format: str = "auto",
    ) -> None:
        from hojo_jp.eval.manifest import load_eval_set

        self.conditions = [Condition(**dict(c)) for c in (conditions or DEFAULT_CONDITIONS)]
        names = [c.name for c in self.conditions]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate condition names: {names}")
        self.limit = limit
        self.sets: dict[str | None, Any] = {None: load_eval_set(_resolve(eval_set))}
        for c in self.conditions:
            if c.eval_set and c.eval_set not in self.sets:
                self.sets[c.eval_set] = load_eval_set(_resolve(c.eval_set))
        for c in self.conditions:
            missing = [it.id for it in self._items(c, None) if self._input(it, c) is None]
            if missing:
                raise ValueError(f"condition {c.name}: no {c.input} for {missing[:5]}")
        if reference_audio is not None and not Path(reference_audio).is_file():
            raise FileNotFoundError(f"reference audio not found: {reference_audio}")
        self.reference_audio = reference_audio
        self.asr_spec = (
            asr
            if asr is not None
            else {"backend": "hf_whisper", "model": "kotoba-whisper-v2.0", "max_new_tokens": 128}
        )
        self.asr_offload = asr_offload
        self.asr_batch_size = asr_batch_size
        self._asr: AsrRunner | None = None
        self.reading_name = reading_converter
        self._reading: Any = None
        self.seed = int(seed)
        self.quick_per_category = quick_per_category
        self.full_every = int(full_every)
        self.save_audio = int(save_audio)
        self.log_file = log_file
        self.guidance = guidance
        self.bind_sampling = bind_sampling
        # Chunked synthesis (None: off, the original one-call-per-sentence behaviour).
        self.chunking: ChunkConfig | None = make_chunk_config(
            chunk_max_chars,
            sentence_gap_s=chunk_sentence_gap_s,
            clause_gap_s=chunk_clause_gap_s,
            clause_end=chunk_clause_end,
            text_format=chunk_text_format,
        )
        if synthesizer is None:
            self.synth: SynthesizeFn = HojoArSynthesizer(
                diffusion_steps=diffusion_steps,
                stop_threshold=stop_threshold,
                max_audio_seconds=max_audio_seconds,
                **dict(synthesizer_kwargs or {}),
            )
        elif isinstance(synthesizer, str):
            self.synth = import_object(synthesizer)(**dict(synthesizer_kwargs or {}))
        else:
            self.synth = synthesizer
        if self.chunking is not None:
            self.synth = ChunkedSynthesizer(self.synth, self.chunking)

    # -- selection -------------------------------------------------------------------------

    @staticmethod
    def _input(item: Any, cond: Condition) -> str | None:
        value = getattr(item, cond.input, None)
        return str(value) if value else None

    def is_full(self, step: int, max_steps: int | None) -> bool:
        if self.quick_per_category is None:
            return True
        if self.full_every and step % self.full_every == 0:
            return True
        return max_steps is not None and step >= max_steps

    def _items(self, cond: Condition, quick: int | None) -> list[Any]:
        items = list(self.sets[cond.eval_set].items)
        if quick is not None:
            seen: dict[str, int] = {}
            picked = []
            for it in items:  # the first N of every category, in file order (stable across steps)
                if seen.get(it.category, 0) < quick:
                    seen[it.category] = seen.get(it.category, 0) + 1
                    picked.append(it)
            items = picked
        if self.limit is not None:
            items = items[: self.limit]
        return items

    # -- lazy resources --------------------------------------------------------------------

    def _asr_runner(self) -> AsrRunner:
        if self._asr is None:
            self._asr = AsrRunner(
                self.asr_spec, offload=self.asr_offload, batch_size=self.asr_batch_size
            )
        return self._asr

    def _reading_conv(self) -> Any:
        if self.reading_name and self._reading is None:
            from hojo_jp.eval.reading import get_reading_converter

            self._reading = get_reading_converter(self.reading_name)
        return self._reading

    # -- run -------------------------------------------------------------------------------

    def __call__(self, ctx: EvalContext) -> dict[str, float] | None:
        if not ctx.is_main_process:
            return None
        if self.reference_audio is None:
            raise ValueError("ReadingCerEvalHook needs reference_audio (voice-clone only model)")
        max_steps = (ctx.config.get("run") or {}).get("max_steps") if ctx.config else None
        full = self.is_full(ctx.step, max_steps)
        quick = None if full else self.quick_per_category
        model = ctx.model
        t0 = time.perf_counter()
        binder: Any = (
            bind_inference_sampling(model, self.guidance)
            if self.bind_sampling
            else contextlib.nullcontext(self.guidance)
        )
        synthesized: dict[str, list[dict[str, Any]]] = {}
        wavs: dict[str, list[np.ndarray]] = {}
        sr = 24000
        with binder as guidance:
            for cond in self.conditions:
                rows, cwavs = [], []
                for idx, item in enumerate(self._items(cond, quick)):
                    text = self._input(item, cond)
                    assert text is not None
                    row: dict[str, Any] = {
                        "id": item.id,
                        "category": item.category,
                        "text": item.text,
                        "input": text,
                    }
                    s0 = time.perf_counter()
                    try:
                        wav, sr, info = self.synth(
                            model, text, self.reference_audio, self.seed + idx, ctx
                        )
                        row.update(info)
                        row["duration_s"] = float(len(wav) / sr) if sr else 0.0
                    except Exception as exc:  # recorded, never fatal for training
                        wav = np.zeros(0, dtype=np.float32)
                        row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    row["synth_s"] = time.perf_counter() - s0
                    rows.append(row)
                    cwavs.append(wav)
                synthesized[cond.name] = rows
                wavs[cond.name] = cwavs
        t_synth = time.perf_counter() - t0

        a0 = time.perf_counter()
        asr = self._asr_runner()
        with asr.on_device():
            for name, rows in synthesized.items():
                ok = [i for i, r in enumerate(rows) if "error" not in r and wavs[name][i].size]
                hyps = asr.transcribe(
                    [wavs[name][i] for i in ok], sr, [f"{name}:{rows[i]['id']}" for i in ok]
                )
                for i, hyp in zip(ok, hyps, strict=True):
                    rows[i]["hypothesis"] = hyp
        t_asr = time.perf_counter() - a0

        from hojo_jp.eval.metrics import score_text

        reading = self._reading_conv()
        out: dict[str, float] = {}
        records = []
        for cond in self.conditions:
            rows = synthesized[cond.name]
            for r in rows:
                if "hypothesis" in r:
                    r.update(score_text(r["text"], r["hypothesis"], reading=reading))
            summary = summarize(rows, seed=self.seed)
            self._write_rows(ctx.output_dir, cond.name, rows, wavs[cond.name], sr)
            for key, value in summary.items():
                if isinstance(value, (int, float)) and value == value:  # drop NaN
                    out[f"{cond.name}/{key}"] = float(value)
            records.append(
                {
                    "step": ctx.step,
                    "condition": cond.name,
                    "input": cond.input,
                    "full": full,
                    "eval_set": self.sets[cond.eval_set].name,
                    **summary,
                }
            )
        total = time.perf_counter() - t0
        out.update({"time_s": total, "synth_s": t_synth, "asr_s": t_asr, "full": float(full)})
        if ctx.device.type == "cuda":
            out["peak_mem_mb"] = torch.cuda.max_memory_allocated(ctx.device) / 2**20
        meta = {
            "guidance": guidance,
            "asr": self._asr_runner().describe(),
            "reading_converter": self.reading_name,
            "time_s": total,
            "synth_s": t_synth,
            "asr_s": t_asr,
        }
        if self.chunking is not None:  # only when on: the log is unchanged otherwise
            meta["chunking"] = self.chunking.describe()
        log_path = ctx.output_dir.parent.parent / self.log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps({**rec, **meta}, ensure_ascii=False) + "\n")
        logger.info(
            "eval step {} ({}): {} in {:.1f}s (synth {:.1f}s, asr {:.1f}s)",
            ctx.step,
            "full" if full else "quick",
            ", ".join(f"{r['condition']} cer_reading={r.get('cer_reading')}" for r in records),
            total,
            t_synth,
            t_asr,
        )
        return out

    def _write_rows(
        self, out_dir: Path, name: str, rows: list[dict[str, Any]], wavs: list[np.ndarray], sr: int
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"rows_{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if self.save_audio <= 0:
            return
        from hojo_jp.eval.audio import save_audio

        for r, w in list(zip(rows, wavs, strict=True))[: self.save_audio]:
            if w.size:
                save_audio(out_dir / "audio" / name / f"{r['id']}.wav", w, sr)


def _resolve(path: str) -> Path:
    """A relative eval-set path is tried from the cwd, then from the repository root."""
    p = Path(path).expanduser()
    if p.is_absolute() or p.exists():
        return p
    repo = Path(__file__).resolve().parents[2] / p
    return repo if repo.exists() else p


def summarize(rows: Sequence[Mapping[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Means (+ 95% bootstrap CI of ``cer_reading``), per-category reading CER, failure rates."""
    from hojo_jp.eval.stats import bootstrap_mean_ci

    n = len(rows)
    out: dict[str, Any] = {"n": n}
    errors = sum(1 for r in rows if "error" in r)
    # Errors and missing transcripts count as CER 1.0 (never silently dropped).
    for key in SUMMARY_KEYS:
        if not any(r.get(key) is not None for r in rows if "hypothesis" in r):
            out[key] = float("nan")  # not computed (e.g. no reading converter): not faked
            continue
        # A sentence without a transcript (synthesis error, empty audio) counts as CER 1.0;
        # a metric that was not computed (e.g. no reading converter) is left out.
        vals = [
            1.0 if "hypothesis" not in r else float(r[key])
            for r in rows
            if "hypothesis" not in r or r.get(key) is not None
        ]
        out[key] = float(np.mean(vals)) if vals else float("nan")
        if key == "cer_reading" and vals:
            lo, hi = bootstrap_mean_ci(vals, seed=seed, resamples=2000)
            out["cer_reading_ci_lo"], out["cer_reading_ci_hi"] = lo, hi
    cats: dict[str, list[float]] = {}
    for r in rows if out["cer_reading"] == out["cer_reading"] else []:
        v = 1.0 if "hypothesis" not in r else r.get("cer_reading")
        if v is not None:
            cats.setdefault(str(r.get("category")), []).append(float(v))
    for cat, vals in sorted(cats.items()):
        out[f"cer_reading/{cat}"] = float(np.mean(vals))
    stopped = [r for r in rows if str(r.get("stop_reason", "")).startswith("stop_at")]
    with_reason = [r for r in rows if "stop_reason" in r]
    out["stop_fail_rate"] = 1.0 - len(stopped) / len(with_reason) if with_reason else float("nan")
    out["error_rate"] = errors / n if n else float("nan")
    durs = [float(r["duration_s"]) for r in rows if r.get("duration_s")]
    out["duration_s_mean"] = float(np.mean(durs)) if durs else float("nan")
    out["synth_s"] = float(sum(float(r.get("synth_s", 0.0)) for r in rows))
    audio = sum(durs)
    out["synth_rtf"] = out["synth_s"] / audio if audio else float("nan")
    chunked = [r for r in rows if "n_chunks" in r]
    if chunked:  # chunked synthesis only (absent otherwise)
        n_chunks = sum(int(r["n_chunks"]) for r in chunked)
        out["n_chunks_mean"] = n_chunks / len(chunked)
        out["chunk_stop_fail_rate"] = (
            sum(int(r.get("chunk_stop_fail", 0)) for r in chunked) / n_chunks
            if n_chunks
            else float("nan")
        )
    return out


__all__ = [
    "AsrRunner",
    "ChunkedSynthesizer",
    "Condition",
    "HojoArSynthesizer",
    "ReadingCerEvalHook",
    "bind_inference_sampling",
    "package_guidance",
    "summarize",
]
