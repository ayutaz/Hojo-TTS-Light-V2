"""Evaluation runner: audio (given / synthesized / real recordings) -> rows -> report.

Per row, in this order: load audio -> signal stats -> primary ASR (+ secondary, + kana)
-> text metrics (:func:`metrics.score_text`) -> failure flags -> duration ratio / F0 vs a
real recording of the same text -> speaker SIM vs the prompt -> MOS (optional).

Rows are keyed by ``EvalItem.id``; comparisons between runs pair rows by id and check
that the texts agree (never by position).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .acoustic import analyze_signal, duration_ratio, f0_metrics
from .asr import ASRBackend, load_asr
from .audio import duration_s, load_audio, save_audio
from .config import EvalConfig
from .failures import FailureThresholds, detect_failures
from .manifest import EvalItem, EvalSet, ManifestHashError, load_eval_set
from .metrics import score_text
from .reading import ReadingConverter, get_reading_converter
from .report import build_meta, summarize_report, write_report

#: Metrics summarized (when present in rows).
SUMMARY_METRICS: tuple[str, ...] = (
    "cer",
    "cer_reading",
    "cer_numeric",
    "cer_std",
    "kana_cer",
    "sim",
    "duration_ratio",
    "chars_per_s",
    "f0_rmse_cent",
    "log_f0_corr",
    "vuv_error",
)

Log = Callable[[str], None]


def _select(eval_set: EvalSet, cfg: EvalConfig) -> list[EvalItem]:
    items = list(eval_set.items)
    if cfg.subsets:
        items = [it for it in items if it.subset in cfg.subsets]
    if cfg.categories:
        items = [it for it in items if it.category in cfg.categories]
    if cfg.mode == "real":
        items = [it for it in items if it.target_audio]
    if cfg.limit is not None:
        items = items[: cfg.limit]
    return items


def _converter(name: str | None) -> ReadingConverter | None:
    if not name:
        return None
    conv = get_reading_converter(name)
    try:
        conv("テスト")
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise RuntimeError(
            f"reading converter {name!r} needs an optional dependency ({exc}); "
            "install the `eval` extra or set metrics.reading_converter: null"
        ) from exc
    return conv


def _optional_converter(name: str | None) -> ReadingConverter | None:
    try:
        return _converter(name)
    except RuntimeError:
        return None


def _synthesize(
    synth: Any, text: str, *, reference_audio: str | None, seed: int | None
) -> tuple[np.ndarray, float, float]:
    from .synth import collect_audio

    start = time.perf_counter()
    out = synth(text, reference_audio=reference_audio, seed=seed)
    first: float | None = None
    if isinstance(out, np.ndarray):
        wav = collect_audio(out)
    else:
        chunks: list[np.ndarray] = []
        for chunk in out:
            if first is None:
                first = time.perf_counter() - start
            chunks.append(collect_audio(np.asarray(chunk)))
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    wall = time.perf_counter() - start
    return wav, wall, first if first is not None else wall


#: ``synth.last_metrics`` keys copied into the row (stop reason of the AR loop, chunking).
SYNTH_INFO_KEYS: tuple[str, ...] = ("stop_reason", "frames", "n_chunks", "chunk_stop_fail")


def _synth_info(synth: Any) -> dict[str, Any]:
    """停止理由など、合成器が ``last_metrics`` に残した情報（無ければ空）。

    ``stop_reason`` が ``stop_at_*`` でない行は停止ヘッドで止まらなかった（学習中の評価の
    ``stop_fail_rate`` と同じ定義。分割合成では、止まらなかった塊があればその理由）。
    """
    info = getattr(synth, "last_metrics", None)
    if not isinstance(info, dict):
        return {}
    out: dict[str, Any] = {}
    for key in SYNTH_INFO_KEYS:
        if key in info and info[key] is not None:
            value = info[key]
            out["synth_frames" if key == "frames" else key] = (
                str(value) if key == "stop_reason" else int(value)
            )
    return out


def _audio_path(cfg: EvalConfig, item: EvalItem, out_dir: Path) -> Path | None:
    if cfg.mode == "real":
        return cfg.resolve(item.target_audio)
    if cfg.mode == "synth":
        return out_dir / "audio" / f"{item.id}.wav"
    assert cfg.audio_dir is not None
    name = cfg.audio_pattern.format(id=item.id, subset=item.subset, category=item.category)
    return Path(cfg.audio_dir) / name


def _speaker_reference(cfg: EvalConfig, item: EvalItem) -> str | None:
    if item.reference_audio:
        p = cfg.resolve(item.reference_audio)
        return str(p) if p else None
    synth_ref = (cfg.synth or {}).get("reference_audio")
    if synth_ref:
        return str(synth_ref)
    speaker_cfg = cfg.metrics.get("speaker") or {}
    ref = speaker_cfg.get("reference_audio") if isinstance(speaker_cfg, dict) else None
    return str(ref) if ref else None


def _load_asrs(cfg: EvalConfig) -> dict[str, ASRBackend]:
    asrs = {"primary": load_asr(cfg.asr["primary"])}
    for role in ("secondary", "kana"):
        if cfg.asr.get(role):
            asrs[role] = load_asr(cfg.asr[role])
    return asrs


def _load_optional_models(cfg: EvalConfig) -> tuple[Any, list[Any]]:
    speaker = None
    sp_cfg = cfg.metrics.get("speaker")
    if sp_cfg:
        from .speaker import load_speaker_embedder

        opts = dict(sp_cfg)
        opts.pop("reference_audio", None)
        speaker = load_speaker_embedder(str(opts.pop("name")), **opts)
    mos: list[Any] = []
    for m in cfg.metrics.get("mos") or []:
        from .mos import load_mos_predictor

        spec = {"name": m} if isinstance(m, str) else dict(m)
        name = str(spec.pop("name"))
        mos.append(load_mos_predictor(name, **spec))
    return speaker, mos


def run_evaluation(
    cfg: EvalConfig,
    *,
    asrs: dict[str, ASRBackend] | None = None,
    log: Log | None = print,
    synth: Any = None,
) -> dict[str, Any]:
    """Run one evaluation. ``asrs`` / ``synth`` reuse already-loaded models (``synth`` is
    used only with ``mode: synth``; ``synth.spec`` / ``synth.options`` are then ignored)."""
    say: Log = log or (lambda _msg: None)
    try:
        eval_set = load_eval_set(cfg.eval_set, expected_sha256=cfg.eval_set_sha256)
    except ManifestHashError as exc:
        raise ValueError(str(exc)) from exc
    items = _select(eval_set, cfg)
    out_dir = Path(cfg.output_dir.format(experiment_id=cfg.experiment_id))
    out_dir.mkdir(parents=True, exist_ok=True)
    say(f"[eval] {cfg.experiment_id}: {len(items)} items from {eval_set.name} v{eval_set.version}")

    asrs = asrs or _load_asrs(cfg)
    reading = _converter(cfg.metrics.get("reading_converter", "pyopenjtalk_cutetts"))
    kana_ref_conv = (
        _optional_converter(cfg.metrics.get("kana_reference_converter", "pyopenjtalk"))
        if "kana" in asrs
        else None
    )
    speaker, mos_predictors = _load_optional_models(cfg)
    want_f0 = bool(cfg.metrics.get("f0", True))
    th = FailureThresholds(**(cfg.metrics.get("failures") or {}))
    synth_cfg = cfg.synth or {}
    max_dur = cfg.metrics.get("max_duration_s", synth_cfg.get("max_duration_s"))

    if cfg.mode != "synth":
        synth = None
    elif synth is None:
        from .synth import load_synthesizer

        synth = load_synthesizer(str(synth_cfg["spec"]), synth_cfg.get("options") or {})

    rows: list[dict[str, Any]] = []
    ref_cache: dict[str, tuple[np.ndarray, int]] = {}
    for n, item in enumerate(items, 1):
        row: dict[str, Any] = {
            "id": item.id,
            "subset": item.subset,
            "category": item.category,
            "text": item.text,
            "status": "ok",
        }
        if item.synth_text is not None:
            row["synth_text"] = item.synth_text
        path = _audio_path(cfg, item, out_dir)
        row["audio"] = str(path) if path else None
        wav: np.ndarray | None = None
        sr = 0
        error: str | None = None
        try:
            if synth is not None:
                ref_audio = _speaker_reference(cfg, item)
                wav, wall, first = _synthesize(
                    synth,
                    item.synth_text if item.synth_text is not None else item.text,
                    reference_audio=ref_audio,
                    seed=synth_cfg.get("seed", cfg.seed),
                )
                sr = int(synth.sample_rate)
                assert path is not None
                save_audio(path, wav, sr)
                row["synth_wall_s"] = wall
                row["synth_first_audio_s"] = first
                row["synth_rtf"] = wall / duration_s(wav, sr) if wav.size else None
                row.update(_synth_info(synth))
            else:
                if path is None or not path.exists():
                    raise FileNotFoundError(f"audio not found: {path}")
                wav, sr = load_audio(path)
            if wav.size == 0:
                raise ValueError("empty audio")
        except Exception as exc:  # recorded, never fatal
            error = f"{type(exc).__name__}: {exc}"[:300]

        if error is not None or wav is None:
            row.update(status="error", error=error)
            rep = detect_failures(item.text, None, error=error or "no audio", thresholds=th)
            row.update(rep.to_dict())
            rows.append(row)
            say(f"  [{n}/{len(items)}] {item.id} ERROR {error}")
            continue

        signal = analyze_signal(wav, sr)
        row.update({f"sig_{k}": v for k, v in signal.to_dict().items()})
        row["duration_s"] = signal.duration_s
        hyp = asrs["primary"].transcribe(wav, sr, key=item.id)
        row["hypothesis"] = hyp
        secondary = (
            asrs["secondary"].transcribe(wav, sr, key=item.id) if "secondary" in asrs else None
        )
        row["hypothesis_secondary"] = secondary
        kana_hyp = asrs["kana"].transcribe(wav, sr, key=item.id) if "kana" in asrs else None
        row["hypothesis_kana"] = kana_hyp
        row.update(
            score_text(
                item.text,
                hyp,
                reading=reading,
                kana_hypothesis=kana_hyp,
                reference_kana=item.reading,
                kana_converter=kana_ref_conv,
            )
        )
        rep = detect_failures(
            item.text,
            hyp,
            secondary=secondary,
            signal=signal.to_dict(),
            max_duration_s=float(max_dur) if max_dur else None,
            thresholds=th,
        )
        row.update(rep.to_dict())
        speech_s = signal.duration_s - signal.leading_silence_s - signal.trailing_silence_s
        row["chars_per_s"] = row["ref_len"] / speech_s if speech_s > 0 and row["ref_len"] else None

        target = cfg.resolve(item.target_audio) if cfg.mode != "real" else None
        if target is not None and target.exists():
            twav, tsr = load_audio(target)
            row["duration_ratio"] = duration_ratio(signal.duration_s, duration_s(twav, tsr))
            if want_f0:
                f0 = f0_metrics(wav, sr, twav, tsr).to_dict()
                row.update({k: f0.get(k) for k in ("f0_rmse_cent", "log_f0_corr", "vuv_error")})
                row["f0_mean_diff_cent"] = f0.get("mean_f0_diff_cent")

        if speaker is not None:
            ref_path = _speaker_reference(cfg, item)
            if ref_path and Path(ref_path).exists():
                if ref_path not in ref_cache:
                    ref_cache[ref_path] = load_audio(ref_path)
                rwav, rsr = ref_cache[ref_path]
                from .speaker import speaker_similarity

                row["sim"] = speaker_similarity(speaker, wav, sr, rwav, rsr)
                row["sim_reference"] = ref_path

        for predictor in mos_predictors:
            from .mos import predict_mos

            for k, v in predict_mos(predictor, wav, sr).items():
                row[f"mos_{predictor.name}_{k}"] = v

        rows.append(row)
        if n % 20 == 0 or n == len(items):
            say(f"  [{n}/{len(items)}] {item.id} cer={row['cer']} flags={row['flags']}")

    perf: dict[str, Any] | None = None
    perf_cfg = synth_cfg.get("perf") if synth is not None else None
    if perf_cfg:
        perf = _run_perf(synth, items, perf_cfg, cfg)

    metrics = list(SUMMARY_METRICS) + sorted({k for r in rows for k in r if k.startswith("mos_")})
    report: dict[str, Any] = {
        "meta": build_meta(
            cfg,
            eval_set,
            items,
            asrs,
            out_dir,
            reading_name=cfg.metrics.get("reading_converter", "pyopenjtalk_cutetts"),
        ),
        "summary": summarize_report(rows, metrics=metrics, seed=cfg.seed),
        "perf": perf,
        "rows": rows,
    }
    write_report(report, out_dir)
    say(f"[eval] wrote {out_dir / 'report.json'} and report.md")
    return report


def _run_perf(
    synth: Any, items: Iterable[EvalItem], perf_cfg: dict[str, Any], cfg: EvalConfig
) -> dict[str, Any]:
    from .perf import long_text_memory, measure

    items = list(items)
    n = int(perf_cfg.get("n", 20))
    texts = [it.text for it in items[:n]]
    ref = (cfg.synth or {}).get("reference_audio")
    report = measure(
        synth,
        texts,
        warmup=int(perf_cfg.get("warmup", 1)),
        repeats=int(perf_cfg.get("repeats", 1)),
        reference_audio=str(ref) if ref else None,
        seed=(cfg.synth or {}).get("seed", cfg.seed),
        track_memory=bool(perf_cfg.get("track_memory", True)),
    )
    out: dict[str, Any] = report.to_dict()
    long_cfg = perf_cfg.get("long_text")
    if long_cfg:
        base = str(long_cfg.get("base_text") or (texts[0] if texts else "あ"))
        lengths = tuple(long_cfg.get("lengths", (50, 100, 200, 400, 800)))
        out["long_text"] = [r.to_dict() for r in long_text_memory(synth, base, lengths=lengths)]
    return out
