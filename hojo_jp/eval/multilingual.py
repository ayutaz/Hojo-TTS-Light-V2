"""English / Mandarin retention check (EXP-022): synthesize -> ASR -> WER / CER.

The same sentences (:mod:`hojo_jp.eval.sets.en_zh`) are synthesized with the public
weights and with the Japanese-adapted checkpoint, transcribed, and scored the way
Seed-TTS-eval scores its EN / ZH sets: WER on lower-cased English words with punctuation
removed, CER on Mandarin characters with punctuation and spaces removed (traditional
characters folded to simplified with ``zhconv`` when it is installed).

ASR choice (:data:`DEFAULT_ASR`):

* English: ``whisper-large-v3`` -- the same model Seed-TTS-eval uses for Seed-EN.
* Mandarin: Seed-TTS-eval uses Paraformer-zh (FunASR). That would add ``funasr`` /
  ``modelscope`` as new dependencies, so ``whisper-large-v3`` with ``language="zh"`` is
  used instead. Whisper's Mandarin CER is higher than Paraformer's and it sometimes emits
  traditional characters (folded by ``zhconv`` when available), so the absolute numbers
  are **not** comparable with published Seed-ZH CERs; only the before / after difference
  of the same pipeline is meaningful.

Each language gets its own ASR backend instance (same weights, different ``language``).

Optional dependency: ``zhconv`` (``pip install zhconv``). Without it Mandarin hypotheses
are not folded to simplified characters and ``t2s`` is ``False`` in rows / scores.

CLI::

    python -m hojo_jp.eval.multilingual --synth hojo_torch --synth-opt device=cuda \\
        --reference-audio ref.wav --out runs/eval/en_zh/base --system-name base
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import statistics
import time
import unicodedata
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .asr import ASRBackend
from .audio import duration_s
from .audio import save_audio as _write_wav
from .cer import edit_distance
from .manifest import EvalItem, EvalSet
from .stats import bootstrap_mean_ci, paired_compare
from .synth import collect_audio

__all__ = [
    "DEFAULT_ASR",
    "METRIC_BY_LANG",
    "char_errors",
    "levenshtein",
    "main",
    "normalize_en",
    "normalize_zh",
    "paired_lang_compare",
    "parse_args",
    "parse_opt_value",
    "parse_synth_opts",
    "run_multilingual",
    "score",
    "word_errors",
]

Log = Callable[[str], None]

METRIC_BY_LANG: dict[str, str] = {"en": "wer", "zh": "cer"}

#: Per-language ASR configs for :func:`hojo_jp.eval.asr.load_asr` (see module docstring).
DEFAULT_ASR: dict[str, dict[str, Any]] = {
    "en": {"backend": "hf_whisper", "model": "whisper-large-v3", "language": "en"},
    "zh": {"backend": "hf_whisper", "model": "whisper-large-v3", "language": "zh"},
}

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "＇": "'"})
_SPACES = re.compile(r"\s+")


def _is_punct_or_symbol(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "S")


# -- normalization ----------------------------------------------------------------------


def normalize_en(text: str) -> str:
    """English text for WER (the Seed-TTS-eval recipe, slightly tightened).

    NFKC, curly apostrophes -> ``'``, lower case, every Unicode punctuation / symbol
    character deleted (not replaced by a space, as Seed-TTS-eval does: ``e-mail`` ->
    ``email``), whitespace collapsed. **Apostrophes are kept only inside a word** (between
    two letters / digits: ``year's``, ``don't``); leading / trailing ones (quotes) are
    removed. Seed-TTS-eval keeps every apostrophe; the difference only matters for quoted
    words, which the eval sentences do not contain.
    """
    s = unicodedata.normalize("NFKC", text).translate(_APOSTROPHES).lower()
    out: list[str] = []
    for i, ch in enumerate(s):
        if ch == "'":
            prev = s[i - 1] if i > 0 else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if prev.isalnum() and nxt.isalnum():
                out.append(ch)
            continue
        if _is_punct_or_symbol(ch):
            continue
        out.append(ch)
    return _SPACES.sub(" ", "".join(out)).strip()


def _zhconv() -> Any | None:
    try:
        import zhconv  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return None
    return zhconv


def normalize_zh(text: str, *, t2s: bool = True) -> tuple[str, bool]:
    """Mandarin text for CER: ``(normalized, converted)``.

    NFKC (full-width -> half-width), lower case (Latin letters in a transcript), every
    punctuation / symbol character (full- and half-width) and all whitespace removed. With
    ``t2s=True`` and ``zhconv`` installed, the result is folded to simplified characters
    (``zhconv.convert(x, "zh-cn")``, as Seed-TTS-eval does) and ``converted`` is ``True``;
    otherwise the text is left as is and ``converted`` is ``False``.
    """
    s = unicodedata.normalize("NFKC", text).lower()
    s = "".join(ch for ch in s if not ch.isspace() and not _is_punct_or_symbol(ch))
    if not t2s:
        return s, False
    zhconv = _zhconv()
    if zhconv is None:
        return s, False
    return str(zhconv.convert(s, "zh-cn")), True


# -- edit distance ----------------------------------------------------------------------


def levenshtein(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> int:
    """Unit-cost Levenshtein distance between two token sequences (words, chars, ...)."""
    row = list(range(len(hyp) + 1))
    for i, rt in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, ht in enumerate(hyp, 1):
            cur = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (rt != ht))
            prev = cur
    return row[len(hyp)]


def _words(x: str | Sequence[str]) -> list[str]:
    return x.split() if isinstance(x, str) else list(x)


def word_errors(ref: str | Sequence[str], hyp: str | Sequence[str]) -> int:
    """Word-level edits (substitutions + deletions + insertions). Strings are split on
    whitespace; pass already-normalized text (:func:`normalize_en`)."""
    return levenshtein(_words(ref), _words(hyp))


def char_errors(ref: str, hyp: str) -> int:
    """Character-level edits. Pass already-normalized text (:func:`normalize_zh`)."""
    return edit_distance(ref, hyp)


def score(lang: str, ref: str, hyp: str) -> dict[str, Any]:
    """Score one transcript: WER for ``en``, CER for ``zh`` (normalizing both sides).

    Returns ``{"metric", "err", "errors", "ref_len", "ref_norm", "hyp_norm", "t2s"}``;
    ``err`` may exceed 1. Raises ``ValueError`` for an unknown language or an empty
    normalized reference.
    """
    if lang == "en":
        ref_norm, hyp_norm = normalize_en(ref), normalize_en(hyp)
        ref_words = ref_norm.split()
        errors = word_errors(ref_words, hyp_norm.split())
        ref_len, converted = len(ref_words), False
    elif lang == "zh":
        ref_norm, _ = normalize_zh(ref)
        hyp_norm, converted = normalize_zh(hyp)
        errors = char_errors(ref_norm, hyp_norm)
        ref_len = len(ref_norm)
    else:
        raise ValueError(f"unknown language {lang!r}; expected one of {sorted(METRIC_BY_LANG)}")
    if ref_len == 0:
        raise ValueError(f"empty reference after normalization: {ref!r}")
    return {
        "metric": METRIC_BY_LANG[lang],
        "err": errors / ref_len,
        "errors": errors,
        "ref_len": ref_len,
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
        "t2s": converted,
    }


# -- runner -----------------------------------------------------------------------------


def _item_lang(item: EvalItem) -> str:
    return str(item.meta.get("lang") or item.subset)


def _synthesize(
    synth: Any, text: str, *, reference_audio: str, seed: int | None
) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    wav = collect_audio(synth(text, reference_audio=reference_audio, seed=seed))
    return wav, time.perf_counter() - start


def _finite(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _lang_summary(rows: Sequence[Mapping[str, Any]], metric: str, *, seed: int) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok" and r.get("err") is not None]
    values = [float(r["err"]) for r in ok]
    out: dict[str, Any] = {
        "metric": metric,
        "n": len(values),
        "n_failed": len(rows) - len(ok),
        "mean": None,
        "ci95": None,
        "micro": None,
        "median": None,
        "n_over_0_5": 0,
    }
    if not values:
        return out
    lo, hi = bootstrap_mean_ci(values, seed=seed)
    total = sum(int(r["ref_len"]) for r in ok)
    out.update(
        mean=statistics.fmean(values),
        ci95=[_finite(lo), _finite(hi)],
        micro=sum(int(r["errors"]) for r in ok) / total if total else None,
        median=statistics.median(values),
        n_over_0_5=sum(v > 0.5 for v in values),
    )
    return out


def _row(item: EvalItem, lang: str) -> dict[str, Any]:
    return {
        "id": item.id,
        "lang": lang,
        "text": item.text,
        "hypothesis": None,
        "metric": METRIC_BY_LANG.get(lang),
        "err": None,
        "errors": None,
        "ref_len": None,
        "ref_norm": None,
        "hyp_norm": None,
        "t2s": None,
        "duration_s": None,
        "synth_wall_s": None,
        "rtf": None,
        "stop_reason": None,
        "status": "ok",
        "error": None,
    }


def run_multilingual(
    synth: Any,
    eval_set: EvalSet,
    *,
    asr: Mapping[str, ASRBackend],
    out_dir: Path,
    reference_audio: str,
    system: Mapping[str, Any],
    seed: int = 42,
    save_audio: bool = True,
    log: Log = print,
) -> dict[str, Any]:
    """Synthesize every item, transcribe it with the ASR of its language, and score it.

    A synthesis or ASR exception marks the row ``status="error"`` (message in ``error``)
    and the run continues; such rows are left out of the means and counted in
    ``n_failed``. Empty audio is *not* a failure: ASR is skipped, the hypothesis is ``""``
    (error rate 1.0) and ``error`` is ``"empty_audio"``.

    Writes ``out_dir/rows.jsonl`` (one row per item, flushed as it goes),
    ``out_dir/summary.json`` and, with ``save_audio``, ``out_dir/audio/<id>.wav``.
    Returns ``{"summary": ..., "rows": [...]}``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = list(eval_set.items)
    langs = list(dict.fromkeys(_item_lang(it) for it in items))
    for lang in langs:
        if lang not in METRIC_BY_LANG:
            raise ValueError(f"unknown language {lang!r} in {eval_set.name}")
        if lang not in asr:
            raise KeyError(f"no ASR backend for language {lang!r}")

    rows: list[dict[str, Any]] = []
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for i, item in enumerate(items, 1):
            lang = _item_lang(item)
            row = _row(item, lang)
            try:
                wav, wall = _synthesize(
                    synth, item.synth_text or item.text, reference_audio=reference_audio, seed=seed
                )
            except Exception as exc:  # recorded in the row; the run continues
                row.update(status="error", error=f"synth: {type(exc).__name__}: {exc}")
                wav = None
            if wav is not None:
                sr = int(synth.sample_rate)
                dur = duration_s(wav, sr)
                metrics = dict(getattr(synth, "last_metrics", None) or {})
                row.update(
                    duration_s=dur,
                    synth_wall_s=wall,
                    rtf=wall / dur if dur > 0 else None,
                    stop_reason=metrics.get("stop_reason"),
                )
                if save_audio and wav.size:
                    _write_wav(out_dir / "audio" / f"{item.id}.wav", wav, sr)
                try:
                    if wav.size:
                        hyp = asr[lang].transcribe(wav, sr, key=item.id)
                    else:
                        hyp = ""
                        row["error"] = "empty_audio"
                    scored = score(lang, item.text, hyp)
                    row["hypothesis"] = hyp
                    row.update({k: scored[k] for k in scored if k != "metric"})
                except Exception as exc:
                    row.update(status="error", error=f"asr: {type(exc).__name__}: {exc}")
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if row["status"] == "ok":
                log(f"[{i}/{len(items)}] {item.id} {row['metric']}={row['err']:.3f}")
            else:
                log(f"[{i}/{len(items)}] {item.id} ERROR {row['error']}")

    summary: dict[str, Any] = {
        "task": "en_zh",
        "system": dict(system),
        "asr": {lang: asr[lang].describe() for lang in langs},
        "reference_audio": reference_audio,
        "seed": seed,
        "eval_set": {
            "name": eval_set.name,
            "version": eval_set.version,
            "content_sha256": eval_set.content_sha256(),
            "n": len(items),
        },
        "by_lang": {
            lang: _lang_summary(
                [r for r in rows if r["lang"] == lang], METRIC_BY_LANG[lang], seed=seed
            )
            for lang in langs
        },
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"summary": summary, "rows": rows}


def paired_lang_compare(
    rows_a: Iterable[Mapping[str, Any]], rows_b: Iterable[Mapping[str, Any]], lang: str
) -> dict[str, Any] | None:
    """Paired comparison of one language between two runs (``difference`` = b - a).

    Rows are matched **by id** (never by position); a pair is used only when both rows are
    ``status == "ok"`` with an error value and the same text. ``n_dropped`` counts the ids
    of that language present in either run but not paired. Returns ``None`` when fewer than
    2 pairs remain.
    """

    def by_id(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
        return {str(r["id"]): r for r in rows if r.get("lang") == lang}

    a, b = by_id(rows_a), by_id(rows_b)

    def usable(r: Mapping[str, Any]) -> bool:
        return r.get("status") == "ok" and r.get("err") is not None

    common = sorted(
        i
        for i in set(a) & set(b)
        if usable(a[i]) and usable(b[i]) and a[i].get("text") == b[i].get("text")
    )
    if len(common) < 2:
        return None
    result = paired_compare(
        [float(a[i]["err"]) for i in common], [float(b[i]["err"]) for i in common]
    ).to_dict()
    result.update(
        lang=lang, metric=METRIC_BY_LANG.get(lang), n_dropped=len(set(a) | set(b)) - len(common)
    )
    return result


# -- CLI --------------------------------------------------------------------------------


def parse_opt_value(value: str) -> Any:
    """``"true"`` / ``"false"`` (any case) -> bool, then int, then float, else the string."""
    low = value.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def parse_synth_opts(pairs: Iterable[str] | None) -> dict[str, Any]:
    """``["key=value", ...]`` -> ``{key: parse_opt_value(value)}`` (later keys win)."""
    out: dict[str, Any] = {}
    for pair in pairs or ():
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--synth-opt must look like key=value, got {pair!r}")
        out[key.strip()] = parse_opt_value(value)
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m hojo_jp.eval.multilingual",
        description="English / Mandarin retention check (EXP-022): synthesize, ASR, WER / CER.",
    )
    p.add_argument("--synth", default="hojo_torch", help="synthesizer spec (default hojo_torch)")
    p.add_argument(
        "--synth-opt",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="synthesizer option (repeatable; numbers -> int/float, true/false -> bool)",
    )
    p.add_argument("--reference-audio", required=True, help="speaker prompt for every sentence")
    p.add_argument("--out", required=True, type=Path, help="output directory")
    p.add_argument("--system-name", required=True, help="name recorded in summary.system")
    p.add_argument("--langs", nargs="+", default=["en", "zh"], choices=sorted(METRIC_BY_LANG))
    p.add_argument("--limit-per-lang", type=int, default=None)
    p.add_argument("--asr-backend", default="hf_whisper", help="ASR backend (default hf_whisper)")
    p.add_argument("--asr-model", default="whisper-large-v3")
    p.add_argument("--asr-device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-save-audio", action="store_true")
    return p.parse_args(argv)


def _asr_config(args: argparse.Namespace, lang: str) -> dict[str, Any]:
    cfg = dict(DEFAULT_ASR[lang])
    cfg.update(backend=args.asr_backend, model=args.asr_model)
    if args.asr_backend == "hf_whisper":
        cfg["device"] = args.asr_device
    elif args.asr_backend == "mock":
        cfg = {"backend": "mock"}
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    from .asr import load_asr
    from .sets.en_zh import en_zh_eval_set
    from .synth import load_synthesizer

    args = parse_args(argv)
    opts = parse_synth_opts(args.synth_opt)
    eval_set = en_zh_eval_set(langs=tuple(args.langs), limit_per_lang=args.limit_per_lang)
    synth = load_synthesizer(args.synth, opts)
    asr = {lang: load_asr(_asr_config(args, lang)) for lang in args.langs}
    system: dict[str, Any] = {"name": args.system_name, "synth": args.synth, "options": opts}
    info = getattr(synth, "info", None)
    if isinstance(info, Mapping):
        system["info"] = dict(info)
    result = run_multilingual(
        synth,
        eval_set,
        asr=asr,
        out_dir=args.out,
        reference_audio=args.reference_audio,
        system=system,
        seed=args.seed,
        save_audio=not args.no_save_audio,
    )
    for lang, s in result["summary"]["by_lang"].items():
        mean = "n/a" if s["mean"] is None else f"{s['mean']:.4f}"
        print(f"{lang} {s['metric']}: mean={mean} n={s['n']} failed={s['n_failed']}")
    print(f"wrote {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
