"""Reports: provenance metadata, summaries, JSON + Markdown, cross-system comparison.

``report.json`` = ``{"meta", "summary": {"overall", "by_category", "by_subset"}, "perf", "rows"}``.
``meta`` records experiment id, git commit (+ dirty flag), system (checkpoint, input
frontend, ...), the full config, eval-set name/version/sha256, the exact ASR settings,
the reading converter, package versions and host. Two reports are comparable only when
eval-set sha256, ASR and reading converter agree; :func:`compare_reports` prints them.
"""

from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import json
import math
import platform
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .stats import group_summaries, paired_compare, summarize_rows

_PACKAGES = (
    "torch",
    "torchaudio",
    "transformers",
    "numpy",
    "faster-whisper",
    "ctranslate2",
    "mlx-whisper",
    "mlx",
    "pyopenjtalk-plus",
    "pyopenjtalk",
    "pymecari",
    "onnxruntime",
)

#: metrics shown in Markdown tables (as percentages when ``True``)
_PERCENT = {"cer", "cer_reading", "cer_numeric", "cer_std", "kana_cer", "vuv_error"}


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout
    except Exception:
        return None
    return out.strip()


def git_info() -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            continue
    return out


def build_meta(
    cfg: Any,
    eval_set: Any,
    items: Sequence[Any],
    asrs: Mapping[str, Any],
    out_dir: Path,
    *,
    reading_name: str | None,
) -> dict[str, Any]:
    return {
        "experiment_id": cfg.experiment_id,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "mode": cfg.mode,
        "system": dict(cfg.system),
        "git": git_info(),
        "eval_set": {
            "path": str(cfg.eval_set),
            "name": eval_set.name,
            "version": eval_set.version,
            "sha256": eval_set.content_sha256(),
            "n_items": len(eval_set.items),
            "n_evaluated": len(items),
            "license": eval_set.license,
        },
        "asr": {role: asr.describe() for role, asr in asrs.items()},
        "reading_converter": reading_name,
        "synth": cfg.synth,
        "config": cfg.to_dict(),
        "packages": package_versions(),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "output_dir": str(out_dir),
    }


def summarize_report(
    rows: Sequence[Mapping[str, Any]], *, metrics: Sequence[str], seed: int = 42
) -> dict[str, Any]:
    present = [m for m in metrics if any(r.get(m) is not None for r in rows)]
    return {
        "metrics": present,
        "overall": summarize_rows(rows, metrics=present, seed=seed),
        "by_category": group_summaries(rows, by="category", metrics=present, seed=seed),
        "by_subset": group_summaries(rows, by="subset", metrics=present, seed=seed),
    }


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _clean(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def write_report(report: Mapping[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(_clean(dict(report)), ensure_ascii=False, indent=2, default=_json_default)
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")


def load_report(path: str | Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


# --- Markdown -------------------------------------------------------------------------------


def _fmt(value: Any, metric: str) -> str:
    if value is None:
        return "—"
    if metric in _PERCENT:
        return f"{100 * float(value):.2f}%"
    return f"{float(value):.3f}"


def _mean_ci(stats: Mapping[str, Any] | None, metric: str) -> str:
    if not stats or not stats.get("n"):
        return "—"
    lo, hi = stats.get("ci95") or (None, None)
    if lo is None or hi is None:
        return _fmt(stats.get("mean"), metric)
    if metric in _PERCENT:
        return f"{100 * stats['mean']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"
    return f"{stats['mean']:.3f} [{lo:.3f}, {hi:.3f}]"


def _asr_label(meta: Mapping[str, Any]) -> str:
    primary = (meta.get("asr") or {}).get("primary") or {}
    return f"{primary.get('backend', '?')}:{primary.get('model', '?')}"


def render_markdown(report: Mapping[str, Any]) -> str:
    meta = report.get("meta") or {}
    summary = report.get("summary") or {}
    metrics: list[str] = list(summary.get("metrics") or [])
    system = meta.get("system") or {}
    es = meta.get("eval_set") or {}
    git = meta.get("git") or {}
    lines = [
        f"# Evaluation report: {meta.get('experiment_id', '?')}",
        "",
        "| key | value |",
        "|---|---|",
        f"| system | {system.get('name', '—')} |",
        f"| checkpoint | {system.get('checkpoint', '—')} |",
        f"| input frontend | {system.get('frontend', '—')} |",
        f"| mode | {meta.get('mode', '—')} |",
        f"| eval set | {es.get('name', '—')} v{es.get('version', '?')} "
        f"(sha256 {str(es.get('sha256', ''))[:12]}…, {es.get('n_evaluated', '?')}/{es.get('n_items', '?')} items) |",
        f"| ASR (primary) | {_asr_label(meta)} |",
        f"| reading converter | {meta.get('reading_converter', '—')} |",
        f"| git | {str(git.get('commit') or '—')[:12]}{' (dirty)' if git.get('dirty') else ''} |",
        f"| created | {meta.get('created_at', '—')} |",
        "",
        "Means are sentence-level (macro) means with a percentile-bootstrap 95% CI; "
        "`micro` = total edits / total reference chars. CuteTTS-jp's 読みCER = `cer_reading`.",
        "",
    ]
    overall = summary.get("overall") or {}
    lines += [
        "## Overall",
        "",
        f"rows {overall.get('n_rows', 0)}, ok {overall.get('n_ok', 0)}, failed {overall.get('n_failed', 0)}, "
        f"hit max length {overall.get('n_truncated', 0)}, any flag {overall.get('n_any_flag', 0)}",
        "",
        "| metric | n | mean [95% CI] | median | micro | mean excl. truncated |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for m in metrics:
        st = overall.get(m) or {}
        lines.append(
            f"| {m} | {st.get('n', 0)} | {_mean_ci(st, m)} | {_fmt(st.get('median'), m)} | "
            f"{_fmt(st.get('micro'), m)} | {_fmt(st.get('mean_excl_truncated'), m)} |"
        )
    for title, key in (("By category", "by_category"), ("By subset", "by_subset")):
        groups = summary.get(key) or {}
        if not groups:
            continue
        shown = [
            m for m in ("cer", "cer_reading", "cer_numeric", "kana_cer", "sim") if m in metrics
        ]
        lines += ["", f"## {title}", "", "| group | n | " + " | ".join(shown) + " | flagged |"]
        lines.append("|---|---:|" + "---|" * len(shown) + "---:|")
        for g, st in groups.items():
            cells = " | ".join(_mean_ci(st.get(m), m) for m in shown)
            lines.append(f"| {g} | {st.get('n_rows', 0)} | {cells} | {st.get('n_any_flag', 0)} |")
    flags = overall.get("flags") or {}
    if flags:
        lines += ["", "## Failure flags", "", "| flag | rows |", "|---|---:|"]
        lines += [f"| {k} | {v} |" for k, v in flags.items()]
    perf = report.get("perf") or {}
    ps = perf.get("summary") if isinstance(perf, Mapping) else None
    if ps:
        lines += [
            "",
            "## Inference performance",
            "",
            "| n | RTF mean | RTF p50 | RTF p95 | FAL p50 (s) | FAL p95 | FAL p99 | peak RAM (MB) | peak VRAM (MB) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| {n} | {a} | {b} | {c} | {d} | {e} | {f} | {g} | {h} |".format(
                n=ps.get("n_ok"),
                a=_fmt(ps.get("rtf_mean"), "x"),
                b=_fmt(ps.get("rtf_p50"), "x"),
                c=_fmt(ps.get("rtf_p95"), "x"),
                d=_fmt(ps.get("fal_p50"), "x"),
                e=_fmt(ps.get("fal_p95"), "x"),
                f=_fmt(ps.get("fal_p99"), "x"),
                g=_fmt(ps.get("peak_rss_mb"), "x"),
                h=_fmt(ps.get("peak_vram_mb"), "x"),
            ),
        ]
    return "\n".join(lines) + "\n"


# --- comparison -----------------------------------------------------------------------------


def _group_stats(report: Mapping[str, Any], group: str | None) -> Mapping[str, Any]:
    summary = report.get("summary") or {}
    if not group:
        return summary.get("overall") or {}
    kind, _, name = group.partition(":")
    return ((summary.get(f"by_{kind}") or {}).get(name)) or {}


def _rows_in_group(report: Mapping[str, Any], group: str | None) -> list[Mapping[str, Any]]:
    rows = list(report.get("rows") or [])
    if not group:
        return rows
    kind, _, name = group.partition(":")
    return [r for r in rows if str(r.get(kind)) == name]


def _paired(
    a: Iterable[Mapping[str, Any]], b: Iterable[Mapping[str, Any]], metric: str
) -> tuple[list[float], list[float], int]:
    """Pair ok rows by id; rows whose texts differ are dropped and counted."""
    map_a = {r["id"]: r for r in a if r.get("status") == "ok" and r.get(metric) is not None}
    xs: list[float] = []
    ys: list[float] = []
    mismatched = 0
    for r in b:
        other = map_a.get(r.get("id"))
        if other is None or r.get("status") != "ok" or r.get(metric) is None:
            continue
        if other.get("text") != r.get("text"):
            mismatched += 1
            continue
        xs.append(float(other[metric]))
        ys.append(float(r[metric]))
    return xs, ys, mismatched


def compare_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = ("cer_reading", "cer"),
    group: str | None = None,
) -> str:
    """One Markdown table, one row per system; paired differences vs. the first report."""
    lines = [
        f"# Comparison{f' ({group})' if group else ''}",
        "",
        "| system | checkpoint | frontend | eval set | ASR | n | "
        + " | ".join(f"{m} [95% CI]" for m in metrics)
        + " | flagged |",
        "|---|---|---|---|---|---:|" + "---|" * len(metrics) + "---:|",
    ]
    for rep in reports:
        meta = rep.get("meta") or {}
        system = meta.get("system") or {}
        st = _group_stats(rep, group)
        es = meta.get("eval_set") or {}
        lines.append(
            f"| {system.get('name') or meta.get('experiment_id')} | {system.get('checkpoint', '—')} | "
            f"{system.get('frontend', '—')} | {es.get('name', '?')} {str(es.get('sha256', ''))[:8]} | "
            f"{_asr_label(meta)} | {st.get('n_ok', '—')} | "
            + " | ".join(_mean_ci(st.get(m), m) for m in metrics)
            + f" | {st.get('n_any_flag', '—')} |"
        )
    if len(reports) > 1:
        base = reports[0]
        base_name = (base.get("meta") or {}).get("experiment_id")
        lines += [
            "",
            f"## Paired differences vs {base_name} (b - a, paired bootstrap by item id)",
            "",
            "| system | metric | n | diff [95% CI] | MDE | better / worse | significant |",
            "|---|---|---:|---|---:|---|---|",
        ]
        for rep in reports[1:]:
            name = (rep.get("meta") or {}).get("experiment_id")
            for m in metrics:
                xs, ys, mism = _paired(_rows_in_group(base, group), _rows_in_group(rep, group), m)
                if len(xs) < 2:
                    lines.append(f"| {name} | {m} | {len(xs)} | — | — | — | — |")
                    continue
                c = paired_compare(xs, ys)
                note = f" ({mism} text mismatches dropped)" if mism else ""
                lines.append(
                    f"| {name} | {m} | {c.n}{note} | {_fmt(c.difference, m)} "
                    f"[{_fmt(c.low, m)}, {_fmt(c.high, m)}] | {_fmt(c.mde, m)} | "
                    f"{c.better} / {c.worse} | {'yes' if c.significant else 'no'} |"
                )
    warn = _comparability_warnings(reports)
    if warn:
        lines += ["", "**Not directly comparable:**", ""] + [f"- {w}" for w in warn]
    return "\n".join(lines) + "\n"


def _comparability_warnings(reports: Sequence[Mapping[str, Any]]) -> list[str]:
    out: list[str] = []
    for key, label in (
        (lambda m: (m.get("eval_set") or {}).get("sha256"), "eval set sha256"),
        (lambda m: _asr_label(m), "primary ASR"),
        (lambda m: m.get("reading_converter"), "reading converter"),
        (lambda m: (m.get("system") or {}).get("frontend"), "input frontend"),
    ):
        values = {str(key(r.get("meta") or {})) for r in reports}
        if len(values) > 1:
            out.append(f"{label} differs: {sorted(values)}")
    return out


# --- CuteTTS-jp import ------------------------------------------------------------------------

_CUTETTS_CATEGORY = {"in_domain": "normal", "out_of_domain": "number", "phonetic": "phonetic"}


def import_cutetts_metrics(
    path: str | Path,
    *,
    frontend: str,
    name: str | None = None,
    max_decode_length: int = 400,
    patch_rate: float = 6.25,
) -> dict[str, Any]:
    """Turn a CuteTTS-jp ``evaluate_japanese_cer.py`` ``metrics.json`` into a report.

    Row ids become ``f"{subset}-{index:03d}"`` (same as the eval-set converter), so the
    CuteTTS-jp run can be paired with ours. Rows at ``max_decode_length / patch_rate - 0.5``
    seconds or longer are flagged ``hit_max_length`` (CuteTTS-jp ``evalstats``).
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    settings = payload.get("settings") or {}
    cap = int(settings.get("max_decode_length", max_decode_length)) / patch_rate - 0.5
    rows: list[dict[str, Any]] = []
    for r in payload.get("rows") or []:
        subset = str(r.get("subset"))
        flags = []
        if r.get("status") != "ok":
            flags.append("generation_failed")
        elif float(r.get("seconds") or 0.0) >= cap:
            flags.append("hit_max_length")
        rows.append(
            {
                "id": f"{subset}-{int(r.get('index', 0)):03d}",
                "subset": subset,
                "category": _CUTETTS_CATEGORY.get(subset, "normal"),
                "text": r.get("text"),
                "status": r.get("status", "ok"),
                "hypothesis": r.get("hypothesis"),
                "cer": r.get("cer"),
                "cer_reading": r.get("cer_reading"),
                "cer_numeric": r.get("cer_numeric"),
                "duration_s": r.get("seconds"),
                "flags": flags,
            }
        )
    metrics = ("cer", "cer_reading", "cer_numeric")
    label = name or str(payload.get("label") or Path(path).stem)
    return {
        "meta": {
            "experiment_id": label,
            "mode": "imported:cutetts-jp",
            "system": {
                "name": label,
                "checkpoint": payload.get("model_dir"),
                "frontend": frontend,
                "source": "CuteTTS-jp evaluate_japanese_cer.py",
            },
            "eval_set": {
                "path": payload.get("eval_set"),
                "name": "cutetts-jp:" + str(Path(str(payload.get("eval_set") or "")).stem),
                "sha256": payload.get("eval_set_sha256"),
                "sha256_kind": "file bytes (CuteTTS-jp), not hojo_jp content hash",
                "n_items": len(rows),
                "n_evaluated": len(rows),
            },
            "asr": {"primary": {"backend": "hf_whisper", "model": payload.get("asr_model")}},
            "reading_converter": "pyopenjtalk_cutetts",
            "synth": settings,
            "git": {},
        },
        "summary": summarize_report(rows, metrics=metrics),
        "perf": None,
        "rows": rows,
    }
