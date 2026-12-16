"""Batch Mecari analysis of a JSONL text list, for machines where pymecari cannot be built.

The Mecari analysis runs on a machine that has pymecari (a Mac); only the result is sent
to the GPU server. Text is small and no audio is involved.

``jsonl``: each input line is a JSON object with an id field and a text field (names given
by ``--id-field`` / ``--text-field``). Each output line has the same layout as the data
pipeline's ``text/shard-*.jsonl`` (``hojo_jp.data.pipeline.writer``), so
``hojo_jp.train.datasets`` reads it either as ``<data_dir>/text/*.jsonl`` (joined with the
manifest by ``utterance_id``) or merged into a manifest row::

    {"utterance_id": ..., "text_raw": ..., "reading": ..., "analysis": {Analysis.to_dict()},
     "style": "D", "text_rendered": ..., "frontend_id": ..., ["source_diff": {...}]}

``text_rendered`` / ``frontend_id`` are ``render_tagged(analysis, style)``: training
renders ``analysis`` again (same function, same result) and uses ``text_rendered`` only
when the row has no ``analysis``.

Texts the pipeline would reject do not get an output line; they go to the failures file
with the same reason names as the pipeline's text stage (``empty_text``,
``no_lexical_content``, ``analysis_failed``), plus ``empty_render`` (the rendered text is
empty; training would drop it), ``bad_json`` / ``missing_id`` / ``missing_text`` /
``duplicate_id`` (input problems).

Resume: ids already in the output or the failures file are skipped (a cut-off last line
is removed first). Workers: one Mecari model per process (``--workers``, default min(CPUs, 32)).

``eval-set``: set ``synth_text`` (the model input) of every item of an evaluation set
(``eval_sets/*.json``) to its rendering in one style; ``text`` stays the scored sentence and
the id goes to ``meta.frontend_id`` (as ``scripts/vast_jobs/make_kana_eval_set.py`` does for
the reading).

Examples::

    python -m hojo_jp.text.batch jsonl manifest.jsonl out.jsonl \\
        --id-field utterance_id --text-field text_raw --compare-field text_normalized
    python -m hojo_jp.text.batch eval-set eval_sets/x/x.json data/eval/x_D.json --style D

See docs/architecture/frontend.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .analysis import Analysis
from .mecari import MecariFrontend
from .render import RenderOptions, Style, render_tagged

__all__ = ["BatchStats", "make_eval_set", "run_batch"]

#: Output fields written for each analysed text (the pipeline's text/ fields first).
OUTPUT_FIELDS = (
    "utterance_id",
    "text_raw",
    "reading",
    "analysis",
    "style",
    "text_rendered",
    "frontend_id",
)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


# --------------------------------------------------------------------------- one text


@dataclass(frozen=True)
class _Job:
    uid: str
    text: str
    compare: dict[str, str] | None = None  # other text fields that differ from ``text``


class _Result(NamedTuple):
    ok: bool
    line: str  # output or failure JSON
    tag: str  # failure reason, or "ok" / "unknown_accent"
    frontend_id: str = ""
    source_diff: bool = False


def _analyse_one(fe: MecariFrontend, job: _Job, style: Style) -> _Result:
    """Analyse, check and render one text (the checks of the pipeline's text stage)."""
    from hojo_jp.data.pipeline.text import count_chars, reading_from_analysis_dict

    text = job.text
    if not unicodedata.normalize("NFKC", text).strip():
        return _Result(False, _fail(job, "empty_text"), "empty_text")
    if count_chars(text) == 0:
        return _Result(False, _fail(job, "no_lexical_content"), "no_lexical_content")
    try:
        analysis = fe.analyze(text, utt_id=job.uid)
        d = analysis.to_dict()
        reading = reading_from_analysis_dict(d)
        rendered = render_tagged(analysis, style)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _Result(False, _fail(job, "analysis_failed", error), "analysis_failed")
    if reading == "":
        return _Result(
            False, _fail(job, "no_lexical_content", "empty reading"), "no_lexical_content"
        )
    if not rendered.text:
        return _Result(False, _fail(job, "empty_render", f"style {style.value}"), "empty_render")
    row: dict[str, Any] = {
        "utterance_id": job.uid,
        "text_raw": text,
        "reading": reading,
        "analysis": d,
        "style": style.value,
        "text_rendered": rendered.text,
        "frontend_id": rendered.frontend_id,
    }
    if job.compare:
        row["source_diff"] = job.compare
    tag = "unknown_accent" if analysis.has_unknown_accent else "ok"
    return _Result(True, _dumps(row), tag, rendered.frontend_id, bool(job.compare))


def _fail(job: _Job, reason: str, error: str | None = None) -> str:
    return _dumps({"utterance_id": job.uid, "text_raw": job.text, "reason": reason, "error": error})


MAX_DEFAULT_WORKERS = 32

# --------------------------------------------------------------------------- workers

_worker_fe: MecariFrontend | None = None
_worker_style: Style = Style.D


def _worker_init(readings: bool, model_path: str | None, style: str) -> None:
    global _worker_fe, _worker_style
    _worker_fe = MecariFrontend(readings=readings, model_path=model_path)
    _worker_style = Style(style)


def _worker_run(jobs: Sequence[_Job]) -> list[_Result]:
    assert _worker_fe is not None, "worker not initialised"
    return [_analyse_one(_worker_fe, j, _worker_style) for j in jobs]


# --------------------------------------------------------------------------- resume


def _done_ids(path: Path) -> set[str]:
    """Ids already written to ``path``; a cut-off last line (no newline) is removed."""
    if not path.is_file():
        return set()
    with path.open("rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            f.truncate(cut)
            data = data[:cut]
    ids: set[str] = set()
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            ids.add(str(json.loads(line)["utterance_id"]))
    return ids


# --------------------------------------------------------------------------- batch


@dataclass
class BatchStats:
    input: str
    output: str
    failures: str
    style: str
    workers: int
    readings: bool
    n_input: int = 0
    n_skipped_done: int = 0
    n_ok: int = 0
    n_failed: int = 0
    n_unknown_accent: int = 0
    n_source_diff: int = 0
    failed: Counter[str] = field(default_factory=Counter)
    frontend_ids: Counter[str] = field(default_factory=Counter)
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        n = self.n_ok + self.n_failed
        return {
            "input": self.input,
            "output": self.output,
            "failures": self.failures,
            "style": self.style,
            "workers": self.workers,
            "readings": self.readings,
            "n_input": self.n_input,
            "n_skipped_done": self.n_skipped_done,
            "n_processed": n,
            "n_ok": self.n_ok,
            "n_failed": self.n_failed,
            "failed": dict(self.failed),
            "n_unknown_accent": self.n_unknown_accent,
            "n_source_diff": self.n_source_diff,
            "frontend_ids": dict(self.frontend_ids),
            "seconds": round(self.seconds, 3),
            "texts_per_second": round(n / self.seconds, 1) if self.seconds > 0 else None,
        }


class _InputError(NamedTuple):
    uid: str
    reason: str
    error: str


def _iter_input(
    path: Path,
    id_field: str,
    text_field: str,
    compare_fields: Sequence[str],
    stats: BatchStats,
) -> Iterator[_Job | _InputError]:
    """Jobs, or :class:`_InputError` for an input problem (id ``line:<n>`` when unknown)."""
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            stats.n_input += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                yield _InputError(f"line:{n}", "bad_json", str(exc))
                continue
            uid = row.get(id_field)
            if uid is None or str(uid) == "":
                yield _InputError(f"line:{n}", "missing_id", id_field)
                continue
            text = row.get(text_field)
            if not isinstance(text, str):
                yield _InputError(str(uid), "missing_text", text_field)
                continue
            compare = {
                k: row[k] for k in compare_fields if isinstance(row.get(k), str) and row[k] != text
            }
            yield _Job(str(uid), text, compare or None)


def _chunks(
    items: Iterator[_Job | _InputError],
    size: int,
    out_fail: Any,
    stats: BatchStats,
    skip: set[str],
) -> Iterator[list[_Job]]:
    """Group jobs; input problems and duplicate ids are written to the failures file here."""
    seen: set[str] = set()
    chunk: list[_Job] = []
    for it in items:
        if it.uid in skip:
            stats.n_skipped_done += 1
            continue
        if isinstance(it, _InputError):
            out_fail.write(_fail(_Job(it.uid, ""), it.reason, it.error) + "\n")
            stats.n_failed += 1
            stats.failed[it.reason] += 1
            continue
        if it.uid in seen:
            out_fail.write(_fail(it, "duplicate_id") + "\n")
            stats.n_failed += 1
            stats.failed["duplicate_id"] += 1
            continue
        seen.add(it.uid)
        chunk.append(it)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def run_batch(
    input_path: str | Path,
    output_path: str | Path,
    *,
    id_field: str = "utterance_id",
    text_field: str = "text_raw",
    compare_fields: Sequence[str] = (),
    failures_path: str | Path | None = None,
    style: Style | str = Style.D,
    readings: bool = False,
    model_path: str | None = None,
    workers: int | None = None,
    chunk_size: int = 256,
    progress: bool = False,
) -> BatchStats:
    """Analyse every text of ``input_path`` and append the results to ``output_path``.

    ``workers=0`` runs in this process (no pool). Returns the statistics of this run.
    """
    inp, out = Path(input_path), Path(output_path)
    fail = Path(failures_path) if failures_path else out.with_name(out.name + ".failures.jsonl")
    st = Style(style)
    # Each worker loads its own Mecari model. On a 384-CPU Vast host one worker per CPU
    # lost every worker and hung the pool (2026-12-16), so the default is capped.
    default_workers = min(os.cpu_count() or 1, MAX_DEFAULT_WORKERS)
    n_workers = default_workers if workers is None else max(0, workers)
    stats = BatchStats(str(inp), str(out), str(fail), st.value, n_workers, readings)
    out.parent.mkdir(parents=True, exist_ok=True)
    fail.parent.mkdir(parents=True, exist_ok=True)
    skip = _done_ids(out) | _done_ids(fail)

    t0 = time.perf_counter()
    with out.open("a", encoding="utf-8") as fo, fail.open("a", encoding="utf-8") as ff:
        jobs = _iter_input(inp, id_field, text_field, compare_fields, stats)
        chunks = _chunks(jobs, chunk_size, ff, stats, skip)

        def consume(results: Iterator[list[_Result]]) -> None:
            last = time.perf_counter()
            for res in results:
                for r in res:
                    if r.ok:
                        fo.write(r.line + "\n")
                        stats.n_ok += 1
                        stats.frontend_ids[r.frontend_id] += 1
                        stats.n_unknown_accent += r.tag == "unknown_accent"
                        stats.n_source_diff += r.source_diff
                    else:
                        ff.write(r.line + "\n")
                        stats.n_failed += 1
                        stats.failed[r.tag] += 1
                fo.flush()
                ff.flush()
                now = time.perf_counter()
                if progress and now - last >= 10:
                    last = now
                    done = stats.n_ok + stats.n_failed
                    print(
                        f"[batch] {done} done ({stats.n_failed} failed), {done / (now - t0):.0f}/s",
                        file=sys.stderr,
                        flush=True,
                    )

        if n_workers == 0:
            fe = MecariFrontend(readings=readings, model_path=model_path)
            try:
                consume([_analyse_one(fe, j, st) for j in c] for c in chunks)
            finally:
                fe.close()
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                n_workers, initializer=_worker_init, initargs=(readings, model_path, st.value)
            ) as pool:
                consume(pool.imap(_worker_run, chunks))
    stats.seconds = time.perf_counter() - t0
    return stats


# --------------------------------------------------------------------------- eval set


def make_eval_set(
    src: str | Path,
    dst: str | Path,
    *,
    style: Style | str = Style.D,
    readings: bool = False,
    model_path: str | None = None,
    options: RenderOptions | None = None,
) -> dict[str, Any]:
    """Write ``src`` with each item's model input (``synth_text``) rendered in ``style``.

    ``text`` stays the scored sentence (``hojo_jp.eval.manifest.EvalItem``); the id to
    compare with the training data goes to ``meta.frontend_id`` of each item and the set. Items that render to ``""`` are dropped (listed in
    ``meta.dropped``). Returns the written set.
    """
    st = Style(style)
    data: dict[str, Any] = json.loads(Path(src).read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    dropped: list[str] = []
    fids: set[str] = set()
    with MecariFrontend(readings=readings, model_path=model_path) as fe:
        for it in data["items"]:
            a: Analysis = fe.analyze(it["text"], utt_id=str(it.get("id")))
            r = render_tagged(a, st, options=options)
            if not r.text:
                dropped.append(str(it.get("id")))
                continue
            fids.add(r.frontend_id)
            item_meta = dict(it.get("meta") or {}, frontend_id=r.frontend_id)
            items.append(dict(it, synth_text=r.text, meta=item_meta))
        info = fe.info.to_dict()
    meta = dict(data.get("meta") or {})
    meta.update(
        text_style=st.value,
        frontend_id=sorted(fids)[0] if len(fids) == 1 else sorted(fids),
        frontend=info,
        source_set=data.get("name"),
        source_content_sha256=data.get("content_sha256"),
        dropped=dropped,
    )
    data.update(
        name=f"{data['name']}_{st.value}",
        description=(
            f"{data.get('description', '')} (model input synth_text rendered by hojo_jp.text "
            f"style {st.value}; text is the scored original)"
        ),
        meta=meta,
        items=items,
        n_items=len(items),
        content_sha256=None,
    )
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return data


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m hojo_jp.text.batch", description=__doc__.split("\n\n")[0]
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    j = sub.add_parser("jsonl", help="analyse a JSONL text list (pipeline text/ format)")
    j.add_argument("input")
    j.add_argument("output")
    j.add_argument("--id-field", default="utterance_id")
    j.add_argument("--text-field", default="text_raw")
    j.add_argument(
        "--compare-field",
        action="append",
        default=[],
        help="other text field; recorded in source_diff when it differs (repeatable)",
    )
    j.add_argument("--failures", default=None, help="default: <output>.failures.jsonl")
    j.add_argument("--summary", default=None, help="default: <output>.summary.json")
    j.add_argument("--workers", type=int, default=None, help="default: min(CPUs, 32); 0 = in-process")
    j.add_argument("--chunk-size", type=int, default=256)

    e = sub.add_parser("eval-set", help="replace the text of an evaluation set by a style")
    e.add_argument("src")
    e.add_argument("dst")

    for q in (j, e):
        q.add_argument("--style", default="D", choices=[s.value for s in Style])
        q.add_argument("--readings", action="store_true", help="also run the readings model")
        q.add_argument("--model-path", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd == "eval-set":
        data = make_eval_set(
            args.src, args.dst, style=args.style, readings=args.readings, model_path=args.model_path
        )
        print(
            f"{data['n_items']} items -> {args.dst} (frontend_id {data['meta']['frontend_id']}, "
            f"dropped {len(data['meta']['dropped'])})"
        )
        return 0
    stats = run_batch(
        args.input,
        args.output,
        id_field=args.id_field,
        text_field=args.text_field,
        compare_fields=args.compare_field,
        failures_path=args.failures,
        style=args.style,
        readings=args.readings,
        model_path=args.model_path,
        workers=args.workers,
        chunk_size=args.chunk_size,
        progress=True,
    )
    summary = stats.as_dict()
    out = Path(args.output)
    summary_path = Path(args.summary) if args.summary else out.with_name(out.name + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    # Import by name so the worker functions pickle as hojo_jp.text.batch.* (spawn).
    from hojo_jp.text.batch import main as _main

    raise SystemExit(_main())
