"""Merge several pipeline output directories into one training ``data_dir``.

Phase 2 preprocesses gol (one directory per machine, ``gol-m<i>``) and the read-speech
sources (``moe``, ``JA_Emilia_Yodas_266h``, ``jvs``, ...) in parallel. Each output has the
pipeline layout (``docs/datasets/pipeline.md``)::

    latents/ speaker/ manifest/ text/ records/ shards/ [manifest.json stats/]

``merge`` renumbers the finished shards of every input into one sequence
(``shard-00000`` ...) and writes the same layout, so ``hojo_jp.train.datasets`` reads the
result as an ordinary pipeline output:

* ``latents/*.bin`` / ``speaker/*.bin`` / ``records/*.jsonl`` are **hard links** to the
  input files (no copy; the inputs may be deleted afterwards). Across file systems the
  ``auto`` mode falls back to symbolic links (then keep the inputs), ``copy`` copies.
* ``*.idx`` files are rewritten (small text; the byte offsets stay valid because the
  ``.bin`` is the same file) and keep only the merged utterances.
* ``manifest/*.jsonl`` rows get ``source`` (the input's name, else the row's own
  ``source``, else ``dataset_id``), ``merge_input`` (the input directory name),
  ``orig_shard``, and ``shard`` (the new number).
* ``text/*.jsonl``: only input text rows that carry a Mecari ``analysis`` (Linux outputs
  have none; ``export-text`` / ``split-text`` fill ``text/`` from a Mac, see
  ``scripts/p2_mecari_roundtrip.sh``) or, for English / Chinese replay data, a
  pre-rendered ``text_rendered`` (the manifest rows carry it too, so the training loader
  does not depend on ``text/`` for them).
* ``manifest.json`` (format ``hojo-jp-merged-v1``) lists the inputs, the shard map and
  per-source and per-language totals.

Languages: manifest rows carry ``language`` (``ja`` / ``en`` / ``zh``; missing = ``ja``).
``export-text`` exports only Japanese rows (Mecari must never see the en / zh replay
texts), so ``split-text`` only writes the shards of Japanese inputs and the en / zh
``text/`` files survive the round trip. ``check`` counts a row as usable when it has an
``analysis`` (ja) or a ``text_rendered`` (en / zh).

Then ``postprocess`` runs dedup (across sources: gol and moe hold copies of the same game
lines), voice clustering and the split over the whole merged set (``splits/``).

CLI (``python -m hojo_jp.data.merge``)::

    merge OUT --input [SOURCE=]DIR ... [--link auto|hardlink|symlink|copy]
          (DIR may also be a directory of worker outputs, e.g. <OUT>/w0 <OUT>/w1)
          [--duplicate-ids error|keep-first] [--force]
    postprocess DATA_DIR [--settings FILE] [--ratios train=0.98,val=0.01,test=0.01]
          [--seed N] [--group-by SOURCE=FIELD] [--pin SOURCE[:FIELD=V1,V2]=SPLIT]
    export-text DATA_DIR --out FILE.jsonl          # texts to analyse with Mecari
    split-text ANALYSED.jsonl --index FILE.jsonl --out-dir DIR   # -> DIR/shard-XXXXX.jsonl
    check DATA_DIR                                  # counts, text coverage, splits

See docs/datasets/merge.md.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_POSTPROCESS",
    "MergeInput",
    "check",
    "expand_inputs",
    "export_text",
    "merge",
    "parse_input",
    "split_text",
]

MERGED_FORMAT = "hojo-jp-merged-v1"
LINK_MODES = ("auto", "hardlink", "symlink", "copy")
DUPLICATE_MODES = ("error", "keep-first")
STORES = ("latents", "speaker")
#: Store meta keys that may differ between inputs (only warned about).
_META_TOLERATED = {"preprocessing_version"}
_SOURCE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_OUTPUTS = ("latents", "speaker", "manifest", "text", "records", "shards", "splits", "stats")

#: Postprocess settings for the merged Phase 2 set (``postprocess`` without ``--settings``).
DEFAULT_POSTPROCESS: dict[str, Any] = {
    "dedup": {"near_text_fields": ["text", "asr_text", "reading"]},
    "voice_threshold": 0.92,
    "split_threshold": 0.92,
    "ratios": {"train": 0.98, "val": 0.01, "test": 0.01},
    "seed": 0,
    "text_leak_policy": "drop_train",
    "group_by": {"gol": "game_id"},
}


def _log(msg: str) -> None:
    print(f"[merge] {msg}", file=sys.stderr, flush=True)


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_lines_atomic(path: Path, lines: Iterable[str]) -> int:
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")
            n += 1
    os.replace(tmp, path)
    return n


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class MergeInput:
    path: Path
    source: str | None = None
    """Name written to every row's ``source`` (``None``: keep the row's own / dataset_id)."""

    @property
    def name(self) -> str:
        return f"{self.path.parent.name}/{self.path.name}"


def expand_inputs(inputs: Sequence[MergeInput]) -> list[MergeInput]:
    """A directory without ``shards/`` stands for its pipeline outputs one level down.

    ``p2_ingest_source.sh`` writes one output per worker (``<OUT>/w0``, ``<OUT>/w1`` ...),
    so ``moe=/workspace/data/p2/moe`` expands to every ``w*`` (any sub-directory with
    ``shards/``, sorted by name) with the same source name.
    """
    out: list[MergeInput] = []
    for inp in inputs:
        if (inp.path / "shards").is_dir() or not inp.path.is_dir():
            out.append(inp)
            continue
        subs = sorted(d for d in inp.path.iterdir() if d.is_dir() and (d / "shards").is_dir())
        if not subs:
            raise ValueError(f"{inp.path} is neither a pipeline output nor holds any (*/shards/)")
        out.extend(MergeInput(d, inp.source) for d in subs)
    return out


def parse_input(spec: str) -> MergeInput:
    """``"[SOURCE=]DIR"`` -> :class:`MergeInput` (``gol=/workspace/data/p2/gol-m0``)."""
    name, sep, rest = spec.partition("=")
    if sep and _SOURCE_NAME.match(name) and "/" not in name:
        return MergeInput(Path(rest).expanduser(), name)
    return MergeInput(Path(spec).expanduser(), None)


def _done_shards(root: Path) -> list[int]:
    return sorted(
        int(m.name[len("shard-") : len("shard-") + 5])
        for m in (root / "shards").glob("shard-*.done.json")
    )


def _store_meta(root: Path, store: str) -> dict[str, Any]:
    path = root / store / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (not a pipeline output?)")
    meta: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return meta


def _check_metas(inputs: Sequence[MergeInput]) -> dict[str, dict[str, Any]]:
    """Store metas of the first input; other inputs must match (except tolerated keys)."""
    first: dict[str, dict[str, Any]] = {}
    for inp in inputs:
        for store in STORES:
            meta = _store_meta(inp.path, store)
            if store not in first:
                first[store] = meta
                continue
            ref = first[store]
            diff = {
                k: (ref.get(k), meta.get(k))
                for k in sorted(set(ref) | set(meta))
                if ref.get(k) != meta.get(k)
            }
            hard = {k: v for k, v in diff.items() if k not in _META_TOLERATED}
            if hard:
                raise ValueError(
                    f"{inp.path}/{store}/meta.json differs from {inputs[0].path}: {hard}"
                )
            if diff:
                _log(f"warning: {inp.path}/{store}/meta.json differs in {sorted(diff)}")
    return first


# --------------------------------------------------------------------------- linking


class _Linker:
    def __init__(self, mode: str) -> None:
        if mode not in LINK_MODES:
            raise ValueError(f"link mode must be one of {LINK_MODES}")
        self.mode = mode
        self.used: Counter[str] = Counter()

    def __call__(self, src: Path, dst: Path) -> None:
        dst.unlink(missing_ok=True)
        if self.mode in ("auto", "hardlink"):
            try:
                os.link(src, dst)
                self.used["hardlink"] += 1
                return
            except OSError as exc:
                if self.mode == "hardlink" or exc.errno not in (
                    errno.EXDEV,
                    errno.EPERM,
                    errno.EMLINK,
                    errno.ENOTSUP,
                ):
                    raise
        if self.mode in ("auto", "symlink"):
            os.symlink(src.resolve(), dst)
            self.used["symlink"] += 1
            return
        shutil.copy2(src, dst)
        self.used["copy"] += 1


def _filtered_idx(src: Path, dst: Path, keep: set[str]) -> int:
    lines: list[str] = []
    with src.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if not line.endswith("\n"):
                break
            if line.split("\t", 1)[0] in keep:
                lines.append(line[:-1])
    return _write_lines_atomic(dst, lines)


# --------------------------------------------------------------------------- merge


def _prepare_out(out: Path, inputs: Sequence[MergeInput], force: bool) -> None:
    resolved = out.resolve()
    for inp in inputs:
        if inp.path.resolve() == resolved:
            raise ValueError(f"output {out} is also an input")
    if out.exists() and any(out.iterdir()):
        present = [n for n in (*_OUTPUTS, "manifest.json") if (out / n).exists()]
        if present and not force:
            raise FileExistsError(f"{out} already holds {present}; use --force to replace them")
        for name in present:
            target = out / name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
    out.mkdir(parents=True, exist_ok=True)


def merge(
    out_dir: str | Path,
    inputs: Sequence[MergeInput | str],
    *,
    link: str = "auto",
    duplicate_ids: str = "error",
    force: bool = False,
) -> dict[str, Any]:
    """Merge ``inputs`` into ``out_dir`` (see the module docstring). Returns ``manifest.json``."""
    if duplicate_ids not in DUPLICATE_MODES:
        raise ValueError(f"duplicate_ids must be one of {DUPLICATE_MODES}")
    items = expand_inputs([parse_input(i) if isinstance(i, str) else i for i in inputs])
    if not items:
        raise ValueError("no inputs")
    for inp in items:
        if not inp.path.is_dir():
            raise FileNotFoundError(f"input {inp.path} is not a directory")
    out = Path(out_dir)
    metas = _check_metas(items)
    linker = _Linker(link)

    # Pass 1: utterance ids of every finished shard (duplicates across inputs).
    plan: list[tuple[int, int, set[str]]] = []  # (input index, shard, kept ids)
    owner: dict[str, tuple[int, int]] = {}
    duplicates: list[dict[str, Any]] = []
    unfinished: dict[str, int] = {}
    for i, inp in enumerate(items):
        done = _done_shards(inp.path)
        if not done:
            raise ValueError(f"{inp.path} has no finished shard (shards/*.done.json)")
        written = {p.stem for p in (inp.path / "manifest").glob("shard-*.jsonl")}
        unfinished[str(inp.path)] = len(written - {f"shard-{s:05d}" for s in done})
        for shard in done:
            keep: set[str] = set()
            for row in _read_jsonl(inp.path / "manifest" / f"shard-{shard:05d}.jsonl"):
                uid = str(row["utterance_id"])
                if uid in owner or uid in keep:
                    prev = owner.get(uid, (i, shard))
                    duplicates.append(
                        {
                            "utterance_id": uid,
                            "kept": f"{items[prev[0]].path}#{prev[1]}",
                            "dropped": f"{inp.path}#{shard}",
                        }
                    )
                    continue
                owner[uid] = (i, shard)
                keep.add(uid)
            plan.append((i, shard, keep))
    if duplicates and duplicate_ids == "error":
        raise ValueError(
            f"{len(duplicates)} utterance ids occur in more than one input shard "
            f"(same data processed twice?), e.g. {duplicates[:3]}. "
            "Fix the inputs or use --duplicate-ids keep-first."
        )
    for path, n in unfinished.items():
        if n:
            _log(f"warning: {path} has {n} manifest shards without a done marker (skipped)")

    _prepare_out(out, items, force)
    for store in STORES:
        (out / store).mkdir()
        _write_text_atomic(
            out / store / "meta.json", json.dumps(metas[store], ensure_ascii=False, indent=2) + "\n"
        )
    for sub in ("manifest", "text", "records", "shards"):
        (out / sub).mkdir()

    shard_map: list[dict[str, Any]] = []
    by_source: dict[str, dict[str, Any]] = {}
    by_language: dict[str, dict[str, Any]] = {}
    per_input: list[dict[str, Any]] = [
        {"path": str(inp.path), "source": inp.source, "shards": 0, "utterances": 0} for inp in items
    ]
    text_rows = 0
    t0 = time.perf_counter()
    for new, (i, shard, keep) in enumerate(plan):
        inp = items[i]
        src_name, dst_name = f"shard-{shard:05d}", f"shard-{new:05d}"
        for store in STORES:
            src_bin = inp.path / store / f"{src_name}.bin"
            src_idx = inp.path / store / f"{src_name}.idx"
            if not src_bin.is_file() or not src_idx.is_file():
                raise FileNotFoundError(f"{src_bin} / .idx missing for a finished shard")
            linker(src_bin, out / store / f"{dst_name}.bin")
            _filtered_idx(src_idx, out / store / f"{dst_name}.idx", keep)

        def rows(
            i: int = i, shard: int = shard, keep: set[str] = keep, new: int = new
        ) -> Iterator[str]:
            for row in _read_jsonl(items[i].path / "manifest" / f"shard-{shard:05d}.jsonl"):
                if row["utterance_id"] not in keep:
                    continue
                source = items[i].source or row.get("source") or row["dataset_id"]
                row["source"] = str(source)
                row["merge_input"] = items[i].name
                row["orig_shard"] = shard
                row["shard"] = new
                entry = by_source.setdefault(
                    row["source"], {"utterances": 0, "hours": 0.0, "speakers": set()}
                )
                entry["utterances"] += 1
                entry["hours"] += float(row.get("duration") or 0.0) / 3600.0
                entry["speakers"].add(f"{row['dataset_id']}/{row['speaker_id']}")
                lang = by_language.setdefault(_row_language(row), {"utterances": 0, "hours": 0.0})
                lang["utterances"] += 1
                lang["hours"] += float(row.get("duration") or 0.0) / 3600.0
                yield _dumps(row)

        n_rows = _write_lines_atomic(out / "manifest" / f"{dst_name}.jsonl", rows())

        text_src = inp.path / "text" / f"{src_name}.jsonl"
        text_lines = []
        if text_src.is_file():
            text_lines = [
                _dumps(r)
                for r in _read_jsonl(text_src)
                if r.get("utterance_id") in keep
                and (r.get("analysis") is not None or r.get("text_rendered") is not None)
            ]
        if text_lines:
            text_rows += _write_lines_atomic(out / "text" / f"{dst_name}.jsonl", text_lines)

        records_src = inp.path / "records" / f"{src_name}.jsonl"
        if records_src.is_file():
            linker(records_src, out / "records" / f"{dst_name}.jsonl")

        marker = json.loads((inp.path / "shards" / f"{src_name}.done.json").read_text("utf-8"))
        marker.update(
            shard=new,
            n_merged=n_rows,
            merged_from={"input": str(inp.path), "source": inp.source, "shard": shard},
        )
        _write_text_atomic(
            out / "shards" / f"{dst_name}.done.json",
            json.dumps(marker, ensure_ascii=False, indent=2) + "\n",
        )
        shard_map.append({"shard": new, "input": str(inp.path), "orig_shard": shard})
        per_input[i]["shards"] += 1
        per_input[i]["utterances"] += n_rows

    for i, inp in enumerate(items):
        man = inp.path / "manifest.json"
        if man.is_file():
            m = json.loads(man.read_text("utf-8"))
            per_input[i]["dataset_version"] = m.get("dataset_version")
            per_input[i]["config_sha256"] = m.get("config_sha256")
            per_input[i]["code_commit"] = (m.get("code") or {}).get("commit")
    manifest = {
        "format": MERGED_FORMAT,
        "inputs": per_input,
        "shards": len(plan),
        "shard_map": shard_map,
        "by_source": {
            k: {
                "utterances": v["utterances"],
                "hours": round(v["hours"], 3),
                "speakers": len(v["speakers"]),
            }
            for k, v in sorted(by_source.items())
        },
        "by_language": {
            k: {"utterances": v["utterances"], "hours": round(v["hours"], 3)}
            for k, v in sorted(by_language.items())
        },
        "utterances": sum(p["utterances"] for p in per_input),
        "text_rows_with_analysis": text_rows,
        "duplicate_ids_skipped": len(duplicates),
        "duplicate_examples": duplicates[:20],
        "link": {"mode": link, "used": dict(linker.used)},
        "seconds": round(time.perf_counter() - t0, 3),
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_text_atomic(
        out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return manifest


# --------------------------------------------------------------------------- Mecari round trip


def _row_language(row: dict[str, Any]) -> str:
    lang = row.get("language")
    return str(lang).strip().lower() if lang else "ja"


def export_text(
    data_dir: str | Path,
    out_path: str | Path,
    *,
    only_kept: bool = False,
    languages: Sequence[str] = ("ja",),
) -> int:
    """Write ``{utterance_id, text_raw, [text_normalized], shard, source}`` per manifest row.

    The file is the input of ``python -m hojo_jp.text.batch jsonl`` (on a Mac) and the index
    of :func:`split_text`. ``only_kept`` skips rows excluded by ``splits/assignments.jsonl``.
    Only rows whose ``language`` is in ``languages`` (default Japanese) and that carry no
    ``text_rendered`` are exported: English / Chinese replay rows are never analysed.
    Returns the number of rows.
    """
    wanted = {str(x).lower() for x in languages}
    root = Path(data_dir)
    excluded: set[str] = set()
    assign = root / "splits" / "assignments.jsonl"
    if only_kept:
        if not assign.is_file():
            raise FileNotFoundError(f"{assign} missing: run postprocess first")
        excluded = {
            r["utterance_id"] for r in _read_jsonl(assign) if r.get("excluded") or not r["split"]
        }

    def rows() -> Iterator[str]:
        for shard in _done_shards(root):
            for row in _read_jsonl(root / "manifest" / f"shard-{shard:05d}.jsonl"):
                if row["utterance_id"] in excluded:
                    continue
                if _row_language(row) not in wanted or row.get("text_rendered") is not None:
                    continue
                out = {"utterance_id": row["utterance_id"], "text_raw": row["text_raw"]}
                if isinstance(row.get("text_normalized"), str):
                    out["text_normalized"] = row["text_normalized"]
                out["shard"] = shard
                out["source"] = row.get("source") or row.get("dataset_id")
                yield _dumps(out)

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_lines_atomic(path, rows())


def split_text(analysed: str | Path, index: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Distribute ``hojo_jp.text.batch`` output into ``out_dir/shard-XXXXX.jsonl``.

    ``index`` is the :func:`export_text` file (gives each utterance's shard). Every shard in
    the index gets a file (empty when none of its texts was analysed), so copying
    ``out_dir`` over ``<data_dir>/text`` replaces the old files completely.
    """
    shard_of: dict[str, int] = {}
    for row in _read_jsonl(Path(index)):
        shard_of[str(row["utterance_id"])] = int(row["shard"])
    per_shard: dict[int, list[str]] = {s: [] for s in sorted(set(shard_of.values()))}
    unknown: list[str] = []
    seen: set[str] = set()
    duplicate = 0
    for row in _read_jsonl(Path(analysed)):
        uid = str(row["utterance_id"])
        if uid in seen:
            duplicate += 1
            continue
        seen.add(uid)
        shard = shard_of.get(uid)
        if shard is None:
            unknown.append(uid)
            continue
        per_shard[shard].append(_dumps(row))
    if unknown:
        raise ValueError(
            f"{len(unknown)} analysed ids are not in the index (another export?), e.g. "
            f"{unknown[:3]}"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for shard, lines in per_shard.items():
        _write_lines_atomic(out / f"shard-{shard:05d}.jsonl", lines)
    return {
        "shards": len(per_shard),
        "analysed": len(seen),
        "index": len(shard_of),
        "missing": len(shard_of) - len(seen),
        "duplicate_lines": duplicate,
    }


# --------------------------------------------------------------------------- check


def check(data_dir: str | Path) -> dict[str, Any]:
    """Counts a training run depends on: rows, latents, embeddings, analysis, splits."""
    root = Path(data_dir)
    done = _done_shards(root)
    latent_keys: set[str] = set()
    speaker_keys: set[str] = set()
    for store, keys in (("latents", latent_keys), ("speaker", speaker_keys)):
        for idx in (root / store).glob("shard-*.idx"):
            with idx.open(encoding="utf-8") as fh:
                keys.update(line.split("\t", 1)[0] for line in fh if line.endswith("\n"))
    analysed: set[str] = set()
    for p in (root / "text").glob("shard-*.jsonl"):
        analysed.update(r["utterance_id"] for r in _read_jsonl(p) if r.get("analysis"))
    by_language: dict[str, Counter[str]] = {}
    assign_path = root / "splits" / "assignments.jsonl"
    assign = (
        {r["utterance_id"]: r for r in _read_jsonl(assign_path)} if assign_path.is_file() else {}
    )
    by_source: dict[str, Counter[str]] = {}
    total = Counter[str]()
    for shard in done:
        for row in _read_jsonl(root / "manifest" / f"shard-{shard:05d}.jsonl"):
            uid = row["utterance_id"]
            c = by_source.setdefault(str(row.get("source") or row.get("dataset_id")), Counter())
            lc = by_language.setdefault(_row_language(row), Counter())
            rendered = row.get("text_rendered") is not None and bool(row.get("frontend_id"))
            has_text = uid in analysed or rendered
            for counter in (c, total, lc):
                counter["rows"] += 1
                counter["latent"] += uid in latent_keys
                counter["speaker"] += uid in speaker_keys
                counter["analysis"] += uid in analysed
                counter["text_rendered"] += rendered
                a = assign.get(uid)
                if a is None:
                    counter["split:none"] += 1
                elif a.get("excluded"):
                    counter[f"excluded:{a['excluded']}"] += 1
                else:
                    counter[f"split:{a.get('split')}"] += 1
                    if has_text:
                        counter[f"usable:{a.get('split')}"] += 1
    return {
        "data_dir": str(root),
        "shards": len(done),
        "postprocessed": bool(assign),
        "total": dict(sorted(total.items())),
        "by_source": {k: dict(sorted(v.items())) for k, v in sorted(by_source.items())},
        "by_language": {k: dict(sorted(v.items())) for k, v in sorted(by_language.items())},
    }


# --------------------------------------------------------------------------- CLI


def _parse_kv(values: Sequence[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"{what}: expected KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def _parse_pin(spec: str) -> dict[str, Any]:
    """``SOURCE[:FIELD=V1,V2]=SPLIT`` (``jsut=test``, ``gol:game_id=g1,g2=test``)."""
    head, sep, split = spec.rpartition("=")
    if not sep or not head or not split:
        raise ValueError(f"--pin: expected SOURCE[:FIELD=V1,V2]=SPLIT, got {spec!r}")
    source, colon, cond = head.partition(":")
    rule: dict[str, Any] = {"source": source, "split": split}
    if colon:
        field, eq, values = cond.partition("=")
        if not eq or not field or not values:
            raise ValueError(f"--pin: bad condition {cond!r}")
        rule.update(field=field, values=values.split(","))
    return rule


def _load_settings(path: str) -> dict[str, Any]:
    text = Path(path).read_text("utf-8")
    if path.endswith((".yaml", ".yml")):
        import yaml

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: settings must be a mapping")
    return dict(data.get("postprocess", data))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m hojo_jp.data.merge",
        description="Merge pipeline outputs into one training data_dir (docs/datasets/merge.md)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge", help="merge finished shards of several outputs")
    m.add_argument("out")
    m.add_argument(
        "--input", action="append", required=True, help="[SOURCE=]DIR (repeat; order kept)"
    )
    m.add_argument("--link", choices=LINK_MODES, default="auto")
    m.add_argument("--duplicate-ids", choices=DUPLICATE_MODES, default="error")
    m.add_argument("--force", action="store_true", help="replace an existing merged output")

    pp = sub.add_parser("postprocess", help="dedup, voice clusters and split (splits/)")
    pp.add_argument("data_dir")
    pp.add_argument("--settings", help="YAML/JSON (a 'postprocess' key or the mapping itself)")
    pp.add_argument("--ratios", help="train=0.98,val=0.01,test=0.01")
    pp.add_argument("--seed", type=int)
    pp.add_argument("--group-by", action="append", default=[], help="SOURCE=FIELD (repeat)")
    pp.add_argument("--pin", action="append", default=[], help="SOURCE[:FIELD=V1,V2]=SPLIT")

    e = sub.add_parser("export-text", help="texts for the Mecari analysis on a Mac")
    e.add_argument("data_dir")
    e.add_argument("--out", required=True)
    e.add_argument("--only-kept", action="store_true", help="skip rows excluded by splits/")

    s = sub.add_parser("split-text", help="hojo_jp.text.batch output -> text/shard-*.jsonl")
    s.add_argument("analysed")
    s.add_argument("--index", required=True, help="the export-text file")
    s.add_argument("--out-dir", required=True)

    c = sub.add_parser("check", help="row / latent / analysis / split counts")
    c.add_argument("data_dir")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "merge":
            result: Any = merge(
                args.out,
                [parse_input(i) for i in args.input],
                link=args.link,
                duplicate_ids=args.duplicate_ids,
                force=args.force,
            )
            result = {k: v for k, v in result.items() if k not in ("shard_map",)}
        elif args.cmd == "postprocess":
            from hojo_jp.data.pipeline.postprocess import postprocess

            settings = (
                _load_settings(args.settings)
                if args.settings
                else json.loads(json.dumps(DEFAULT_POSTPROCESS))
            )
            if args.ratios:
                settings["ratios"] = {
                    k: float(v) for k, v in _parse_kv(args.ratios.split(","), "--ratios").items()
                }
            if args.seed is not None:
                settings["seed"] = args.seed
            if args.group_by:
                settings["group_by"] = {
                    **(settings.get("group_by") or {}),
                    **_parse_kv(args.group_by, "--group-by"),
                }
            if args.pin:
                settings["pin"] = [*(settings.get("pin") or []), *map(_parse_pin, args.pin)]
            result = postprocess(args.data_dir, settings)["summary"]
        elif args.cmd == "export-text":
            result = {"rows": export_text(args.data_dir, args.out, only_kept=args.only_kept)}
        elif args.cmd == "split-text":
            result = split_text(args.analysed, args.index, args.out_dir)
        else:
            result = check(args.data_dir)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
