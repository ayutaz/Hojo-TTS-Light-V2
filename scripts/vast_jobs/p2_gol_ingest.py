"""Phase 2: ingest gol games on one Vast machine (driver of scripts/vast_jobs/p2_ingest_gol.sh).

Subcommands (run from the repository root):

* ``plan``     build the deterministic ingest plan from gol ``metadata.tsv`` (downloaded
               at the pinned revision when missing) and the tar sizes of the repo.
* ``fetch``    download this machine's tars in plan order, a few games ahead, build the
               offset index, mark them ready, and delete tars of finished games.
* ``work``     one GPU worker: loads the stages once, then for each game waits for its
               tars and runs the pipeline on it, appending to the same output_dir
               (``shard_id_base`` = the game's range; shards ``id % W == k``).
* ``status``   one progress line (games, input hours, accepted hours, ETA, disk).
* ``finalize`` ``stats/summary.json`` over all shards and ``stats/machine.json``.

Resume: shard done markers (pipeline) skip finished shards; per-worker game markers
``games/<game>.w<k>of<W>.done.json`` skip finished games; the fetcher skips games that all
workers finished and re-downloads (``hf_hub_download`` resumes) the rest.

The plan comes from gol metadata, so it stays out of git (``data/`` or the instance).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hojo_jp.data.sources.accounting import IncompleteShardError  # noqa: E402
from hojo_jp.data.sources.gol import (  # noqa: E402
    GOL_REPO,
    build_ingest_plan,
    local_gol_source,
    machine_games,
    read_metadata_groups,
)

GB = 1e9


# --------------------------------------------------------------------------- layout


class Layout:
    """Where markers, tars and outputs of one machine live."""

    def __init__(self, out: Path | str, tar_root: Path | str, num_workers: int) -> None:
        self.out = Path(out)
        self.tar_root = Path(tar_root)
        self.num_workers = int(num_workers)
        self.games_dir = self.out / "games"
        self.index_dir = self.out / "gol-index"

    def tar_dir(self, game: str) -> Path:
        return self.tar_root / game

    def ready(self, game: str) -> Path:
        return self.games_dir / f"{game}.ready.json"

    def failed(self, game: str) -> Path:
        return self.games_dir / f"{game}.failed.json"

    def worker_done(self, game: str, worker: int) -> Path:
        return self.games_dir / f"{game}.w{worker}of{self.num_workers}.done.json"

    def complete(self, game: str) -> bool:
        return all(self.worker_done(game, k).is_file() for k in range(self.num_workers))

    def tar_bytes_on_disk(self) -> int:
        if not self.tar_root.is_dir():
            return 0
        return sum(p.stat().st_size for p in self.tar_root.rglob("*") if p.is_file())


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8")
    os.replace(tmp, path)


def load_plan(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text("utf-8"))


# --------------------------------------------------------------------------- plan


def tar_sizes_from_hub(revision: str) -> dict[str, int]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_tree(GOL_REPO, repo_type="dataset", revision=revision)
    return {
        f.path: int(f.size)
        for f in files
        if f.path.endswith(".tar") and "/" not in f.path and getattr(f, "size", None)
    }


def cmd_plan(args: argparse.Namespace) -> int:
    meta = Path(args.metadata)
    if not meta.is_file():
        from huggingface_hub import hf_hub_download

        meta.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            GOL_REPO,
            "metadata.tsv",
            repo_type="dataset",
            revision=args.revision,
            local_dir=str(meta.parent),
        )
    if args.tar_sizes and Path(args.tar_sizes).is_file():
        sizes = {str(k): int(v) for k, v in json.loads(Path(args.tar_sizes).read_text()).items()}
    else:
        sizes = tar_sizes_from_hub(args.revision)
        if args.tar_sizes:
            write_json(Path(args.tar_sizes), sizes)
    t0 = time.time()
    groups = read_metadata_groups(meta)
    plan = build_ingest_plan(
        groups,
        sizes,
        num_machines=args.num_machines,
        target_input_hours=args.target_input_hours,
        min_speaker_seconds=args.min_speaker_hours * 3600,
        max_seconds_per_speaker=args.max_hours_per_speaker * 3600,
        many_games_min=args.many_games_min,
        seed=args.seed,
        num_heldout=args.num_heldout,
        shard_size=args.shard_size,
        shard_stride=args.shard_stride,
        revision=args.revision,
    )
    write_json(Path(args.out), plan)
    print(json.dumps(plan_report(plan), ensure_ascii=False, indent=1))
    print(f"plan {plan['plan_id']} -> {args.out} ({time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


def plan_report(plan: Mapping[str, Any], sec_per_input_hour: float = 32.0) -> dict[str, Any]:
    """Short summary of a plan, with a processing-time estimate per machine."""
    machines = [
        {
            **m,
            "games": len(m["games"]),
            "est_process_hours": round(m["selected_hours"] * sec_per_input_hour / 3600, 2),
        }
        for m in plan["machines"]
    ]
    return {
        "plan_id": plan["plan_id"],
        "revision": plan["revision"],
        "totals": {
            k: v
            for k, v in plan["totals"].items()
            if k not in ("games_without_tar", "tars_without_metadata")
        },
        "games_without_tar": len(plan["totals"]["games_without_tar"]),
        "tars_without_metadata": plan["totals"]["tars_without_metadata"],
        "heldout": plan["heldout"],
        "machines": machines,
    }


# --------------------------------------------------------------------------- fetch


def download_game(game: Mapping[str, Any], layout: Layout, revision: str | None) -> None:
    """Download all tars of ``game`` into its own directory and check their sizes."""
    from huggingface_hub import hf_hub_download

    target = layout.tar_dir(game["game_id"])
    target.mkdir(parents=True, exist_ok=True)
    for tar in game["tars"]:
        hf_hub_download(
            GOL_REPO, tar, repo_type="dataset", revision=revision, local_dir=str(target)
        )
    got = sum((target / t).stat().st_size for t in game["tars"])
    if got != game["tar_bytes"]:
        raise OSError(f"{game['game_id']}: downloaded {got} bytes, plan says {game['tar_bytes']}")


def build_index(game: Mapping[str, Any], layout: Layout) -> dict[str, Any]:
    """Offset index of the local tars (about 2 s per tar), shared by all workers."""
    src = local_gol_source(layout.tar_dir(game["game_id"]), layout.index_dir)
    indexes = src.index(game["game_id"])
    return {
        "members": sum(len(i.members) for i in indexes),
        "index_rows": sum(len(i.entries) for i in indexes),
    }


def cleanup_finished(games: Iterable[Mapping[str, Any]], layout: Layout) -> list[str]:
    """Delete the tar directories of games every worker finished (or that failed)."""
    removed = []
    for g in games:
        gid = g["game_id"]
        d = layout.tar_dir(gid)
        if d.exists() and (layout.complete(gid) or layout.failed(gid).is_file()):
            shutil.rmtree(d, ignore_errors=True)
            removed.append(gid)
    return removed


def held_games(games: Iterable[Mapping[str, Any]], layout: Layout) -> list[Mapping[str, Any]]:
    """Games whose tars are on disk and still needed by a worker."""
    return [
        g
        for g in games
        if layout.ready(g["game_id"]).is_file()
        and layout.tar_dir(g["game_id"]).is_dir()
        and not layout.complete(g["game_id"])
        and not layout.failed(g["game_id"]).is_file()
    ]


def room_for(
    game: Mapping[str, Any],
    held: list[Mapping[str, Any]],
    in_flight: list[Mapping[str, Any]],
    *,
    prefetch: int,
    max_tar_bytes: float,
    free_bytes: float,
    min_free_bytes: float,
) -> bool:
    """May ``game`` start downloading now?

    ``held``: ready games not finished yet (one is being processed), ``in_flight``:
    downloads running. At most ``prefetch`` games wait besides the one being processed,
    their tars (plan sizes) stay under ``max_tar_bytes``, and the disk keeps
    ``min_free_bytes`` after every running download completes. With nothing on disk a
    game may always start (so one huge tar cannot block the run).
    """
    pending = list(held) + list(in_flight)
    if not pending:
        return True
    if len(pending) > prefetch:
        return False
    if sum(g["tar_bytes"] for g in pending) + game["tar_bytes"] > max_tar_bytes:
        return False
    need = game["tar_bytes"] + sum(g["tar_bytes"] for g in in_flight)
    return free_bytes - need >= min_free_bytes


def fetch_one(game: Mapping[str, Any], layout: Layout, revision: str | None, retries: int) -> bool:
    """Download + index one game with retries; mark it ready or failed."""
    gid = game["game_id"]
    error = None
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            download_game(game, layout, revision)
            info = build_index(game, layout)
        except Exception as exc:  # network / disk; retried, then the game is skipped
            error = f"{type(exc).__name__}: {exc}"
            print(f"fetch {gid} attempt {attempt} failed: {error}", flush=True)
            time.sleep(min(60, 5 * attempt))
            continue
        sec = time.time() - t0
        rec = {
            "game": gid,
            "tar_bytes": game["tar_bytes"],
            "seconds": round(sec, 1),
            "mb_per_s": round(game["tar_bytes"] / 1e6 / max(sec, 1e-6), 1),
            **info,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        write_json(layout.ready(gid), rec)
        log = layout.out / "logs" / "fetch.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"fetched {gid}: {game['tar_bytes'] / GB:.1f} GB in {sec:.0f} s", flush=True)
        return True
    write_json(layout.failed(gid), {"game": gid, "error": error})
    shutil.rmtree(layout.tar_dir(gid), ignore_errors=True)
    return False


def cmd_fetch(args: argparse.Namespace) -> int:
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    plan = load_plan(args.plan)
    layout = Layout(args.out, args.tar_root, args.num_workers)
    layout.tar_root.mkdir(parents=True, exist_ok=True)
    layout.games_dir.mkdir(parents=True, exist_ok=True)
    (layout.out / "logs").mkdir(parents=True, exist_ok=True)
    games = machine_games(plan, args.machine_index)
    cleanup_finished(games, layout)
    todo = deque(
        g
        for g in games
        if not layout.complete(g["game_id"])
        and not layout.failed(g["game_id"]).is_file()
        and not (layout.ready(g["game_id"]).is_file() and layout.tar_dir(g["game_id"]).is_dir())
    )
    running: dict[Future[bool], Mapping[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        while todo or running:
            while (
                todo
                and len(running) < args.parallel
                and room_for(
                    todo[0],
                    held_games(games, layout),
                    list(running.values()),
                    prefetch=args.prefetch,
                    max_tar_bytes=args.max_tar_gb * GB,
                    free_bytes=shutil.disk_usage(layout.tar_root).free,
                    min_free_bytes=args.min_free_gb * GB,
                )
            ):
                game = todo.popleft()
                running[
                    pool.submit(fetch_one, game, layout, plan.get("revision"), args.retries)
                ] = game
            done, _ = wait(list(running), timeout=args.poll, return_when=FIRST_COMPLETED)
            for fut in done:
                running.pop(fut)
                fut.result()
            cleanup_finished(games, layout)
    # Keep deleting finished tars until every game is done (the job script stops us).
    while not all(
        layout.complete(g["game_id"]) or layout.failed(g["game_id"]).is_file() for g in games
    ):
        cleanup_finished(games, layout)
        time.sleep(args.poll)
    cleanup_finished(games, layout)
    return 0


# --------------------------------------------------------------------------- work


def _tag_shard(utts: Iterable[Any], game: str) -> Iterator[Any]:
    for utt in utts:
        utt.meta.setdefault("source_shard", game)
        yield utt


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_ready(layout: Layout, game: str, poll: float, fetch_alive: Any = None) -> bool:
    """Block until the game's tars are ready (True) or the fetch gave up on it (False)."""
    while True:
        if layout.failed(game).is_file():
            return False
        if layout.ready(game).is_file():
            return True
        if fetch_alive is not None and not fetch_alive():
            raise RuntimeError(f"fetcher stopped before {game} was ready")
        time.sleep(poll)


def ingest_config(plan: Mapping[str, Any], raw: Mapping[str, Any]) -> dict[str, Any]:
    """The config recorded in the manifest: the plan's selection instead of local paths."""
    source = {
        "kind": "source",
        "target": "hojo_jp.data.sources.gol:local_gol_source",
        "kwargs": {"selection": plan["selection"]},
        "plan_id": plan["plan_id"],
        "revision": plan.get("revision"),
    }
    return {**dict(raw), "source": source}


def cmd_work(args: argparse.Namespace) -> int:
    from hojo_jp.data.pipeline import runtime
    from hojo_jp.data.pipeline.config import config_sha256, load_config
    from hojo_jp.data.pipeline.runner import build_stages, code_version, run

    plan = load_plan(args.plan)
    layout = Layout(args.out, args.tar_root, args.num_workers)
    cfg, raw = load_config(args.config)
    cfg.output_dir = str(layout.out)
    raw = ingest_config(plan, {**raw, "output_dir": str(layout.out)})
    sha = config_sha256(raw)
    code = code_version(REPO)
    runtime.configure_threads(args.num_threads or "auto", num_workers=args.num_workers)
    runtime.configure_cuda_memory(args.cuda_memory_fraction)
    stages = build_stages(cfg)
    stride = int(plan["params"]["shard_stride"])
    games = machine_games(plan, args.machine_index)
    accounting = (cfg.source.get("kwargs") or {}).get("accounting")
    fetch_alive = None if args.fetch_pid is None else (lambda: pid_alive(args.fetch_pid))
    common = dict(
        stages=stages,
        raw_config=raw,
        config_sha256=sha,
        code=code,
        num_workers=args.num_workers,
        worker_index=args.worker_index,
    )
    for n, game in enumerate(games, 1):
        gid = game["game_id"]
        marker = layout.worker_done(gid, args.worker_index)
        if marker.is_file():
            continue
        if not wait_ready(layout, gid, args.poll, fetch_alive):
            print(f"worker {args.worker_index}: skip {gid} (download failed)", flush=True)
            continue
        t0 = time.time()
        src = local_gol_source(
            layout.tar_dir(gid),
            layout.index_dir,
            selection=plan["selection"],
            accounting=accounting,
        )
        error = None
        try:
            run(
                cfg,
                source=_tag_shard(src.iter_utterances(shard=gid), gid),
                shard_id_base=int(game["shard_base"]),
                max_shards=stride,
                close_stages=False,
                write_manifest=False,
                **common,
            )
        except IncompleteShardError as exc:
            # Too many selected members missing from the tar. Shards already written stay;
            # the gap is recorded and the run goes on (time first; finalize lists it).
            error = f"{type(exc).__name__}: {exc}"
            print(f"worker {args.worker_index}: {gid}: {error}", flush=True)
        report = src.reports.get(gid)
        write_json(
            marker,
            {
                "game": gid,
                "worker": args.worker_index,
                "seconds": round(time.time() - t0, 1),
                "planned_selected_seconds": game["selected_seconds"],
                "accounting": None if report is None else report.to_dict(),
                "error": error,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
        print(f"worker {args.worker_index}: game {n}/{len(games)} {gid} done", flush=True)
    # Close the stages and write manifest.json once (serialised over the workers).
    lock = layout.out / ".manifest.lock"
    with lock.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        run(cfg, source=[], write_manifest=True, close_stages=True, **common)
    return 0


# --------------------------------------------------------------------------- status


def shard_stats(out: Path) -> list[dict[str, Any]]:
    stats = []
    for p in sorted((out / "shards").glob("shard-*.done.json")):
        try:
            stats.append(json.loads(p.read_text("utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return stats


def status(plan: Mapping[str, Any], layout: Layout, machine: int) -> dict[str, Any]:
    games = machine_games(plan, machine)
    ids = [g["game_id"] for g in games]
    stats = shard_stats(layout.out)
    in_sec = sum(float(s.get("input_sec", 0.0)) for s in stats)
    acc_sec = sum(float(s.get("accepted_sec", 0.0)) for s in stats)
    planned = sum(float(g["selected_seconds"]) for g in games)
    start = layout.out / "logs" / "start_time"
    elapsed = time.time() - float(start.read_text()) if start.is_file() else None
    remaining = None
    if elapsed and in_sec > 0:
        remaining = elapsed * max(0.0, planned - in_sec) / in_sec
    on_disk = layout.tar_bytes_on_disk()
    free = shutil.disk_usage(layout.out if layout.out.exists() else "/").free
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": machine,
        "games_total": len(ids),
        "games_done": sum(layout.complete(g) for g in ids),
        "games_failed": sum(layout.failed(g).is_file() for g in ids),
        "games_ready": sum(
            layout.ready(g).is_file() and not layout.complete(g) and layout.tar_dir(g).is_dir()
            for g in ids
        ),
        "shards_done": len(stats),
        "input_hours": round(in_sec / 3600, 3),
        "planned_input_hours": round(planned / 3600, 3),
        "accepted_hours": round(acc_sec / 3600, 3),
        "accepted_rate": round(acc_sec / in_sec, 4) if in_sec else None,
        "elapsed_sec": None if elapsed is None else round(elapsed),
        "eta_sec": None if remaining is None else round(remaining),
        "tar_on_disk_gb": round(on_disk / GB, 2),
        "disk_free_gb": round(free / GB, 1),
    }


def format_status(s: Mapping[str, Any]) -> str:
    rate = "-" if s["accepted_rate"] is None else f"{s['accepted_rate']:.1%}"
    return (
        f"progress m{s['machine']}: games {s['games_done']}/{s['games_total']} done "
        f"({s['games_failed']} failed, {s['games_ready']} on disk), "
        f"input {s['input_hours']:.1f}/{s['planned_input_hours']:.1f} h, "
        f"accepted {s['accepted_hours']:.1f} h ({rate}), elapsed {s['elapsed_sec']} s, "
        f"eta {s['eta_sec']} s, tars {s['tar_on_disk_gb']:.1f} GB, free {s['disk_free_gb']:.0f} GB"
    )


def cmd_status(args: argparse.Namespace) -> int:
    plan = load_plan(args.plan)
    layout = Layout(args.out, args.tar_root, args.num_workers)
    s = status(plan, layout, args.machine_index)
    log = layout.out / "logs" / "progress.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(s) + "\n")
    print(format_status(s), flush=True)
    return 0


# --------------------------------------------------------------------------- finalize


def cmd_finalize(args: argparse.Namespace) -> int:
    from hojo_jp.data.pipeline.cli import format_summary
    from hojo_jp.data.pipeline.config import STAGE_ORDER, load_config
    from hojo_jp.data.pipeline.runner import summarize

    plan = load_plan(args.plan)
    layout = Layout(args.out, args.tar_root, args.num_workers)
    cfg, _ = load_config(args.config)
    stats = shard_stats(layout.out)
    summary = summarize(stats, [s for s in STAGE_ORDER if cfg.stage_enabled(s)])
    write_json(layout.out / "stats" / "summary.json", summary)
    stride = int(plan["params"]["shard_stride"])
    per_game: dict[str, dict[str, float]] = {}
    by_base = {int(g["shard_base"]) // stride: g["game_id"] for g in plan["games"]}
    for st in stats:
        gid = by_base.get(int(st["shard"]) // stride, "?")
        row = per_game.setdefault(gid, {"input_sec": 0.0, "accepted_sec": 0.0, "shards": 0})
        row["input_sec"] += float(st["input_sec"])
        row["accepted_sec"] += float(st["accepted_sec"])
        row["shards"] += 1
    warnings = []
    for p in sorted(layout.games_dir.glob("*.done.json")):
        marker = json.loads(p.read_text("utf-8"))
        acc = marker.get("accounting") or {}
        err = marker.get("error")
        if err or (acc and (not acc.get("ok", True) or acc.get("warnings"))):
            warnings.append(
                {
                    "marker": p.name,
                    "warnings": acc.get("warnings"),
                    "ok": acc.get("ok"),
                    "error": err,
                }
            )
    s = status(plan, layout, args.machine_index)
    machine = {
        "plan_id": plan["plan_id"],
        "status": s,
        "failed_games": [
            json.loads(p.read_text("utf-8")) for p in sorted(layout.games_dir.glob("*.failed.json"))
        ],
        "per_game": per_game,
        "accounting_warnings": warnings,
        "summary": {k: v for k, v in summary.items() if k != "stages"},
    }
    write_json(layout.out / "stats" / "machine.json", machine)
    print(format_summary(summary))
    print(format_status(s))
    return 0


# --------------------------------------------------------------------------- cli


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--plan", required=True)
        sp.add_argument("--out", required=True, help="output_dir of this machine")
        sp.add_argument("--tar-root", required=True)
        sp.add_argument("--machine-index", type=int, required=True)
        sp.add_argument("--num-workers", type=int, default=3, help="GPU worker processes")
        sp.add_argument("--poll", type=float, default=5.0)

    sp = sub.add_parser("plan")
    sp.add_argument("--metadata", required=True, help="metadata.tsv (downloaded when missing)")
    sp.add_argument("--tar-sizes", help="JSON {tar: bytes}; fetched from the Hub when missing")
    sp.add_argument("--revision", required=True, help="gol-dataset commit (pin it)")
    sp.add_argument("--out", required=True)
    sp.add_argument("--num-machines", type=int, required=True)
    sp.add_argument("--target-input-hours", type=float, default=590.0)
    sp.add_argument("--min-speaker-hours", type=float, default=0.5)
    sp.add_argument("--max-hours-per-speaker", type=float, default=0.25)
    sp.add_argument("--many-games-min", type=int, default=10)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--num-heldout", type=int, default=5)
    sp.add_argument("--shard-size", type=int, default=500)
    sp.add_argument("--shard-stride", type=int, default=100)
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("fetch")
    common(sp)
    sp.add_argument(
        "--prefetch", type=int, default=3, help="games on disk besides the one in progress"
    )
    sp.add_argument("--parallel", type=int, default=2, help="games downloaded at once")
    sp.add_argument("--max-tar-gb", type=float, default=120.0)
    sp.add_argument("--min-free-gb", type=float, default=20.0)
    sp.add_argument("--retries", type=int, default=3)
    sp.set_defaults(func=cmd_fetch)

    sp = sub.add_parser("work")
    common(sp)
    sp.add_argument("--config", required=True)
    sp.add_argument("--worker-index", type=int, required=True)
    sp.add_argument("--fetch-pid", type=int, help="fail instead of waiting if it exits")
    sp.add_argument("--num-threads")
    sp.add_argument("--cuda-memory-fraction", type=float)
    sp.set_defaults(func=cmd_work)

    sp = sub.add_parser("status")
    common(sp)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("finalize")
    common(sp)
    sp.add_argument("--config", required=True)
    sp.set_defaults(func=cmd_finalize)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
