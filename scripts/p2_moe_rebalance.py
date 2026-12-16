"""moe（p2_ingest_source.sh の出力）の残りのキャラクターを、応援の台に分け直す（Mac で実行）。

    .venv/bin/python scripts/p2_moe_rebalance.py --main 66217716 \
        --helpers 111 222:p2gol0:0 333:p2-corpora [--margin 3]

応援の台は "<id>[:<待つ tmux セッション,...>[:<gol の台番号>]]"。待つセッションが終わってから、
gol の台番号があれば取得に失敗したゲームを取り直し（p2_moe_helper.sh）、そのあと moe を取り込む。

1. 元の台のジョブを止め、ワーカーごとの処理済みの位置（p2_moe_progress.py）を測る。
2. 元の台の割り当てを「処理済みの位置 + margin」までに切り詰めて再開する（出力 shard は先頭から
   同じ順で作られるので、完了済みの shard はそのまま飛ばされる）。
3. 残りのキャラクターを応援の台に均等に配り、それぞれ /workspace/data/p2/moe-h<k> に別の出力として
   取り込む（同じキャラクターが 2 か所に入らない）。統合（hojo_jp.data.merge）では source=moe になる。
応援の台は、前のジョブ（gol など）が終わっていることを確かめてから渡すこと。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VAST = [sys.executable, "-m", "tools.vast"]
CONFIG = "configs/data/p2_moe_plus.yaml"
MAIN_OUT = "/workspace/data/p2/moe"


def vast(*args: str, check: bool = True) -> str:
    proc = subprocess.run([*VAST, *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise SystemExit(f"tools.vast {' '.join(args[:3])} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def stop_job(instance: str, session: str) -> None:
    script = (
        f"tmux kill-session -t {session} 2>/dev/null; sleep 1; "
        "pkill -f hojo_jp[.]data[.]pipeline; sleep 3; pgrep -fc hojo_jp[.]data[.]pipeline || true"
    )
    vast("exec", "--timeout", "120", instance, "--", "bash", "-c", f"'{script}'", check=False)


def put_partition(instance: str, remote_dir: str, part: dict) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "partition.json"
        path.write_text(json.dumps(part, ensure_ascii=False, indent=1) + "\n", "utf-8")
        vast("exec", "--timeout", "60", instance, "--", "mkdir", "-p", remote_dir)
        vast("relay", f"local:{path}", f"{instance}:{remote_dir}")


def start(instance: str, session: str, out: str) -> None:
    vast(
        "run",
        "--session",
        session,
        instance,
        "--",
        "env",
        f"CONFIG={CONFIG}",
        f"OUT={out}",
        "WORKERS=3",
        "bash",
        "scripts/vast_jobs/p2_ingest_source.sh",
    )


def start_helper(instance: str, session: str, out: str, wait: str, gol_index: str) -> None:
    env = [f"OUT={out}", f"CONFIG={CONFIG}", f"WAIT_SESSIONS={wait.replace(',', ' ')}"]
    if gol_index:
        env += [f"GOL_INDEX={gol_index}", "GOL_MACHINES=6"]
    vast(
        "run",
        "--session",
        session,
        instance,
        "--",
        "env",
        *env,
        "bash",
        "scripts/vast_jobs/p2_moe_helper.sh",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--main-session", default="p2-moeplus")
    ap.add_argument("--helpers", nargs="+", required=True)
    ap.add_argument("--margin", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run:
        stop_job(args.main, args.main_session)
    out = vast(
        "exec",
        "--timeout",
        "300",
        args.main,
        "--",
        ".venv/bin/python",
        "scripts/vast_jobs/p2_moe_progress.py",
        MAIN_OUT,
    )
    state = json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])
    keep: list[list[str]] = []
    rest: list[str] = []
    for w, group in zip(state["workers"], state["shards"], strict=True):
        cut = min(len(group), w["last_done_index"] + 1 + args.margin)
        keep.append(group[:cut])
        rest.extend(group[cut:])
    n_help = len(args.helpers)
    per_helper = [rest[k::n_help] for k in range(n_help)]
    print(
        json.dumps(
            {
                "main_keep": [len(g) for g in keep],
                "rest": len(rest),
                "per_helper": [len(p) for p in per_helper],
            }
        )
    )
    if args.dry_run:
        return
    put_partition(args.main, MAIN_OUT, {"workers": len(keep), "shards": keep, "config": CONFIG})
    start(args.main, args.main_session, MAIN_OUT)
    for k, (spec, names) in enumerate(zip(args.helpers, per_helper, strict=True)):
        if not names:
            continue
        instance, wait, gol_index = (spec.split(":") + ["", ""])[:3]
        hout = f"/workspace/data/p2/moe-h{k}"
        groups = [names[j::3] for j in range(min(3, len(names)))]
        vast("sync", instance)
        put_partition(instance, hout, {"workers": len(groups), "shards": groups, "config": CONFIG})
        start_helper(instance, f"p2-moe-h{k}", hout, wait, gol_index)
        print(f"helper {k}: {instance} -> {hout} ({len(names)} characters)")


if __name__ == "__main__":
    main()
