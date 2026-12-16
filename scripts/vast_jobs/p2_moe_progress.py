"""p2_ingest_source.sh の出力について、ワーカーごとに処理済みの shard（ソース側の単位）の位置を出す。

    .venv/bin/python scripts/vast_jobs/p2_moe_progress.py /workspace/data/p2/moe

出力（JSON 1 行）: {"workers": [{"n": 158, "last_done_index": 41}, ...], "shards": [[...], ...]}
last_done_index は、完了した出力 shard（done マーカーのある records）に現れたソース shard
（moe ならキャラクター）のうち、ワーカーの割り当て順で最も後ろの位置。無ければ -1。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def source_shard_of(utterance_id: str) -> str:
    # moe:<character>:<index>
    parts = utterance_id.split(":")
    return parts[1] if len(parts) >= 3 else ""


def main(out: str) -> None:
    root = Path(out)
    part = json.loads((root / "partition.json").read_text("utf-8"))
    workers = []
    for i, group in enumerate(part["shards"]):
        order = {name: k for k, name in enumerate(group)}
        last = -1
        wdir = root / f"w{i}"
        for done in sorted((wdir / "shards").glob("shard-*.done.json")):
            rec = wdir / "records" / (done.name.replace(".done.json", ".jsonl"))
            if not rec.exists():
                continue
            for line in rec.open(encoding="utf-8"):
                uid = json.loads(line).get("utterance_id", "")
                last = max(last, order.get(source_shard_of(uid), -1))
        workers.append({"n": len(group), "last_done_index": last})
    print(json.dumps({"workers": workers, "shards": part["shards"]}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
