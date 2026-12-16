"""評価セットの入力文を、検証済みの片仮名読み（reading）に置き換えた派生セットを作る。

学習前ベースラインで「片仮名入力なら読めるか」を測るために使う（EXP-001 の B 条件）。
使い方: python scripts/vast_jobs/make_kana_eval_set.py <元のセット.json> <出力.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(src: str, dst: str) -> None:
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    items = [dict(it, text=it["reading"], original_text=it["text"]) for it in data["items"] if it.get("reading")]
    data.update(
        name=f"{data['name']}_kana",
        description=f"{data.get('description', '')} (text replaced by the verified katakana reading)",
        items=items,
        n_items=len(items),
        content_sha256=None,
    )
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} items -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
