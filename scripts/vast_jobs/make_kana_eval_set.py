"""評価セットのモデル入力（synth_text）を、検証済みの片仮名読み（reading）にした派生セットを作る。採点は元の text で行う。

学習前ベースラインで「片仮名入力なら読めるか」を測るために使う（EXP-001 の B 条件）。
使い方: python scripts/vast_jobs/make_kana_eval_set.py <元のセット.json> <出力.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(src: str, dst: str) -> None:
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    # text stays the scored sentence; the model reads synth_text (hojo_jp.eval EvalItem)
    items = [
        dict(
            it,
            synth_text=it["reading"],
            meta=dict(it.get("meta") or {}, frontend_id="kana_reading"),
        )
        for it in data["items"]
        if it.get("reading")
    ]
    data.update(
        name=f"{data['name']}_kana",
        description=f"{data.get('description', '')} (model input synth_text = the verified katakana reading)",
        items=items,
        n_items=len(items),
        content_sha256=None,
    )
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} items -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
