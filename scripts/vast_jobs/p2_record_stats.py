"""前処理の records を集計する（落とした理由、DNSMOS OVRL の分布）。

.venv/bin/python scripts/vast_jobs/p2_record_stats.py /workspace/data/p2/gol-m0
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main(root: str) -> None:
    reasons: Counter[str] = Counter()
    ovrl: list[float] = []
    for path in sorted(Path(root).glob("**/records/*.jsonl")):
        for line in path.open(encoding="utf-8"):
            rec = json.loads(line)
            reasons["accepted" if rec.get("accepted") else str(rec.get("reason"))] += 1
            value = (rec.get("metrics") or {}).get("quality.dnsmos_ovrl")
            if value is not None:
                ovrl.append(float(value))
    total = sum(reasons.values())
    print(json.dumps({"total": total, "reasons": reasons.most_common()}, ensure_ascii=False))
    if ovrl:
        ovrl.sort()
        qs = {
            f"p{q}": round(ovrl[int(q / 100 * (len(ovrl) - 1))], 3) for q in (5, 10, 25, 50, 75, 90)
        }
        below = {t: round(sum(v < t for v in ovrl) / len(ovrl), 3) for t in (1.8, 2.0, 2.2, 2.5)}
        print(json.dumps({"dnsmos_ovrl_n": len(ovrl), "quantiles": qs, "share_below": below}))


if __name__ == "__main__":
    main(sys.argv[1])
