"""run_smoke.py / asr_cer.py の出力を Markdown 表に集計する。

usage: python scripts/smoke/summarize.py <out_dir>...
"""

import json
import statistics as st
import sys
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


print(
    "| run | ref | 群 | n | RTF 平均 | 初回PCM ms 平均 | 停止ヘッドで停止 | 言語判定 (ja/zh/en) | CER 表記 | CER 読み(かな) | WER |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for d in sys.argv[1:]:
    d = Path(d)
    metrics = {(m["ref"], m["id"]): m for m in load(d / "metrics.jsonl")}
    asr = load(d / "asr.jsonl") if (d / "asr.jsonl").is_file() else []
    asr_by = {(a["ref"], a["id"]): a for a in asr}
    groups = {}
    for (ref, sid), m in metrics.items():
        key = (ref, m["lang"] if m["lang"] != "ja" else f"ja_{m['script']}")
        groups.setdefault(key, []).append((m, asr_by.get((ref, sid))))
    for (ref, g), items in sorted(groups.items()):
        ms = [m for m, _ in items]
        as_ = [a for _, a in items if a]
        langs = [a["detected_lang"] for a in as_]
        lang_s = "/".join(str(langs.count(x)) for x in ("ja", "zh", "en")) if as_ else "-"
        fp = [m.get("first_pcm_seconds") for m in ms]
        fp_s = f"{mean([x * 1000 for x in fp if x is not None]):.1f}" if any(fp) else "-"
        stopped = sum(m["stop_reason"].startswith("stop_at") for m in ms)
        cer_o = f"{mean([a['cer_orth'] for a in as_]):.3f}" if as_ else "-"
        cer_k = (
            f"{mean([a.get('cer_kana') for a in as_]):.3f}" if as_ and g.startswith("ja") else "-"
        )
        wer = f"{mean([a.get('wer') for a in as_]):.3f}" if as_ and g == "en" else "-"
        print(
            f"| {d.name} | {ref} | {g} | {len(ms)} | {mean([m['rtf'] for m in ms]):.3f} | {fp_s} | "
            f"{stopped}/{len(ms)} | {lang_s} | {cer_o} | {cer_k} | {wer} |"
        )
