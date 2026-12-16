"""目安の ASR / CER (mlx-whisper, Mac 専用)。厳密な評価ではない。

metrics.jsonl (run_smoke.py の出力) を読み、各 wav を
  1) 言語自動判定ありで書き起こし (detected_lang を記録 = 中国語読みの検出用)
  2) 期待言語を指定して書き起こし (CER 用)
し、asr.jsonl に追記する。

CER:
  cer_orth : 句読点・空白を除いた表記どうしの CER。日本語は常に漢字かな混じり文 (ja_mix*) を参照とする。
  cer_kana : 日本語のみ。参照と ASR 出力の両方を pykakasi でカタカナ読みに変換して比較 (表記揺れを吸収)。
  en は単語単位の WER も出す。
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import jiwer
import mlx_whisper

PUNCT = re.compile(r"[\s、。，．,.!?！？「」『』・:：;；\"'“”‘’\-ー―…]")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return PUNCT.sub("", text)


def norm_keep_choon(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\s、。，．,.!?！？「」『』・:：;；\"'“”‘’…]", "", text)


_kks = None


def to_kana(text: str) -> str:
    global _kks
    if _kks is None:
        import pykakasi

        _kks = pykakasi.kakasi()
    kana = "".join(item["kana"] for item in _kks.convert(text))
    return norm_keep_choon(kana)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics", nargs="+")
    p.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    p.add_argument("--sentences", required=True)
    args = p.parse_args()
    sentences = json.loads(Path(args.sentences).read_text(encoding="utf-8"))
    mixed_ref = {s["group"]: s["text"] for s in sentences if s.get("script") == "mixed"}

    for mpath in args.metrics:
        mpath = Path(mpath)
        out = mpath.with_name("asr.jsonl")
        with open(out, "w", encoding="utf-8") as fh:
            for line in mpath.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                auto = mlx_whisper.transcribe(
                    row["wav"], path_or_hf_repo=args.model, condition_on_previous_text=False
                )
                forced = mlx_whisper.transcribe(
                    row["wav"],
                    path_or_hf_repo=args.model,
                    language=row["lang"],
                    condition_on_previous_text=False,
                )
                hyp = forced["text"].strip()
                ref = mixed_ref[row["group"]] if row["lang"] == "ja" else row["text"]
                res = {
                    k: row[k]
                    for k in (
                        "backend",
                        "device",
                        "diffusion_steps",
                        "ref",
                        "id",
                        "lang",
                        "script",
                        "audio_seconds",
                        "stop_reason",
                        "wav",
                    )
                }
                res.update(
                    ref_text=ref,
                    detected_lang=auto.get("language"),
                    auto_text=auto["text"].strip(),
                    hyp=hyp,
                    cer_orth=jiwer.cer(norm(ref), norm(hyp)) if norm(hyp) else 1.0,
                )
                if row["lang"] == "en":

                    def en(t):
                        return " ".join(re.sub(r"[^a-z0-9: ]", " ", t.lower()).split())

                    res["wer"] = jiwer.wer(en(ref), en(hyp))
                if row["lang"] == "ja":
                    rk, hk = to_kana(ref), to_kana(hyp)
                    res.update(ref_kana=rk, hyp_kana=hk, cer_kana=jiwer.cer(rk, hk) if hk else 1.0)
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    f"{row['ref']}__{row['id']}: lang={res['detected_lang']} "
                    f"cer={res['cer_orth']:.3f} kana={res.get('cer_kana', float('nan')):.3f} "
                    f"| {hyp}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
