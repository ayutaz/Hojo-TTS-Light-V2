# cutetts_jp_fixed — CuteTTS-jp の固定 22 文（読み付き）

CuteTTS-jp の評価 set（v1〜v3 共通）に入っている固定文。`cutetts_jp_v3` を手元で作れない／
元ファイルが無いときでも、この 22 文だけは CuteTTS-jp と**同じ文・同じ id** で比べられる。

| ファイル | 件数 | content_sha256 |
|---|---|---|
| `cutetts_jp_fixed.json` | 22（out_of_domain 12 + phonetic 10） | `2e258b1db4c3581526a7bfccfeb5d8ecae3277acad27eb7b2ea65318561ff8df` |

- id は `out_of_domain-000`〜`out_of_domain-011`、`phonetic-000`〜`phonetic-009`。
  CuteTTS-jp の評価結果の行キー `(subset, index)`（0 始まり）とそのまま対応する
  （`convert_cutetts_eval_json` で v3 を変換したときの id と同じ。テストで一致を確認している）。
- category: out_of_domain → `number`（固有名詞を含む文もあるが、CuteTTS-jp は subset 単位で集計するので
  subset を保持している）、phonetic → `phonetic`。
- PHONETIC はもとは 12 文で、ロシア語 `ессь` と英語 `father` は CuteTTS-jp 自身のフィルタ
  （かな・漢字を含まない文を除く）で落ちる。ここでも除いて 10 文。

## 読み

全件に人手で確かめた読みを付けた。表記は発音形カタカナ（は→ワ、を→オ、へ→エ）、句読点なし、
長音は「ー」（pyopenjtalk の `g2p(kana=True)` と同じ流儀）。揺れのある語は `meta.alternatives` に
**文全体**の別読みを持たせた（零三 ゼロサン/レーサン、七 ナナ/シチ、関心事 カンシンジ/カンシンゴト、
ざあざあ ザーザー/ザアザア）。

照合結果: pyopenjtalk-plus とは 22/22 一致。pymecari（`prons` モデル, models-20261212）とは 20/22 一致で、
食い違いは「零三」（レーサン。別読みに採用）と「九分九厘」（キューブキューリン。慣用句なのでクブクリンが正しいと判断）。

## 再生成

```bash
.venv/bin/python -m hojo_jp.eval.sets.cutetts fixed --out eval_sets/cutetts_jp_fixed/cutetts_jp_fixed.json
```

文と読みは `hojo_jp/eval/sets/cutetts.py`（`_ood(...)` / `_phon(...)`）にある。

## ライセンスと帰属

Apache-2.0。文は CuteTTS-jp（Copyright 2026 ayutaz, https://github.com/ayutaz/CuteTTS-jp ,
`scripts/build_eval_set.py` の `OUT_OF_DOMAIN` / `PHONETIC`）からの引用。読みは本リポジトリで付けたもの
（Apache-2.0）。
