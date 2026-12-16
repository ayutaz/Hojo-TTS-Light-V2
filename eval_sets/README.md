# eval_sets — 評価セット（テキストとメタのみ）

音声はここに置かない。ライセンス上テキストも置けないセットは、取得・構築スクリプトと README だけを置く。
マニフェストはすべて `hojo_jp.eval.manifest.save_eval_set` / `save_reference_set` で書かれ、
`content_sha256` で固定されている（`load_eval_set(path, expected_sha256=...)` で改ざんを検出できる）。
構築ロジックは `hojo_jp/eval/sets/` にある。

| ディレクトリ | 中身 | 件数 | content_sha256 | ライセンス |
|---|---|---|---|---|
| `cutetts_jp_fixed/` | CuteTTS-jp の固定文（out_of_domain 12 + phonetic 10）、読み付き | 22 | `2e258b1db4c3581526a7bfccfeb5d8ecae3277acad27eb7b2ea65318561ff8df` | Apache-2.0（帰属表示あり） |
| `cutetts_jp_v3/` | CuteTTS-jp v3（622 文）の変換・作り直し・ASR 床の手順のみ | 622（期待値） | 未入手 | gol 由来のため置かない |
| `hojo_ja_cat_v1/` | 自作のカテゴリ別 6 × 20 文、読み付き | 120 | `2e97ae7466072c538cccea0b63bb340d9c14665e43e43725351bbc085ce8d5f6` | CC0-1.0 |
| `jvs_unseen_v1/` | JVS の未学習話者の参照音声の選び方（`build.py`） | 60 本（20 話者 × 3）期待値 | JVS 未入手のため未生成 | JVS: 音声の再配布不可 |
| `jsut_basic5000/` | JSUT basic5000 と jsut-label の人手かなの取得（`fetch.py`） | 5000 | 出力は `data/eval/jsut_basic5000.json`（リポジトリ外） | CC-BY-SA 4.0 ほか。置かない |

読みの表記はどのセットも同じ: 発音形カタカナ（は→ワ、を→オ、へ→エ）、句読点なし、長音は「ー」
（pyopenjtalk の `g2p(kana=True)` と同じ流儀）。揺れのある読みは `meta.alternatives` に文全体の別読みで持つ。
