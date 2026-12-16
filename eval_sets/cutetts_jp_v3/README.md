# cutetts_jp_v3 — CuteTTS-jp の v3 評価 set（622 文）と比べるための置き場

**このディレクトリにはテキストを置かない。** 取得・構築の手順と、元ファイルが見つかったときの
差し替え方だけを書く。

## 何か

CuteTTS-jp（https://github.com/ayutaz/CuteTTS-jp ）が CER を報告している評価 set
`data/eval/eval_set_v3.json`。`scripts/build_eval_set.py` を次の引数で実行して作られた。

```
--in-domain-count 600 --scan-limit 4000000 --seed 20260903
--train-manifest data/manifests/all_clustered.jsonl
```

| subset | 件数 | 中身 | Hojo の category |
|---|---|---|---|
| in_domain | 600 | gol-dataset の台詞（1 話者 1 文、学習 manifest に無い発話） | normal |
| out_of_domain | 12 | 数字・日付・単位・固有名詞の固定文 | number |
| phonetic | 10 | 促音・撥音・長音・無声化の固定文 | phonetic |

合計 622 文。id は `f"{subset}-{index:03d}"`（例 `in_domain-042`）で、CuteTTS-jp の評価結果の行キー
`(subset, index)`（0 始まり）と対応する。

## 手元に置けない理由

- v3 のファイルは CuteTTS-jp の git にも Hugging Face にもこの Mac にも無い。
- in_domain の 600 文は gol-dataset（midralab/gol-dataset）由来で、gol-dataset にはライセンス記載が無い。
  テキストも再配布しない。
- 作り直すには gol の `metadata.tsv`（約 740 万行）と CuteTTS-jp の学習 manifest
  （`all_clustered.jsonl`）が要る。学習 manifest は公開されていないので、**作り直しても v3 と同じ 600 文になる保証は無い**。

固定 22 文（Apache-2.0）だけは `eval_sets/cutetts_jp_fixed/` に読み付きで置いてある。

## 3 つの経路

置き場所はリポジトリ直下の `data/`（`.gitignore` 済み）。

```
data/raw/gol/metadata.tsv                   # gol-dataset のメタデータ
data/manifests/all_clustered.jsonl          # CuteTTS-jp の学習 manifest（入手できた場合）
data/eval/eval_set_v3.json                  # CuteTTS-jp の元ファイル（入手できた場合）
data/eval/asr_floor/items.json + *.wav      # measure_asr_floor.py --build の標本
```

### 1. 元ファイルを変換する（最優先。見つかったらこれで差し替える）

```bash
.venv/bin/python -m hojo_jp.eval.sets.cutetts convert data/eval/eval_set_v3.json \
    --out data/eval/cutetts_jp_v3.json
```

`convert_cutetts_eval_json(path)` は `meta.source_sha256` に元ファイルの sha256、`meta.source_version` /
`source_seed` に元の version / seed を残す。in_domain は `speaker`（gol の話者 hash）と
`meta.utterance_id` / `meta.duration` を持つ。固定文には `cutetts_jp_fixed` と同じ読みが付く。

### 2. 同じアルゴリズムで作り直す

```bash
.venv/bin/python -m hojo_jp.eval.sets.cutetts rebuild \
    --gol-metadata data/raw/gol/metadata.tsv \
    --train-manifest data/manifests/all_clustered.jsonl \
    --out data/eval/cutetts_jp_v3_rebuild.json \
    --cutetts-json-out data/eval/eval_set_v3_rebuild.json   # CuteTTS-jp 形式でも書く
```

`build_cutetts_v3(gol_metadata_tsv, train_manifest_jsonl | None, *, count=600, seed=20260903,
scan_limit=4_000_000)` は `build_eval_set.py::pick_in_domain` の忠実な移植
（ヘッダ 1 行を飛ばして先頭 `scan_limit` 行、列不足・学習 id・総称ラベル話者・16〜40 字外・句読点のみ・
markup・主人公名変数・語彙的内容なし・正規化テキストが学習と一致・duration 不正を除外 →
`sha256(f"{seed}:{utterance_id}")` 順 → 1 話者 1 文）。フィルタは `hojo_jp/eval/sets/cutetts_rules.py`
（CuteTTS-jp の `text_rules.py` から移植、Apache-2.0）。CuteTTS-jp の元コードと 3 万行の合成 TSV で
選ばれる行が完全一致することを確認した。

- `--train-manifest` を省くと除外なしで作る。このとき `meta.matches_cutetts_v3 = false` と、
  `meta.note_ja` に「CuteTTS-jp の eval_set_v3.json とは一致しない」と書かれる。
- 学習 manifest があっても、gol の metadata.tsv と manifest が CuteTTS-jp のものと同一なときだけ一致する。
  `meta.gol_metadata_sha256` / `meta.train_manifest_sha256` で入力を固定する。
- 注意: `build_eval_set.py` は payload の `"version"` を 2 と書く（v3 でも 2）。`--cutetts-json-out` も同じ。

### 3. ASR の誤り床（人間の実音声 40 + 40 文）

```bash
.venv/bin/python -m hojo_jp.eval.sets.cutetts asr-floor data/eval/asr_floor/items.json \
    --audio-prefix data/eval/asr_floor --out data/eval/cutetts_jp_asr_floor.json
```

`convert_asr_floor_items(path)` は `measure_asr_floor.py --build` の `items.json` を変換する。
group plain → category normal、digit → number（subset は group のまま）、id は group 内の通し番号
`plain-000` / `digit-000`、`target_audio` は `{audio_prefix}/{wav}`。元の行番号は `meta.row_index`。

## 期待する件数と元ファイルの sha256

| ファイル | 件数 | 元ファイル sha256 | 変換後 content_sha256 |
|---|---|---|---|
| eval_set_v3.json（CuteTTS-jp） | 622（600 + 12 + 10） | 未入手（分かったら記入） | 未入手 |
| asr_floor/items.json | 80（plain 40 + digit 40。数字入りの候補が足りないと減る） | 未入手 | 未入手 |
| 作り直し（学習 manifest あり） | 622 | — | 未作成 |

元ファイルが見つかったら、`convert` を実行して上の表に sha256 を書き、評価はそのファイルを
`load_eval_set(..., expected_sha256=...)` で固定して使う。
