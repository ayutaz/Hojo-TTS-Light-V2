# 前処理の出力をまとめる（Phase 2）: 統合・後処理・Mecari の往復・台をまたぐ転送

- 作成日: 2026-12-16
- コード: `hojo_jp/data/merge.py`、`hojo_jp/data/pipeline/{postprocess,dedup,split}.py`、`tools/vast/`（`relay`・`exec`）
- スクリプト: `scripts/vast_jobs/p2_merge.sh`（インスタンスで実行）、`scripts/p2_mecari_roundtrip.sh`（Mac で実行）
- テスト: `tests/data/pipeline/test_merge.py`、`test_pipeline_dedup.py`、`test_pipeline_split.py`、`tests/vast/test_relay.py`

## 1. 全体の流れ

```
台 A: gol-m0  台 B: gol-m1 ...  台 C: moe, JA_Emilia_Yodas_266h, jvs, jsut, cv（各 /workspace/data/p2/<名前>）
        │ (1) relay: Mac を経由して tar を流す（ディスクに貯めない）
        ▼
まとめる台 M: /workspace/data/p2/{gol-m0, gol-m1, ..., moe, ...}
        │ (2) p2_merge.sh: merge → postprocess（重複排除・声クラスタ・split）→ export-text
        ▼
M: /workspace/data/p2/merged（学習の data_dir）
        │ (3) p2_mecari_roundtrip.sh（Mac）: テキストだけを Mac へ → Mecari → text/ を M へ戻す
        ▼
学習: data_dir: /workspace/data/p2/merged
```

- 各台の出力は、パイプラインの出力形式（`latents/ speaker/ manifest/ text/ records/ shards/`、後処理前）です。`p2_ingest_source.sh` はワーカーごとに `<OUT>/w0`、`<OUT>/w1` … に書きます。merge は、`shards/` を持たないディレクトリを渡すと、その下の `*/shards/` を持つディレクトリに展開します。
- latent の量は小さく、1,000 時間で約 5.8 GB です（12.5 フレーム/秒 × 64 次元 × float16）。Mac を経由しても転送の時間はかかりません。

## 2. 台をまたぐ転送（`python -m tools.vast relay`）

Vast のインスタンス同士は直接 ssh できません（秘密鍵をインスタンスに置かないため）。そこで Mac が両方に ssh し、`ssh A 'tar c' | ssh B 'tar x'` の形で流します。

```bash
# 台 111 の gol-m1 を、まとめる台 222 の /workspace/data/p2/gol-m1 に置く
python -m tools.vast relay 111:/workspace/data/p2/gol-m1 222:/workspace/data/p2/
python -m tools.vast relay --dry-run 111:/workspace/data/p2/gol-m1 222:/workspace/data/p2/   # 大きさだけ
# 手元とのやり取り（Mecari の往復で使う）
python -m tools.vast relay 222:/workspace/data/p2/merged/mecari/input.jsonl local:data/p2/mecari/222/
python -m tools.vast relay local:data/p2/mecari/222/text 222:/workspace/data/p2/merged
# 短いコマンドを同期で実行する（tmux を使わない。終了コードが返る）
python -m tools.vast exec 222 --timeout 600 -- .venv/bin/python -m hojo_jp.data.merge check /workspace/data/p2/merged
```

- SRC の basename（ディレクトリでもファイルでもよい）を、DST ディレクトリの中に置きます。DST は自動で作ります。同じ名前のファイルは上書きされ、ほかのファイルは残ります。
- 指定の形は `<instance_id>:<path>` か `local:<path>` です。相対パスは、リモートなら `--remote-dir`（既定はリポジトリの場所）から、手元なら cwd から解きます。使える文字は英数字と `_ . / -` だけで、`..` は使えません。local から local への転送は扱いません。
- 送り側がリモートのときは、目印の行より前（Vast の案内文）を捨てます。sync や pull と同じ方式です。既定は無圧縮です（latent はほとんど縮まないため）。`--gzip` で圧縮し、`--exclude` で除外できます。
- label が `hojo-v2-` のインスタンスにしか触りません。台帳には `relay` という event で記録します。費用の集計には入らず、destroy の前の pull 確認の代わりにもなりません。課金の操作はしません。

## 3. 統合と後処理（まとめる台で）

```bash
python -m tools.vast run --session p2merge <id> -- bash scripts/vast_jobs/p2_merge.sh
# 例: 比率を変え、JSUT と JVS を丸ごと test に置く
python -m tools.vast run --session p2merge <id> -- env RATIOS=train=0.98,val=0.01,test=0.01 \
    PINS="jsut=test jvs=test" bash scripts/vast_jobs/p2_merge.sh
```

`p2_merge.sh` は、次の 4 つを順に実行します。

```bash
python -m hojo_jp.data.merge merge /workspace/data/p2/merged \
    --input gol=/workspace/data/p2/gol-m0 --input gol=/workspace/data/p2/gol-m1 \
    --input /workspace/data/p2/moe --input /workspace/data/p2/jsut ...
python -m hojo_jp.data.merge postprocess /workspace/data/p2/merged [--ratios ...] [--pin ...] [--group-by ...] [--settings x.yaml]
python -m hojo_jp.data.merge export-text /workspace/data/p2/merged --out /workspace/data/p2/merged/mecari/input.jsonl
python -m hojo_jp.data.merge check /workspace/data/p2/merged
```

- 入力の指定を省くと、`/workspace/data/p2` の下のディレクトリを全部使います（`merged` と `mecari` は除きます）。`gol-m*` は source を `gol` に揃えます。それ以外は、行の `dataset_id` を source にします。`INPUTS="gol=/path moe=/path"` で明示もできます。

### 3.1 merge がすること

| 対象 | 扱い |
|---|---|
| shard の番号 | 入力の順（同じ入力の中は shard の番号順）に `shard-00000` から振り直します。完了マーカーの無い shard は飛ばし、警告を出します |
| `latents/*.bin`、`speaker/*.bin`、`records/*.jsonl` | **ハードリンク**にします（コピーしません）。後で入力を消しても残ります。ファイルシステムが違う場合、`--link auto` はシンボリックリンクに切り替えます（このときは入力を消さないこと）。`--link copy` でコピーします |
| `*.idx` | 書き直します（小さい）。`.bin` は同じファイルなので、オフセットはそのまま使えます。残す発話だけを載せます |
| `manifest/*.jsonl` | 各行に `source`（入力に付けた名前、無ければ行の `source`、それも無ければ `dataset_id`）、`merge_input`（入力ディレクトリ名）、`orig_shard`、`shard`（新しい番号）を足します |
| `text/*.jsonl` | 入力の text 行のうち、Mecari の `analysis` を持つものだけを入れます。Linux で処理した出力には analysis が無いので、第 4 節の往復で埋めます |
| `shards/*.done.json` | `shard` を新しい番号にし、`merged_from` を足します |
| `latents/meta.json`、`speaker/meta.json` | 全入力で一致していることを確かめます（`vae_checkpoint_sha256`、dtype など）。`preprocessing_version` の違いは警告だけにします |
| `manifest.json` | 形式は `hojo-jp-merged-v1`。入力の一覧（各入力の `dataset_version`、commit）、shard の対応表、source ごとの発話数・時間・話者数を入れます |

- 同じ `utterance_id` が 2 つの入力にあると、既定ではエラーで止まります。同じ gol のゲームを 2 台で処理した、といった事故を見つけるためです。`--duplicate-ids keep-first` にすると、先の入力の方を残します。
- 出力先が既にあると止まります。`--force`（`FORCE=1`）を付けると、管理対象のディレクトリだけを作り直します。**このとき text/ も消えるので、Mecari の往復をやり直してください。**

### 3.2 後処理（`postprocess`）

パイプラインの `--postprocess` と同じ処理を、まとめた全体に対して行います（`docs/datasets/pipeline.md` 第 5 節）。既定の設定は `merge.DEFAULT_POSTPROCESS` です。

```yaml
dedup: {near_text_fields: [text, asr_text, reading]}
voice_threshold: 0.92
split_threshold: 0.92
ratios: {train: 0.98, val: 0.01, test: 0.01}
seed: 0
text_leak_policy: drop_train
group_by: {gol: game_id}
# pin: [{source: jsut, split: test}, {source: gol, field: game_id, values: [G1, G2], split: test}]
```

1. 重複排除（gol と moe の重複を含む。survey §8.1 の方法）
   - 音声の完全一致（`audio_sha256`）。
   - 近い重複: 次のすべてを満たす組です。
     - 文字起こしのどれかが一致する。原文どうし、原文と ASR 文（gol は台本、moe は anime-whisper の書き起こし、両方に同じ kotoba-whisper の `asr_text` がある）、読み（カタカナとひらがなを揃える）。
     - 長さの差が max(0.15 秒, 3%) 以内。
     - 話者埋め込みのコサイン類似度が 0.95 以上。
   - 残す方は品質（DNSMOS）が高い方です。
   - `report.json` の `dedup_cross_source_speakers` に、ソースをまたいで重複した（落とした話者, 残した話者）の組と件数が出ます。moe のキャラクターと gol の話者の対応を確かめるのに使えます。
   - survey の「±10 ms」より緩めてあります。trim の後の長さは、元のエンコードの違いで数十 ms ずれるためです。テキストと声の一致を必須にしているので、誤って落とすことはまれです。
2. 声クラスタ: `voice_cluster_id`（完全連結。参照音声と目的音声の組を作る単位）と `split_group_id`（単連結。split の単位）。閾値は 0.92 です。
3. split の単位（`group_by`）: gol は `game_id` が同じ話者を 1 つの split グループにまとめます。これで評価には**ゲーム単位の held-out** が入ります。声で結ばれた話者（同じ声優が別のゲームで演じたもの）も同じグループに入るので、声の漏れも起きません。
   - 注意: gol では、同じ声優が多くのゲームに出ています。そのため、ゲームが連鎖して 1 つの大きなグループになることがあります。評価の目標時間（既定は全体の 1%）より大きいグループは、必ず train に入ります。`report.json` の `summary.clusters.split_groups_largest_size` と `split_groups_before_group_by` / `group_by_units` で確かめます。偏りが大きいときは、`split_threshold` を上げるか、`group_by` を外します。
4. 固定（`pin`、`--pin SOURCE[:FIELD=V1,V2]=SPLIT`）: 当てはまる発話の split グループを、先にその split に置きます。置いた分も評価の目標時間に数えます。1 つのグループが 2 つの split に固定されるとエラーになります（声やゲームで結ばれているため）。
5. テキストの漏れ: 同じ正規化テキストが train と評価にまたがるときは、train 側を除きます（`drop_train`）。最後に `check_leakage` で、話者グループ・テキスト・音声ハッシュの漏れと、split 間の話者の近さを報告します（`summary.leakage_ok`）。

出力は `splits/assignments.jsonl` と `splits/report.json` です。assignments.jsonl の列は `utterance_id, source, split, excluded, duplicate_of, voice_cluster_id, split_group_id` で、`summary.by_source` に source ごとの残った件数と split の内訳が入ります。

## 4. Mecari の往復（Mac で実行）

Linux では pymecari をビルドできません（clang 16 以上が要る）。そこで、解析に要るテキストだけを Mac に持ってきて解析し、`text/` を戻します。

```bash
export PYMECARI_CACHE_DIR=<モデルのキャッシュ> PYMECARI_OFFLINE=1
bash scripts/p2_mecari_roundtrip.sh <instance_id> /workspace/data/p2/merged
```

| 段階 | 場所 | 内容 |
|---|---|---|
| 1 | インスタンス | `merge export-text` で `mecari/input.jsonl` を書きます（列は `utterance_id, text_raw, [text_normalized], shard, source`。`exec` で同期実行） |
| 2 | Mac | `relay` で `data/p2/mecari/<id>/input.jsonl` に取ります |
| 3 | Mac | `python -m hojo_jp.text.batch jsonl ... --style D --readings` を実行します。中断しても、同じコマンドで続きから再開します。入力が前回と変わったときは、前回の結果を消してやり直します |
| 4 | Mac | `merge split-text` で shard ごとの `text/shard-XXXXX.jsonl` に分けます。index にある全 shard のファイルを作ります（解析できた行が無い shard は空のファイル） |
| 5 | インスタンス | `relay local:.../text <id>:<data_dir>` で `<data_dir>/text/` に上書きします |
| 6 | インスタンス | `merge check` で、`analysis` の付いた行の数を確かめます |

- テキストは非公開データです。Mac 側では `data/p2/mecari/<id>/`（`data/` は git の管理外、権限 700）にだけ置きます。インスタンス側も `mecari/` を 700 にします。
- 解析できなかった文（`empty_text`、`no_lexical_content`、`analysis_failed`、`empty_render`）は `text/` に入りません。学習では `render_failed` として除かれます。内訳は Mac の `analysed.jsonl.failures.jsonl` にあります。
- 速さの目安: CuteTTS-jp の 28.7 万文が 47 秒でした（`docs/architecture/frontend.md` 第 9 節）。後処理をやり直しても、テキストと shard は変わりません。merge をやり直した（`--force`）ときだけ、往復も必要です。

## 5. 学習の data_dir の最終形

```
/workspace/data/p2/merged/
  manifest.json                 hojo-jp-merged-v1（入力・shard の対応・source ごとの集計）
  latents/meta.json             入力と同じ（VAE の sha256 を学習側が照合）
  latents/shard-NNNNN.bin       入力の .bin へのハードリンク
  latents/shard-NNNNN.idx       書き直したもの
  speaker/...                   同上
  manifest/shard-NNNNN.jsonl    行に source, merge_input, orig_shard, shard（新しい番号）
  text/shard-NNNNN.jsonl        Mecari の解析（第 4 節で埋める）
  records/shard-NNNNN.jsonl     入力へのハードリンク（落とした理由の集計用）
  shards/shard-NNNNN.done.json  完了マーカー（merged_from つき）
  splits/assignments.jsonl      split, excluded, voice_cluster_id, split_group_id, source
  splits/report.json
  mecari/input.jsonl            export-text の出力（学習では使わない）
```

- 学習の設定では、`data.kwargs.data_dir: /workspace/data/p2/merged` とします。`load_pipeline_rows` が manifest・text・splits を `utterance_id` で結びます。source ごとの混合比（`source_weights`）のキーは、manifest の `source` 列（`gol`、`moe` など。`check` の `by_source` に出る名前）です。
- 使える行は、`split` が付いていて、`excluded` が無く、`analysis` が付いているものです。`check` の `usable:<split>` がその数です。

## 6. 注意

- ハードリンクは、同じファイルシステムの中でしか張れません。Vast では `/workspace` の下に置けば同じです。シンボリックリンクになった場合（`manifest.json` の `link.used`）は、入力を消さないでください。
- 入力どうしで `latents/meta.json` が食い違う場合（VAE が違うなど）、merge はエラーで止まります。
- まとめたデータ（latent、話者埋め込み、テキスト）は公開しません。HF に退避するときも private repo に限ります（AGENTS.md）。
