# HF に上げる前の staging と安全確認

- 作成: 2026-12-18
- 道具: `scripts/deploy/make_hf_upload.py`（テストは `tests/deploy/`）
- 関係する文書: [publish-checklist.md](publish-checklist.md)（何を上げるか・何を決めるか）、[export.md](export.md)（書き出しの中身）、[hf/](hf/)（HF に置くカード・ライセンス。印の一覧は [hf/PLACEHOLDERS.md](hf/PLACEHOLDERS.md)）

この道具は、`python -m hojo_jp.export package` の書き出しから「上げてよいファイル」だけを別のディレクトリ（staging）に集めて、安全確認をする。**アップロードはしない**。HF にもほかの外部にも書き込まず、ネットワークにも触れない。公開は publish-checklist.md 7 章の承認を得てから、別の手順で行う。

## 1. 使い方

```bash
.venv/bin/python scripts/deploy/make_hf_upload.py \
  --export ~/hojo-vast-runs/<run>/export/nj4_stop_step15000 \
  --out <staging ディレクトリ> \
  --card docs/deployment/hf/README.md \
  --extra docs/deployment/hf/LICENSE.md \
  --extra docs/deployment/hf/LICENSE-APACHE-2.0.txt \
  --extra docs/deployment/hf/NOTICE.md \
  --git-commit <学習に使った commit の sha> \
  --drop cuda/locenc \
  --report <staging の外の JSON>
```

| 引数 | 意味 |
|---|---|
| `--export` | 書き出しのディレクトリ。読むだけで、書き換えない |
| `--out` | staging。無いか空であること（上書きしない）。`--export` の中には置けない |
| `--card` | `README.md` にする md。書き出しの `README.md`（上流のカードのコピー）は使わない。公開するカードは `docs/deployment/hf/README.md` |
| `--extra` | staging の直下に同じ名前で置くファイル。複数回指定できる。拡張子は `.md`・`.txt` だけ（`EXTRA_ALLOWED_EXTS`）。書き出しから来る名前（`README.md`・`config.json` など）と隠しファイルは使えない。同じ名前を 2 回渡すとエラー。書き出しに同名のファイルがあれば、そちらは上げずに `--extra` を置く（報告の `excluded` に `replaced_by_extra`）。`docs/deployment/hf/PLACEHOLDERS.md` は渡さない |
| `--git-commit` | `hojo_jp_export.json` の `training.git_commit` が `null` のときに入れる sha。すでに値があれば書き換えない（違えば警告） |
| `--drop` | 上げない相対パス。ファイルかディレクトリ。複数回指定できる。当たるファイルが無いとエラー（打ち間違いを防ぐ） |
| `--copy` | ハードリンクでなくコピーする（ディスクを書き出しと同じだけ使う） |
| `--report` | 結果の JSON。`--out` の中には置けない。省略すると標準出力 |
| `--check-only DIR` | 既存の staging を確かめ直すだけ（手で触ったあとなど） |

終了コード: 0 は全部通った、1 は安全確認のどれかに失敗、2 は入力の誤り（staging を作れない）。

### 1.1 ディスクの使い方

- 1 MiB 以上のファイル（重みと ONNX）はハードリンクで置く。ディスクはほとんど使わない。ハードリンクを張れない（別のボリュームなど）ときは止まる。自動ではコピーしない。
- ハードリンクなので、**staging の中の重みをその場で書き換えないこと**（元の書き出しも変わる）。1 MiB 未満のファイルはコピーで置く。`README.md` と `hojo_jp_export.json` は新しく書く。
- 使い終わった staging は `rm -rf` で消してよい（元の書き出しは残る）。

## 2. 何を上げるか（publish-checklist.md 4 章）

| 対象 | 扱い |
|---|---|
| `README.md` | `--card` で置き換える |
| `LICENSE.md`、`LICENSE-APACHE-2.0.txt`、`NOTICE.md` | `--extra` で直下に置く（書き出しには無い） |
| `config.json`、`export_meta.json` | そのまま（中身を変えない。3 節） |
| `hojo_jp_export.json` | 整えて書き直す（4 節） |
| `.gitattributes` | そのまま |
| `tokenizer/`（`.json`・`.model`） | そのまま |
| `cuda/llm/`、`cuda/dit/`、`cuda/locenc/`（`.safetensors`） | そのまま。`cuda/locenc` は推論で使わないので、`--drop cuda/locenc` で外せる（3 節） |
| `cuda/audio_vae/`、`cuda/speaker_encoder/`（`.json`・`.safetensors`） | そのまま |
| `onnx/`（`.json`・`.onnx`） | そのまま |
| `.cache/` | **必ず除く**（HF のダウンロードの lock と metadata） |
| 上の一覧に無いもの | 除く。除いたファイルと理由（`cache`・`dropped`・`not_allowlisted`・`not_allowlisted_ext`・`hidden`・`symlink`）は報告の `excluded` に出る |

一覧は許可するものを並べる形（allowlist）にしている。書き出しに知らないファイルが増えても、黙って上がることはない。

## 3. `config.json`・`export_meta.json` と上流のローダ

`config.json` の `export.publisher: hojoai`・`export.source: HojoAI Guidance-Step`、`export_meta.json` の `publisher: hojoai`・`model: Hojo-TTS-Light-V2` は、公式の配布物と誤解されうる（publish-checklist.md 4 章）。この道具は既定では書き換えない。上流のローダ（2026-12-18 に `model/`・`onnx/`・`infer.py` を読んで確かめた）は次のとおりである。

| ローダ | 読むフィールド |
|---|---|
| `model/hf_load.py::load_model_from_hf`（`infer.py` と `onnx/infer.py` が使う） | `variant`（`distill` でなければエラー）、`inference_defaults.cfg_strength`（蒸留の guidance。既定 2.0、0〜`cfg_strength_max` でなければエラー）。`is_hf_model_dir` は `config.json`・`cuda/llm`・`cuda/dit`・`cuda/llm/online_adapters.safetensors`・`cuda/audio_vae/model.safetensors` の存在だけを見る |
| `model/tts/core/modeling.py` | `architecture`（`lm_config`、`lm_keep_num_hidden_layers`、`extended_vocab_size`、`diff_dit_*` など） |
| `model/runtime.py::load_runtime` | `model_type`（`hojo`）、`variant`（`base`/`distill`）、`architecture`、`processor`、`sample_rate`。ただし `weights/tts/` の別の構成用で、HF パッケージの経路では使わない |
| `onnx/cpu/sessions/runtime.py` | `onnx/*.json`（グラフごとのメタ情報）だけ |

- `export` ブロック（`publisher`・`source`・`architecture`・`split_weights`・`dtypes`）と `export_meta.json` は、上流のどのローダも読まない。書き換えても、消しても、上流の推論には響かない。
- `variant`、`inference_defaults`、`architecture`、`processor`、`model_type` は変えてはいけない。
- `cuda/locenc/` は `load_model_from_hf` が読まない（llm・dit・online_adapters だけをまとめる）。`--drop cuda/locenc` にしても `is_hf_model_dir` は真のまま（J4 で確かめた）。ただし `config.json` の `export.split_weights.locenc` と `export_meta.json` の `locenc_*` は残る（読まれないので害はないが、記載とファイルが食い違う）。
- `hojo_jp.export` は `export_meta.json` を base として読み、テンソルの数を更新する。公開物を base にして書き出し直すことは想定していないが、`publisher` を書き換えても動く。

## 4. `hojo_jp_export.json` の整え方

| 変更 | 内容 |
|---|---|
| 作業機のパスの匿名化 | すべての文字列について、`/workspace` → `<workspace>`、`/root` → `<home>`、`/Users/<名前>` と `/home/<名前>` → `<home>`、`/private/tmp`・`/private/var`・`/var/folders` 以下 → `<tmp>`、`/mnt` → `<mnt>` に置き換える。J4 では `base.path` と `extra.state` |
| `files` | 作り直す。staging にある全ファイル（`hojo_jp_export.json` 自身を除く）の sha256 と大きさを、staging の実ファイルから計算する。`.cache/`・除いたファイルのエントリーは消える。`README.md` の sha はカードのものになる |
| `onnx.files` | 除いた ONNX のファイルを外す |
| `training.git_commit` | `null` なら `--git-commit` の値を入れる |
| `staging` | 新しく足す。道具の名前、作った時刻、`--drop` の一覧、除いたファイルの数 |

変更点は報告の `export_json_changes` に出る（元の値を含むので、報告は staging の外に置き、上げない）。

## 5. 安全確認の一覧

失敗が 1 つでもあれば終了コード 1。報告の `checks` に、確認ごとの `ok` と詳細が出る。

| 確認（`name`） | 失敗とするもの | checklist |
|---|---|---|
| `export_integrity` | そのままコピーしたファイルの sha256 が、書き出し時の `hojo_jp_export.json` の `files` と違う（Vast からの転送で壊れた、など） | — |
| `forbidden_files` | 音声（`.wav`・`.flac`・`.mp3`・`.ogg`・`.m4a`・`.opus`・`.aac`・`.mp4`）、`.npy`・`.npz`・`.pt`・`.pth`・`.ckpt`・`.pkl`、パスの途中に `latents/`・`speaker/`・`manifest/`・`.cache/`、名前が `step-` で始まるもの、`.env`・`.env.*`、`.gitattributes` 以外の隠しファイル、シンボリックリンク、空の staging | 3-1、3-2、3-5、3-6、3-7 |
| `secrets` | 全ファイル（重み・ONNX も含めて全バイト）に、`hf_` ＋英数字 30 字以上、`AKIA` ＋大文字英数字 16 字、`-----BEGIN` がある。報告には種類と位置だけを書き、文字列そのものは書かない | 3-6 |
| `absolute_paths` | テキスト系（`.json`・`.md`・`.txt`・`.yaml`・`.yml`・`.gitattributes`）に `/workspace/`・`/root/`・`/Users/`・`/home/`・`/mnt/`・`/private/tmp/`・`/private/var/`・`/var/folders/`・`C:\Users\` がある。重み・ONNX のバイト列に `/workspace/`・`/root/`・`/Users/`・`/home/` がある | 3-6、3-8 |
| `emails` | テキスト系にメールアドレスらしき文字列がある | 3-6 |
| `gitattributes_lfs` | `.gitattributes` が無い、`*.safetensors` か `*.onnx` の LFS 指定が無い、10 MB を超えるのに LFS の対象でないファイルがある | 4 章 |
| `export_json_files` | `hojo_jp_export.json` の `files` と staging の実ファイルが食い違う（足りない・余分・sha256・大きさ） | 3-8 |
| `card_placeholders` | staging の直下の `.md`・`.txt`（`README.md` と `--extra` のもの）に `{{` がある。埋め忘れの印（`{{NJ4_JA_CER_CHUNK40}}` など）とみなす。行番号と印の名前を出す。`tokenizer/` などの下の JSON は見ない（chat template が `{{` を正当に含む） | 6 章 |
| `required_files` | 上流のローダが要るファイル（`README.md`、`config.json`、`tokenizer/tokenizer.model`、`cuda/llm` の 2 つ、`cuda/dit`、`cuda/audio_vae`、`cuda/speaker_encoder`）が無い | — |

警告（失敗にはしない。報告の `warnings`）:

- `training.git_commit` が `null` のまま、または `--git-commit` と違う。
- カードに下書きの印（`license_name: tbd`、`下書き`、`要確認`）が残っている。`{{` の印と違い、失敗にはしない。

この道具で確かめられないもの（人が確かめる）:

- カードと `hojo_jp_export.json` に、話者・キャラクターの名前や ID が無いこと（3-3）。名前の一覧が無いので、機械では判定しない。
- ライセンス・データの条件（1・2 章）、モデル名とリポジトリ（5 章）、カードの数値（6 章）。
- staging から `infer.py`（CUDA）と `onnx/infer.py`（CPU）で 1 文ずつ合成できること（4 章の末尾）。

## 6. J4 での試行（2026-12-18）

`~/hojo-vast-runs/j2j4/export/j4_stop_step15000/` に対して、カードを `model-card-draft.md`、`--git-commit 0855d31`（試行用の値。実際の J4 の学習の commit ではない）で実行した。J4 は JSUT を含むので公開しない。JSUT 抜きの学び直し（`nj4_stop_step15000`）にそのまま使う。

- 安全確認は全部通った（終了コード 0、約 9 秒）。そのまま置いた 28 ファイルの sha256 は、書き出し時の記録とすべて一致した。重み・ONNX のバイト列にも、パスとトークンらしきものは無かった。
- staging: 30 ファイル、2,409,838,122 バイト（約 2.4 GB）。うち 11 ファイル（重みと ONNX）はハードリンク。`--drop cuda/locenc` では 29 ファイル、2,285,808,384 バイト。
- 除いたもの: `.cache/huggingface/` の 35 ファイルだけ。
- `hojo_jp_export.json` で変えたもの: `base.path`（`/workspace/export/j1_prod_step120000` → `<workspace>/export/j1_prod_step120000`）、`extra.state`（`/workspace/runs/j4_stop/final/step-00015000.pt` → `<workspace>/runs/...`）、`training.git_commit`（`null` → sha）、`files` から `.cache/` の 35 エントリーを除き、`README.md` の sha を更新、`staging` を追加。
- 警告: カードが下書きのまま（`license_name: tbd` など）。

## 6.1 NJ4 のカードでの試行（2026-12-18）

J4 の書き出し（`~/hojo-vast-runs/j2j4/export/j4_stop_step15000/`、NJ4 の書き出しの代わり）に、`--card docs/deployment/hf/README.md` と `--extra` の 3 ファイル、`--drop cuda/locenc` で実行した。

- `docs/deployment/hf/README.md` のまま: **終了コード 1**。失敗は `card_placeholders` だけ（NJ4 の評価の印が 14 行に残っているため）。ほかの確認は全部通り、下書きの警告も無かった。
- 印を仮の値で埋めた写しのカード（scratch に置いた）: 終了コード 0。安全確認は全部通り、警告も無かった。
- staging: 32 ファイル（`--drop cuda/locenc` の 29 ＋ `--extra` の 3）、2,285,842,628 バイト。うち 10 ファイルはハードリンク。除いたものは `.cache/` の 35 ファイルと `cuda/locenc` の 1 ファイル。約 9 秒。
- `--git-commit f5e2f7f` は試行用の値（NJ4 の学習の commit ではない）。staging は確かめた後に消した。

## 7. テスト

```bash
.venv/bin/python -m pytest -q tests/deploy
```

小さな偽の書き出し（本物と同じ構成。`.cache/` と、`/workspace/` を含む `hojo_jp_export.json` を持つ）を tmp に作って確かめる。除外と `--drop`、ハードリンクとコピー、パスの匿名化、`files` の sha の作り直し、元の書き出しが変わらないこと、安全確認の失敗（`config.json` に残した `/workspace/`、トークン・メールアドレス、staging に混ぜた wav・`latents/`・`step-*.pt`・`.env`、LFS の指定漏れ、転送で壊れたファイル）、カードの下書きの警告。`--extra`（直下に置く、CLI、書き出しの同名ファイルの置き換え、許さない拡張子・名前の重なり・無いファイルのエラー）、`{{` の印（カードと `--extra` に残ると失敗、閉じていない `{{` も拾う、埋めたカードは通る、tokenizer の JSON の `{{` は見ない、`--check-only` でも見つける）。
