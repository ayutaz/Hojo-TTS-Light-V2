# 日本語テキストフロントエンド（hojo_jp.text）

作成: 2026-12-16。調査の根拠は [research/mecari-frontend.md](../research/mecari-frontend.md)。

## 1. 役割と流れ

テキスト → Mecari（`prons_pitch`）で解析 → **解析結果 `Analysis` を JSONL に保存** → `render()` で表記 A〜F を作る。

```text
原文 ──analyze()──> Analysis ──to_json()──> JSONL（前処理で保存）
                        │                         │
                        └──────render()───────────┘──> 表記（学習・推論で同じ関数）
```

- 学習時も推論時も、表記は必ず `render()`（または `render_tagged()`）を通す。表記の規則を変えても、保存した JSONL から作り直せる（Mecari を再実行しなくてよい）。
- `render()` は純関数。pymecari が無くても動く（`hojo_jp/text/kana.py` などは標準ライブラリのみ）。
- pymecari が要るのは `analyze()` / `MecariFrontend` だけ。import は遅延で、無ければ `FrontendUnavailableError`（`ImportError` の子）。

| ファイル | 内容 |
|---|---|
| `hojo_jp/text/symbols.py` | 記号体系の定数（D 案の `'` `/` `|` `#`、文末記号、ポーズ扱いの文字、`RENDER_VERSION`）。**ここが唯一の定義** |
| `hojo_jp/text/kana.py` | 片仮名の正規化、モーラ分割、音素（OpenJTalk 式） |
| `hojo_jp/text/analysis.py` | `Analysis` / `Token` / `PronPart` / `Override` / `FrontendInfo`、アクセント句の計算、JSON/JSONL |
| `hojo_jp/text/render.py` | `render`、`Style`、`RenderOptions`、`frontend_id`、`render_tagged`、`check_frontend_id` |
| `hojo_jp/text/mecari.py` | pymecari の呼び出し、`MecariFrontend`、`analyze`、読み（`readings` モデル）の対応付け |

## 2. 使い方

```python
from hojo_jp.text import MecariFrontend, Override, read_jsonl, render_tagged, write_jsonl

fe = MecariFrontend(readings=False)          # 1 回作って使い回す（読み込み 0.5〜1 s）
a = fe.analyze("今日はいい天気ですね。", utt_id="utt-0001")
write_jsonl("analysis.jsonl", [a])           # 前処理

for a in read_jsonl("analysis.jsonl"):       # 学習のデータローダー
    r = render_tagged(a, "D")
    r.text         # "キョ'ーワ/イ'ー/テ'ンキデスネ。"
    r.frontend_id  # "mecari-prons_pitch-D-r1+<12桁>" — 学習データのメタに保存する
```

推論時は `render_tagged(fe.analyze(text), "D")` の `frontend_id` を、学習時に保存した値と `check_frontend_id(expected, actual)` で照合する（違えば `FrontendMismatchError`）。CuteTTS-jp で起きた「学習と推論で表記が食い違う」問題（[research/cutetts-jp-review.md](../research/cutetts-jp-review.md)）を防ぐため。

## 3. Analysis の保存形式（JSONL、`schema: 1`）

1 行 1 発話。`Analysis.to_json()` / `Analysis.from_json()`、`write_jsonl()` / `read_jsonl()`。

```json
{"schema":1,"id":"utt-0001","text":"今日はいい天気ですね。","normalized_text":"今日はいい天気ですね。",
 "frontend":{"name":"mecari","model":"prons_pitch","release":"models-20261212","sha256":"43c1a804…",
             "binding":"pymecari","binding_version":"0.0.1.dev60+ge0b0e551a","readings_model":null,"readings_sha256":null},
 "tokens":[{"surface":"今日","start":0,"end":2,"semiotic":null,"foreign":false,"reading":null,
            "parts":[{"pron":"きょー","phrase":0,"accent":1}]},
           {"surface":"。","start":10,"end":11,"semiotic":null,"foreign":false,"reading":null,
            "parts":[{"pron":"sil-m","special":true}]}],
 "overrides":[]}
```

- `tokens` は Mecari の短単位。`start`/`end` は原文の文字位置（コードポイント）。
- `parts[].pron` は Mecari の出力そのまま（平仮名、または特殊記号 `sil-s/m/l`・`∅`・`*`）。片仮名への正規化は `render` の時に行うので、正規化の規則を変えても再解析は要らない。
- `parts[].phrase` はアクセント句の番号（文の中で 0 から）。数字のように 1 トークンが複数の句にまたがることがある（`2026` → 3 句）。
- `parts[].accent` はパート内の核の位置（1 始まり、0 = このパート内で下がらない、`null` = アクセント情報なし）。句の核は `Analysis.accent_phrases()` で計算する（pymecari の `accent_phrases` と同じ規則。テストで 19 文が一致することを確認）。
- 読み（表記 B 用）は `MecariFrontend(readings=True)` のときだけ入る（`readings` モデルを追加で読む）。2 つのモデルで区切りが違う所は、文字範囲で対応付け、その範囲の最初のトークンに読みをまとめる。
- 前処理での正規化は最小限: 制御文字・書式文字を空白に置き換えるだけ（1 文字を 1 文字に置き換えるので位置は原文と同じ）。数字・記号・英字の読みは Mecari に任せる。

## 4. 表記 A〜F

| 表記 | 内容 | 「今日はいい天気ですね。」 |
|---|---|---|
| A | 原文 | `今日はいい天気ですね。` |
| B | 読み仮名（片仮名、`readings` モデル） | `キョウハイイテンキデスネ。` |
| C | 発音（片仮名） | `キョーワイーテンキデスネ。` |
| **D** | 発音＋アクセント（推奨） | `キョ'ーワ/イ'ー/テ'ンキデスネ。` |
| E | モーラを空白区切り＋D の記号 | `キョ ' ー ワ / イ ' ー / テ ' ン キ デ ス ネ 。` |
| F | 音素（OpenJTalk 式）＋D の記号 | `ky o ' o w a / i ' i / t e ' N k i d e s u n e 。` |

### 4.1 D 案の記号体系（`hojo_jp/text/symbols.py`）

| 記号 | 意味 |
|---|---|
| `'` | アクセント核の直後（下がる直前の最後の高いモーラの後ろ）。平板は印なし |
| `/` | ポーズの無いアクセント句境界 |
| `|` | 文中のポーズ（`、` や Mecari の `sil-*`）。B・C では `、` |
| `。` `?` `!` | 原文の文末記号（`。．.`→`。`、`？`→`?`、`！`→`!`）。文中の文末記号は `|` の代わりに書き、文の最後の記号は末尾に残す。`？。` は `?` にまとめる |
| `#` | Mecari がアクセントを決められなかった句の末尾（`RenderOptions(unknown_accent="ignore")` で消す）。学習データでは `Analysis.has_unknown_accent` で除くこともできる |

- 記号だけの文、空の文は、B〜F では `""`（A は原文）。英字だけの文は Mecari のかな読み（`Hello world` → `ハローワ'ールド`）。
- `RenderOptions(final_mark="ensure")` は文末記号が無い文に `。` を足す。`"drop"` は文末記号を消す。
- 記号を変えたら `RENDER_VERSION` を上げ、学習データを作り直す（`frontend_id` が変わるので、古い学習データとの混在は照合で検出される）。

### 4.2 片仮名の正規化（`kana.normalize_kana`）

- NFKC（半角片仮名 → 全角）、平仮名 → 片仮名。
- 長音: `ー` はそのまま。仮名の直後の `〜` `~` `-` `−` `‐` `―` `─` は `ー` にする。
- `ヴ` → バ行（`ヴァ`→`バ`、`ヴ`→`ブ`、`ヴュ`→`ビュ`）。Mecari 自身の発音も `ヴァイオリン`→`ばいおりん` なので、overrides も同じ形にそろえる。モーラ数は変わらない。
- `ヲ`→`オ`、`ヰ`→`イ`、`ヱ`→`エ`、`ヵ`→`カ`、`ヶ`→`ケ`、`ヷヸヹヺ`→`バビベボ`。小書き文字（`ァィゥェォャュョッヮ`）は残す。
- それ以外（句読点、英字、数字、特殊記号）は落とす。
- モーラ分割は Mecari と同じ規則（小書き文字は前の仮名と 1 モーラ。ただし前が小書き・`ー`・`ッ`・`ン` のときは別）。

### 4.3 frontend 識別子

`frontend_id(analysis, style, options)` = `"<読める部分>+<SHA256 の先頭 12 桁>"`。ハッシュの対象は、style、`RenderOptions`、`RENDER_VERSION`、symbols の全定数、frontend 名・モデル名・リリース・モデルの SHA256（B では readings モデルも）。A（原文）はモデルに依存しないので frontend の情報を含めない。

## 5. 読みの修正（overrides）

```python
a = fe.analyze("ピアノを弾く", overrides=[Override(surface="弾く", pron="ひく", accent=0)])
# または保存済みの解析に後から足す: a.with_overrides([...])
```

- `surface` はトークン境界で始まり終わる文字列（複数トークンにまたがってよい）。文中のすべての出現を置き換える。境界に合わない場合は `UserWarning` を出して無視する。
- `pron` は平仮名でも片仮名でもよい（Mecari の出力と同じく正規化される）。`accent` は `pron` 内の核の位置（0 = 下がらない、`None` = 不明）。`reading` は表記 B 用（省略時は `pron`）。`phrase_start=False` で前の句に続ける。
- overrides は `Analysis.overrides` に別に保存され、トークン（Mecari の出力）は変えない。`render` の直前に `Analysis.resolved()` で当てる。
- Mecari の誤りの例（今回の 19 文）: 「弾く」→ハジク（正しくはヒク）、「橋の」→平板（正しくは尾高）、固有名詞の連続が 1 句になる。

## 6. テスト

```bash
uv run pytest tests/text -q                                  # pymecari 無し: Mecari のテストは skip
PYMECARI_CACHE_DIR=<モデルのキャッシュ> uv run pytest tests/text -q   # Mecari も実行
```

- `tests/text/fixtures/handmade.json`: 手で作った Analysis（基本文、疑問・感嘆、数字、空、記号のみ、英字のみ、アクセント不明）。
- `tests/text/fixtures/mecari_golden.jsonl` と `mecari_golden_expected.json`: 調査の 15 文＋端の 4 文を Mecari で解析した結果と、その A〜F の出力（スナップショット）。render の回帰は pymecari 無しで確認し、pymecari があるときは「今の Mecari の出力が保存した解析と同じか」（モデルや binding の変化の検出）も確認する。
- 学習経路（JSONL に保存 → 読み込み → render）と推論経路（解析 → そのまま render）が同じ文字列と同じ `frontend_id` を返すことを、フィクスチャと Mecari の両方で確認する。
- テストはモデルをダウンロードしない（`PYMECARI_OFFLINE=1`）。キャッシュにモデルが無ければ skip。CI（`uv pip install -e . --group dev`、jp extra なし）では pymecari が入らないので skip になる。

## 7. Mac でのセットアップ（開発機）

リポジトリの `.venv` に、ローカルの pymecari（ビルド済みの dylib 入り）を editable で入れる。

```bash
PYMECARI_SKIP_NATIVE_BUILD=1 uv pip install --python .venv/bin/python -e /Users/s19447/Desktop/pymecari
export PYMECARI_CACHE_DIR=<models/models-20261212/*.bin.xz を含むディレクトリ> PYMECARI_OFFLINE=1
.venv/bin/python -c "from hojo_jp.text import analyze, render; print(render(analyze('今日はいい天気ですね。'), 'D'))"
```

`uv run` は既定で余分なパッケージを消さないので、この pymecari は `uv run` の後も残る（`uv sync` は消すので、その後は入れ直す）。

## 8. Linux（Vast.ai）で pymecari を使う

`pyproject.toml` の `jp` extra は pymecari を固定コミット（`e0b0e55`）の git から入れる。この方法はソースからのビルドになり、bazelisk と clang が要る（下記）。

### 8.1 Python の版

本プロジェクトは Python 3.10〜3.12 を許すが、pymecari は 3.11 以上が必要。pymecari を入れる venv は 3.11 か 3.12 で作る（`jp` extra は 3.10 では pymecari を入れない）。

```bash
uv venv --python 3.12 .venv
```

### 8.2 入手方法（推奨順）

pymecari は PyPI にも GitHub Releases にも無い（2026-12-16 時点）。wheel にはネイティブライブラリ `libmecari_capi.so` が入るので、Python の版には依存しないがプラットフォームには依存する（タグ `py3-none-<platform>`）。

1. **GitHub Actions の wheel 成果物 `wheel-linux-x86_64`（推奨）**。タグは `manylinux_2_27_x86_64.manylinux_2_28_x86_64`（glibc 2.28 以上。Ubuntu 22.04 / 24.04 は満たす）。成果物は 14 日で消え、公開リポジトリでもダウンロードには GitHub へのログインが要る。サーバーで gh にログインできないときは、手元で落として scp で送る。
2. Mac で作った wheel は使えない（中身が macOS の `.dylib`）。
3. **ソースからビルド**（成果物が期限切れのとき）。

```bash
RUN_ID=$(gh run list -R ayutaz/pymecari --workflow build-wheels.yml --branch main --status success -L 1 --json databaseId --jq '.[0].databaseId')
gh run download "$RUN_ID" -R ayutaz/pymecari -n wheel-linux-x86_64 -D /tmp/pymecari-wheel
uv pip install --python .venv/bin/python /tmp/pymecari-wheel/pymecari-*.whl
```

wheel を長く使うなら、プロジェクトの外（例: 自前のストレージ）に保存しておく。

### 8.3 ソースからのビルド

- **clang が必須で、gcc ではビルドできない**（上流の依存 Gloop が clang 専用）。Bazel のアクションは `PATH` が違うので、`CC` に clang の絶対パスを渡す。
- 資料でビルドが確認されている clang は Xcode clang 17 と AlmaLinux の clang 22.x。apt の clang（22.04 は 14、24.04 は 18）で通るかは**未確認**。
- 初回は ICU・abseil・protobuf などをネットから取得してコンパイルする。ディスク量と時間は**未計測**。
- ここで作る wheel は auditwheel を通さないので `linux_x86_64` タグ。同じサーバーで使う分には問題ない。

```bash
apt-get update && apt-get install -y git curl xz-utils clang lld llvm
curl -fL -o /usr/local/bin/bazelisk https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-amd64
echo "37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1  /usr/local/bin/bazelisk" | sha256sum -c -
chmod +x /usr/local/bin/bazelisk      # 版と SHA256 は pymecari の scripts/ci/install_bazelisk.py の固定値
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
git clone --recursive https://github.com/ayutaz/pymecari.git /opt/pymecari
cd /opt/pymecari && git checkout e0b0e551ab8611eb9be21fe48e73a51355840b31 && git submodule update --init
uv venv --python 3.12 .build-venv && . .build-venv/bin/activate && uv pip install build
export PYMECARI_BAZEL_DISK_CACHE=/root/.cache/pymecari-bazel   # 再ビルドが速くなる
CC="$(command -v clang)" python scripts/build_native.py       # → src/pymecari/_lib/libmecari_capi.so
python -m build --wheel                                         # → dist/pymecari-*.whl
deactivate && cd /path/to/Hojo-TTS-Light-V2
uv pip install --python .venv/bin/python /opt/pymecari/dist/pymecari-*.whl
```

bazelisk と clang を入れた後なら、`uv pip install -e '.[jp]'`（または `uv sync --extra jp`）でも git からビルドされる（同じ手順を pip の中で行う。ログが見にくいので上の手順を推奨）。

### 8.4 モデルの取得とオフライン

モデルは wheel に入っていない。`import pymecari` では通信せず、初回の解析か `download_model()` のときに `https://github.com/google/mecari/releases/download/models-20261212/` から取得し、固定のサイズと SHA256 で検証する（`mecari_prons_pitch.bin.xz` は約 26 MB、`readings` は約 15 MB）。キャッシュは `PYMECARI_CACHE_DIR` > `$XDG_CACHE_HOME/pymecari` > `~/.cache/pymecari`、置き場所は `<cache>/models/models-20261212/<file>`。

```bash
export PYMECARI_CACHE_DIR=/root/.cache/pymecari
.venv/bin/python -c "import pymecari; pymecari.download_model('prons_pitch'); pymecari.download_model('readings')"
# GitHub に出られない場合: 出られるマシンで取得・照合してから送る
curl -LO https://github.com/google/mecari/releases/download/models-20261212/mecari_prons_pitch.bin.xz
curl -LO https://github.com/google/mecari/releases/download/models-20261212/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
mkdir -p "$PYMECARI_CACHE_DIR/models/models-20261212"            # ← ここからサーバー側
scp somehost:mecari_prons_pitch.bin.xz "$PYMECARI_CACHE_DIR/models/models-20261212/"
export PYMECARI_OFFLINE=1   # 以後ダウンロードしない。キャッシュに無ければ ModelNotFoundError
```

`MecariFrontend(model_path=...)` でファイルを直接読むこともできる（pymecari は検証しないが、`FrontendInfo.sha256` には hojo_jp がファイルの SHA256 を計算して入れる）。

### 8.5 動作確認

```bash
.venv/bin/python -c "from hojo_jp.text import analyze, render; print(render(analyze('今日はいい天気ですね。'), 'D'))"
# 期待: キョ'ーワ/イ'ー/テ'ンキデスネ。
PYMECARI_CACHE_DIR=/root/.cache/pymecari uv run pytest tests/text -q   # skip が 0 件になること
```

### 8.6 よくある失敗

- gcc でビルドして失敗する → clang を入れ、`CC="$(command -v clang)"` で絶対パスを渡す。
- `bazelisk` が見つからない → `/usr/local/bin` に置くか `--bazel /path/to/bazelisk`。Bazel 9.x は bazelisk が初回に取得するのでネットが要る。
- submodule が空 → `git submodule update --init third_party/mecari`。
- `NativeLibraryError` → ビルドせずに git checkout を入れた、他 OS の wheel を入れた、`PYMECARI_NATIVE_LIB` が別の版を指している、のどれか。
- `ModelNotFoundError` / `ModelIntegrityError` → オフラインでキャッシュに無いか、コピーが途中で切れた。`pymecari.download_model("prons_pitch", force=True)`。

## 9. Mac で解析して結果だけを GPU へ送る（`hojo_jp.text.batch`）

Linux で pymecari をビルドできない間（clang 16 以上が要る）は、Mac で解析し、結果の JSONL だけを GPU インスタンスへ送る。テキストだけなので小さい（CuteTTS-jp 28.7 万行で約 0.98 GB、音声は扱わない）。

```bash
export PYMECARI_CACHE_DIR=<モデルのキャッシュ> PYMECARI_OFFLINE=1
.venv/bin/python -m hojo_jp.text.batch jsonl <manifest.jsonl> <out.jsonl> \
    --id-field utterance_id --text-field text_raw --compare-field text_normalized --readings
.venv/bin/python -m hojo_jp.text.batch eval-set eval_sets/hojo_ja_cat_v1/hojo_ja_cat_v1.json \
    data/eval/hojo_ja_cat_v1_D.json --style D        # C 案は --style C
```

- 出力の 1 行は前処理パイプラインの `text/shard-*.jsonl`（`hojo_jp/data/pipeline/writer.py`）と同じ列 `utterance_id, text_raw, reading, analysis` に、`style, text_rendered, frontend_id` を足したもの。`reading` はパイプラインと同じ `reading_from_analysis_dict`。入力の別の列（`--compare-field`）が原文と違えば `source_diff` に入れる。
- 学習側（`hojo_jp/train/datasets.py`）での読み方: (1) パイプライン出力の `<data_dir>/text/shard-*.jsonl` として置く（manifest と `utterance_id` で結合。`analysis` から `render_tagged` し直すので同じ文字列・同じ `frontend_id` になる）、(2) manifest の行に列を足した 1 ファイル（`analysis` があればそれを、無ければ `text_rendered` + `frontend_id` を使う）。どちらも Mecari は要らない。
- パイプラインの text 段階が落とす文は出力に書かず、`<out>.failures.jsonl` に理由つきで書く（`empty_text` / `no_lexical_content` / `analysis_failed`、および `empty_render`、入力不備の `bad_json` / `missing_id` / `missing_text` / `duplicate_id`）。集計は `<out>.summary.json`。
- 中断再開: 出力と失敗ファイルにある ID は飛ばす（途中で切れた最後の行は消してから再開）。`--workers`（既定は CPU 数）のプロセスがそれぞれモデルを読む。
- `eval-set` は各項目の `text` を指定の表記に置き換え、元の文を `original_text`、`frontend_id` を項目と `meta` に入れる（`scripts/vast_jobs/make_kana_eval_set.py` と同じ考え方）。表記が空になる項目は落として `meta.dropped` に記録する。
- 実測（2026-12-16、M 系 Mac 16 CPU、`--readings` あり）: CuteTTS-jp `manifests-v2/all_clustered.jsonl` 286,864 行が 47 秒（約 6,100 行/s）、失敗 0、アクセント不明（`#`）2 行（「うわぁぁ…！」のような長い伸ばし）。`text_raw` と `text_normalized` の差は 15 行で、すべて前後の空白だけ（D 案の出力は同じ）。

## 10. 未解決

- pymecari は PyPI 未公開。学習サーバー用の Linux wheel を固定して保管する場所を決める（Actions の成果物は 14 日で消える）。
- `#`（アクセント不明）を学習に入れるか、その文を除くか。`/`（句境界）の効果。実験で決める。
- tokenizer に無い片仮名 20 字（ヤ・ユ・ヨ・ホなど）は byte fallback になる。tokenizer 側（`hojo_jp/tokenizer`）で扱う。
- 文中の「。」の後に引用の続き（`「…です。」と`）が来ると、`。` を書いてから次の句が続く（`ソ'ーデス。ト/…`）。現状のまま。
- 無声化は Mecari が出さないので、表記にも入れない（音響モデルに任せる）。
