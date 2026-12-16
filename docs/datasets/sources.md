# データセット取得アダプタ（`hojo_jp/data/sources/`）

日本語音声データセットを、丸ごと落とさずに読むためのアダプタです。tar の HTTP Range 読み、zip の中央ディレクトリ読み、parquet の行グループ読み、WebDataset のストリーム読みを使います。データセットごとの構成と権利は [dataset-survey.md](dataset-survey.md) を見てください。変換（リサンプル・品質判定・latent・書き出し）は `hojo_jp/data/pipeline/` の担当です。

- アダプタは、音声をファイル本来の SR のまま float32 mono にデコードして返します。リサンプルはしません。
- データや規約への同意操作は、アダプタも確認作業も一切していません。gate のあるデータは、事前にアクセスできるアカウントのトークンが要ります。

## 1. 共通インターフェース（`base.py`）

```python
@dataclass
class RawUtterance:
    source: str            # "gol" など
    utt_id: str            # source 内で一意・再現可能
    speaker_key: str       # "gol/<game_id>/<speaker>" など
    audio: np.ndarray      # float32 mono
    sample_rate: int       # ファイル本来の SR
    text: str              # 原文（台本・ASR・人手）
    text_source: str       # "script" | "asr" | "manual"
    meta: dict[str, Any]   # 元の行の情報。meta["shard_position"] は下記
    is_generic_speaker: bool = False   # 「？？？」などの汎用名

class Source(Protocol):
    def iter_utterances(self, *, shard: str | None = None, limit: int | None = None) -> Iterator[RawUtterance]: ...
    def list_shards(self) -> list[str]: ...
```

本パッケージのアダプタには、共通で次の 2 つが加わっています。

- `iter_utterances(..., start=k)` を受け付けます。shard 内の選択順で k 件を、取得せずに飛ばします（tar のストリーム読みだけは、デコードを省くものの、バイトは読み進めます）。
- `meta["shard_position"]`（`SHARD_POSITION_KEY`）を持ちます。shard 内の選択順での位置で、欠落・デコード失敗で飛ばした分も数えます。`start` と同じ単位なので、欠落があっても再開位置はずれません。

## 2. アダプタ一覧

| データ | クラス（モジュール） | source 名 | shard | 取得方式 | speaker_key | text_source |
|---|---|---|---|---|---|---|
| midralab/gol-dataset | `GolSource`（gol） | gol | **ゲーム**（`_part1/_part2` を束ねる） | tar ヘッダを Range で辿った**オフセット索引**から、選んだ話者の WAV だけ Range 取得 | `gol/<game_id>/<speaker>` | script |
| litagin/moe-speech | `MoeSpeechSource`（moe） | moe | キャラクター uuid | WAV を 1 ファイルずつ取得。テキストは litagin/moe-speech-metadata の `transcript.txt` | `moe/<uuid>` | asr |
| ayousanz/moe-speech-plus | `MoeSpeechPlusZipSource`（moe） | moe | zip（キャラクター） | zip の**中央ディレクトリを先に Range 読み**し、メンバー単位で取得。`.bak` の json は除外 | `moe/<uuid>` | asr |
| JVS（公式 zip） | `JvsSource`（corpus_zip） | jvs | 話者 jvsNNN | ローカル zip（パスかファイルオブジェクト）。ダウンロードはしない | `jvs/jvsNNN` | manual |
| JSUT（公式 zip） | `JsutSource`（corpus_zip） | jsut | サブセット | 同上 | `jsut/jsut` | manual |
| Emilia/JA, Emilia-YODAS/JA | `EmiliaSource`（stream） | emilia_ja / emilia_yodas_ja | tar | WebDataset の tar をストリーム読み。`select(json)` で選別し、外れた mp3 はデコードしない | `<source>/<speaker>` | asr |
| Common Voice ja（fsicoli ミラー） | `common_voice_ja()` → `TarTsvSource`（stream） | cv_ja | split | tsv を先に読み、tar をストリームで突き合わせる | `cv_ja/<client_id>` | manual |
| FLEURS ja | `fleurs_ja()` → `TarTsvSource`（stream） | fleurs_ja | split | 同上（tar.gz） | `fleurs_ja/<id>`（話者 ID 無し） | manual |
| JA_Emilia_Yodas_266h | `ParquetSource("ja_emilia_yodas_266h")`（parquet） | 同左 | parquet | `RangeFile` 上で pyarrow を開き、**行グループ単位**で読む。`select` は音声以外の列を先に読む | `<source>/<speaker>` | asr（`text_scribe`） |
| Reazon ミラー（japanese-asr/ja_asr.reazon_speech_all） | `ParquetSource("reazon_ja_asr")` | reazon | parquet | 同上 | `reazon/<utt>`（話者ラベル無し） | asr |
| YodaLingua-Japanese | `ParquetSource("yodalingua_ja")` | 同左 | parquet | 同上（未承認のため実物は未確認） | `<source>/<speaker_id>` | asr |

`list_shards()` の既定は HF API の一覧です。テストやオフラインでは、一覧の関数や shard 名を引数で渡します。

## 3. gol（`gol.py`）

### 3.1 オフセット索引

- tar の先頭から、ヘッダ（512 B）だけを Range で辿ります。実物は全メンバーに PAX ヘッダが付くので、PAX ヘッダ・その本体・実ヘッダを 1 回の窓読み（1,536 B）で取り、**1 メンバー 1 リクエスト**にしています。
- `index.json`（`Speaker, Text, FilePath, Duration`。`FilePath` はファイル名だけ）を読み、メンバー名 `<Speaker>/<FilePath>` と対応づけます。
- 索引は `<index_dir>/<tar名>.index.json.gz`（gzip した JSON）に保存し、2 回目からは再利用します。中身は `version, tar_name, tar_size, members[[名前, データ開始位置, サイズ]], entries[index.json の行]` です。
- **区間並列の走査**（`scan_tar_members_parallel`、既定 16 本）: 順に辿る方式では大きな tar の 1 本に 2 時間以上かかります（実測で 1 リクエスト約 0.67 秒）。そこで tar をバイト区間（既定 256 MB 以上）に分け、各区間の先頭から正しいヘッダ（ustar の magic とチェックサム。PAX ヘッダを優先）を探して境目とし、区間ごとに並列で辿ります。つなぎ合わせでは、前の区間の終点が次の境目にぴったり一致した場合だけ次の区間の結果を採用し、一致しなければ実際の終点から順に辿り直します。音声データの中に偶然ヘッダらしいバイト列があっても、結果は順に辿った場合と同じになります（テストで確認）。
- 一括作成: `python -m hojo_jp.data.sources.gol INDEX_DIR [TAR ...] --workers 4 --scan-workers 16`（TAR を省くと全 602 本。`--workers` は同時に扱う tar の数）。

### 3.2 取得と話者選択

- 選んだメンバーは tar 内の順に並べ、隣り合うもの（隙間 4 KB 以内、1 回 64 MB まで）を 1 回の Range 要求にまとめます。話者ごとのフォルダが連続しているので、1 話者分はほぼ 1〜数リクエストで取れます。
- `SpeakerSelection` で、呼び出し側が指定します。
  - `min_seconds`: 索引上の合計時間が短い話者（`game_id/speaker` 単位）を除外
  - `max_seconds_per_speaker`: 1 話者の頭打ち（`order="tar"` は連続取得で効率重視、`"shuffle"` は seed 付きで多様性重視）
  - `exclude_generic`（既定 True）: 汎用名を除外。False なら残して `is_generic_speaker=True` を付ける
  - 汎用名の判定: 話者ハッシュは表示名の `SHA-256[:32]` の大文字（CuteTTS-jp の実測）なので、「？？？」「男子生徒」など 87 語のハッシュを既定で持ちます。さらに `extra_generic_ids=speakers_in_many_games(gol_speakers.csv, min_games=20)` で、多数のゲームに出るハッシュを足せます。
  - `speakers` / `exclude_speakers`: `"<game_id>/<speaker>"` か話者ハッシュでの許可・除外
- SR はファイルごとに読みます（44.1 kHz と 48 kHz が混在。実物の 8033C44F… は 48 kHz）。

### 3.3 分割 tar

shard はゲーム単位です。`<game>_part1.tar` と `_part2.tar` の索引をまとめ、`index.json` の行はメンバーの和集合と突き合わせます（両方の part に同じ行があっても二重にしません）。CuteTTS-jp では tar 名をゲーム ID として扱ったため、分割ゲームの 170 時間がエラー無しで消えていました。この事故を防ぐテストがあります（`test_split_game_reads_all_parts`、`test_missing_part_fails_loudly`）。

## 4. 件数・時間の突き合わせ（`accounting.py`）

全アダプタが、shard ごとに次を数えます。

- expected: 索引（index.json・中央ディレクトリ・transcript・tsv・parquet のメタデータ）で選ばれた件数と秒数
- extracted: 実際に返した件数と、デコード後の秒数
- missing[理由]: 選ばれたのに返せなかった件数（`member_not_in_tar`、`decode_error`、`not_in_tsv` など）

shard を読み切ると、`ShardAccounting.finalize` が次のように判定します。

- 欠落の割合が `max_missing_ratio`（既定 1%。JVS は実物に欠番があるので 5%）を超えたら `IncompleteShardError`。
- どの理由にも数えられていない差（黙って消えた分）も、同じ閾値で失敗にします。
- 閾値以下の欠落、秒数の差（既定 2% 超）、索引に無い tar メンバーは警告にします。
- 結果は `source.reports[shard]` に残し、`AccountingOptions(report_path=...)` を渡すと JSONL に 1 shard 1 行で追記します（失敗時も書きます）。
- `limit` で打ち切ったときと `start>0` で再開したときは partial 扱いで、処理した範囲の欠落率だけを見ます。

## 5. 中断再開（`cursor.py`）

```python
store = CursorStore("work/cursor.json")
for shard, position, utt in iter_resumable(source, store, source_name="gol"):
    write(utt)   # 次の要素を取りに来た時点で、この要素は処理済みとして記録される
```

- JSON の形は `{source: {shard: {position, done, last_utt_id}}}` で、一時ファイルからの置き換えで書きます（既定で 30 秒ごとと、shard の終わり、終了時）。
- 書き出しをまとめて行う場合は `autocommit=False` にし、書き終えたところで `store.advance(source, shard, position + 1)` と `store.save()` を呼びます。shard の完了は自動で記録します。

## 6. HTTP と認証（`http.py`）

- `HttpRangeFetcher` は HF の resolve URL に Range 要求を送ります。トークンは `huggingface_hub.get_token()`（`HF_TOKEN` かキャッシュ）から取ります。
- トークンは `repr`・ログ・例外文に出しません。HF からの署名付き CDN URL も出しません。トークンは HF のホストにだけ送り、CDN には送りません。
- 1 回目の要求で得たリダイレクト先を 5 分キャッシュします。リダイレクトを毎回辿ると 1 リクエストあたり約 0.8 秒かかったためです。署名が切れて 403 などが返れば、取り直します。
- 一時的なエラー（429・5xx・接続断）は指数バックオフで再試行し、短い応答や Range を無視した応答はエラーにします。
- `RangeFile` は、fetcher を seek 可能なファイルとして見せ、ブロック単位でキャッシュします。zipfile と pyarrow はこれを通して必要な部分だけを読みます。

## 7. 実データでの確認（2026-12-16）

| 確認 | 結果 |
|---|---|
| gol の最小の tar（8033C44F…、84 MB）の索引作成 | 107 メンバー、110 リクエスト、0.19 MB。index.json 107 行と全件一致、索引に無いメンバー 0 件。2 件の取得は 2 リクエスト・2.3 MB、48 kHz、index の Duration と 1 ms 以内で一致 |
| gol の索引作成の速さ（最小の tar） | リダイレクトをキャッシュする前は 1 リクエスト約 0.84 秒（110 リクエストに 92 秒）。キャッシュ後は 13 秒 |
| gol の標準サイズの tar（00EC323E…、11.9 GB）を区間並列（16 本）で索引化 | 9,044 メンバー、index.json 9,044 行と全件一致（欠落 0、索引に無いメンバー 0）。9,100 リクエスト・71.5 MB・**445 秒**、索引は 428 KB。メンバーの間隔はすべて 1,536 B（PAX ヘッダ＋本体＋実ヘッダ）で、取りこぼしは無い。順に辿った場合の見込みは約 100 分（1 リクエスト約 0.67 秒） |
| moe-speech-plus の最小の zip（fd6ca23b.zip、52.7 MB）の中央ディレクトリ | 2 リクエスト・85.6 KB・1.5 秒。wav 124、本体 json 124、bak 372。1 件の取得は追加で 4 リクエスト・344 KB |
| litagin/moe-speech の 1 件（00013899） | 2 リクエスト・483 KB（transcript 98 KB と wav）。44.1 kHz、サイズからの秒数の見積もりと一致 |
| parquet の列名（フッタだけ読んだ、計 176 KB） | JA_Emilia_Yodas_266h: file_id, audio{bytes,path}, text_scribe, events_scribe, CE, CU, PC, PQ, text_emilia, duration, speaker, language, dnsmos, phone_count。Reazon ミラー: audio{bytes,path}, transcription, transcription/en_gpt3.5 |

確認に使ったファイルは保存していません（gol の索引 2 本、計約 430 KB を scratchpad に作り、確認後に削除）。転送量は合計で約 80 MB です。

## 8. 依存

- `pyarrow<26` を `train` extra に足しました。pyarrow 26 は NumPy 2 を要求し、core の `numpy==1.26.4` と組み合わせると import できないためです（lock では 25.0.1）。
- parquet 系のテストは、pyarrow が無い環境（CI の既定）では skip します。
- テストはネットワークに出ません。`tests/data/sources/conftest.py` がソケット接続を禁止しています。

## 9. 未確認・残課題

- CV と FLEURS は、tar 内のファイル名を basename で tsv と突き合わせています。実物の tar の中身はまだ見ていません。
- YodaLingua の列名は、カードの記載だけが根拠です（アクセス未承認）。
- gol の分割ゲームで、`index.json` が part ごとに分かれているのか全体が重複しているのかは未確認です（どちらでも動くようにしてあります）。
- gol 全 602 本の索引作成は、約 740 万リクエスト・約 43 GB の転送（1 本 71.5 MB × 602 本。うちヘッダ分は約 11 GB で、残りは境目探し）です。この Mac からの実測（1 本 9,044 メンバーに 16 本並列で 445 秒）では、tar 4 本を同時に扱っても約 25 時間かかります。Vast.ai など HF に近い場所で回すか、必要なゲームだけ索引化することを勧めます。
- 転送の大半（71.5 MB 中の約 50 MB）は、区間の境目を探す読み込み（1 回 1 MB）です。`probe_chunk` を小さくすると減らせますが、まだ調整していません。
