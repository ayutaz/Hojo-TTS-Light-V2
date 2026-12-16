# Phase 2: gol 以外のソースの取り込み

- 作成日: 2026-12-16
- 対象: moe、JA_Emilia_Yodas_266h、JVS、JSUT、Common Voice ja、FLEURS ja（評価用）。gol は別の文書で扱う。
- 前提: Vast.ai の RTX 4090 1 台で 3 プロセスを動かし、入力 1 時間あたり 32 秒で前処理できる（EXP-002）。
- 設定: `configs/data/p2_<source>.yaml`、ジョブ: `scripts/vast_jobs/p2_ingest_source.sh`
- 根拠: `docs/datasets/dataset-survey.md` §8.2 の代案

## 1. 実行のしかた

```bash
python -m tools.vast run --session p2-<source> <id> -- env CONFIG=configs/data/p2_<source>.yaml \
  OUT=/workspace/data/p2/<source> WORKERS=3 [DOWNLOADS="URL=DEST ..."] bash scripts/vast_jobs/p2_ingest_source.sh
```

1. 必要なら事前に取得する（`DOWNLOADS`。JVS と JSUT の zip）。
2. Silero・DNSMOS・kotoba-whisper を 1 回だけ取得する。
3. ソースの shard（moe はキャラクター、parquet はファイル、CV と FLEURS は tar）を round-robin でワーカーに分け、`$OUT/partition.json` に保存する。
   - パイプラインの `--num-workers` は、全ワーカーが同じソースを最初から読む。HTTP やストリームのソースでは、転送がワーカー数の倍になる。
   - そこで、ワーカーごとに別の出力ディレクトリ `$OUT/w<i>/` を作り、`--num-workers 1` で走らせる。
4. 集計を `$OUT/summary.json` に書く。中身は入力・採用の時間、落とした理由、実時間、受信バイト数（`/proc/net/dev`）。
5. 後処理（重複排除・声クラスタ・split）はしない。全ソースの `$OUT/w<i>/` を集めてから、別に行う。

再実行すると `partition.json` を使い、完了した shard を飛ばして続きから処理する。

### manifest のソース名

manifest の各行の `dataset_id` には、ソースの名前（`RawUtterance.source`）が入る。学習の混合比は、この列で決める。

| 設定 | `dataset_id` | `speaker_id` の形 | `source_shard` |
|---|---|---|---|
| p2_moe | `moe` | `moe/<uuid>` | キャラクターの uuid |
| p2_emilia_yodas_266h | `ja_emilia_yodas_266h` | `ja_emilia_yodas_266h/<speaker>` | `data/train-000NN-of-00096.parquet` |
| p2_jvs | `jvs` | `jvs/jvsNNN` | `jvsNNN` |
| p2_jsut | `jsut` | `jsut/jsut` | サブセット名 |
| p2_cv_ja | `cv_ja` | `cv_ja/<client_id>` | `<split>::audio/ja/<split>/ja_<split>_0.tar` |
| p2_fleurs_ja_eval | `fleurs_ja` | `fleurs_ja/<文 ID>`（話者 ID が無い） | `<split>::data/ja_jp/audio/<split>.tar.gz` |

## 2. アクセスの確認（2026-12-16、ayousanz のトークン、読み取りのみ）

確認したのは HEAD・Range（16 バイト）・ファイル一覧と、小さなメタデータだけ。同意の操作はしていない。

| データ | gate | 結果 | 実測の構成 |
|---|---|---|---|
| litagin/moe-speech | manual | **取得可**（206） | `data/<uuid>/wav/` が 473 キャラクター。`info.csv` あり |
| litagin/moe-speech-metadata | manual | **取得可**（206） | `data/<uuid>/transcript.txt`（faster-whisper large-v3 による書き起こし、手直しなし） |
| ayousanz/moe-speech-plus | manual | **取得可**（206） | zip 473 本、151.6 GB。JSON の `Audio_Emotion_Scores` は 10 クラスの確率（Sexual1・Sexual2 を含む）。Range で数件を読んで確認 |
| MrDragonFox/JA_Emilia_Yodas_266h | なし | **取得可**（206） | `data/` に parquet 96 本、45.3 GB |
| fsicoli/common_voice_17_0（ja） | なし | **取得可**（206） | 音声は train/dev/test/other/invalidated のみ。**validated の音声は無い**（下記） |
| google/fleurs（ja_jp） | なし | **取得可**（206） | dev 179 MB、test 449 MB、train 1.33 GB の tar.gz |
| amphion/Emilia-Dataset | auto | **取得可**（206） | Emilia/JA は 70 tar・84.5 GB、Emilia-YODAS/JA は 30 tar・30.9 GB |
| JSUT（配布元） | なし | **取得可**（HEAD 200） | `jsut_ver1.1.zip` 2.69 GB |
| JVS（配布元） | なし | 案内ページは 200 | zip は Google Drive。Vast では gdown で取るか、手で置く |
| Thomcles/YodaLingua-Japanese | manual | 未承認のまま | — |
| japanese-asr/ja_asr.reazon_speech_all | なし | 一覧のみ確認 | — |

### Common Voice の制約

ミラーの tsv と `clip_durations.tsv` から、時間を集計した。

| split | 時間 | validated に含まれる時間 |
|---|---:|---:|
| validated.tsv（全体） | 124.3 h | — |
| train | 13.5 h | 13.5 h |
| dev | 8.3 h | 8.3 h |
| test | 8.9 h | 8.9 h |
| other | 334.5 h | 0 h |
| **validated のうち、音声がどの tar にも無いもの** | **93.7 h** | — |

- 調査で見込んだ「validated の品質上位 60 h」は、このミラーでは取れない。使えるのは **30.7 h が上限**になる。
- 公式の配布は Mozilla Data Collective に移った。そこから取得すると、再ホストが禁止される。
- 60 h を確保するなら、次のどちらかが要る。
  - MDC から ja の全体を取得する（要確認）。
  - `other`（未検証）から、パイプラインの ASR 一致で選ぶ。

## 3. ソースごとの設定

| 設定 | 取得の方式 | 主な選別 | DNSMOS 下限 | SNR | 読み CER / 素 CER | 長さ |
|---|---|---|---:|---:|---|---|
| p2_moe | litagin/moe-speech の WAV を 1 本ずつ Range で取る（32 本を先読み）。加えて、moe-speech-plus の zip から JSON だけを取る | 各キャラクターを 0.5 h で頭打ち。f0_mean < 180 Hz の 84 キャラクターは全量。成人向けは下記で除外 | 2.5 | 15 | 0.20 / 0.30 | 1〜20 s |
| p2_emilia_yodas_266h | parquet を行グループ単位で Range | 全量。テキストは text_scribe | 2.8 | 15 | 0.20 / 0.30 | 1〜20 s |
| p2_jvs | zip（ローカル） | parallel100 と nonpara30 のみ | 2.0 | 15 | 0.20 / 0.30 | 1〜20 s |
| p2_jsut | zip（ローカル） | 全サブセット | 2.0 | 15 | 0.20 / 0.30 | 1〜20 s |
| p2_cv_ja | tar をストリーミング（tar ごとに shard） | `down_votes` が 0 の発話のみ | 3.0 | 20 | 0.15 / 0.25 | 1〜15 s |
| p2_fleurs_ja_eval | tar.gz をストリーミング | dev と test のみ（評価専用） | 1.5 | 5 | 0.30 / 0.40 | 1〜30 s |

閾値を決めた理由:

- **moe**: 演技音声なので、gol と同じ出発点にした。原文も ASR なので、比較は ASR どうし（`asr_vs_asr`）になる。
- **Emilia**: YouTube 由来で、BGM が入りやすい。そのため DNSMOS を少し上げた。
- **JVS と JSUT**: スタジオ収録の朗読でも、DNSMOS は 2.2〜3.2 と低めに出る（pipeline.md §7）。そのため緩くした。
- **CV**: 低ビットレートの MP3 で、マイクの質がばらつく。そのため厳しくした。「品質上位」は、混合のときに manifest の `metrics`（DNSMOS）で選ぶ。

### moe の選び方（調査 §3.3 と §8.4 に従う）

- **音声は元データ（litagin/moe-speech）から取る。** 権利の面で、こちらが素直なため。
- **テキストは moe-speech-plus の `anime_whisper_transcription` を使う。** 句読点があるため。空のときは litagin/moe-speech-metadata の書き起こしを使う。
- **成人向けの発話を除外する。** moe-speech-plus の JSON で、次のどれかに当たる発話を落とす。
  - `Audio_Emotion_Top_Label` が Sexual1 か Sexual2
  - `Audio_Emotion_Scores.Sexual1` が 0.3 を超える
  - `Audio_Emotion_Scores.Sexual2` が 0.3 を超える
  - 0.3 は未検証の値。選別で落ちた発話は records に残らない（ソースの段階で除くため）。ソースの report の件数と、`info.csv` の件数の差で確かめる。
- **JSON の取得は小さい。** キャラクターごとに zip の中央ディレクトリ（約 0.5 MB）を読み、JSON 1 件につき 8 KB 程度の Range を 1 回送る。全体で約 2 GB。
- **頭打ちは、入力の WAV サイズから推定した時間で判定する。** 前処理で落ちる分（約 3 割）は考えない。そのため、採用後の時間は 1 キャラクターあたり 0.35 h 前後になる。
- 試しに 5 件を Range で読んだ。中央ディレクトリと JSON 5 件で、6 リクエスト・0.59 MB だった。

### 学習と評価の分け方

| 用途 | データ | 理由 |
|---|---|---|
| 評価（読みの CER） | FLEURS ja の dev+test（3.3 h）、CuteTTS-jp 互換の 600 文 | 学習に入らない文。FLEURS は 16 kHz なので、そもそも学習には使わない |
| 評価（未知話者の声の類似度） | JVS の jvs091〜jvs100（10 話者）、CV の test split（話者は train/dev と別） | 後処理で split=test に固定する |
| 学習 | moe、JA_Emilia_Yodas_266h、JVS の jvs001〜jvs090、JSUT 全部、CV の train と dev | — |

- JVS の parallel100 は、JSUT の voiceactress100 と同じ文である。そのため、この 100 文は読みの評価文に使わない。
- 後処理の担当への依頼は 3 つある。
  - `dataset_id == "jvs"` で `speaker_id` が jvs091〜jvs100 のものと、`dataset_id == "cv_ja"` で `source_shard` が `test::` で始まるものは、split=test に固定する。
  - `fleurs_ja` は学習から外す。
  - 今の `postprocess` はハッシュで split を決める。そのため、固定するには pipeline 側に指定の口が要る。

## 4. 時間・転送量・推定処理時間

処理時間は「入力 1 時間あたり 32 秒」（4090 1 台・3 プロセス、gol で実測）で見積もった。ほかに、セットアップ（uv sync とモデルの取得）がおよそ 10〜15 分かかる。

| ソース | 入力時間 | 転送量 | 推定処理時間（1 台） | shard 数 |
|---|---:|---:|---:|---:|
| moe（頭打ち後、成人向けを除く前） | 約 257 h | 約 82 GB（WAV）+ 約 2 GB（JSON） | 約 2.3 h | 473 |
| JA_Emilia_Yodas_266h | 約 266 h | 45.3 GB | 約 2.4 h | 96 |
| JVS（parallel100 + nonpara30） | 約 26 h | 約 3.5 GB（zip 全体） | 約 15 分 + 取得 | 100 |
| JSUT | 約 10 h | 2.69 GB | 約 5 分 + 取得 | 9 |
| CV ja（train + dev + test） | 30.7 h | 約 0.7 GB | 約 16 分 | 3 |
| FLEURS ja（dev + test、評価用） | 3.3 h | 約 0.63 GB | 約 2 分 | 2 |
| **合計** | **約 593 h** | **約 137 GB** | **約 5.3 h** | — |

- moe の時間は、`info.csv` から計算した（`min(0.5 h, キャラクターの時間)`。男性声 84 キャラクターは全量）。転送量は 44.1 kHz・16 bit の WAV（0.3175 GB/h）で求めた。
- moe は WAV 1 本ごとに HTTP を 1 回送る（約 16 万回）。各ワーカーが 32 本を先読みするので、1 ワーカーに必要な 7 本/秒前後は満たせる見込み。
- 採用率を EXP-002 と同じ 69% とすると、採用は約 410 h になる。内訳は moe 約 177 h、Emilia-YODAS 約 184 h、朗読系 約 45 h。

## 5. 台の割り振り案（時間優先）

| 台 | ソース | 見込み |
|---|---|---|
| A | moe | 約 2.3 h |
| B | JA_Emilia_Yodas_266h | 約 2.4 h |
| C | JSUT → JVS → CV → FLEURS（順に実行） | 約 0.7 h + 取得 |

- 3 台では、約 2.5 時間（セットアップを含めて 2.8 時間前後）で全部が終わる。4090 を 1 台 $0.4/h とすると、合計は $3〜4 になる。
- 2 台にするなら、A が moe、B が残り全部になる。この場合、B は約 3.2 時間かかる。
- C は gol の台と相乗りしてもよい。ただし GPU を分けると、両方が遅くなる。
- 下り速度の目安は、moe と Emilia が 0.1〜0.2 Gbps である。1 Gbps のホストで足りる。

## 6. 入れる場合の設定だけ用意したもの（今回は使わない）

| 設定 | 内容 | 使わない理由 |
|---|---|---|
| p2_emilia_ja.yaml | Emilia/JA。データ側の dnsmos が 3.3 以上のもの。`limit_hours: 300` | CC BY-NC。商用モデルに使えない |
| p2_emilia_yodas_ja.yaml | Emilia-YODAS/JA | 同意文が非商用の研究限定。JA_Emilia_Yodas_266h と重複する |
| p2_reazon.yaml | ja_asr.reazon_speech_all。`limit_hours: 100` | 16 kHz で、話者ラベルが無い |
| p2_yodalingua_ja.yaml | YodaLingua | 未承認（manual gate） |

- tar の Emilia は、`select` で絞っても全バイトを受け取る。

## 7. この段で足した取得元の機能

| 場所 | 内容 |
|---|---|
| `base.make_select` / `as_select` | YAML で書ける選別ルール（`{field: a.b, min/max/lt/gt/eq/ne/in/not_in, missing: keep\|drop}`）。全ソースの `select` が、callable とルールのどちらも受ける |
| `accounting.AccountingOptions.of` | YAML の `kwargs.accounting`（`max_missing_ratio` など）を受ける |
| `moe.iter_plan(prefetch=)` | 読み込みをスレッドで先読みする。順序は変わらない |
| `MoeSpeechSource` | `uncap_below_f0_hz` と `info_csv`（男性声の頭打ちを外す）、`scores_repo` と `select`（moe-speech-plus の JSON で選ぶ）、`text_field`、`prefetch` |
| `MoeSpeechPlusZipSource` | ルールの `select`、頭打ちの解除、JSON と WAV の先読み |
| `http.RangeFile` | ブロックキャッシュをスレッド安全にした |
| `stream.TarTsvSource` / `common_voice_ja` / `fleurs_ja` | `shard_by_tar`（tar ごとの shard `"<split>::<tar>"`）、`select`、CV の `durations`（`clip_durations.tsv`） |
| `ParquetSource` / `EmiliaSource` | ルールの `select` |

テスト: `tests/data/sources/test_src_p2_moe.py` と `test_src_p2_stream.py`。どちらもネットワークに出ない。

## 8. 未解決のこと

- **JVS の Google Drive の id。** 公式ページのリンクから確かめ、`DOWNLOADS="gdrive:<id>=/workspace/data/corpora/jvs_ver1.zip"` に入れる。gdown で取れない場合は、手で置く。
- **CV の 60 h。** このミラーでは 30.7 h が上限である（§2）。
- **moe の成人向けの閾値 0.3。** 未検証。落ちる件数を見て調整する。
- **評価用の split の固定。** 後処理の側に、指定の口が要る（§3）。
- **ワーカーへの割り当て。** shard の大きさを見ない round-robin である。moe はキャラクターごとの量がばらつくので、終わる時刻が 10〜20% ずれうる。
- **HF の resolve の回数制限（未確認）。** p2_moe は WAV 1 本ごとに resolve を 1 回送る（2.3 時間で約 16 万回、5 分あたり約 6,000 回）。CDN へのリダイレクトはファイルごとなので、キャッシュが効かない。ログに 429 の再試行が続く場合は、`configs/data/p2_moe_plus.yaml` に切り替える。
  - こちらは音声も moe-speech-plus の zip から Range で読む。resolve は zip 1 本につき 1 回で済む。
  - 選別とテキストは p2_moe と同じで、`dataset_id` と `utterance_id` の形も同じ。
  - 権利の面では p2_moe を優先する（調査 §3.3）。
