# 英語・中国語の replay データ（EXP-022）

- 作成日: 2026-12-17
- 目的: J1（日本語 708 時間だけで継続学習）は、日本語を読めるようになった代わりに英語と中国語をほぼ失った（動作確認で英語 WER 0% → 96%、中国語 CER 0% → 100%）。英中のデータを少し混ぜて学習し（replay）、これを防ぐ。
- 設定: `configs/data/p4_{emilia_yodas_en,libritts_r_en,aishell3_zh,emilia_yodas_zh}.yaml`、`configs/train/j2_replay.yaml`
- ジョブ: `scripts/vast_jobs/p4_ingest_replay.sh`（前処理）。学習は J1 と同じ `scripts/vast_jobs/p2_train_j1.sh`
- コード: `hojo_jp/data/pipeline/lang.py`（新規）、`text.py`・`asr.py`・`writer.py`・`types.py`、`hojo_jp/data/sources/aishell3.py`（新規）・`stream.py`・`parquet.py`、`hojo_jp/data/merge.py`、`hojo_jp/train/datasets.py`
- テスト: `tests/data/pipeline/test_pipeline_replay.py`、`tests/data/sources/test_src_replay.py`、`tests/train/test_replay_mix.py`（どれもネットワークに出ない）

## 1. 選んだデータ

| 言語 | 設定 | データ | ライセンス | 話し方 | 入力 | 採用の見込み |
|---|---|---|---|---|---:|---:|
| 英 | `p4_emilia_yodas_en` | Amphion/Emilia-Dataset の Emilia-YODAS/EN（6 本の tar の先頭から各 10 h） | CC BY 4.0（gate auto） | 会話（YouTube） | 約 60 h | 35〜40 h |
| 英 | `p4_libritts_r_en` | mythicinfinity/libritts_r の train-clean-100（parquet 18 本） | CC BY 4.0（gate なし） | 読み上げ（オーディオブック） | 53.8 h・247 話者 | 約 45 h |
| 中 | `p4_aishell3_zh` | AISHELL-3（OpenSLR SLR93、tgz 1 本） | Apache 2.0 | 読み上げ | 約 85 h・218 話者 | 55〜65 h |
| 中 | `p4_emilia_yodas_zh` | Emilia-YODAS/ZH（9 本の tar の先頭から各 5 h） | CC BY 4.0（gate auto） | 会話（講演・番組） | 約 43 h | 15〜25 h |

合わせて、英語は約 80〜85 h、中国語は約 70〜90 h を見込む。依頼の「各 50〜100 h」に収まる。採用率は EXP-004 の実績（Emilia 系 約 67%、朗読 約 85%）から置いた。Emilia-YODAS/ZH は ASR の判定を厳しくするので、低めに見た。

### 1.1 選んだ理由

1. **公開重みの学習データに近い。** 論文メモ（`docs/research/paper-hojo-tts-light-v2.md`）によると、TTS の事前学習は中英の約 131k h で、中身は Emilia・MLS・LibriTTS-R である。
   - LibriTTS-R は、事前学習そのものに入っている。
   - Emilia-YODAS は、Emilia と同じ Emilia-Pipe で作られている。
   - 会話（Emilia 系）と読み上げ（LibriTTS-R・AISHELL-3）を両方入れて、元の分布の両側を戻す。
2. **学習と公開の条件がはっきりしている。** 使うのは CC BY 4.0 と Apache 2.0 だけ。非商用（NC）や再配布禁止のものは使わない（1.3 節）。
3. **話者が多い。**
   - Emilia は動画ごとに話者が分かれている。tar を丸ごと 1 本取るのをやめ、離れた複数の tar の先頭だけを読む。こうすると、動画と話者が散らばる。
   - LibriTTS-R は 247 話者、AISHELL-3 は 218 話者。
4. **まとめて取れる形である（HF の回数制限を避ける）。** EXP-004 で、1 ファイルずつの resolve を多数台で回し、アカウント単位の 429 で全台が止まった。その反省から選んだ。
   - Emilia は tar（1 本 1 GB）、LibriTTS-R は parquet（1 本 0.5 GB）。HF への resolve は全部で 33 回ほどで済む（リダイレクト先は 5 分保持）。
   - AISHELL-3 は HF にもあるが、wav を 1 本ずつ取る形（約 8.8 万本）なので使わない。代わりに OpenSLR の tgz（HF の外）から取る。
   - 設定には shard（tar・parquet の名前）を書いておいた。一覧の取得（HF の API）も要らない。

### 1.2 確かめたこと（2026-12-17、HF へのリクエストは合わせて 14 回）

| データ | 確かめた内容 |
|---|---|
| Emilia-YODAS/EN | tar 1,362 本（`Emilia-YODAS/EN/EN-B000000.tar`〜`EN-B001361.tar`）、合計 1.489 TB、1 本 約 1.09 GB。公称 92.2k h から、1 本 約 68 h と推定 |
| Emilia-YODAS/ZH | tar 9 本（`ZH-B000000`〜`ZH-B000008`）、合計 8.55 GB（最後の 1 本は 0.09 GB）。公称は 0.3k h だが、大きさからは 1 本 35〜68 h になり、合わない（未解決）。そのため、時間で止める（`max_hours_per_shard`） |
| Emilia の tar の中身 | ZH の先頭 256 KB を Range で読んだ。`ZH_<動画ID>_W<6桁>.json` と `.mp3` の組（mp3 は 24 kHz mono）。json のキーは `text, duration, speaker, language, dnsmos, phone_count, _id`。speaker は `<動画ID>_SPEAKER_NN`（動画ごとの話者）。EN も同じ形と見ている（未確認） |
| Emilia の gate | `auto`。データのライセンスは cc-by-4.0。同意文の要旨は次のとおり（**「非商用の研究と教育に限る」という文言は無い**）。<br>・Emilia は CC BY-NC、Emilia-YODAS は CC BY で使う<br>・権利の保証はしない<br>・利用者が責任を負い、作者を補償する<br>・同僚に渡すときは、相手も同じ条件に同意する<br>・作者はいつでもアクセスを止められる<br>・営利企業に勤める場合は、雇用主も条件に拘束される<br>※ dataset-survey.md の「同意文は非商用の研究限定」という記述は、この確認とは食い違う。利用者に確かめたい（6 節） |
| LibriTTS-R | `data/train.clean.100/train.clean.100-000NN-of-00018.parquet`（18 本、9.24 GB）。列名（`audio, text_normalized, text_original, speaker_id, path, chapter_id, id`）はデータセットのカードによるもので、footer は読んでいない。違っていれば、`ParquetSource` が開いた時点で止まる |
| AISHELL-3 | OpenSLR の `data_aishell3.tgz`（19 GB）。`content.txt` は「`ファイル名<TAB>漢字 拼音 漢字 拼音 …`」の形（拼音に声調の数字が付く）。句読点は無いと見ている |

### 1.3 比べて外したもの

| 候補 | 外した理由 |
|---|---|
| Emilia/EN・Emilia/ZH（YODAS でない方） | CC BY-NC 4.0。商用モデルに使えない（`EmiliaSource` の subset には足したが、設定は作っていない） |
| WenetSpeech4TTS | 同意文が「非商用の研究と教育」限定。元の WenetSpeech も非商用 |
| KeSpeech | 独自ライセンスで、商用不可・第三者への配布不可 |
| MagicData-RAMC | CC BY-NC-ND 4.0 |
| Common Voice en / zh-CN | CC0 だが、配布が Mozilla Data Collective に移った（取得の手順と規約は未確認）。録音の質のばらつきも大きい |
| HiFi-TTS | 話者が 10 人しかいない |
| VCTK | 110 話者で 48 kHz、zip 1 本（10.9 GB）。LibriTTS-R と役割が重なり、量も少ない |
| FLEURS cmn | 量が足りない（約 10 h）。16 kHz |

### 1.4 テキストの性質と注意

- **Emilia（EN・ZH）**
  - 書き起こしは Whisper 系の ASR。句読点がある。
  - ZH には、繁体字・広東語の誤認識らしいもの・明らかな誤りが混じる。例:「中華民國四十四年底又轉戰佛山」「可以要阿爷的心,肝,脾,肺,腎,事但一样吾听底」「历史漫才」。
  - そこで、ZH は ASR の判定を厳しくした（CER 0.15）。簡体字への変換もしない（2.3 節）。
- **LibriTTS-R**
  - `text_original`（大文字小文字と句読点がある原文）を使う。推論で人が打つ形に近いため。
  - `text_normalized` は、原文が空のときだけ使う。
- **AISHELL-3**
  - 人手の書き起こしで、句読点が無い。漢字だけをつなぎ、拼音は捨てる。

## 2. パイプラインの言語対応

言語の名前は、`ja` / `en` / `zh` の 3 つ。決め方は次の順で、最初に当たったものを使う。

1. 設定の `stages.text.language`
2. ソースの `meta["language"]`
   - Emilia は subset から決める。LibriTTS-R は `extra_meta`、AISHELL-3 はアダプタが入れる。
   - 未知のラベルは `ja` として扱う。Phase 2 の日本語ソースの動作を変えないため。
3. どちらも無ければ `ja`

決まった言語は manifest の `language` 列に残る。

### 2.1 text 段（`hojo_jp/data/pipeline/text.py`、`lang.py`）

- **日本語は今までどおり。** Mecari で解析し、`analysis` と `reading` を付ける。
- **英語と中国語は Mecari を通さない。**
  - 解析器も作らない。解析器は、最初の日本語の行が来たときに初めて作る。
  - `text_rendered` には、上流の推論が tokenizer に入れるのと同じ形の生テキストを入れる。`frontend_id` は `upstream-raw-en-r1` / `upstream-raw-zh-r1` にする。
- **上流の正規化を読んだ結果**（`model/engine.py` の `_generate`、`model/api.py`、`utils/infer_qwtts_rvq.py` の `generate_voice_clone`）
  - テキストへの処理は `str(text).strip()` だけ。そのあと `"...text input:\n" + text + "\n..."` のプロンプトに入れ、`_tokenize_text`（special token なし）で符号化している。
  - NFKC も、小文字化も、句読点の除去もしない。中国語の全角句読点も、そのまま入る。
  - `upstream_raw_text` は、この `strip` に加えて、連続する空白（改行・タブ・二重スペース）を 1 つにまとめる。書き起こし側の崩れを取るためで、人が推論に打つ形は変えない。
- **秒/文字の判定は言語別の閾値**で行う（設定に書く。既定の値は日本語の文字用）。

| 言語 | `max_seconds_per_char` | `min_seconds_per_char` | 根拠 |
|---|---:|---:|---|
| en | 0.25 | 0.03 | 英字（空白と記号を除く）は普通の速さで 0.07〜0.12 s/字。0.25 を超えるものは、テキストが途中で切れている |
| zh | 0.50 | 0.08 | 漢字は 1 字 1 音節で、0.17〜0.30 s/字 |

### 2.2 quality 段

- 品質の判定（DNSMOS・WADA-SNR・クリップ・BGM・効果音・F0 の二峰性）は、どれも言語に依らない。そのため、コードは変えていない。
- 閾値は、Phase 2 の似たソースに合わせた。
  - 会話（YouTube）は DNSMOS 2.8。JA_Emilia_Yodas_266h と同じ。
  - 朗読は 2.5。
  - SNR はどちらも 15 dB。
- 中国語は声調で F0 が動くので、`multi_speaker_suspected` で落ちすぎないかを summary で確かめる。多ければ、`multi_speaker_min_f0_gap_st` を上げる。

### 2.3 ASR 段（`hojo_jp/data/pipeline/asr.py`）

- `asr.language`（既定 `ja`）で判定を切り替える。

| language | ASR | 判定 | 閾値 |
|---|---|---|---|
| ja | kotoba-whisper-v2.0 | 読み CER（今までどおり） | `max_cer` |
| en | 多言語の Whisper（設定は `openai/whisper-large-v3-turbo`）、`language=en` | WER。小文字にし、句読点を除く。語の中のアポストロフィは残す。J1 の最終評価と同じ正規化 | `max_raw_cer` |
| zh | 同上、`language=zh` | CER。句読点・記号・空白を除く | `max_raw_cer` |

- 英中では、日本語の読み（Mecari・pyopenjtalk）を一切使わない。
- `language` が `ja` 以外なのに `model_id` が kotoba-whisper のままだと、設定の読み込みでエラーにする（kotoba-whisper は日本語専用）。
- 行の言語が設定と違うときは、`language_mismatch` で落とす。
- 簡体字への変換は `zh_to_simplified`（既定 false、`zhconv` が要る）。
  - 既定では変換しない。繁体字の書き起こしは、whisper の簡体字の出力と食い違って落ちる。学習のテキストは簡体字の普通話にしたいので、これでよい。
  - 広東語の音声も、`language=zh` の出力と食い違って落ちる。
- **書き起こしをそのまま使う**場合は、`asr.enabled: false` にする。ASR の時間（1 台で数分〜十数分）が浮く代わりに、テキストと音声の食い違いを落とせない。
  - CuteTTS-jp では、テキストが途中で切れた組を学習して、停止しなくなった（`text.py` の `DEFAULT_MAX_SECONDS_PER_CHAR` の注）。そのため、既定は判定ありにした。
- 閾値は次のとおり。
  - Emilia-YODAS/EN は 0.20。ASR どうしの比較（`asr_vs_asr`）になる。
  - LibriTTS-R と AISHELL-3 は 0.20。人手の原文との比較で、数字の読み方などの表記ゆれを許す。
  - Emilia-YODAS/ZH は 0.15（厳しめ）。

### 2.4 書き出し・統合・学習

- **writer**: manifest の行に `language`・`text_rendered`・`frontend_id` を書く。`text/` の行にも同じものを書く（`analysis` は無い）。
- **merge**（`hojo_jp/data/merge.py`）
  - `text/` には、`analysis` を持つ行に加えて、`text_rendered` を持つ行も残す。
  - `manifest.json` と `check` に、言語ごとの集計（`by_language`）を足した。`check` の `usable:<split>` は、`analysis`（ja）か `text_rendered`（en・zh）を持つ行を数える。
  - `export-text` が出すのは、日本語の行だけ。Mecari に英中を渡さないため。
  - `split-text` は日本語の shard のファイルだけを書く。そのため、Mecari の往復をやり直しても、英中の `text/` は消えない。
- **学習**（`hojo_jp/train/datasets.py`。変えたのは次の 4 か所）
  - `load_pipeline_rows` が、`text/` の `text_rendered`・`frontend_id` も結ぶ。manifest に値があれば、そちらを優先する。
  - `render_row` は、`language` が `ja` 以外の行では、`text_rendered` を先に使う。誤って `analysis` が付いていても、日本語の表記にはしない。
  - frontend id が混在しているという警告は、言語ごとに見るようにした。日本語の D 案と英中の raw が並ぶのは、正常なため。
  - 混合比に `source_weight_unit: hours` を足した。重みを、引く発話の数ではなく**音声の時間の割合**として扱う。
    - 各 language の引く回数を、その平均の長さで割って決める。
    - `summary()` に、1 epoch あたりの時間（`hours_per_epoch`）と、時間の割合（`hours_share`）を出す。

## 3. 取得と前処理（Vast.ai の RTX 4090）

```bash
# 4 台案（時間優先。各台に 1 ソース）
python -m tools.vast run --session p4-en1 <id1> -- env SOURCES=emilia_yodas_en bash scripts/vast_jobs/p4_ingest_replay.sh
python -m tools.vast run --session p4-en2 <id2> -- env SOURCES=libritts_r_en  bash scripts/vast_jobs/p4_ingest_replay.sh
python -m tools.vast run --session p4-zh1 <id3> -- env SOURCES=aishell3_zh    bash scripts/vast_jobs/p4_ingest_replay.sh
python -m tools.vast run --session p4-zh2 <id4> -- env SOURCES=emilia_yodas_zh bash scripts/vast_jobs/p4_ingest_replay.sh
# 2 台案（英・中で 1 台ずつ）
python -m tools.vast run --session p4-en <idA> -- env SOURCES="emilia_yodas_en libritts_r_en" bash scripts/vast_jobs/p4_ingest_replay.sh
python -m tools.vast run --session p4-zh <idB> -- env SOURCES="aishell3_zh emilia_yodas_zh" bash scripts/vast_jobs/p4_ingest_replay.sh
```

- 中身は、ソースごとに `p2_ingest_source.sh` を呼ぶだけ。
  - shard を 3 ワーカーに分け、出力は `/workspace/data/p4/<名前>/w<i>/`。
  - 同じコマンドで、続きから再開できる。
- AISHELL-3 の取得
  - OpenSLR の本家・US・EU のミラーを順に試し、tgz を取って `/workspace/data/corpora/aishell3` に展開する。
  - 展開のあと、書き起こしの数と wav の数を突き合わせる。tar が黙って欠ける事故に備えるため。
  - 展開を終えたら、tgz は消す（残すなら `KEEP_TGZ=1`）。
- Whisper のモデル（`openai/whisper-large-v3-turbo`、約 1.6 GB）は、`p2_ingest_source.sh` が起動前に 1 回だけ取る。
- Emilia の gate は、`.env` の `HF_TOKEN` のアカウントで同意済み（JA で確認済み）。
- 最後に、`/workspace/data/p4/replay_summary.json` にソースごとの入力・採用時間をまとめる。

### 3.1 台の条件

- RTX 4090、32 CPU 前後。
- ディスクは、AISHELL-3 の台が 80 GB 以上（tgz 19 GB と展開した分 約 21 GB）。ほかの台は 50 GB でよい。
- 下り速度
  - AISHELL-3（19 GB を 1 本）は、取得元（OpenSLR）の速さで決まる。手元の回線より、OpenSLR 側が遅いことが多い。
  - ほかのソースは、合計でも数 GB しか取らない。1 Gbps で足りる。

### 3.2 所要時間と費用の見積もり

- 処理の速さは、EXP-004 の実測（4090 1 台・3 プロセス、kotoba-whisper で入力 1 時間あたり 32 秒）を元にした。
  - whisper-large-v3-turbo は、decoder が 4 層ある（kotoba は 2 層）。そのぶん重いので、**入力 1 時間あたり 45 秒**と置いた（未計測）。
  - セットアップ（uv sync とモデルの取得）は 15 分とした。

| ソース | 入力 | 転送量 | 前処理 | 取得・展開 | 1 台での合計 |
|---|---:|---:|---:|---:|---:|
| emilia_yodas_en | 約 60 h | 約 1.5 GB（tar 6 本の先頭） | 約 45 分 | — | 約 1.0 h |
| libritts_r_en | 53.8 h | 9.24 GB | 約 40 分 | — | 約 0.95 h |
| aishell3_zh | 約 85 h | 19 GB（OpenSLR） | 約 65 分 | 20〜40 分（10〜20 MB/s と仮定） | 1.7〜2.0 h |
| emilia_yodas_zh | 約 43 h | 約 1.5 GB（tar 9 本の先頭） | 約 32 分 | — | 約 0.8 h |
| **合計** | **約 240 h** | **約 31 GB** | **約 3.0 h** | — | — |

| 台数 | 完了まで | 台・時間 | 費用（4090 を $0.4〜0.5/h とする） |
|---|---:|---:|---:|
| 4 台（推奨。時間優先） | 約 2 h（AISHELL-3 の台が律速） | 約 4.6 h | **$1.9〜2.3** |
| 2 台（英・中） | 約 2.4 h（中の台が律速） | 約 4.1 h | $1.6〜2.1 |
| 1 台 | 約 4 h | 約 4 h | $1.6〜2.0 |

- 学習（4 節）は、4090 で約 2.5 時間。$1〜1.3。
- 前処理・統合・学習を合わせて、**$4 前後**になる（予算 $500 のうち）。

### 3.3 実績（2026-12-17）

| 設定 | 入力 | 採用 | 採用率（時間） | 主な不採用 | 台・所要 |
|---|---:|---:|---:|---|---|
| `p4_emilia_yodas_en` | 60.0 h | 48.1 h | 80% | ASR 不一致 1,835 | 4090、16 分（取得の途中切断を Range で再開、17 回） |
| `p4_libritts_r_en` | 53.5 h | 46.4 h | 87% | ASR 不一致 998 | 4090、27 分 |
| `p4_aishell3_zh` | 85.6 h | 39.4 h | 46% | ASR 不一致 21,822、低 SNR 12,957 | 4090、53 分（取得は OpenSLR の EU ミラー `openslr.elda.org`、本家は 1 MB/s） |
| `p4_emilia_yodas_zh` | 43.2 h | 23.1 h | 53% | ASR 不一致 5,633、長すぎ 707 | 4090 |

- AISHELL-3 の不採用が見込みより多い。収録はきれいなので、ASR 不一致には Whisper の繁体字の出力が混ざっている疑いがある（`zhconv` を入れていない）。低 SNR の判定も、無音の短い区間で厳しく出ている可能性がある。replay の量としては足りるので、作り直していない。
- J2 の最初の run は、Emilia-YODAS/ZH が届く前に始めた（中国語は AISHELL-3 のみ。混合で 1.55 倍に繰り返す）。

## 4. 統合と学習

### 4.1 統合（`docs/datasets/merge.md`）

日本語は、J1 の統合済みディレクトリ（`/workspace/data/p2/merged`。Mecari の往復済み）を、そのまま 1 つの入力にする。

- 行の `source`（gol、moe …）と `text/` の `analysis` は、そのまま引き継がれる。テストで確認済み（`test_remerge_j1_merged_dir_with_replay_keeps_sources_and_analysis`）。
- そのため、**Mecari の往復は要らない。**
- 英中の入力は、`w<i>/` を持つディレクトリを渡せば展開される。`source` は行の `dataset_id`（`emilia_yodas_en`・`libritts_r`・`aishell3`・`emilia_yodas_zh`）になる。

```bash
# まとめる台で（p4 の出力は relay で /workspace/data/p4/<名前> に集めておく）
python -m hojo_jp.data.merge merge /workspace/data/j2 \
  --input /workspace/data/p2/merged \
  --input /workspace/data/p4/emilia_yodas_en --input /workspace/data/p4/libritts_r_en \
  --input /workspace/data/p4/aishell3_zh --input /workspace/data/p4/emilia_yodas_zh
python -m hojo_jp.data.merge postprocess /workspace/data/j2   # 重複排除・声クラスタ・split（gol は game 単位）
python -m hojo_jp.data.merge check /workspace/data/j2         # by_language の usable:train を見る
```

- ハードリンクは、同じファイルシステムの中でしか張れない（`/workspace` の下に置く）。
- J1 の統合済みディレクトリが残っていない場合は、J1 と同じ入力（`/workspace/data/p2/<ソース>`）を並べる。このときは、Mecari の往復（merge.md の 4 節）をやり直す。英中の行は、export に出ない。
- 後処理をやり直すと、日本語の split が J1 とずれることがある（英中の話者が加わるため）。学習中の評価は外部の固定セット（`hojo_ja_cat_v1_D.json`）なので、影響は小さい。

ジョブ: `scripts/vast_jobs/p4_j2_train.sh`（統合 → 後処理 → check → 学習。`summary.json` がある英中の出力だけを入れる）。

- **RTX 4090 では batch 16 がメモリ不足になる**（J1 は H100 で回していた）。`BATCH=8 EXTRA_OVERRIDES=optim.grad_accum_steps=2` で 18GB、1 step 約 0.2 秒。

### 4.2 混ぜ方（`configs/train/j2_replay.yaml`）

```yaml
source_key: language
source_weights: {ja: 0.85, en: 0.075, zh: 0.075}
source_weight_unit: hours
```

- 混ぜる単位は language。日本語の中のソースの割合（gol・moe・Emilia・CV・JSUT）は、J1 と同じ自然な割合のまま。
- 重みは音声の時間の割合。英語の LibriTTS-R は長め（平均 6 秒前後の見込み）、中国語の AISHELL-3 は短め（平均 3〜4 秒の見込み）である。発話の数で混ぜると、中国語が時間で少なくなる。そこで、時間で揃えた。
- 量の目安
  - 30k step × batch 16 = 48 万発話。音声にして約 650 h。
  - 英中は、それぞれ約 49 h ぶん（入力の 0.6 回ぶん前後）を見る。
  - 日本語は、約 550 h ぶん（約 0.8 epoch）を見る。
- 学習中の評価は、日本語の読み CER のまま（J1 と同じフック）。
- 英中は、終わったあとに `docs/evaluation/j1-final.md` の `en_zh`（英 41 文の WER・中 35 文の CER、public・j1 と並べて）で測る。必要なら、途中の checkpoint（10k・20k）も書き出して測る。

起動（J1 と同じジョブ）:

```bash
python -m tools.vast run --session j2 <id> -- env K=4 CONFIG=configs/train/j2_replay.yaml RUN_NAME=j2_replay \
  DATA_DIR=/workspace/data/j2 bash scripts/vast_jobs/p2_train_j1.sh
```

前提: `/workspace/export/j1_prod_step120000`（`p2_j1_finish.sh` の出力。EXP-006 で評価したパッケージと同じ）が、その台にあること。

### 4.3 J1 から続けるか、公開重みからやり直すか

| | A: J1 の最終 checkpoint から短く続ける（**既定**） | B: 公開重みから、replay を混ぜてやり直す |
|---|---|---|
| 設定 | `j2_replay.yaml` のまま（30k step、warmup 600、LR 2e-5→2e-6） | `j2_replay.yaml` に下の override を足す |
| 費用・時間 | 学習 約 1.7 h、評価込み 約 2.5 h（4090 で $1〜1.3） | 120k step で 9.5〜10.5 h（$4〜5）。日本語の学び直しが要る |
| 日本語 | J1 の 120k step の学習をそのまま引き継ぐ。LR を下げて短く回すので、崩れにくい | J1 と同じ量を学べば、同じくらいまで戻る見込み。ただし、英中と取り合うぶん、少し遅れうる |
| 英中 | 一度失った能力を戻すことになる。戻り切るかは未知。replay で比較的早く戻るという報告は多いが、このモデルで確かめていない | 最初から失わせないので、英中の維持は確実に近い |
| 初期値の精度 | 書き出したパッケージから読む。LM は bf16 に丸めて保存されているので、J1 の fp32 master の下位ビットは失う。これは EXP-006 で評価したものと同じ重みで、公開重みも bf16 なので扱いは同じ。optimizer の状態は引き継がない（warmup をやり直す） | 公開重み（bf16）から fp32 master で始める（J1 と同じ） |
| 実験の読みやすさ | 「忘れたものを戻せるか」を測る | 「replay で忘れを防げるか」を測る（EXP-022 の本来の比較） |
| 後の段 | RL（`configs/rl/j1_grow.yaml`）や few-step の出発点を、J2 に差し替えるだけで済む | 同じ |

- 既定を A にした理由は 2 つある。費用と時間が 1/4 で済むこと。A で英中が戻れば、B を回す必要がないこと。
- A の判定
  - `en_zh` で、英 WER と中 CER が公開重みの値から大きく離れない。
  - 日本語の読み CER（120 文の full）が、J1 から悪化しない（信頼区間で見る）。
  - 戻りが足りなければ、次の順で試す。
    1. 同じ run を `MAX_STEPS` と `scheduler.total_steps` を増やして延ばす。
    2. 英中の重みを各 10% にする。
    3. B を回す。
- B の override:

```bash
EXTRA_OVERRIDES="model.kwargs.hf_dir=null model.kwargs.tokenizer_extension=true \
  data.kwargs.hf_dir=null data.kwargs.tokenizer_extension=true optim.lr=3e-5 \
  scheduler.warmup_steps=1200 scheduler.total_steps=120000" MAX_STEPS=120000 \
  K=4 CONFIG=configs/train/j2_replay.yaml RUN_NAME=j2_replay_scratch DATA_DIR=/workspace/data/j2 \
  bash scripts/vast_jobs/p2_train_j1.sh
```

- A の代わりに、学習の checkpoint（`step-00120000.pt`）から fp32 のまま重みだけを読む案もある。ただし、今の学習ループには「重みだけを読んで、optimizer と step は新しく始める」口が無い。`checkpoint.resume` は、optimizer・scheduler・データの位置まで戻す。
  - 足すなら `hojo_jp/train/` に小さな変更が要る。今回の担当範囲（混合まわり）の外なので、入れていない。
  - bf16 の丸めが問題になる兆候（日本語が J1 の評価より最初から悪い、など）が出たら検討する。

## 5. 公開と権利

- **データ・latent・話者埋め込み**は公開しない（AGENTS.md）。HF に退避するときも private に限る。CC BY のデータでも、外部への公開は利用者の確認が要る。
- **モデルを公開するとき**は、学習データの帰属表示を model card に書く。
  - LibriTTS-R: CC BY 4.0（Koizumi et al. 2023）
  - Emilia-YODAS: CC BY 4.0。Amphion の Emilia / Emilia-Large の論文、元の YODAS2（YouTube の CC 動画）
  - AISHELL-3: Apache 2.0（Shi et al. 2021）
- Emilia の gate の同意文の扱い
  - 補償の条項と、営利企業の雇用主を拘束する条項がある。モデル公開の前に、利用者が文言を確認する。
  - dataset-survey.md の記述（「非商用の研究と教育」限定）とは食い違う。今回の確認では、その文言は無かった。

## 6. 未確認・リスク

| 項目 | 内容 | 対処 |
|---|---|---|
| Emilia-YODAS/ZH の時間 | 公称 0.3k h と、大きさからの推定 約 550 h が合わない | 時間（`max_hours_per_shard`）で止めるので、どちらでも入力は約 43 h になる |
| Emilia-YODAS/EN の json | 実物は見ていない（ZH と同じキーと見ている） | `dnsmos` が無ければ、`select` の `missing: drop` で全部落ちて 0 件になる。最初の数分で `worker0.log` の件数を見る |
| LibriTTS-R の列名 | カードによる | 違えば、開いた時点で止まる。そのときは `hojo_jp/data/sources/parquet.py` の preset を直す |
| AISHELL-3 の取得速度 | OpenSLR が遅いと、律速になる | 取得元を `AISHELL3_URLS` で替える。取得を先に始める |
| whisper-large-v3-turbo の速さ | 未計測 | 最初の shard の `asr` の s/h を見る |
| 中国語の多話者判定 | 声調による F0 の誤検出 | summary の `multi_speaker_suspected` の率を見る |
| J1 からの回復 | 英中が戻り切るかは未知 | 4.3 節の判定と、次の手 |
| 学習の重みの精度 | bf16 に丸めた書き出しから始める | 4.3 節 |
| 依存 | `zhconv` は使っていない（`zh_to_simplified: false`）。新しい依存は無い | — |
