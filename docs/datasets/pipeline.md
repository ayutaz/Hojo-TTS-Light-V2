# 音声の前処理パイプライン（`hojo_jp.data.pipeline`）

- 作成日: 2026-12-16
- コード: `hojo_jp/data/pipeline/`、テスト: `tests/data/pipeline/`、設定: `configs/data/`
- 実行: `python -m hojo_jp.data.pipeline --config configs/data/xxx.yaml`（リポジトリのルートから。上流の `model/` を import するため）

## 1. 全体の流れ

入力は `RawUtterance`（`source, utt_id, speaker_key, audio(float32 mono), sample_rate, text, text_source, meta`）の列です。ローダは別担当の `hojo_jp.data.sources` にあり、パイプラインは形（`types.RawUtteranceLike`）と `Source` プロトコル（`list_shards()` / `iter_utterances(shard=, limit=)`）だけに依存します。

| `source.kind` | 内容 |
|---|---|
| `source` | `target: "hojo_jp.data.sources.gol:GolSource"` と `kwargs` でアダプタを作り、`shards`（省略時は `list_shards()`）の順に読む。`limit_per_shard` も指定可 |
| `python` | `target: "module:callable"` が返す任意の iterable |
| `audio_dir` | 手元の wav/flac と任意の書き起こし JSONL（確認用） |
| `synthetic` | 合成音（テストとベンチマーク用） |

段階は次の順に実行します。どれも設定の節を消すか `enabled: false` にすれば止まります。

| 段階 | モジュール | 内容 | 主な落とす理由 |
|---|---|---|---|
| resample | `audio.py` | 24 kHz へ変換（torchaudio の sinc、kaiser_best 相当） | `low_sample_rate`（任意） |
| trim | `audio.py` | 先頭と末尾の無音を切る（Silero VAD v5 の ONNX、または簡易なエネルギー判定）。途中のポーズは残す | `no_speech` |
| loudness | `audio.py` | BS.1770-4 の積分ラウドネスで -23 LUFS に。ピークは -1 dBFS を超えないよう利得を下げる（リミッタは掛けない） | `silent` |
| length | `audio.py` | 1〜20 秒 | `too_short` / `too_long` |
| text | `text.py` | `hojo_jp.text`（Mecari）で解析し、解析 JSON と読みを付ける。秒/文字で音声とテキストの対応を確かめる | `empty_text` / `no_lexical_content` / `analysis_failed` / `text_audio_length_mismatch` |
| quality | `quality.py` | DNSMOS P.835、クリッピング、WADA-SNR、BGM・効果音・複数話者の簡易判定 | `low_dnsmos` / `clipping` / `low_snr` / `bgm_suspected` / `multi_speaker_suspected` など |
| asr | `asr.py` | ASR（既定は kotoba-whisper-v2.0）で書き起こし、読み CER と素 CER で原文との一致を測る | `asr_mismatch` / `too_long_for_asr` / `asr_failed` |
| features | `features.py` | AudioVAE の mu `[T,64]` と ECAPA の埋め込み 256 次元を一括で作る | `nonfinite_latent` など |

- 各段階は、生きている発話だけを受け取り、`accept` か `reject(理由, 詳細)` を記録します。落とした発話も消さずに `records/` に理由つきで残すので、段階ごとの採用率を後から数えられます。
- 処理は `batch_size` 件ずつ全段階に通し、終わった発話は波形のハッシュを取ってから波形を捨てます（メモリを抑えるため）。

## 2. 出力形式（CuteTTS-jp の `shard-v1` に揃えた）

```
<output_dir>/
  manifest.json                 データセットのバージョン、設定のハッシュ、コードの commit、ソース shard 一覧、合計
  latents/meta.json             VAE latent の store（CuteTTS-jp の LatentCacheReader でそのまま読める）
  latents/shard-00000.bin|.idx
  speaker/meta.json             ECAPA の store（SpeakerEmbeddingCacheReader でそのまま読める）
  speaker/shard-00000.bin|.idx
  manifest/shard-00000.jsonl    採用した発話（CuteTTS-jp の Utterance の列＋追加の列）
  text/shard-00000.jsonl        読みと Mecari 解析 JSON（utterance_id で対応）
  records/shard-00000.jsonl     全入力の判定（段階ごとの accept/reject、理由、測定値）
  shards/shard-00000.done.json  完了マーカーと shard の統計
  stats/summary.json            スループットと採用率の集計
  splits/assignments.jsonl      後処理（重複排除・話者クラスタ・split）の結果
  splits/report.json
```

- `.bin` はヘッダの無い little-endian float16 の連結で、1 発話が `[T,64]`（speaker は `[1,256]`）。`.idx` は `"<utterance_id>\t<byte offset>\t<行数>\n"`。`meta.json` は CuteTTS-jp の `CacheMeta` と同じキー（`vae_checkpoint_sha256`、`preprocessing_version`、`sample_rate`、`latent_dim`、`dtype`）に `cache_format: "shard-v1"`、`record_kind`、`row_dim`、`frame_rate` を足したもの。`vae_checkpoint_sha256` には Hojo の `cuda/audio_vae/model.safetensors` の sha256（`8bccc2c2…cfe9`）が入ります。
- **latent は正規化前の posterior mean（mu）**です。`speech_bias_factor` / `speech_scaling_factor` は学習・推論の forward で掛けます（`docs/research/vae-compatibility.md`）。
- speaker は float16 で、ECAPA の出力 `embedding` は L2 正規化済み（ノルム 1.0000 を確認）。CuteTTS-jp の speaker-v2 と同じ形です。
- 確認: Mac の試運転の出力を CuteTTS-jp の `LatentCacheReader` / `SpeakerEmbeddingCacheReader` で読めました。
- `manifest/*.jsonl` の列: `utterance_id, dataset_id, audio_ref, text_raw, speaker_id, duration, sample_rate, language`（ここまで CuteTTS-jp と同じ意味）、ソースが渡せば `game_id, text_normalized, quality_score`、加えて `reading, text_source, orig_duration, latent_frames, audio_sha256, asr_text, metrics, shard, source_shard`。
  - `duration` は**保存した 24 kHz 波形（trim 後）の長さ**、`sample_rate` は**元の音声のサンプルレート**です（CuteTTS-jp と同じ意味）。trim を有効にすると `duration` は元の長さより短くなります。
- `audio_sha256` は 24 kHz・16 bit PCM にした最終波形の sha256（完全重複の検出用）。

### utterance_id

決め方（`writer.utterance_id_of`）:

1. ソースが `meta["utterance_id"]` を渡せばそれ。
2. `writer.id_style: cutetts` かつ gol なら `gol:<game_id>:<ファイル名>`（CuteTTS-jp の `manifests-v2` と同じ形。拡張子つき）。
3. `utt_id` が `"<source>:"` で始まればそのまま（`hojo_jp.data.sources` の gol は `gol:<game_id>:<speaker_hash>/<FilePath>`）。
4. それ以外は `"<source>:<utt_id>"`。

- 元の `utt_id` は manifest の `source_utt_id` に残します。
- **注意**: `hojo_jp.data.sources.gol` の id は話者ディレクトリを含むので、CuteTTS-jp の id（ファイル名だけ）とは既定では一致しません。1 対 1 で結ぶときは `id_style: cutetts` を使います（`configs/data/gol_cutetts_compat.yaml`）。同じ game の中でファイル名が重複すると shard 内で例外になります（CuteTTS-jp も同じ前提）。moe の id の対応は未確認です。
- 入力の shard 名は `meta["source_shard"]`、無ければ `meta["tar"]`、`meta["shard"]`。`kind: source` で読むと、アダプタの shard 名（gol は game）が入ります。
- `audio_ref` は `meta["audio_ref"]`、無ければ gol の meta から `<tar>::<speaker_hash>/<FilePath>` を作ります。`is_generic_speaker`（「？？？」などの総称話者）も manifest に残します。

### CuteTTS-jp と揃えられない点

| 点 | 内容 |
|---|---|
| shard の切り方 | CuteTTS-jp は `.bin` を 1 GiB ごとに切りますが、こちらは処理単位（`shard_size` 件）ごとに 1 本です。読む側は `shard-*.idx` をすべて読むだけなので互換です。 |
| trim と音量正規化 | CuteTTS-jp は元の波形全体をそのまま encode しています。既定の設定では trim と loudness を掛けるので、latent の長さと値が CuteTTS-jp の manifest の `duration` と合いません。1 対 1 で作り直すときは `configs/data/gol_cutetts_compat.yaml`（trim と loudness なし、1〜30 秒）を使います。 |
| リサンプル | CuteTTS-jp は torchaudio の既定、こちらは kaiser_best 相当（`resample.quality: default` で同じにできる）。 |
| テキスト | CuteTTS-jp の `reading` は pyopenjtalk の `read`。こちらは `hojo_jp.text`（Mecari）の読みで、readings モデルが無いときは pron 由来（「きょー」の形）になります。 |
| speaker_id | CuteTTS-jp は gol の話者ハッシュだけ、こちらはソースの `speaker_key`（gol は `gol/<game_id>/<speaker_hash>`）をそのまま書きます。CuteTTS-jp の `voice_cluster_id` / `split_group_id` / `split` は持たず、後処理（第 5 節）で作り直します。匿名化はしていません（公開時の扱いは `docs/research/cutetts-jp-review.md` 7.3 節）。 |

## 3. 中断と再開、並列

- shard は `*.tmp` に書いてから名前を変え、最後に `shards/shard-XXXXX.done.json` を書きます。再実行すると完了マーカーのある shard は飛ばし、それ以外は最初から書き直します。
- 入力の順番が決まっていることが前提です（ソースは決定的な順に列挙すること）。飛ばす shard の入力も読み進めるので、ソースは波形の読み込みを遅延させると速くなります。
- `--num-workers N --worker-index i` で、`shard id % N == i` の shard だけを処理します（1 GPU を複数プロセスで分ける、GPU ごとに 1 プロセスなど）。全員が終わったら `--summary-only` で集計し直します。各ワーカーは全入力を読み進める（gol のソースは波形を読み込み時に復号する）ので、読み込み（実測 2 s/h）はワーカー数ぶん重複します。
- `limit_hours`（または `--limit-hours`）で、入力が指定時間に達した shard で止まります。複数ワーカーでは合計の時間で、各ワーカーは `limit_hours / N` で止まります。
- 1 台の中の推奨（RTX 4090 24 GB・32 CPU）は第 10 節。

## 4. データセットのバージョン

`manifest.json` の `dataset_version` は、次の 3 つを並べた JSON の sha256 の先頭 16 桁です。

1. 設定のハッシュ（`config_sha256`。`output_dir`・`limit_hours`・`batch_size`・`name`・`runtime` は除く）
2. コードの commit（`git rev-parse HEAD`。`hojo_jp/`・`model/`・`configs/` に未 commit の変更があれば `code.dirty: true`）
3. ソース shard の一覧（`meta["source_shard"]` の集合を並べ替えたもの）

`manifest.json` には、設定そのもの、VAE と ECAPA の重みの sha256（`provenance.features`）、合計値も入ります。

## 5. 後処理: 重複排除、話者クラスタ、split（`--postprocess`）

全 shard が終わったあとに `python -m hojo_jp.data.pipeline --config ... --postprocess` を実行します（設定は `runtime.postprocess`）。

1. 重複排除（`dedup.py`）
   - 音声の完全一致（`audio_sha256`）。
   - 近重複: 正規化テキストが一致し、長さの差が max(0.15 秒, 3%) 以内で、ECAPA のコサインが 0.95 以上（latent の平均・標準偏差を渡せば、そのコサインも 0.98 以上）。ECAPA は同じ話者の別の台詞でも 0.9 前後になるので、テキストの一致を必須にしています。
   - 残す方は品質（既定 `quality.dnsmos_ovrl`）が高い方、無ければ id の辞書順。
2. 話者クラスタ（`split.py`、CuteTTS-jp の `voice_clusters.py` を流用）
   - speaker_key ごとの重心（外れ値 20% を除いた平均）から、完全連結の `voice_cluster_id`（参照と目的の組を作る単位）と単連結の `split_group_id`（split の単位）を作ります。閾値は CuteTTS-jp が実データで決めた 0.92。同じ声優が演じた別キャラクターは `split_group_id` で束ねられます。
3. split
   - `split_group_id` ごとにハッシュで決定的に割り当て、時間の比率（既定 98/1/1）を満たすように詰めます（話者のリーク防止）。
   - 同じ正規化テキストが train と val/test にまたがる場合は、train 側を除きます（`text_leak_policy: drop_train`。テキストのリーク防止）。
   - `check_leakage` で話者グループ・speaker_key・テキスト・音声ハッシュの漏れと、split 間で最も近い話者の組を報告します。

規模の見積もり（担当の CPU 実測）: 1 万 speaker_key のクラスタが 0.16 秒、30 万発話で重複排除 1.6 秒・split 0.5 秒。単連結の成分が 2 万キーを超えると完全連結が行列を持てず例外になるので、閾値を上げて対処します。

## 6. スループットと採用率の計測

- 各 shard の完了マーカーに、入力時間、採用時間、段階ごとの所要秒（`source` は読み込み、`write` は書き出し）、段階ごとの落とした件数と時間が入ります。
- 実行の最後（または `--summary-only`）に `stats/summary.json` と次のような表を出します。`s/h` は**入力音声 1 時間あたりの処理秒**です。

```
shards=2 inputs=6 accepted=4 (66.7% of utterances, 84.4% of hours)
input 0.005 h -> accepted 0.004 h; wall 2.9 s = 621.9 s per input hour (RTF 0.1728)
stage       reached rejected    pass       s/h  reasons
resample          6        0  100.0%       4.1
trim              6        1   83.3%      13.9  no_speech=1
...
```

- 段階の中の内訳（`quality.dnsmos`、`asr.asr`、`features.vae` など、各段階の `timings`）も shard ごとに `stage_detail_seconds` として完了マーカーと `summary.json` に入り、表の下に `detail (s/h)` として出ます。
- 進捗: `runtime.progress_every`（既定 500、`--progress-every`、0 で無効）件ごとに、shard 内の件数・入力時間・s/h と、段階ごと・内訳ごとの秒をログに出します（`progress shard 0: 200/500 items, ...`）。
- Vast.ai で「10 時間分で前処理速度と採用率を測る」には `configs/data/vast_bench_local.yaml`（tar を手元に置く。`scripts/vast_jobs/p1_bench_local.sh`）か `configs/data/vast_benchmark_10h.yaml`（HTTP の範囲読み出し）を使います（`limit_hours: 10`）。

## 7. 既定の閾値（出発点。実データの分布で調整する）

| 段階 | 設定 | 既定 | 根拠 |
|---|---|---|---|
| length | `min_sec` / `max_sec` | 1 / 20 秒 | 依頼の例。CuteTTS-jp は 1〜30 秒 |
| text | `max_seconds_per_char` / `min_seconds_per_char` | 0.40 / 0.04 | 0.40 は CuteTTS-jp の実測（超えるとテキストが途中で切れた発話。学習で停止しなくなった）。0.04 は推定 |
| quality | `min_dnsmos_ovrl` | コード 3.0、配布設定 2.5 | 3.0 は Emilia の選別値として記憶している値（出典未確認）。Mac の確認でスタジオ収録のつくよみちゃん（22.05 kHz）が 2.24〜3.15 で、3.0 では 24 本中 18 本が落ちた。音量（-23/-16 LUFS/無加工）による差は ±0.3 程度 |
| quality | クリップ率 / 平坦部率 | 0.1% / 0.1% | 平坦部は振幅に依らずに検出（正規化後でも拾える） |
| quality | `min_wada_snr_db` | 15 dB | 明らかに雑音の多いものだけを落とす控えめな値 |
| quality | BGM・効果音・複数話者 | 第 7.1 節 | 簡易判定。限界あり |
| asr | `max_cer`（読み）/ `max_raw_cer`（素） | 0.20 / 0.30 | CuteTTS-jp で人間の録音を kotoba-whisper にかけた床が読み CER 5.59%・素 CER 10.4% |

- quality は全チェックを回し、理由は clipping → low_snr → low_dnsmos → bgm_suspected → sfx_suspected → multi_speaker_suspected の順で最初のものを `reason` に、全部を `detail.reasons` に残します。
- ASR の読み CER は CuteTTS-jp の `evaluate_japanese_cer.py` と同じく NFKC・句読点と空白の除去・長音「ー」の除去・カタカナ→ひらがなをします。違いは、記号を Unicode の分類（P/S/Z/C）ですべて消すこと（CuteTTS-jp は固定の一覧）と、読みが Mecari の pron 由来になりうること。原文が ASR 由来の発話は `detail.comparison = "asr_vs_asr"` で区別します。
- ASR は `asr.backend` の登録表（`register_backend`）で差し替えられます。一括の書き起こしが失敗したら 1 本ずつやり直します。

### 7.1 簡易判定の限界（quality）

- BGM: 谷のフレームの音量が発話から -35 dB 以内で、同じ周波数に山が立ち続ける割合が 0.85 以上。持続音（パッド・和音）向けで、旋律の動く BGM や声に隠れた BGM は見逃します。
- 効果音: 孤立した短い過渡音が 3 回以上かつ 1 回/秒以上。発話と重なる効果音は苦手です。
- 複数話者: 0.5 秒ごとの F0 中央値の二峰性（差 7 半音以上など）。声の高さが近い話者どうしは見逃し、叫び声への跳躍は誤検出しえます。ECAPA の窓ごとの埋め込みを `embed_fn` で渡す口があります（閾値の既定は無し）。
- WADA-SNR は純音のような合成音では値が張り付きます。

## 8. Mac での実測（M4 Max、CPU、参考値）

試運転: `assets/demo.mp4` の断片 6 本（日本語ではなく英語と中国語）と、HF キャッシュにあったつくよみちゃんコーパス 24 文、計 30 本・166 秒を `configs/data/smoke_mac.yaml` 相当で全段階に通しました（ASR は whisper-base）。

| 段階 | 入力 1 時間あたりの処理秒 | 備考 |
|---|---:|---|
| resample | 1〜4 | |
| trim（Silero） | 約 10 | |
| loudness | 約 1.3 | |
| text（Mecari） | 約 14 | 初回は解析器の読み込みで数十秒 |
| quality | 約 180〜250 | 9 割が DNSMOS（短い音声も 9 秒窓に繰り返すため） |
| asr（whisper-base、CPU） | 約 130〜170 | GPU の kotoba-whisper は未測定 |
| features（VAE＋ECAPA、CPU） | 約 600〜720 | 実時間係数は VAE 0.15、ECAPA 0.046 |
| 全体 | 約 560（RTF 0.16） | 採用 13/30（ASR 不一致 9 は whisper-base の誤認識が主） |

- 結果: 30 本中、無音 1・短すぎ 1・テキスト無し 4・DNSMOS 2・ASR 不一致 9 で、13 本を採用（時間で 54.8%）。latent は `[T,64]`、std 2.9〜3.3（`latent_stats.json` の 3.29 と同程度）、埋め込みのノルム 1.0000。
- 一致の確認: VAE は上流の `_encode_wav_batch` と完全一致、ECAPA は `_encode_speaker_embeddings` と 1e-5 以内。VAE は因果畳み込みなので右パディングして束ねても一致し（最大差 3.8e-6）、長さ順にバッチ化しています。ECAPA は注意プーリングがありパディングで結果が変わるので、同じ長さどうしだけ束ねます。fp16 保存による丸め誤差は最大 0.0076（値の範囲は ±19 程度）。
- GPU（Vast.ai）での値は `configs/data/vast_benchmark_10h.yaml` で測ります。

## 9. 依存と重さ

新しい依存は足していません（pyproject は変更なし）。DNSMOS と Silero の GPU 実行は、onnxruntime-gpu ではなく torch への移植で行います（第 10 節）。

| 用途 | 使うもの | 重さ |
|---|---|---|
| リサンプル、ラウドネスのフィルタ | torch / torchaudio（既存） | — |
| VAD | Silero VAD v5.1.2 の ONNX を onnxruntime（既存）で実行 | 2.3 MB（初回に GitHub から取得、sha256 を照合） |
| DNSMOS | `sig_bak_ovr.onnx`（P.835、DNS-Challenge commit 82f1b17）を onnxruntime で実行。公式 `dnsmos_local.py` の手順と係数を再現（リサンプルだけ librosa でなく torchaudio） | 1.2 MB（`dnsmos_auto_download: true` で取得、sha256 照合） |
| ASR | transformers（既存）の Whisper。GPU は kotoba-whisper-v2.0（約 1.5 GB）、Mac の確認は whisper-base（281 MB） | — |
| 読み | `hojo_jp.text`（別担当、Mecari）。無ければ簡易なかな正規化。pyopenjtalk があれば使える（任意） | — |
| 設定 | pyyaml（huggingface-hub の依存なので常に入っている） | — |

モデルの置き場所は `~/.cache/hojo_jp/models`（設定の `model_dir` で変更可）と HF のキャッシュです。

## 10. 速度の改善（2026-12-16）

### 10.1 出発点（Vast RTX 4090 + 32 CPU、1 プロセス、gol の tar を手元に置いて読む）

入力 2.41 時間（2,000 発話）に 694 秒 = **入力 1 時間あたり 288 秒**。段階別: quality（DNSMOS）299 / asr 109 / resample 89 / trim 88 / loudness 76 / features 28 / source 5 秒。CPU 3100 % 張り付き、GPU 使用率ほぼ 0 %。onnxruntime は CPU 版（providers: Azure, CPU）で DNSMOS も CPU。`features: VAE batch of 32 failed; retrying one by one` が出た。

### 10.2 原因と対策

| 原因 | 対策 |
|---|---|
| スレッドの過剰。コンテナは cgroup で 32 CPU に制限されているのに、torch と onnxruntime はホストのコア数ぶんスレッドを作る。Mac では resample 0.6 ms・loudness 1.2 ms / 発話なのに、Vast では 40 ms 前後だった | `runtime.py` の `configure_threads`: `cpu.max`（cgroup v2）か `cfs_quota_us`（v1）と affinity から使える CPU 数を求め、`// ワーカー数` を torch の intra-op に。onnxruntime のセッションも同じ数（`runtime.num_threads: auto`、`--num-threads`） |
| DNSMOS が CPU（onnxruntime-gpu が無い） | DNSMOS P.835 を torch に移植（`dnsmos_torch.py`）。全発話の 9.01 秒窓をまとめて GPU で推論（`dnsmos_backend: auto` は cuda なら torch、CPU では従来の onnxruntime） |
| Silero VAD が CPU で 32 ms チャンクごとに逐次 | Silero v5 を torch に移植（`silero_torch.py`）。encoder は状態に依存しないので全チャンクを一度に通し、LSTM だけを時間方向に回す |
| resample・loudness が 1 発話ずつ CPU | 同じサンプルレートの発話をゼロ詰めで束ね、デバイス上で一括（`device: auto`）。loudness の K 特性フィルタはバッチで計算 |
| VAE のバッチが OOM | `max_batch_seconds: 600` は VAE の活性だけで約 50 GB（CPU で実測 85 MB / 秒。encoder は 24 kHz で 128 ch）。OOM の例外を記録し、バッチを半分に割って再試行し、以後のバッチの上限を失敗した大きさの半分にする。設定は 60 秒（約 5 GB） |
| ASR の log-mel が CPU | Whisper の特徴抽出（torch の STFT）を GPU で（`device=` を渡す） |

onnxruntime-gpu を使わない理由: core 依存の `onnxruntime`（CPU 版、上流の `onnx/infer.py` が使う）と同じ `onnxruntime/` に入るため、同時に入ると壊れる。core から外すのは「extra の追加のみ」の範囲を超え、CUDA 12 と cuDNN 9 の組み合わせ（torch 2.7.1+cu128 同梱の nvidia-* と共有できるか）も実機で確かめる必要がある。torch への移植は重みを同じ ONNX ファイルから読み（`onnx_weights.py` が protobuf を直接読む。onnx パッケージは不要）、onnxruntime との数値一致を Mac のテストで確かめられる。

### 10.3 数値の一致（Mac のテスト）

- DNSMOS: torch（CPU）と onnxruntime（CPU）の raw 出力の差は最大 1.2e-6（M4 Max）。複数発話を 1 回にまとめた結果は 1 本ずつと一致（1e-5 以内）。
- Silero: torch と onnxruntime の確率の差は最大 4.2e-7。Mac CPU でも torch 版の方が速い（ORT 0.41 s に対し torch 0.08〜0.10 s、64 発話）ので `backend: auto` は常に torch。
- resample のバッチ版と 1 本ずつの差は最大 6.0e-7。loudness のバッチ版は既存の `integrated_loudness` と LUFS で一致（テスト）。
- CUDA の経路は Mac では skip。GPU と CPU の一致は Vast で `pytest -m gpu` 相当（CUDA があると走るテスト）で確かめる。

### 10.4 1 台の中の複数プロセス（推奨: RTX 4090 24 GB・32 CPU で 3 プロセス）

- `scripts/vast_jobs/p1_bench_local.sh` は `WORKERS`（既定 3）個のプロセスを起動し、各プロセスに `--cuda-memory-fraction 0.95/WORKERS`、CPU スレッドは `cgroup の CPU 数 // WORKERS`（32 CPU なら 10）。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。モデル（Silero・DNSMOS・kotoba-whisper）は起動前に 1 回だけ取得する。
- GPU メモリの見積り（1 プロセス）: kotoba-whisper fp16 の重み約 1.5 GB、VAE は 85 MB / 秒 × `max_batch_seconds` 60 = 約 5 GB、DNSMOS は 16 窓で 2〜3 GB、ASR バッチ 16。段階のピークは重ならないので 1 プロセス 7 GB 前後、3 プロセスで 24 GB に収まる見込み。上限を超えると VAE はバッチを半分にする。
- 旧設定の約 21 GB は、`max_batch_seconds: 600` の VAE が OOM するまで確保した分。

### 10.5 見込み（未実測。Vast で確かめる）

- 1 プロセス: resample・trim・loudness・DNSMOS が GPU とスレッド修正で各数 s/h、ASR は 20〜45 s/h、features 12 s/h、text（Mecari）と quality の numpy 判定（BGM・F0）が合わせて 30 s/h 前後で、全体 60〜90 s/h（旧 288 s/h）。
- 3 プロセス: CPU の部分が並ぶので 1 台で 25〜40 s/h。1,000 時間なら 1 台 7〜11 時間、4 台で 2〜3 時間。

## 11. 本番の取り込み: gol を N 台で（Phase 2）

- ジョブ: `scripts/vast_jobs/p2_ingest_gol.sh`、ドライバ: `scripts/vast_jobs/p2_gol_ingest.py`（plan / fetch / work / status / finalize）、設定: `configs/data/p2_gol.yaml`（ステージは EXP-002 と同じ）。
- 実行（台ごと。`MACHINE_INDEX` は 0〜N-1）:

```
python -m tools.vast run --session p2gol0 <id> -- \
  env MACHINE_INDEX=0 NUM_MACHINES=4 bash scripts/vast_jobs/p2_ingest_gol.sh
```

- 再開は同じコマンドをもう一度実行する。終わった shard（完了マーカー）とゲーム（`games/<game>.w<k>of<W>.done.json`）は飛ばす。取得に失敗したゲームは `games/<game>.failed.json` に残して飛ばす。
- 台の条件: RTX 4090・32 CPU 前後、ディスク 200GB 以上（tar は既定で 120GB まで置く）、下り 2Gbps 以上（1 台あたり約 800GB を約 80 分で取る。足りないと取得が律速になる）。

### 11.1 計画（ゲームと話者の選び方）

`p2_gol_ingest.py plan` が gol の `metadata.tsv`（リビジョン `3548e28b…` に固定）と tar の大きさから、全台で同じ計画を作る（約 20 秒）。gol のメタデータ由来なので git には入れない（インスタンス上で作るか `data/` に置く）。

1. 話者は `game_id/speaker`。0.5 h 以上の話者を、各 0.25 h まで（話者ごとに seed つきの shuffle。行の順に依らない）。汎用名のハッシュと、10 ゲーム以上に出るハッシュ（206 種）は除く。同じ選択を、取り込み時に各 tar の `index.json` へもう一度かける（`selection_from_mapping`）。
2. held-out: 選ばれる話者が 10 人以上のゲームから、seed つきのハッシュで 5 本を学習から外し、計画の `heldout` に記録する（この取り込みでは落とさない）。
3. 残りのゲームを「選ばれる時間 / tar のバイト数」の大きい順に並べ、選択時間の合計が `TARGET_INPUT_HOURS`（既定 590 h。採用率 69% で約 400 h）に届くまで取る。
4. 台への割り当ては選択時間で均等にする（大きいゲームから、いちばん軽い台へ）。各台は tar の最も小さいゲームから始め（GPU を早く動かすため）、あとは効率の順。
5. 出力の shard id は `順位 × 100` から始まるゲームごとの範囲で、全台を通して重ならない（後でまとめるときに名前を変えずに済む）。

2026-12-16 の計画（N=4、plan_id `13d8c6e84fccd50a`）:

| 項目 | 値 |
|---|---|
| 条件を満たす話者・時間（頭打ち後） | 582 ゲーム、3,783 人、949.6 h |
| 選んだゲーム | 333（ゲームの全体は 5,138 h） |
| 話者 | 2,356 人 |
| 入力（選択時間） | 591.3 h（42.5 万発話） |
| ダウンロード | 3,217 GB（tar 333 本ぶん。ゲームの中央値 9.2 GB、最大 58 GB） |
| 1 台あたり | 約 83 ゲーム、147.8 h、790〜821 GB |
| 推定時間（1 台） | 前処理 約 1.3 時間（32 s/h）。取得が 170 MB/s 以上なら前処理が律速。起動（モデル・metadata の取得）に 5〜10 分 |
| held-out | `2B29228F…`、`F4736E42…`、`D491F243…`、`9E6C9F7C…`、`4630792F…`（計 72 人、18.1 h） |
| metadata に無い tar | `FD8F9FE1…`（未索引。使わない） |

- 頭打ちとダウンロード量はトレードオフになる（同じ 590 h の入力で）: 0.25 h → 333 ゲーム・2,356 人・3.2 TB、0.35 h → 241・1,682 人・2.0 TB、0.5 h → 172・1,179 人・1.2 TB。`MAX_HOURS_PER_SPEAKER` で変えられる（計画ファイル名に入る）。
- 台数を変えると割り当てだけが変わる（選ぶゲームは同じ）。N=5 なら 1 台 118 h・約 640 GB、N=6 なら 99 h・約 540 GB。

### 11.2 1 台の中の流れ

- 取得（1 プロセス、裏で）: 担当ゲームの tar を順に `hf_hub_download` でゲームごとのディレクトリへ落とす（同時に 2 ゲーム。`PARALLEL`）。処理中のほかに置くのは 3 ゲーム（`PREFETCH`）・合計 120 GB（`MAX_TAR_GB`）まで、空きは 20 GB（`MIN_FREE_GB`）残す。落としたら大きさを計画と照合し、オフセット索引を作って `games/<game>.ready.json` を置く。失敗は 3 回まで再試行。全ワーカーが終えたゲームの tar は消す。
- 前処理（`WORKERS` 個、既定 3）: 各プロセスはモデルを 1 回だけ読み、ゲームの順に `ready` を待って、同じ出力先へ追記する（`runner.run(shard_id_base=…, max_shards=100, close_stages=False, write_manifest=False)`。shard は `id % WORKERS` で分担）。選んだ発話が tar に 5% 以上無ければ、そのゲームを記録して先へ進む。最後に `manifest.json` を 1 回書く（ロックで直列化）。
- ログ（`$OUT/logs/`）: `progress.log` と `progress.jsonl`（60 秒ごと。ゲーム数・入力時間・採用時間・残り時間の推定・tar の量・空き）、`gpu.csv`（30 秒ごと）、`fetch.log` と `fetch.jsonl`（ゲームごとの取得秒と MB/s）、`worker<k>.log`。
- 集計: `stats/summary.json`（段階ごとの採用率と速度）、`stats/machine.json`（ゲーム別の入力・採用時間、取得の失敗、tar と index の突き合わせの警告）。
- 後処理（重複排除・声クラスタ・split）はしない。全台の `/workspace/data/p2/gol-m<i>` を集めてから別に行う。
- テキストは Linux では簡易なかな正規化になる（pymecari が無い）。Mecari の解析は Mac で行って `text/` を差し替える。
- 単体で使える部品: `python -m hojo_jp.data.pipeline --config ... --source-shards <game> --shard-id-base <n>` で、特定の shard（ゲーム）だけを処理して同じ出力先に追記できる。
