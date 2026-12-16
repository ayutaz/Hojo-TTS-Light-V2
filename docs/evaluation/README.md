# 日本語 TTS の自動評価（`hojo_jp.eval`）

作成日: 2026-12-16。対象: Hojo-TTS-Light V2 日本語化の評価基盤。
根拠にした資料: [related-work.md](../research/related-work.md) の第 0.3 節と第 5 節、[cutetts-jp-review.md](../research/cutetts-jp-review.md)、CuteTTS-jp の `scripts/evaluate_japanese_cer.py`・`measure_asr_floor.py`・`src/cutetts/training/{yomi,reading,evalstats}.py`。

## 1. 使い方

```bash
# 合成済みの音声ディレクトリ（{id}.wav）を評価する、または合成関数を呼んで評価する
.venv/bin/python -m hojo_jp.eval --config configs/eval/standard_vast.yaml
.venv/bin/python -m hojo_jp.eval --config configs/eval/cutetts_compat.yaml --set limit=20

# 複数のシステムを 1 つの表に並べる（1 つ目との対応ありの差・95% CI・MDE つき）
.venv/bin/python -m hojo_jp.eval --compare runs/eval/a/report.json runs/eval/b/report.json \
    --metric cer_reading --metric cer --group subset:in_domain --out cmp.md

# CuteTTS-jp の metrics.json を同じ表に入れる（入力の frontend は必須）
.venv/bin/python -m hojo_jp.eval --import-cutetts metrics.json --frontend accent --out cutetts.json
```

| モード | 音声の出どころ | 用途 |
|---|---|---|
| `audio_dir` | `audio_dir/{id}.wav`（`audio_pattern` で変更可） | 他のモデル（CuteTTS-jp ほか）の出力、別マシンで合成した音声 |
| `synth` | `synth.spec` の合成関数（`hojo_torch` / `hojo_onnx` / `pkg.mod:factory`）を呼ぶ。音声は `output_dir/audio/` に保存 | 学習中のチェックポイント、公式 torch 経路、ONNX CPU 経路。`synth.perf` で RTF・初回音声遅延・ピークメモリも測る |
| `real` | 各項目の `target_audio`（同じ文の人間の録音） | ASR 自体の誤り率（床）を**同じ手順で**測る |

出力は `output_dir/report.json` と `report.md`。`meta` に実験 ID、git の commit と dirty、システム名・チェックポイント・**入力 frontend**（必須。無いと設定の読み込みで止まる）、設定全体、評価セットの名前・版・content_sha256、ASR の全設定、読みの変換器、パッケージの版、ホストを残す。

J1 の最終モデルの評価一式（読み・未学習話者 zero-shot と SIM・英中の維持・CUDA と ONNX の速さ）は [j1-final.md](j1-final.md)（`python -m hojo_jp.eval.final`）。

## 2. 指標の定義

| 列 | 定義 | CuteTTS-jp との関係 |
|---|---|---|
| `cer` | NFKC → `[\s、。「」『』・…‥！？!?,.\-―ー~〜"'()（）]` を削除 → Levenshtein / 参照長 | **同一**（`normalize` と `cer` の移植）。「ー」も消える |
| `cer_reading` | 両辺を pyopenjtalk(-plus) の `run_frontend` の `read`（記号・フィラー・その他を除く）→ 平仮名 → 句読点と「ー」を削除、そのうえで `cer` | **同一**（`reading_form` / `reading_cer` の移植）。CuteTTS-jp の「読みCER」= 30.94 / 13.38 / 7.12 / 5.59 |
| `cer_numeric` | 両辺の漢数字を算用数字にしてから `cer` | **同一**（`to_arabic_numerals` の移植） |
| `cer_std` | NFKC → `[\p{P}\p{S}\s]` を削除（「ー」と濁点は残す） | 追加。related-work §5.7 の標準 |
| `kana_cer` | かな出力の ASR（kana-whisper）を、検証済みの読み（`EvalItem.reading`）と比較。両辺を NFKC・カタカナ化・記号除去 | 追加。Sarashina 型の Kana-CER |
| `sim` | 話者埋め込みの cos 類似度（主: WavLM-large＋ECAPA、Seed-TTS-eval と同じ。併記: CAM++、wavlm-base-plus-sv） | 追加（CuteTTS-jp は未公開） |
| `duration_ratio` / `chars_per_s` | 同じ文の実録音との長さの比 / 発話区間あたりの文字数 | 追加 |
| `f0_rmse_cent` / `log_f0_corr` / `vuv_error` | 実録音と MFCC の DTW で時間を合わせ、両方有声のフレームで比較（YIN、無声は 0） | 追加 |
| `mos_*` | UTMOS22 / UTMOSv2 / DNSMOS（任意）。アクセント誤りを捉えず平均 F0 に偏るので補助 | 追加 |

集計: 文ごとの値の**平均（macro）が主**で、CuteTTS-jp の `cer_mean` / `cer_reading_mean` と同じ。必ずパーセンタイル・ブートストラップの 95% 信頼区間を付ける（30 文では検出限界が 6.9pt で順位を読み違えた事例がある）。`micro`（誤り総数 / 参照文字総数）、中央値、CuteTTS-jp 式の p90、最大長に張り付いた行を除いた平均も出す。カテゴリ別・subset 別にも同じ集計をする。2 つの実行の比較は**項目 id で対応づけ、文が一致しない行は捨てて数を表示する**（位置で対応づけない）。

失敗の検出（行ごとの `flags`。CER とは別勘定）:

| flag | 判定 |
|---|---|
| `truncated_end` / `truncated_start` | 参照の末尾（先頭）が、最良一致の接頭辞の外に max(2 字, 参照長の 10%) 以上残る（文末欠落） |
| `extra_tail` | 仮説の最良一致の接頭辞の後に同じ量以上の余り（末尾の余計な発話） |
| `repetition` | 同じ 1 字が 5 回以上、または 2 字以上の単位が 3 回以上連続し、参照より多い |
| `runaway` | 仮説長 / 参照長 > 2 かつ 5 字以上多い |
| `asr_disagreement` | 主 ASR と副 ASR（非自己回帰の parakeet / ReazonSpeech NeMo）の文字の食い違いが 30% 超（ハルシネーションの疑い） |
| `silent` / `nonfinite_audio` / `empty_transcript` | 全体が無音 / NaN・Inf / 書き起こしが空 |
| `long_leading_silence` / `long_trailing_silence` / `long_pause` | 前後の無音 > 1.0 s、内部の無音 > 1.5 s（-40 dBFS 未満） |
| `hit_max_length` | 長さが最大生成長（`max_duration_s`）− 0.5 s 以上。CuteTTS-jp と同様に停止の失敗として別勘定 |
| `generation_failed` | 合成の例外、音声ファイルが無い、空 |

閾値はすべて `metrics.failures` で変えられる（`FailureThresholds`）。

## 3. CuteTTS-jp と同じ条件で測るには

`configs/eval/cutetts_compat.yaml` を使う。揃える条件:

1. ASR: `kotoba-tech/kotoba-whisper-v2.0`、transformers の `generate(language="ja", task="transcribe", max_new_tokens=128)`、CUDA では fp16、greedy（`backend: hf_whisper`）。Mac の `mlx_whisper` は同じ重みの MLX 変換で、ビット単位では一致しない。
2. 正規化と読み: 上の表の `cer` と `cer_reading`（`reading_converter: pyopenjtalk_cutetts`、pyopenjtalk-plus）。
3. 評価セット: v3（in_domain 600 + out_of_domain 12 + phonetic 10）。**見出しの値は `by_subset.in_domain` の平均**で、全体の平均ではない。
4. 合成: voice_clone、全文で共通の参照音声（CuteTTS-jp の `assets/default_reference.wav`）、seed 42、1 文 1 回。
5. 入力 frontend を `system.frontend` に必ず書く。30.94% は frontend なしの未学習モデル、7.12% は `accent` frontend の公開モデルで、条件が違う（frontend を揃えると 30.94% → 13.38%）。
6. 床: 5.59%（読み）/ 10.42%（文字）は v3 ではなく、**gol の人間の録音 40 文（通常文、`measure_asr_floor.py` の plain）**。`configs/eval/cutetts_asr_floor.yaml`（`mode: real`）で同じ手順で測り、`by_category.normal` を見る。

CuteTTS-jp の結果（`metrics.json`）は `--import-cutetts` で取り込み、行 id `"{subset}-{index:03d}"` で Hojo の結果と対応づけて比較できる。

## 4. 評価セット

詳細は [eval_sets/README.md](../../eval_sets/README.md)。音声はリポジトリに置かない。

| セット | 件数 | 所在 | 備考 |
|---|---:|---|---|
| CuteTTS-jp v3 | 622（期待値） | 未入手。`python -m hojo_jp.eval.sets.cutetts convert|rebuild` | gol-dataset 由来でライセンス記載なし。元ファイルが見つかれば変換して sha256 を固定、無ければ同じアルゴリズムで作り直す（学習 manifest が無いと同じ 600 文にはならない） |
| CuteTTS-jp 固定文 | 22 | `eval_sets/cutetts_jp_fixed/` | Apache-2.0。数字・単位・固有名詞 12 + 音韻 10、読み付き |
| hojo_ja_cat_v1 | 120 | `eval_sets/hojo_ja_cat_v1/` | CC0。normal / number / proper_noun / long / alnum_mixed / short 各 20、全件に検証済みの読み |
| JSUT basic5000 | 5000 | `eval_sets/jsut_basic5000/fetch.py` → `data/eval/` | 人手のかな（jsut-label）で Kana-CER。テキストは置かない |
| jvs_unseen_v1（参照音声） | 60（期待値） | `eval_sets/jvs_unseen_v1/build.py` | 男女 10 話者ずつ × 参照長 short/mid/long。劣化版（雑音・電話帯域・クリップ）は seed 固定で生成 |

## 5. ASR バックエンド

`asr.primary` / `asr.secondary` / `asr.kana` に `{backend, model, ...}` を書く。`model` はプリセット名（`kotoba-whisper-v2.0`、`whisper-large-v3`、`whisper-large-v3-turbo`、`kana-whisper`、`whisper-small`、`parakeet-tdt_ctc-0.6b-ja`、`reazonspeech-nemo-v2`）か HF の id。

| backend | 実行環境 | 依存 |
|---|---|---|
| `hf_whisper` | GPU / CPU | transformers（core） |
| `faster_whisper` | GPU（fp16）/ CPU（int8） | `eval` extra |
| `mlx_whisper` | Apple silicon | `eval` extra（macOS arm64 のみ） |
| `nemo` | GPU | 手動で `nemo_toolkit[asr]` |
| `parakeet_mlx` | Apple silicon | 手動で `parakeet-mlx` |
| `mock` | テスト | なし |

既定のデコード: `language="ja"`、temperature 0（fallback なし）、initial prompt なし、`condition_on_previous_text=False`、`remove_diacritics` は使わない。30 秒を超える音声は transformers の long-form で書き起こす。

## 6. Mac での確認（2026-12-16）

つくよみちゃんコーパス（`ayousanz/tsukuyomi-chan-ljspeech`、手元のキャッシュ 24 本）の人間の録音を `mode: real`、主 ASR は kotoba-whisper-v2.0 の MLX 版（キャッシュ済み、ダウンロードなし）で評価した（`configs/eval/mac_smoke_real.yaml`）。

| 指標 | 値（n=24） |
|---|---|
| `cer_reading` | 3.66% [2.08, 5.44] |
| `cer` | 6.65% [4.15, 9.22] |

24 本で約 11 秒。副 ASR（whisper-large-v3-turbo の MLX 版）、SIM（wavlm-base-plus-sv）、F0、UTMOS22 を含む全経路も 4 本で通した。CuteTTS-jp の床（gol の 40 文で 5.59%）とは音声も ASR の実装も違うので、値そのものは比べない。

推論性能ハーネス（`hojo_jp.eval.perf.measure`、アダプタ `hojo_torch` / `hojo_onnx`）の Mac での参考値（日本語 2 文、ウォームアップ 1 回、他の処理と同時に走っていたため参考値。FAL には参照音声の登録 約 0.5 秒を含む）:

| 経路 | RTF | FAL | peak RAM |
|---|---|---|---|
| ONNX（CPU） | 0.54 | 1.0 s | 3.8 GB |
| torch MPS stream | 0.52 | 0.15 s | 1.8 GB（VRAM 2.3 GB） |
| torch CPU offline | 0.43 | 全体時間 | 3.2 GB |
| torch CPU stream | 2.25 | 0.76 s | 2.9 GB |

`hojo_onnx` は重みが ONNX に焼き込まれているので学習中のチェックポイントは受けられない（学習中のモデルは `hojo_torch` の `checkpoint`）。J1 の checkpoint は tokenizer を拡張しているので `hojo_torch` でも読めない。`scripts/eval_checkpoint_chunking.py` で評価する（[chunked-synthesis.md](chunked-synthesis.md) の 6.3 節）。

長い入力を文と句で分けて合成する「分割合成」（`chunk_max_chars`、既定は無効）は、`hojo_torch`・`hojo_onnx` の adapter と学習中の評価フックで使える。分け方・末尾の扱い・使い方は [chunked-synthesis.md](chunked-synthesis.md)。

## 7. 未解決

- CuteTTS-jp v3 の 600 文の元ファイルが未入手（利用者に確認中）。作り直した版は CuteTTS-jp の数値と直接は比べられない。
- WavLM-large＋ECAPA（UniSpeech のチェックポイント）、CAM++、NeMo、kana-whisper、UTMOSv2、DNSMOS は実際の重みでは未確認（GPU 環境で確認する）。
- Mac の `mlx_whisper` と transformers の kotoba-whisper の出力の差は未測定。
- JVS が Hojo の事前学習に含まれるかは未確認（含まれていれば「未学習話者」にならない）。
