# J1 本番の学習手順（RTX 4090 24GB）

- 設定: `configs/train/j1_prod.yaml`（K=4・batch 16・120k step）、`configs/train/j1_prod_k10.yaml`（K=10 比較・batch 6・10k step）
- ジョブ: `scripts/vast_jobs/p2_train_j1.sh`
- 学習ループの仕様: [trainer.md](trainer.md)。測定値の根拠: [EXP-003](../experiments/EXP-003-j1-train-smoke.md)

K は 1 フレームあたりの時刻 t のサンプル数（`TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES`、上流の既定 10）。上流の `modeling.py` が import 時に環境変数から読むので、config ではなくジョブの環境変数 `K` で決める。

## 1. 手順

1. データを用意する: 前処理の出力（`latents/ speaker/ manifest/ text/ splits/`）を 1 つの `DATA_DIR` にまとめる。各行の `source` に元のデータセット名が入る。`text/` は Mac で Mecari の D 案に解析して送る（Linux では pymecari を作れない）。
2. 参照音声 `/workspace/ref_ja_tsukuyomi.wav`（EXP-001 と同じ）と評価セット `data/eval/hojo_ja_cat_v1_D.json`（リポジトリ内）があることを確かめる。
3. 起動する（Mac から）:
   ```bash
   python -m tools.vast run --session j1 <id> -- \
     env DATA_DIR=/workspace/data/j1 RUN_NAME=j1_prod bash scripts/vast_jobs/p2_train_j1.sh
   ```
4. 止まったら同じコマンドで再開する（`checkpoint.resume: auto`。SIGTERM では step を終えて保存し、終了コード 75 で終わる）。
5. checkpoint（`/workspace/runs/<RUN_NAME>/checkpoints/step-*.pt`、1 個 1.9GB、最新 3 個）は HF の **private** repo に退避する（ADR-005）。退避してから destroy する。

| 環境変数 | 既定 | 意味 |
|---|---|---|
| `DATA_DIR` | （必須） | 前処理の出力。`text/`・`latents/`・`speaker/` が無ければ止まる |
| `RUN_NAME` | `j1_prod` | 出力先 `/workspace/runs/$RUN_NAME` |
| `K` | `4` | t のサンプル数。`TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES` に入る |
| `CONFIG` | `configs/train/j1_prod.yaml` | K=10 なら `configs/train/j1_prod_k10.yaml`（K≥8 で batch 16 のままだと警告） |
| `BATCH` | config の値 | `data.batch_size` を上書き |
| `MAX_STEPS` | config の値 | `run.max_steps` を上書き（LR の曲線は `scheduler.total_steps` で固定） |
| `REF_AUDIO` | `/workspace/ref_ja_tsukuyomi.wav` | 評価フックの参照音声 |
| `EXTRA_OVERRIDES` | なし | 空白区切りの `a.b=c` |
| `HOJO_TTS_HF_DIR` | `/workspace/ckpt/Hojo-TTS-Light-V2` | 公開重み |

`eval.hooks` はリストなので `--override` では要素を書き換えられない。ジョブは config を読んで評価フックの `reference_audio` を `REF_AUDIO` に書き換え、`$OUT/job_config.yaml` として使う。学習ログは `$OUT/train.log` にも残る。

## 2. max_steps の根拠

- 1,000 時間 ÷ 平均 4.8 秒 ≈ 75 万発話。batch 16 なら 1 epoch ≈ 46,900 step。
- 速度は約 80 発話/秒（EXP-003 の中央値 79）＝ 毎時 384 時間分の音声。1 epoch ≈ 2.6 時間。EXP-003 の「1 周 45 分」は計算違い（80 × 4.8 秒 × 3,600 = 384 時間/時）。
- **max_steps 120,000（約 2.56 epoch）** を提案する。学習だけで約 6.7 時間。評価を足すと約 9.5〜10.5 時間（4090 で $4 前後。3 節）。warmup は 1%（1,200 step）、cosine、最終 LR はピークの 0.1 倍。
- データが 1,000 時間より少ないときは、2〜3 epoch になるよう `MAX_STEPS` と `scheduler.total_steps` を一緒に変える（`EXTRA_OVERRIDES="scheduler.total_steps=<N>"`）。
- 混合比（`data.kwargs.source_weights`、例 `{gol: 0.4, ...}`）を使うときは、1 epoch の大きさが `samples_per_epoch` で決まるので、step 数もそれに合わせて計算する。

## 3. 学習中の評価

- 500 step ごと: 各カテゴリ 5 文（30 文）× 2 条件。5,000 step の倍数と最後: 120 文 × 2 条件。
  - 条件 `D`: 学習と同じ D 案の入力（`synth_text`）。条件 `raw`: 原文（`text`）。採点はどちらも原文の読みに対して行う（EXP-001 と同じ読み CER、`pyopenjtalk_cutetts`）。
  - 条件は config の `conditions` に足せる。
- 時間の見積もり（未計測。Mac の CPU で合成の RTF 0.25 を確かめた。4090 では 1 文ずつの AR で RTF 0.1〜0.2 と見込む）: quick（30 文 × 2）で約 30〜60 秒、full（120 × 2）で約 2〜4 分。最初の評価の `eval/time_s`・`eval/synth_s`・`eval/asr_s` で確かめる。生成は 1 文ずつなので、遅ければ複数文をまとめて生成する AR に置き換える余地がある。500 step の学習は約 100 秒なので、毎回 full にすると学習時間がほぼ倍になる。そのため quick と full を分けた。
  - 120k step の合計: quick 216 回で 1.8〜2.7 時間、full 24 回で 0.8〜1.2 時間。学習 6.7 時間に対して約 +40〜60%。重いと感じたら、序盤（〜10k step）を過ぎたあと `eval.every` を 1000〜2000 にする（`EXTRA_OVERRIDES="eval.every=2000"`、`full_every` の倍数に揃える）。
- メモリ: 学習中のモデルを `eval()` のまま使って生成する（別のプロセスで二重に載せない。重みと optimizer の状態はそのまま GPU に残り、生成の分だけが増える）。ASR（kotoba-whisper v2.0、fp16 で約 1.5GB）は評価の間だけ GPU に載せ、終わったら CPU に戻す。学習のピーク（18〜21GB）は評価と同時には起きない。
- ログ:
  - `<run>/metrics.jsonl` の `kind: eval` 行に `eval/D/cer_reading`、`eval/raw/cer_reading` などが入る。
  - `<run>/eval_reading.jsonl` に、評価ごと・条件ごとの集計（読み CER と 95% 信頼区間、カテゴリ別、停止の失敗率 `stop_fail_rate`、合成と ASR の時間）が 1 行ずつ入る。
  - 文ごとの結果（入力、ASR の結果、CER、停止の理由）は `<run>/eval/step-XXXXXXXX/rows_<条件>.jsonl`。
  - 音声は `<run>/eval/step-XXXXXXXX/audio/` に条件ごと 4 本（git に入れない。外部に公開しない）。
- 長い文（long）は停止せずに上限まで生成しやすい（step 20,000 で long の読み CER 30.9%）。文と句で分けて合成する評価（分割合成）はフックの `chunk_max_chars` で有効にできる（既定は無効。既存の config は変えていない）。学習を止めずに checkpoint を分割あり・なしで評価する手順は [chunked-synthesis.md](../evaluation/chunked-synthesis.md) の 6.3 節。
- 判断の注意: 30 文の値は傾向を見るためのもの。順位や成功の判断は full の 120 文と、のちの 600 文評価（信頼区間つき）で行う。loss だけで成功と判断しない。

## 4. K=10 との比較

同じデータ・同じ 10,000 step で 2 本回し、step 5,000・10,000 の full 評価（120 文）と FM loss を比べる。

```bash
# K=10、batch 6（K=10 batch 8 は probe で 22.7GB。終盤に +3GB 伸びるので余裕が無い）
K=10 CONFIG=configs/train/j1_prod_k10.yaml RUN_NAME=j1_k10 DATA_DIR=/workspace/data/j1 \
  bash scripts/vast_jobs/p2_train_j1.sh
# K=4、batch 16、同じ長さ・warmup・LR の曲線
K=4 CONFIG=configs/train/j1_prod_k4_10k.yaml RUN_NAME=j1_k4_10k DATA_DIR=/workspace/data/j1 \
  bash scripts/vast_jobs/p2_train_j1.sh
```

- K=10 batch 6 は、本番データでは 24GB の 4090 に収まらない（step 約 100 でメモリ不足）。48GB の GPU（RTX 6000 Ada など）で、2 本を同じ GPU で順に回す。

- 1 step で DiT が見るサンプル数は K=10 batch 6 で 60、K=4 batch 16 で 64 とほぼ同じ。LM が見る発話数は K=4 側が 2.7 倍多い。
- 1 本あたり学習は約 35〜60 分。2 台に分けて同時に回してもよい。
