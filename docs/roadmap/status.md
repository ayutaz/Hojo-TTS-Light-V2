# 現在の状況（2026-12-17 更新）

## いまの段階

J1（708 時間、K=4、120k step）が終わり、最終評価を EXP-006 にまとめた。いま並行して動いているもの:

- **Stop-Aware GROW（強化学習）**: H100（instance 66223651）、run `rl_grow`、J1 の最終 checkpoint から 1,500 step（batch 2 × 勾配累積 4、約 11 秒/step）。経過は `python -m tools.vast logs 66223651 --session rl`、評価は `/workspace/runs/rl_grow/`。
- **英中の replay の前処理**: LibriTTS-R EN・Emilia-YODAS EN は完了。AISHELL-3（66285594）と Emilia-YODAS ZH（66302146）を処理中。出力は J2 の台（66285592）の `/workspace/data/p4/` に Mac 経由で集め、送り終えた台は削除する。
- **J2（英中 replay）の準備**: 66285592 に J1 のデータ（`/workspace/data/p2/merged`）と書き出し（`/workspace/export/j1_prod_step120000`）を送り済み。英中がそろったら merge して `configs/train/j2_replay.yaml` で学習する。

J1 の書き出し・最終 checkpoint・評価は Mac の `~/hojo-vast-runs/p2j1/` に回収済み。Vast.ai の費用は累計 約 $30（概算、台帳: docs/costs/ledger.jsonl）。

## 完了したこと

| 項目 | 結果 | 文書 |
|---|---|---|
| 論文の精読 | 構成・loss・RL・蒸留を整理。精度と速度は別チェックポイント | research/paper-hojo-tts-light-v2.md |
| 公式コード調査 | 学習ループ等が無い。蒸留版 DiT で公式 loss が動かない | research/code-analysis.md |
| 公開重みと tokenizer | 蒸留後の生徒のみ。仮名 43 字欠け | research/checkpoint-and-tokenizer.md |
| VAE 互換性 | Speaker Encoder は同一、VAE は別物 | research/vae-compatibility.md |
| CuteTTS-jp の振り返り | 失敗事例・評価条件・再利用できるもの | research/cutetts-jp-review.md |
| pocket-tts 系の振り返り | 停止の学習、読みの伸ばし方 | research/pocket-tts-ja-review.md |
| Mecari | D 案を推奨 | research/mecari-frontend.md |
| データセット | 実構成と利用条件、1,000h の構成案 | datasets/dataset-survey.md |
| 関連研究 | 比較対象、評価方法、新規性 | research/related-work.md |
| Vast.ai | 価格、管理ツール | vastai/vastai-survey.md、vastai/automation.md |
| 学習 1 step の成立検証 | dt=0・cfg=0 の FM を採用（ADR-007） | research/train-step-feasibility.md |
| Mac smoke（EXP-000） | ONNX CPU で RTF 0.176、初回音声 66ms。学習前の日本語は読めない | experiments/EXP-000-baseline-mac-smoke.md |
| GPU 推論とベースライン（EXP-001） | 4090 で RTF 0.055、初回音声 7.8ms。評価セットの読み CER は原文 66.1%、D 案 86.1% | experiments/EXP-001-baseline-gpu.md |
| 前処理ベンチ（EXP-002） | 1 台で入力 1 時間あたり 32 秒（高速化前 288 秒）。採用率は時間で 69% | experiments/EXP-002-preprocess-bench.md |
| 学習 smoke（EXP-003） | t サンプル 4・batch 16 で 18〜21GB、約 80 発話/秒。1,000 step を完走 | experiments/EXP-003-j1-train-smoke.md |
| 本番データの取り込み（EXP-004） | gol 293h・moe 218h・Emilia-YODAS 179h・CV 9h・JSUT 9h（計 708h、43.5 万発話）。4090 × 9 台で約 2.5 時間、約 $12 | experiments/EXP-004-p2-ingest.md |
| t サンプル数の比較（EXP-005） | 10k step で K=4 が読み CER 10.6%、K=10 が 20.4%。K=4 を採用 | experiments/EXP-005-j1-k-compare.md |
| J1 の最終評価（EXP-006） | 読み CER 5.5%（学習前 83%、40 字分割）。未学習話者の参照で停止が壊れる（FLEURS で 76%）。英中を失った。速さは学習前と同じ（Mac CPU RTF 0.17） | experiments/EXP-006-j1-final.md |
| 実装 | uv・CI、Vast.ai CLI、Mecari 前処理と一括解析、tokenizer 拡張、学習ループ、HF・ONNX への書き戻し、データ取得と前処理、評価 | architecture/、training/、datasets/、evaluation/、deployment/ |

## 次に行うこと

1. 強化学習の評価（500 step ごとの full 評価）を見て、J1 より良ければ書き出し、読み（40 字分割）と FLEURS zero-shot の停止の失敗を測り直す（EXP-006 5 節と同じ条件）。
2. 英中がそろったら J2: merge → `K=4 CONFIG=configs/train/j2_replay.yaml RUN_NAME=j2_replay DATA_DIR=/workspace/data/j2 bash scripts/vast_jobs/p2_train_j1.sh`。英語 WER・中国語 CER と日本語の読みを測る。
3. 未学習話者への頑健化: 参照音声の拡張（帯域制限・雑音・残響）と、読み上げの多話者データの追加（EXP-006 6 節）。
4. gol の取り直しと JVS の追加（EXP-004）、CuteTTS-jp 互換の 600 文評価。

## 利用者に確認中・依頼中のこと

- CuteTTS-jp の 600 文評価セット `data/eval/eval_set_v3.json` の所在
- （モデル公開の前）gol の利用条件（GPL-3・非商用・モデル公開の義務）の扱い
- （必要になったとき）YodaLingua のアクセス申請、ReazonSpeech ミラーの同意

## 環境メモ

- Mac: M4 Max、64GB、ディスク空き約 18GB。Python 環境はリポジトリの `.venv`（`uv sync --group dev`）。
- 公開重み: `~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3/`
- Vast.ai: キーは `.env` から `~/.config/vastai/vast_api_key` に設定済み。SSH 鍵は登録済み。操作は label `hojo-v2-` のインスタンスだけ。下り 1Gbps 以上（大量取得は 2Gbps 以上）のホストを選ぶ。
- Vast での手順: `python -m tools.vast run --session <名前> <id> -- bash scripts/vast_jobs/<job>.sh`（`--session` は id より前）。転送は tar over ssh（rsync は案内文で壊れる）。
- pymecari: 0.1.0 から PyPI に manylinux の wheel がある。Vast でも `uv pip install pymecari==0.1.0` で使え、Mecari 解析はインスタンス上で行う（scripts/vast_jobs/p2_mecari_remote.sh）。
- HF の回数制限（429）はアカウント単位。多数の台で 1 ファイルずつ resolve しない（EXP-004）。
- 台をまたぐ転送は Mac 経由（`tools.vast relay`、3〜8 MB/s）。
