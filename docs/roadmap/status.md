# 現在の状況（2026-12-17 更新）

## いまの段階

Phase 2 の本番データの取り込み（708 時間）が終わり、J1 本番の学習を H100 で回している（run `j1_prod`、instance 66223651、120k step、2,000 step ごとに読み CER を評価）。t サンプル数 10 との比較（`j1_k10`、10k step）を 4090（instance 66241976）で並行して回す。Vast.ai の費用は累計 約 $13（概算、台帳: docs/costs/ledger.jsonl）。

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
| 実装 | uv・CI、Vast.ai CLI、Mecari 前処理と一括解析、tokenizer 拡張、学習ループ、HF・ONNX への書き戻し、データ取得と前処理、評価 | architecture/、training/、datasets/、evaluation/、deployment/ |

## 次に行うこと

1. J1 本番の経過を見る: `python -m tools.vast logs 66223651 --session j1`。評価は `/workspace/runs/j1_prod/eval_reading.jsonl`。終わったら checkpoint と評価を pull し、EXP-005 にまとめる。
2. t サンプル数 4 と 10 の比較（10k step の full 評価どうし）: docs/training/j1_prod.md。
3. gol の取得に失敗した約 30 ゲームの取り直しと JVS の追加（EXP-004）。
4. CuteTTS-jp 互換の 600 文評価（所在の確認待ち。無ければ seed 20260903 で再構築する）。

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
