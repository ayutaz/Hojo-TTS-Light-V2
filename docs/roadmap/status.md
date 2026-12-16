# 現在の状況（2026-12-16 更新）

## いまの段階

Phase 0（調査・設計）と Phase 1 の GPU smoke が終わった。学習・前処理・評価の基盤は、4090 で動くことを確かめた。次は本番データの取り込み（Phase 2）。Vast.ai の費用は累計 $0.73、稼働中のインスタンスは 0（台帳: docs/costs/ledger.jsonl）。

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
| 実装 | uv・CI、Vast.ai CLI、Mecari 前処理と一括解析、tokenizer 拡張、学習ループ、HF・ONNX への書き戻し、データ取得と前処理、評価 | architecture/、training/、datasets/、evaluation/、deployment/ |

## 次に行うこと

1. 本番データの取り込み: gol（約 400 時間を目標）と読み上げ系を、4090 × 4 台で並列に前処理する（約 2〜3 時間、$5 前後）。tar を落としながら処理して消す流れをジョブに組み込む。
2. テキストの Mecari 解析を Mac で行い、`text/` を送る（Linux では pymecari をビルドできない。EXP-002）。
3. J1 本番: 500 step ごとに EXP-001 と同じ 4 条件で評価する。t サンプル 4 と 10 を比べる。
4. CuteTTS-jp 互換の 600 文評価（所在の確認待ち。無ければ seed 20260903 で再構築する）。

## 利用者に確認中・依頼中のこと

- CuteTTS-jp の 600 文評価セット `data/eval/eval_set_v3.json` の所在
- （モデル公開の前）gol の利用条件（GPL-3・非商用・モデル公開の義務）の扱い
- （必要になったとき）YodaLingua のアクセス申請、ReazonSpeech ミラーの同意

## 環境メモ

- Mac: M4 Max、64GB、ディスク空き約 15GB。Python 環境はリポジトリの `.venv`（`uv sync --group dev`）。
- 公開重み: `~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3/`
- Vast.ai: キーは `.env` から `~/.config/vastai/vast_api_key` に設定済み。SSH 鍵は登録済み。操作は label `hojo-v2-` のインスタンスだけ。下り 1Gbps 以上（大量取得は 2Gbps 以上）のホストを選ぶ。
- Vast での手順: `python -m tools.vast run --session <名前> <id> -- bash scripts/vast_jobs/<job>.sh`（`--session` は id より前）。転送は tar over ssh（rsync は案内文で壊れる）。
- Linux の pymecari: Ubuntu 22.04 の clang 14・15 ではビルドできない。clang 16 以上が要る。
