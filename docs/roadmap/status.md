# 現在の状況（2026-12-16 更新）

## いまの段階

Phase 0（調査・設計）が完了し、Phase 1〜2 の実装を並行で進めている。Vast.ai の有料インスタンスはまだ作っていない（費用 $0）。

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
| Mac smoke（EXP-000） | ONNX CPU で RTF 0.176、初回音声 66ms。学習前の日本語は読めない（Kana-CER 約 0.5〜0.8） | experiments/EXP-000-baseline-mac-smoke.md |
| 実装 | uv・CI、Vast.ai CLI、Mecari 前処理（`hojo_jp/text`）、tokenizer 拡張（`hojo_jp/tokenizer`） | architecture/ |

## 進行中

- 学習 1 step の成立検証と、蒸留版 DiT の学習方法の比較（ADR-007 の材料）
- 学習ループ（`hojo_jp/train`）
- HF 形式・ONNX への書き戻し（`hojo_jp/export`）
- データ取得（`hojo_jp/data/sources`）と前処理パイプライン（`hojo_jp/data/pipeline`）
- 評価基盤（`hojo_jp/eval`）

## 次に行うこと

1. 実装がそろったら、統合してテストを通し、論理単位でコミットする。
2. 利用者の確認を取ってから、Vast.ai で Phase 1 の GPU smoke（RTX 4090、上限 5 時間、約 $3〜5）。
3. gol 326h の latent 作り直しと、学習形式の比較（EXP-011）。

## 利用者に確認中・依頼中のこと

- CuteTTS-jp の 600 文評価セット `data/eval/eval_set_v3.json` の所在
- 初回の有料インスタンス作成の承認
- （必要になったとき）YodaLingua のアクセス申請、ReazonSpeech ミラーの同意

## 環境メモ

- Mac: M4 Max、64GB、ディスク空き約 13GB。Python 環境はリポジトリの `.venv`（`uv sync --group dev`）。
- 公開重み: `~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3/`
- Vast.ai: キーは `.env` から `~/.config/vastai/vast_api_key` に設定済み。SSH 鍵は登録済み。操作は label `hojo-v2-` のインスタンスだけ。
