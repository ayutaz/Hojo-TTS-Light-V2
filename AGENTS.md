# AGENTS.md — Hojo-TTS-Light-V2-jp

Hojo-TTS-Light V2（HojoAI/Hojo-TTS-Light-V2 の fork）を日本語に継続学習し、RL・few-step・ONNX まで進めて公開する研究開発リポジトリです。Claude Code・Codex など、どのエージェントもこのファイルに従ってください。

## 最初に読むもの

1. `docs/roadmap/status.md` — 現在の状況と次にやること
2. `docs/roadmap/plan.md` — フェーズ・実験一覧・リスク
3. `docs/decisions/README.md` — 決定済みの事項（覆すときは理由を書いて新しい ADR を足す）
4. `docs/costs/budget.md` — Vast.ai の予算と台帳

## 言語

- 利用者への説明・報告・docs は日本語。コードの識別子・コマンド・技術用語は元の表記のまま。

## コードの置き場所

- upstream のコード（`model/`, `onnx/`, `utils/`, `infer.py`）は**変更しない**。日本語化のコードは `hojo_jp/` に置き、継承・ラップで足す。upstream の更新を取り込みやすくするため。
- `tools/vast/` は Vast.ai の管理 CLI、`scripts/` は調査・smoke 用の使い捨てスクリプト。
- ruff・mypy は `hojo_jp/`・`tools/`・`tests/` が対象（upstream は対象外）。

## 環境

- Python は uv で管理（`.python-version` は 3.11）。`uv sync --group dev` → `uv run pytest -q`。
- Mac（Apple Silicon）は CUDA なし。公式の CPU 推論は `onnx/infer.py`（diffusion_steps=1 のみ）。`infer.py` と `model/engine.py` は CUDA 専用。
- Mac のディスクは空きが少ない（2026-12 時点で約 13GB）。重みは HF 既定キャッシュを共有し、大きなデータは Vast.ai で扱う。新しい venv をむやみに作らない。

## 守ること（過去の失敗から）

| 罠 | 対策 |
|---|---|
| bf16 の重みのまま AdamW で更新すると、ほとんど動かない（CuteTTS-jp R-020、19 回の学習が無効） | 学習対象は fp32 master。モジュール別の更新割合をログで確かめる |
| 学習と推論で frontend の表記が食い違う（R-045/R-062） | `hojo_jp.text.render_tagged()` の frontend 識別子をデータに保存し、推論時に照合 |
| tar の一部がエラーなしで読み飛ばされる | 取得件数と時間を index と突き合わせる |
| 小さな評価セットで順位を読み違える | 600 文以上と信頼区間で判断。loss だけで成功と判断しない |
| HF の `add_tokens` は既存の分割を崩す | tokenizer は `hojo_jp.tokenizer` で SentencePiece に直接追記 |
| 蒸留版 DiT は `cfg_strength` と `dt` 無しで呼ぶと ValueError | ADR-007 の方式に従う |
| 生成長の上限が片仮名を英語扱いする（`utils/infer_qwtts_rvq.py:372`） | 日本語用の上限で上書きし、打ち切りを別に数える |

## 確認が要る操作（利用者に先に聞く）

- Vast.ai の有料インスタンスの作成（見積もりを示す）、予算 $500 の超過
- データセット・latent の外部公開、学習済みモデルの一般公開
- 既存の重要なデータを失う可能性がある操作

## Vast.ai

- 操作は `python -m tools.vast ...` を使う。label が `hojo-v2-` のインスタンスだけを触る（アカウントを他プロジェクトと共用している可能性がある）。
- 作成は dry-run が既定。終了は destroy（stop でもディスク課金が続く）。チェックポイントは HF の **private** repo に退避。
- 費用は `docs/costs/` の台帳に記録する。

## 秘密情報とデータ

- `.env`（git 除外済み）に `VAST_API_KEY`・`HF_TOKEN` がある。値を表示・ログ・コミットしない。
- gol・moe・Reazon の音声、復元できる latent、話者 ID と声の対応は公開しない。音声・重み・データを git に入れない。

## 記録

- 実験は `docs/experiments/EXP-<3桁>-<名前>.md` に、目的・commit・GPU・費用・設定・結果・失敗と原因・次の手を書く。
- 状況が変わったら `docs/roadmap/status.md` を更新し、コンテキストがリセットされても再開できるようにする。
