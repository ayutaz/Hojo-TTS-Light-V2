# Hojo-TTS-Light-V2-jp 研究開発ドキュメント

Hojo-TTS-Light V2 を日本語に対応させる研究開発の記録です。新しいセッションや別のエージェントは、まず次の順に読んでください。

1. [roadmap/plan.md](roadmap/plan.md) — 開発計画・フェーズ・実験一覧
2. [roadmap/status.md](roadmap/status.md) — 現在の状況と次に実行するコマンド
3. [costs/budget.md](costs/budget.md) — Vast.ai の予算と費用台帳
4. [decisions/](decisions/) — 技術的な意思決定（ADR）

## 構成

| ディレクトリ | 内容 |
|---|---|
| research/ | 論文・公式実装・公開重み・CuteTTS-jp・Mecari・関連研究の調査 |
| architecture/ | 日本語化後のモデル構成と学習コードの設計 |
| datasets/ | データセットの構成・利用条件・前処理 |
| training/ | 学習設定と手順 |
| evaluation/ | 評価方法・評価セット |
| experiments/ | 実験記録（EXP-XXX） |
| deployment/ | ONNX・量子化・配布 |
| vastai/ | Vast.ai の料金調査と管理ツール |
| decisions/ | ADR |
| roadmap/ | 計画と現状 |
| costs/ | 費用台帳 |

## 実験記録の書き方

`experiments/EXP-<3桁>-<短い名前>.md` に、目的、Git Commit Hash、GPU、費用、データ、設定、結果、失敗と原因、次の手を書きます。
