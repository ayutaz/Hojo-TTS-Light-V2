# EXP-006 J1 の最終評価

- 日付:
- 目的: J1（K=4、120k step、708h）の最終モデルを、公開形式のパッケージで評価する。読み・未学習話者（実文と演技）・話者類似度・英中の維持・速さを、学習前と比べる。
- 手順: [docs/evaluation/j1-final.md](../evaluation/j1-final.md)
- Git Commit Hash:
- 評価したパッケージ: `/workspace/export/j1_prod_step120000`（`hojo_jp_export.json` の sha256:          ）
- 比較相手: base_ext（公開重み + 拡張 tokenizer）、public（公開重みそのもの）
- GPU: H100（instance           ）、Mac: M4 Max（ONNX CPU、ORT 4 スレッド）
- 費用:
- 結果ディレクトリ（リポジトリ外）: H100 `/workspace/eval/j1_final_j1_prod_step120000`、Mac `~/hojo-vast-runs/j1_final/...`

## 結論

1.
2.
3.

## 1. 読み CER（hojo_ja_cat_v1、120 文、D 案入力）

| system | 分割 | 読み CER（95% CI） | 表記 CER | normal | number | proper_noun | long | alnum_mixed | short | 停止の失敗 | 塊の停止の失敗 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| j1 | 40 字 | | | | | | | | | | |
| j1 | なし | | | | | | | | | | |
| base_ext | 40 字 | | | | | | | | | | |
| 参考: 学習中（step 80k、fp32 offline、分割なし） | なし | 5.3% | | | | | | | | 5.8% | — |
| 参考: `p2_j1_finish.sh`（step 120k、fp32 offline） | なし / 40 字 | | | | | | | | | | |

j1 − base_ext（対応あり、40 字）: 差 　　pt [　　,　　]

## 2. 未学習話者 zero-shot（参照 = 同じ話者の別発話）

| セット | system | n | 読み CER（95% CI） | 表記 CER | SIM wavlm_sv（95% CI） | SIM wavlm_ecapa | 停止の失敗 |
|---|---|---:|---|---|---|---|---|
| FLEURS ja test | gt（VAE 再構成） | | | | | | — |
| FLEURS ja test | j1 | | | | | | |
| FLEURS ja test | base_ext | | | | | | |
| gol held-out | gt（VAE 再構成） | | | | | | — |
| gol held-out | j1 | | | | | | |
| gol held-out | base_ext | | | | | | |

- FLEURS の疑似話者: クラスタ数　　、2 件以上のクラスタ　　、閾値 0.75（`build_info.json`）
- gol: ゲーム数　　、話者数　　
- j1 − base_ext（対応あり）: FLEURS SIM 　　、gol SIM 　　、FLEURS 読み CER 　　、gol 読み CER 　　

## 3. 英語・中国語の維持（EXP-022）

| 言語 | 指標 | public（95% CI） | j1（95% CI） | j1 − public（対応あり、95% CI） | n |
|---|---|---|---|---|---:|
| 英語 | WER（whisper-large-v3） | | | | 41 |
| 中国語 | CER（whisper-large-v3、zhconv:　） | | | | 35 |

## 4. 速さ

| 経路 | system | 文 | RTF 中央値 | RTF p95 | 初回音声 中央値 | 初回音声 p95 | 登録 中央値 | 上限で停止 |
|---|---|---|---|---|---|---|---|---|
| CUDA `infer.py`（H100） | j1 | D 案 12 文 | | | | | | |
| CUDA `infer.py`（H100） | base_ext | D 案 12 文 | | | | | | |
| CUDA `infer.py`（H100） | public | 英 3 文 | | | | | | |
| CUDA `infer.py`（H100） | j1 | 英 3 文 | | | | | | |
| CPU `onnx/infer.py`（Mac） | j1 | D 案 12 文 | | | | | | |
| CPU `onnx/infer.py`（Mac） | public | D 案 12 文 | | | | | | |
| CPU `onnx/infer.py`（Mac） | j1 | 英 1 文 | | | | | | |
| CPU `onnx/infer.py`（Mac） | public | 英 1 文 | | | | | | |
| 参考: EXP-001（4090、公開重み） | public | 英中日 15 文 | 0.0554 | | 7.8 ms | | | 0/15 |
| 参考: EXP-000（Mac、公開重み） | public | 30 文 | 0.176（平均） | 0.191 | 66.0 ms | 73.5 ms | 336 ms（平均） | |

計画の目標（plan.md 1 節）: GPU RTF 0.1 以下（最終 0.05）、GPU 初回音声 50ms 以下（最終 20ms）、CPU RTF 1.0 以下（最終 0.5）。

## 5. 失敗と原因

## 6. 次の手
