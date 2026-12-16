# EXP-004 Phase 2 本番データの取り込み（2026-12-16）

## 目的

J1 本番の学習データ（目標 約 1,000 時間）を、Vast.ai の RTX 4090 で並列に前処理する。手順は docs/datasets/pipeline.md 第 11 節、docs/datasets/p2-sources.md、docs/datasets/merge.md。

## 結果

統合した学習データ（後処理の重複除外の前）は **43.5 万発話・708 時間**。

| source | 発話 | 時間 | 話者 | 取得の仕方 |
|---|---:|---:|---:|---|
| gol | 202,694 | 293.3 h | 2,104 | 333 ゲームを 6 台に分け、tar を丸ごと取って処理後に削除（話者ごと 0.25 h で頭打ち） |
| moe（moe-speech-plus） | 140,160 | 217.6 h | 473 | キャラクターごとの zip。0.5 h で頭打ち、男性声は全量 |
| JA_Emilia_Yodas_266h | 76,208 | 178.5 h | 6,531 | parquet 96 本 |
| Common Voice ja | 8,052 | 9.0 h | 1,878 | train / dev / test の tar |
| JSUT | 6,907 | 8.7 h | 1 | 配布元の zip |
| FLEURS ja（評価専用、split を test に固定） | 535 | 1.3 h | 362 | dev / test |

- 採用率（時間）: gol 約 53%（DNSMOS の基準を下げた後）、JSUT 約 85%（SNR の基準を下げた後）。
- gol は計画の入力 591 h のうち、取得に失敗した約 30 ゲーム（約 9%）を取り直していない。
- JVS は Google Drive の「ダウンロード数が多すぎる」で取れず、入っていない。
- 費用: 4090 を 9 台（最大同時）で約 $11.7（概算）。所要は約 2.5 時間。

## 途中で分かったこと・直したこと

1. **DNSMOS の基準 2.5 は演技音声に厳しすぎた。** gol の 19% がこれで落ちていた（中央値 2.78、スタジオ録音のつくよみちゃんでも 2.24〜3.15）。gol と moe は 2.2 にした。
2. **WADA-SNR の基準 15 dB はスタジオ朗読を落とす。** JSUT の 29% が 10〜15 dB で落ちていた（DNSMOS の中央値は 3.33）。JSUT と JVS は 8 dB にした。
3. **HF の回数制限（429）はアカウント単位。** moe を WAV 1 本ずつ resolve する設定（5 分に約 6,000 回）にすると、同じトークンの全台が 429 になり、gol の取得失敗と CV・FLEURS の失敗を招いた。zip 単位で読む moe-speech-plus に切り替えた。
4. **pyarrow が依存に入っていなかった**（環境構築が extra を入れていなかった）。setup で train・eval の extra を入れるようにした。pyarrow 26 は NumPy 2 を要るので 26 未満。
5. **moe は CPU 律速**（品質判定と ASR 用のリサンプリング、BGM 判定）。32 CPU の台で入力 1 時間あたり約 47 秒。残りのキャラクターを 8 台に分け直した（scripts/p2_moe_rebalance.py）。
6. **応援ジョブの誤り。** gol の取り直しに moe 用の `OUT` を渡してしまい、gol の全ゲームを moe-h<k> に処理し直した。止めて、moe は別の出力先（moe2-h<k>）でやり直した（誤った出力は使っていない）。
7. **台をまたぐ転送は Mac 経由で 3〜8 MB/s。** インスタンス同士で直接つなぐ方法（使い捨ての鍵）は権限チェックで止められたので使っていない。records を除き gzip で送った。
8. **pymecari 0.1.0 が PyPI に manylinux の wheel を出した。** Linux でもビルド不要になり、Mecari 解析をインスタンス上で行えるようになった。H100 で作った D 案は、Mac のソースビルドと評価 120 文すべてで一致した。

## 次

- J1 本番（H100、K=4・batch 16、120k step、途中評価 2,000 step ごと）: docs/training/j1_prod.md。
- gol の取得に失敗したゲームの取り直し、JVS の追加、Emilia/JA（非商用）・Yoda の検討。
