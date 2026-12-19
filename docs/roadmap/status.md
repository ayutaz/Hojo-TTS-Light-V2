# 現在の状況（2026-12-17 更新、J4 まで）

## いまの段階

**2026-12-19: JSUT を除いて学び直した NJ4 を HF に公開した（EXP-014）。**
- 公開先: [ayousanz/Hojo-TTS-Light-V2-ja](https://huggingface.co/ayousanz/Hojo-TTS-Light-V2-ja)。public。2026-12-19 に利用者の判断で Apache License 2.0（商用利用可）・gate なしに変えた（当初は gated・非商用）。カードの確定版は deployment/hf/README.md。コードは GitHub の fork（dev/japanese-adaptation）に push した。
- NJ4: 日本語の読み CER 4.8%（40 字分割）、未学習話者（Common Voice ja test）5.2%・SIM 0.914、英 WER 2.1〜2.8%・中 CER 5.4〜5.8%（`auto`）。日本語と英語は J4 と同じ水準、中国語だけ J4（0.9〜1.7%）より悪い。
- **FLEURS ja が J3 以降の学習データに入っていた**（`data/j3` の統合で test の固定を落とした）。EXP-010〜013 の FLEURS の値は未学習話者の値ではない。未学習話者の評価は Common Voice ja の split test（`zeroshot_cv`）に替えた。
- 台 66544869 は削除した。結果は Mac の `~/hojo-vast-runs/nj/`。


日本語化の学習は J4 まで終わった。公開したのは、同じ手順で JSUT を除いた **NJ4**（EXP-014）。J4 は JSUT を含むので公開しない。

- **J4 の推奨設定:** `chunk_max_chars: auto`（日本語 40 字・中国語 10 字・英語 30 字で単語でも分ける、EXP-013）、`stop_threshold` 0.3（0.8 は未学習話者で逆効果、EXP-012）、未知の録音を参照にするときは参照の雑音除去（`ref_denoise`）。
- **日本語の読み CER:** 5.1%（学習前 83%）。
- **未学習話者（FLEURS、雑音除去あり）:** 読み CER 9.1%、SIM 0.882。
- **英中（auto の分割、同じ言語の参照）:** 英 WER 0.9〜2.4%、中 CER 0.9〜1.7%。公開重みは 0.2%・0.7〜1.1%（EXP-013）。

**Mac に残しているもの（`~/hojo-vast-runs/`、2026-12-19 に整理）:** NJ4 の書き出し（公開したものの元）と最終 checkpoint（`nj/`）、NJ1〜NJ4 と J1〜J4 の評価結果・学習ログ、学習データ（`data_j3/`）。JSUT を含む J1〜J4 の重み・checkpoint と、NJ1〜NJ3 の途中の checkpoint は消した。

**動いている台:** 無し（NJ の 66544869 も削除した）。
- J2〜J5 に使った RTX 4090（66285592）は、データと結果を回収して削除した。
- EXP-013 の評価に使った 4090（66521174）も削除した。結果は `~/hojo-vast-runs/p5stop/`。
- 学習データ（`data/j3`: ja・en・zh の統合 latent、`data/p2/merged`: J1 のデータ）は Mac の `~/hojo-vast-runs/data_j3/data/` にある。
- 続けて学習するときは、新しい台に `tools.vast relay` で送る（Mac 経由、3〜8 MB/s）。
- これらは復元可能な latent を含むので、公開しない。

**費用:** Vast.ai は累計 $129.76（台帳: docs/costs/ledger.jsonl、`python -m tools.vast ledger show`）。残りの予算は $370.24。
- 内訳: 前処理 $45.92、J1 $32.17、J2〜J5 $11.04、EXP-013 $0.86、NJ1〜NJ4（EXP-014）$36.64、その他 $3.13。
- 正確な額は `ledger invoices` で実際の請求から更新する。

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
| Stop-Aware GROW（EXP-007） | 効かなかった。step 500 で読み CER 13.7%（J1 9.0%）、停止の失敗が増えた。止めた | experiments/EXP-007-rl-grow.md |
| J2 英中 replay 7.5%（EXP-008） | 日本語を保ったまま、英 WER 76%・中 CER 29%（J1 は 99%・102%） | experiments/EXP-008-j2-replay.md |
| 参照の雑音と停止（EXP-009） | 未学習話者で止まらない原因は参照の背景雑音。参照の雑音除去で FLEURS の停止の失敗 76% → 12% | experiments/EXP-009-ref-noise.md |
| J3 英中 replay 20%（EXP-010） | 英中の話す力は戻ったが、止まれない。原因は後ろに足した無音 | experiments/EXP-010-j3-replay.md |
| J4 無音を足さずに止める（EXP-011） | 日本語の読み CER 4.0%・止まらない失敗 2.5%。英 WER 約 20%・中 CER 17%（同じ言語の参照） | experiments/EXP-011-j4-stop.md |
| J5 静かなフレームを 2 つ足す（EXP-012） | 採らない。英 WER 15% に良くなったが、中 CER 23%・日本語の長文で止まらない失敗が戻った。`stop_threshold` 0.8 は未学習話者で逆効果と分かった | experiments/EXP-012-j5-floor.md |
| 推論側の止め方（EXP-013） | 英中は句と単語の切れ目で短く分けると、公開重みにほぼ並ぶ（英 0.9〜2.4%、中 0.9〜1.7%）。`chunk_max_chars: auto` を推奨。無音による打ち切りは効かない | experiments/EXP-013-inference-stop.md |
| JSUT を除いた学び直しと公開（EXP-014） | NJ4 を HF（ayousanz/Hojo-TTS-Light-V2-ja、public、Apache 2.0）に公開。日本語・英語は J4 と同じ水準、中国語は悪い。FLEURS が J3 以降の学習に入っていたと分かった | experiments/EXP-014-nj-no-jsut.md |
| 実装 | uv・CI、Vast.ai CLI、Mecari 前処理と一括解析、tokenizer 拡張、学習ループ、HF・ONNX への書き戻し、データ取得と前処理、評価 | architecture/、training/、datasets/、evaluation/、deployment/ |

## 次に行うこと

1. **英中の止める位置**は、推論側の分割で直った（EXP-013）。別の英文セットで、単語の切れ目の規則を確かめる。
2. **雑音のある参照に、学習側で強くする。** 参照音声を拡張する（帯域制限・雑音・残響）。
3. **言語をまたいだ参照**（日本語話者の声で英語を読む）を学習に入れる。
4. **CFG・few-step 蒸留。** 公開の教師が無いので、J4 を生徒のまま使う形で十分かを先に判断する。
5. **公開:** 済み（EXP-014）。中国語の止まらない塊（NJ4 で J4 より悪化）の原因を調べる。
6. gol の取り直しと JVS の追加（EXP-004）、CuteTTS-jp 互換の 600 文評価。

## 利用者に確認中・依頼中のこと

- CuteTTS-jp の 600 文評価セット `data/eval/eval_set_v3.json` の所在
- （モデル公開の前）gol の利用条件（GPL-3・非商用・モデル公開の義務）の扱い
- （必要になったとき）YodaLingua のアクセス申請、ReazonSpeech ミラーの同意

## 環境メモ

- Mac: M4 Max、64GB、ディスク空き約 36GB。Python 環境はリポジトリの `.venv`（`uv sync --group dev`）。
- 公開重み: `~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3/`
- Vast.ai: キーは `.env` から `~/.config/vastai/vast_api_key` に設定済み。SSH 鍵は登録済み。操作は label `hojo-v2-` のインスタンスだけ。下り 1Gbps 以上（大量取得は 2Gbps 以上）のホストを選ぶ。
- Vast での手順: `python -m tools.vast run --session <名前> <id> -- bash scripts/vast_jobs/<job>.sh`（`--session` は id より前）。転送は tar over ssh（rsync は案内文で壊れる）。
- pymecari: 0.1.0 から PyPI に manylinux の wheel がある。Vast でも `uv pip install pymecari==0.1.0` で使え、Mecari 解析はインスタンス上で行う（scripts/vast_jobs/p2_mecari_remote.sh）。
- HF の回数制限（429）はアカウント単位。多数の台で 1 ファイルずつ resolve しない（EXP-004）。
- 台をまたぐ転送は Mac 経由（`tools.vast relay`、3〜8 MB/s）。
