# 開発計画（Hojo-TTS-Light-V2-jp）

- 作成: 2026-12-16（Phase 0 の調査結果に基づく初版）
- 現状は [status.md](status.md)、決定は [../decisions/README.md](../decisions/README.md)、費用は [../costs/budget.md](../costs/budget.md)

## 1. 目的と判断基準

Hojo-TTS-Light V2（LM 86.5M＋DiT 70.5M、12.5Hz、64 次元 VAE latent、ストリーミング）を日本語に継続学習し、RL・few-step・ONNX まで進めて公開する。

| 項目 | 初期目標 | 最終目標 |
|---|---:|---:|
| Reading（Kana）CER | 10% 以下 | 7% 以下 |
| Zero-shot | 動作 | 未学習話者で安定 |
| Speaker SIM | 測定可能 | CuteTTS-jp 以上 |
| GPU 初回音声 | 50ms 以下 | 20ms 以下 |
| GPU RTF | 0.1 以下 | 0.05 以下 |
| CPU RTF | 1.0 以下 | 0.5 以下 |

判断は loss ではなく、固定した評価セットでの CER・SIM と信頼区間（文単位の対応ありブートストラップ）で行う。

## 2. 調査で分かった前提（Phase 0 の結論）

| 項目 | 結論 | 出典 |
|---|---|---|
| 公開重み | 蒸留後の生徒 1 つだけ（1/2/4 step 対応、guidance 2.0）。10-step の教師は非公開 | research/checkpoint-and-tokenizer.md |
| 学習コード | 学習用 forward と FM・stop の loss はあるが、蒸留版 DiT ではそのまま動かない。学習ループ・データローダ・保存・書き戻し・ONNX 書き出しは無い | research/code-analysis.md |
| Tokenizer | 独自 SentencePiece 16385。仮名 43 字が欠け、漢字は中国語読み | research/checkpoint-and-tokenizer.md |
| VAE | CuteTTS と別物。latent は作り直し。Speaker Encoder は同一 | research/vae-compatibility.md |
| 参照テキスト | 公開コードは参照音声の書き起こしをプロンプトに入れない | research/code-analysis.md |
| 論文の数値 | 精度（1.85%/1.19%）は 10-step 教師、速度（11.9ms/RTF 0.032）は 1-step 生徒 | research/paper-hojo-tts-light-v2.md |
| 日本語前処理 | Mecari（Apache-2.0）で D 案。pymecari は PyPI 未公開、Linux はソースからビルド | research/mecari-frontend.md |
| データ | gol は VisualNovel_Dataset 由来の可能性。話者 ID はキャラ名。初期案は女性・演技に偏る | datasets/dataset-survey.md |
| 過去の教訓 | bf16 更新で 91% 不動、frontend の食い違い、tar の無言欠落、小さな評価セットの読み違い | research/cutetts-jp-review.md |
| 停止 | 目標の後ろに無音 latent 6 フレームで止まらない問題が 10.9%→0.9%（外部の同系統モデル） | research/pocket-tts-ja-review.md |

## 3. アーキテクチャ方針

- 公式の推論コード（`model/`, `onnx/`, `infer.py`）は変更しない。日本語化のコードはすべて `hojo_jp/` に置き、公式クラスを継承・ラップする。
- 書き戻しは公式の HF パッケージ形式（`cuda/llm`・`cuda/dit`・`online_adapters`・tokenizer）と同じ形にし、公式の `infer.py` と `onnx/infer.py` でそのまま動かす。
- プラットフォーム依存（CUDA Graph、fused AdamW、デバイス）は `hojo_jp/train/platform.py` に隔離する。

```
テキスト ─ Mecari 解析(JSONL保存) ─ render(style) ─ 拡張 SentencePiece ─┐
参照音声 ─ ECAPA(凍結, 256) ────────────────────────────────────────┤→ LM(7層) → DiT(蒸留版) → VAE decoder(凍結)
         └ VAE encoder(凍結, mu 64×12.5Hz) ────────────────────────┘        ↑ stop head
```

| ディレクトリ | 役割 |
|---|---|
| `hojo_jp/text` | Mecari 解析、A〜F の表記、frontend 識別子 |
| `hojo_jp/tokenizer` | 語彙拡張、embedding 初期化、拡張パッケージの書き出し |
| `hojo_jp/data/sources` | データセット別の部分取得（tar/zip の Range 読み） |
| `hojo_jp/data/pipeline` | 24kHz 化、品質判定、ASR 照合、latent・話者埋め込み、shard 書き出し、分割 |
| `hojo_jp/train` | 学習ループ、凍結、精度、チェックポイント、再開 |
| `hojo_jp/export` | 公式 HF 形式と ONNX への書き戻し |
| `hojo_jp/eval` | CER・Kana-CER・SIM・F0・停止誤り・速度 |
| `tools/vast` | Vast.ai の検索・作成・実行・回収・削除・費用台帳 |

## 4. フェーズ

各フェーズの終わりに結果を見て、次に進む価値があるかを判断する。

| Phase | 内容 | 主な成果物 | 想定期間 | 想定 GPU 費 |
|---|---|---|---|---:|
| 0 | 調査・設計 | docs/research、本計画 | 完了 | $0 |
| 1 | 推論と互換性、GPU smoke | 学習前ベースライン、前処理速度・学習速度・VRAM の実測 | 0.5 日 | $3〜5 |
| 2 | 日本語学習の実装と小規模検証 | 学習コード一式、overfit テスト、326h の latent | 1〜2 日 | $10〜15 |
| 3 | 初期日本語モデル（326〜700h） | 学習形式・入力表現の比較、CuteTTS-jp との比較 | 2〜3 日 | $20〜40 |
| 4 | 本格学習（1,000h〜） | データ構成の最適化、未学習話者・長文評価 | 3〜5 日 | $40〜80 |
| 5 | Stop-Aware RL | 日本語版 GROW、報酬設計、アブレーション | 3〜5 日 | $40〜100 |
| 6 | 高速化 | few-step の回復、ONNX、量子化、CPU ベンチ | 2〜3 日 | $15〜30 |
| 7 | 公開準備 | README（日英）、モデルカード、CI、Tech Report の材料 | 2 日 | $5 |
| | 合計（見込み） | | | **$135〜275** |

期間は、担当を並列に回し、GPU の待ち時間を含めた目安。

### Phase 1（次に行う）

1. Mac（進行中）: ONNX CPU 推論、日本語入力での学習前の挙動、CPU の RTF。
2. Vast.ai smoke（RTX 4090 1 台、上限 5 時間）:
   - CUDA の公式推論と速度（初回音声、RTF）
   - 学習前ベースライン（原文・片仮名・D 案で日本語を合成し CER を測る）
   - pymecari の Linux ビルド
   - gol の 1 tar（約 12GB）で前処理の速度と採用率
   - 学習 1,000 step の速度と VRAM
   - インスタンスが自分を削除できるか（ウォッチドッグ）

### Phase 2〜3 の主な判断

- **蒸留版 DiT の学習方法（ADR-007）**: (1) DiT 凍結で LM 側だけ、(2) dt=0 の FM loss で DiT も学習、(3) (2) に自己整合の loss を足して few-step を保つ。学習 1 step の検証の結果で候補を絞り、Phase 3 の最初に 30k step で比べる。
- 入力表現は D 案を既定に、A（原文）・C（アクセント無し）と比べる。E・F は D の結果次第。

## 5. 実験一覧

| ID | 内容 | 比べる条件 | 主な指標 | Phase |
|---|---|---|---|---|
| EXP-000 | Mac smoke | ONNX CPU、日本語入力 | 動作、RTF | 1 |
| EXP-001 | 学習前ベースライン | 原文 / 片仮名 / D 案、EN・ZH | CER、Kana-CER、SIM | 1 |
| EXP-002 | 前処理の実測 | gol 1 tar | 時間あたりの処理量、採用率 | 1 |
| EXP-003 | 学習速度・VRAM | batch、精度 | step/s、VRAM | 1 |
| EXP-010 | overfit テスト | 少数発話 | loss、生成音声 | 2 |
| EXP-011 | 学習形式の比較 | DiT 凍結 / dt=0 FM / +自己整合 | Kana-CER、SIM、1/2/4 step の差 | 3 |
| EXP-012 | 入力表現の比較 | A / C / D（後で E / F） | Kana-CER、アクセント一致 | 3 |
| EXP-013 | 新しい仮名の初期化 | related / byte_mean / kana_mean | 初期の loss、CER | 3 |
| EXP-014 | 停止の学習 | 無音 6 フレームの有無 | 文末欠落・余計な発話 | 3 |
| EXP-015 | 凍結範囲 | LM のみ / +DiT 低 LR / 全体 / LoRA | CER、SIM、忘却 | 3 |
| EXP-020 | データ量 | 50 / 100 / 326 / 700 / 1,000h | Kana-CER の伸び | 4 |
| EXP-021 | データ構成 | 演技中心 / 平読み追加 / 男性追加 | 男女別・話し方別 SIM と CER | 4 |
| EXP-022 | 英中の維持 | Replay の有無 | Seed-EN/ZH の悪化幅 | 4 |
| EXP-023 | decoder の日本語調整 | VAE decoder の微調整の有無 | SIM、音質 | 4（任意） |
| EXP-030 | RL | SFT / 通常 RL / Stop-Aware RL | 文末誤り、CER、SIM | 5 |
| EXP-031 | 報酬のアブレーション | Kana-CER、SIM、末尾、長さ、アクセント | 同上 | 5 |
| EXP-040 | few-step | 1 / 2 / 4 step、再蒸留の有無 | CER、SIM、RTF | 6 |
| EXP-041 | CPU 推論 | ONNX FP32 / INT8 / スレッド数 | RTF、初回音声、RAM | 6 |

評価は固定セットで行う: CuteTTS-jp 互換の 600 文（元ファイルが見つからなければ同じ定義で再作成）、JSUT、JVS 未学習話者（男女・参照長別）、数字・固有名詞・長文・英数字混在のカテゴリ別セット。

## 6. データ構成

- Phase 2〜3: CuteTTS-jp の gol 326h（manifest と話者クラスタを再利用、latent を作り直す）。
- Phase 4（1,000h 案）: gol 400h（話者ごとに上限）、moe-speech 200h（男性声は全量）、平読み 250h（Emilia-JA / YODAS 系 / Yoda）、朗読 100h（JVS / JSUT / CV）、Reazon 50h（品質上位、16kHz の印付き）。gol と moe は重複を除く。
- 分割は ECAPA のクラスタ（同じ声優の別キャラを束ねる）で行い、話者とテキストの漏れを防ぐ。

## 7. 主なリスクと対策

| リスク | 影響 | 対策 |
|---|---|---|
| 蒸留版 DiT を壊して few-step の品質が落ちる | 高 | DiT 凍結から始める。dt を変えた評価を毎回出す。必要なら自前で再蒸留（Phase 6） |
| 教師モデルが無く、論文どおりの RL・蒸留を再現できない | 中 | RL は生徒に直接適用し、蒸留は自前の教師（dt=0 学習）から作る |
| 片仮名化で漢字の読み誤りを Mecari に任せる | 中 | Mecari の読み誤りを overrides で直す。読み専用の評価を持つ |
| データの偏り（女性・演技） | 中 | 平読みと男性声を足す。男女別に評価する |
| データの権利（gol の由来、moe の再配布禁止） | 高 | データと latent を公開しない。モデル公開前に利用者と条件を確認する |
| 評価のばらつきで判断を誤る | 中 | 600 文以上、信頼区間、ASR 自体の誤り率を併記 |
| Mac のディスク不足（空き 13GB） | 中 | 大きなデータは Vast.ai で扱う。HF キャッシュを共有する |
| 生成長の上限 `_estimate_max_frames`（`utils/infer_qwtts_rvq.py:372`）が漢字しか CJK と数えない | 中 | 片仮名入力は英語扱い（1 文字約 0.17 秒の上限）になり、ゆっくりした発話で途中打ち切りの恐れ。公開時の推論経路で日本語用の上限に差し替え、評価では打ち切りを別に数える |
| Vast.ai の消し忘れ・暴走 | 中 | 上限時間で自分を削除、Mac 側の見張り、費用台帳と予算ガード |

## 8. Kotonari への引き継ぎ

Phase ごとに次の知見を [../research/](../research/) と実験記録に残す: 連続潜在 AR の推論のボトルネック、VAE（64 次元 12.5Hz）の日本語での再構成品質、入力表現とアクセント表現の効果、データ量と品質の関係、few-step 化の影響、CPU・ARM での速度。
