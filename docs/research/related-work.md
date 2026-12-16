# 関連研究・比較対象モデルの調査（Hojo-TTS-Light V2 日本語化）

調査日: 2026-12-16。Web 検索・arXiv・GitHub・Hugging Face で一次資料（論文の本文と表、モデルカード、README、issue）を読んでまとめた。

- 数値は、出典の本文・表・モデルカードで確かめたものだけを書く。確かめられなかったものは「未確認」と書く。
- 調査の途中で、セッションの WebSearch 上限（200 回）に達した。後半は WebFetch と GitHub API で一次資料を直接読んだ。国内学会（ASJ など）の予稿は、検索では直接確かめられていない。「先行例なし」は「今回の検索で見つからなかった」という意味である。
- arXiv 番号は 2026 年のもの（26xx.xxxxx）が多い。投稿から日が浅いものは、論文に引用する前にもう一度確かめる。

## 0. 要約（比較実験の設計と、新規性の主張のため）

### 0.1 先に押さえるべき事実

1. **V2 は「拡散ヘッド」と呼ばれているが、実体は flow matching の DiT（4 層、70.5M）である。** CuteTTS の重みを枝刈りして初期化している。パラメータ数は、論文の中で 157M と「80M backbone」の 2 通りに書かれている。対応言語は英中だけで、他言語への拡張は今後の課題としている（第 2.0 節）。
2. **同じ系統の日本語化はすでにある。**
   - **pocket-tts-ja(-cc)**: 英語の Pocket TTS（12.5Hz の連続潜在、AR、codec 込み 110M）を日本語化したもの。約 1.3k〜2.6k h で FT し、JSUT Kana-CER 約 2.1〜2.3%、ECAPA の SIM 0.58〜0.65。
   - **CuteTTS-jp**: V2 の初期値である CuteTTS を、日本語 326h で追加学習したもの。
   - したがって、「この種の構成を初めて日本語化した」とは言えない。
3. **V2 自体がすでに Stop-Aware RL と 1〜4 step の蒸留を持っている。** 日本語化で手法として新しく主張できるのは、日本語への適用、日本語に特有の報酬、分析の部分になる。
4. **V2 のテキストトークナイザは独自の SentencePiece である**（`model/modeling/tokenizer.py`）。日本語のかなや漢字が語彙にどれだけ入っているかは、手元で確かめる必要がある。pocket-tts-ja は、日本語用の SentencePiece（4k）に替えて、テキスト埋め込みを初期化し直している。
5. **Seed-TTS-eval には日本語がない。** 日本語の公開値は、ASR・正規化・SIM モデルが論文ごとに違うので、そのままは比べられない。比較対象は、同じスクリプトで測り直す前提で選ぶ。

### 0.2 比較対象の推奨

| 順 | モデル | 役割 | 理由 |
|---|---|---|---|
| 1 | **pocket-tts-ja-cc**（必要なら ja 版も） | 同じ系統・同じ規模の直接の競合 | 12.5Hz の連続潜在 AR、約 110M、CPU で動く、zero-shot。日本語の公開値がある。CC BY |
| 2 | **CuteTTS-jp**（元の CuteTTS も） | 構成がほぼ同じものの日本語化 | V2 の初期値と同じ構成。326h という少ないデータでの日本語化の基準になる。元の CuteTTS は遅延・RTF を公開している。SIM は公開されていないので、測り直す |
| 3 | **Qwen3-TTS-12Hz-0.6B** | 少し大きいストリーミング zero-shot | 初回 97ms、Apache-2.0、日本語は公式対応で、公開値が最も多い。漢字の読みが弱い（JKYB 60.5%）ので、勝てる余地を示しやすい |
| 4 | **Fun-CosyVoice3-0.5B**（または CosyVoice2-0.5B） | 業界標準の基準 | 多くの論文で比較対象になっている。CV3-Eval ja の値と遅延の実測がある。Apache-2.0 |
| 5 | **Irodori-TTS v5-Small** | 日本語品質の上限（別枠） | 日本語 9.6 万 h、JKYB 95.1%。ただし 1.19B の NAR でストリーミングがないので、遅延の比較からは外す |
| 6 | **MioTTS-0.1B** | 同じ規模の離散トークン AR | 日本語特化の 0.1B AR。短文で不安定なこと（J-HARD short 50.55）が公開値で分かっており、連続潜在の利点を示す比較になる |

- 補欠: Kokoro-82M と piper-plus（zero-shot ではない。100M 以下の速度の参照）、Sarashina2.2-TTS（19 万 h の上限、非商用）、XTTS-v2（古典的な基準、非商用）。
- VibeVoice-Realtime-0.5B は、日本語が実験的で、zero-shot のエンコーダも外されているので、比較対象には向かない。

### 0.3 評価用 ASR と指標の推奨（詳しくは第 5 節）

- **文字 CER**: 主は Whisper-large-v3（temperature 0、prompt なし）。CosyVoice2、MiniMax、T5Gemma、J-HARD と比べられる。Sarashina や Irodori と比べるときは、large-v3-turbo の値も併記する。
- **読み（Kana-CER）**: kana-whisper（sbintuitions、MIT）。JKYB と JSUT の人手のかなと比べる。J-HARD は pyopenjtalk で両辺をかなにする方式で、これも併記する。
- **反復するハルシネーションの検出**: 非 AR の parakeet-tdt_ctc-0.6b-ja、または ReazonSpeech（NeMo / ESPnet v2）。
- **正規化**: NFKC → 句読点・記号・空白を除く。`remove_diacritics=True` は濁点を消すので使わない。数字や英字を含む文は別に集計する。
- **SIM**: WavLM-large＋ECAPA（Seed-TTS-eval と J-HARD）を主にする。CAM++（Irodori、Sarashina）と ECAPA（pocket-tts-ja）も併記する。
- **MOS**: UTMOS / UTMOSv2 はアクセントの誤りを捉えず、平均 F0 に偏る。補助にとどめ、アクセントは聴取試験で確かめる。
- **テストセット**: JSUT BASIC5000、JKYB、J-HARD-TTS-Eval、JVS zero-shot、CV3-Eval ja、MiniMax ja。

### 0.4 新規性: 既に先行例がある点

- 英語で学習した小型の連続潜在 AR TTS の日本語化（pocket-tts-ja）と、CuteTTS 系の日本語化（CuteTTS-jp）。
- tokenizer の差し替え、テキスト埋め込みの初期化し直し、少量データでのデータ量アブレーション（F5 系、Align2Speak）。ただし、どれも NAR か離散のモデル。
- 日本語の入力として、かなやアクセント記号を使うこと（CosyVoice3、VALL-E X、GPT-SoVITS、UtterTune、Sarashina、Kurihara ら）。
- 連続潜在 AR＋拡散/FM ヘッドへの RL（GROW、VoxMel、ARDM-DPO、LongCat）。
- AR 拡散 TTS で、RL により長さ・話速が伸びるハッキングと、その対策としての duration 報酬（LongCat-AudioDiT2、Seed-TTS）。
- 日本語での Kana-CER 報酬の GRPO（Sarashina2.2-TTS、離散）、TKTO。
- 拡散ヘッドの CFG 蒸留、2〜4 step 化（dots.tts、VoxMel、LongCat）。日本語の MeanFlow 4 step 化（Irodori v5、NAR）。

### 0.5 新規性: 主張できそうな点（今回の調査で先行例を見つけられなかったもの）

1. **英中で学習した FM ヘッドの連続 VAE 潜在 AR（157M、12.5Hz、ストリーミング）を、日本語へ継続学習した、論文としての報告。** pocket-tts-ja は英語だけのモデルが元で、consistency ヘッド、モデルカードだけ。軸が重ならない。
2. **データ量のスケーリング曲線**（例: 10 / 100 / 500 / 2k h）と、**英語・中国語の忘却の定量**（replay の比率、LoRA と全体 FT の比較）。連続潜在 AR で日本語について測った例は見つからなかった。
3. **同じモデル・同じデータでの入力表現の比較**（原文、かな、音素、かな＋アクセント記号）を、Kana-CER とアクセントの正しさの両方で評価すること。
4. **英中で学習した凍結 VAE の日本語での再構成品質**と、FT の要否。FlexiCodec では、英語だけで学習すると日本語の WER が 58.5% まで悪化した、という傍証がある。
5. **日本語での停止を RL で直接扱うこと**（Stop-Aware RL の日本語版）。停止ヘッドの Bernoulli 方策を直接最適化する研究は見つからなかった。ただし、長さのハッキングという問題設定は LongCat が近い。主張は「停止の直接最適化」と「日本語での分析」に絞る。
6. **日本語に特有の報酬**: ピッチアクセントの報酬は先行例なし。Kana-CER との組み合わせもない。CER 報酬で韻律が単調になる報告（韓国語）を、日本語のアクセントで検証する。
7. **日本語の AR 拡散ヘッドの few-step 化と、RL との相互作用**: RL を教師にかけるか生徒にかけるか、蒸留後に CPU で動かすストリーミング（RTF 0.71）で日本語の品質が保たれるか。
8. **157M・CPU で実時間より速いストリーミング**での、日本語 zero-shot の品質と速度のトレードオフ。1B 超の日本語モデル（Irodori v5、Sarashina）との比較として示す。

---

## 1. 日本語の軽量 Zero-Shot TTS・ストリーミング TTS の現状

日本語の数値は、論文やモデルカードのあいだで横に比べられない。
- 指標がまちまち: Kana-CER、文字 CER、「WER」表記が混ざる。同じ CV3-Eval ja でも、CER と書く論文と WER と書く論文がある。
- ASR がまちまち: Whisper-large-v3 / v3-turbo / medium、kana-whisper、ReazonSpeech ESPnet、Qwen3-ASR。
- SIM の話者モデルがまちまち: CAM++、ERes2Net、ECAPA、WavLM-ECAPA。

そのため比較対象は、**同じ評価スクリプトで測り直す**前提で選ぶ（第 5 節）。

### 1.1 Hojo V2 と同じ系統の日本語モデル（最も近い先行例）

**pocket-tts-ja / pocket-tts-ja-cc（takuma104）**: Kyutai Pocket TTS（CALM）を日本語にしたもの。
https://huggingface.co/takuma104/pocket-tts-ja 、https://huggingface.co/takuma104/pocket-tts-ja-cc

| 項目 | 内容 |
|---|---|
| 日本語化の方法 | 英語の 24 層 FlowLM から出発。日本語 SentencePiece（4,000 piece）に替え、G2P は使わない。Mimi の decoder（10M）を日本語で FT。6 層に蒸留 |
| パラメータ数 | 6 層版は **codec 込みで 110M**、24 層版は codec 込みで 336M。codec を除いた数は記載なし |
| 潜在 | Mimi 系の連続潜在、約 12.5Hz（「3 frames = 240ms」から読める。明記はない）。ヘッドは 1 step の LSD（consistency 系） |
| ライセンス（重み） | ja は CC BY-NC 4.0（Emilia を含むため）、**ja-cc は CC BY 4.0**。コードのライセンスは記載なし |
| zero-shot / ストリーミング | zero-shot は ○。本家は CPU で初回約 200ms（https://github.com/kyutai-labs/pocket-tts ）。ja 版のカードには遅延の記載なし |
| 日本語の値（ja） | JSUT 1,000 文の Kana-CER 2.28%（GPU）/ 2.15%（CPU）。JVS 10 話者の Kana-CER 2.32%、**SIM（ECAPA）0.577**。JKYB-Parakeet 94.75% |
| 日本語の値（ja-cc） | JSUT の Kana-CER 2.14%。JVS 2.18%、**SIM（ECAPA）0.651**。JKYB 94.77% |
| ASR | Kana-CER の ASR は記載なし |
| 学習データ | ja は 2,586h（Emilia-ja 1,531h、音量を変えた複製 227h、Irodori による合成 828h）。ja-cc は 1,276h（YODAS3 556h、Emilia-YODAS の CC BY 分 305h ほか） |
| 停止 | 6 層版は 0.1〜0.3% の割合で止まらない |

**CuteTTS（OPPO。Hojo V2 の初期値）と CuteTTS-jp（ayutaz）**

| 項目 | CuteTTS | CuteTTS-jp |
|---|---|---|
| 日本語 | 非対応。README では en/zh/fr/de/es。論文には言語の記載なし | OPPOer/CuteTTS から日本語で追加学習。読みとアクセントは pyopenjtalk-plus。同じ文の参照から韻律を写す機能もある |
| 構成 | Qwen3 系の因果 LM 126.9M、patch encoder 31.0M、FM ヘッド 70.5M。合計 228.6M。VAE は **127.9M（別）**、12.5Hz、64 次元、24kHz。patch=2 で LM は 6.25Hz | 同じ |
| ライセンス | コードは Apache-2.0、重みは記載なし | コードは Apache-2.0、**重みは CC BY-SA 4.0** |
| ストリーミング | RTX 4090、batch 1 で初回 49.0ms・RTF 0.184。蒸留版は 37.6ms・RTF 0.109 | 逐次生成に対応。RTF と遅延は記載なし |
| 誤り率 / SIM | Seed-EN 2.04 / 76.5、Seed-ZH 1.41 / 77.8。SIM は WavLM-Large の FT 版 | 独自の 600 文（eval_set_v3）で、読み誤り率 30.94%（学習前）→ **7.12%**（人の録音は 5.59%）。CER は 35.86% → 16.39%（人は 10.42%）。**ASR 名は記載なし、SIM は報告なし** |
| 学習データ | 社内の多言語データ約 55 万 h | **日本語 325.9h**（gol-dataset と moe-speech-plus。どちらも利用申請が必要） |

出典: https://github.com/OPPO-Mente-Lab/CuteTTS 、https://arxiv.org/html/2608.08638v2 、https://github.com/ayutaz/CuteTTS-jp 、https://huggingface.co/ayousanz/CuteTTS-jp

- **Kotonari**（https://github.com/ayutaz/Kotonari ）は private で、2026-12-16 に作られた空のリポジトリだった（gh api で size 0）。読める中身はなかった。
- `ayousanz/pocket-tts-ja-phase1`、`ayousanz/CuteTTS-jp`、`ayousanz/piper-plus-base` は利用者本人の成果物（2026-12-16 確認、[pocket-tts-ja-review.md](pocket-tts-ja-review.md)）。自分たちの予備実験として扱う。一方 `takuma104/pocket-tts-ja(-cc)` は別の作者の外部モデルで、外部の比較対象・先行例として扱う。

### 1.2 日本語専用・日本語特化のモデル

**Irodori-TTS（Aratako）**: https://github.com/Aratako/Irodori-TTS 、https://arxiv.org/html/2612.20156
- v5-Small の構成: rectified-flow の DiT（Echo-TTS 系）。**非自己回帰**で、Semantic-DACVAE-Japanese-32dim（25fps、48kHz）を一括生成する。MeanFlow で 4 step にした版もある。
- パラメータ数: **1,186.9M（VAE を含まない）**。内訳は DiT 397.8M、ModernBERT-ja 314.6M×2 など。
  - v4-Small 約 766M、v4-Large 約 3.29B、v3 約 500M。
- ライセンス: MIT に倫理面の追加制限。v4-Large だけ Gemma Terms of Use。
- zero-shot ○（参照は最長 120 秒）。ストリーミング ×。RTF は報告なし。
- 日本語の値（v5-Small）:
  - JSUT BASIC5000 の Kana-CER 3.18%、CER 6.82%。
  - JVS 100 話者の SIM（CAM++）は、参照 1 本で **0.694**、120 秒で 0.787。
  - ASR は、かなが kana-whisper、文字 CER が Whisper large-v3-turbo。
  - v4-Small は JSUT CER 7.32%、CAM++ 0.661。
- 学習データ: **日本語約 9.6 万 h**、英語約 2.7 万 h。

Irodori v5 論文の Table 3（JKYB-Parakeet、13,536 文、5 回の平均。値は「読み正解率 / Text CER」）:

| モデル | 参照なし | 参照あり |
|---|---|---|
| Irodori-TTS v5 Small | 95.09 / 3.96 | 95.00 / 3.85 |
| Fish Audio Drama 3 | 92.88 / 5.94 | 94.03 / 4.48 |
| Sarashina2.2-TTS | 90.02 / 7.93 | 91.49 / 5.62 |
| T5Gemma-TTS | 88.51 / 6.39 | 89.38 / 6.11 |
| Fish Audio S2 Pro | 84.75 / 7.92 | 89.72 / 5.42 |
| OmniVoice | 83.81 / 4.80 | 84.10 / 4.86 |
| Qwen3-TTS 1.7B | – | 72.32 / 7.41 |
| Qwen3-TTS 0.6B | – | 60.46 / 10.32 |

**Style-Bert-VITS2（litagin02）**: https://github.com/litagin02/Style-Bert-VITS2
- 構成: Bert-VITS2 v2.1 と JP-Extra を元にしたもの。日本語 BERT は ku-nlp/deberta-v2-large-japanese-char-wwm（約 0.3B）。
- パラメータ数: 本体の公式値は未確認。
- ライセンス: コードも事前学習の重みも **AGPL-3.0**。
- **zero-shot ではない**（話者ごとに FT する）。ストリーミングの公式記述はない。CPU で合成できる。
- 日本語の値: 公式値はない。第三者（https://arxiv.org/html/2505.17320v1 、キャラクター 3 人を各 10〜15 分で FT）が MOS 4.37、WER 0.04 を報告している。

**piper-plus（ayutaz）**: https://github.com/ayutaz/piper-plus
- 構成: Piper（VITS）の MIT フォーク。MB-iSTFT デコーダを持つ。日本語の G2P は OpenJTalk 系（A1/A2/A3 の韻律を使う）。
- パラメータ数: **19.6M**。
- ライセンス: コードは MIT。piper-plus-base の重みは CC BY-SA 4.0。
- zero-shot は実験的: `zs-v1`（2026-10-10）は 6 言語・571 話者、CAM++ の埋め込み。品質の承認はまだ。
- ストリーミング ○。
- 日本語の CER・SIM・MOS は公開されていない。
- 速度: RTF 0.078、P50 27ms（固定 22 音素での ONNX 推論、Xeon E5-2650 v4）。

**その他の日本語モデル**

| モデル | 構成 | パラメータ数 | 重みのライセンス | zero-shot | 日本語の値 | 日本語データ | 出典 |
|---|---|---|---|---|---|---|---|
| **MioTTS-0.1B**（Aratako） | AR LLM＋NAR＋MioCodec（25Hz） | AR 114.5M＋NAR 81.3M。**MioCodec 132M は別** | 0.1B は Falcon-LLM License、0.6B と 1.7B は Apache-2.0 | ○ | J-HARD の平均 CER: short 50.55、rep 22.29。SIM 0.5387。RTF 0.04〜0.05（RTX 5090） | 英日で約 10 万 h | https://huggingface.co/Aratako/MioTTS-0.1B |
| **Sarashina2.2-TTS**（SB Intuitions） | Sarashina2.2-0.5B で S3 トークンを生成＋CosyVoice2 の flow | backbone 0.5B | **非商用** | ○ | JSUT CER 8.02 / Kana-CER 2.91。CV3-Ja の SIM（CAM++）**74.75** | **日本語 19.4 万 h** | https://arxiv.org/html/2606.25369v1 |
| **T5Gemma-TTS** | encoder-decoder＋XCodec2 | 4B | Gemma 系 | ○ | JSUT 100 文で CER 0.126、SIM 0.677。RTF 0.8〜2.0（MI300X） | 約 2 万 h | https://arxiv.org/html/2604.01760v1 |
| Japanese Parler-TTS Mini | parler-tts を日本語で再学習 | 878M | 独自 | ×（文章で声を指定） | なし | JSUT | https://huggingface.co/2121-8/japanese-parler-tts-mini |
| Kotoba-Speech v0.1 | MetaVoice 系 | 1.2B | Apache-2.0 | ○ | なし | 未確認 | https://huggingface.co/kotoba-tech/kotoba-speech-v0.1 |
| Kani-TTS 370m ja | LFM2-350M＋NanoCodec | 370M | Apache-2.0 | 記載なし | 方法の記載なし | 未確認 | https://huggingface.co/nineninesix/kani-tts-370m-expo2025-osaka-ja |
| Magpie TTS Multilingual | 12 言語の 1 つ | 364M | NVIDIA Open Model License | ×（clone は削除済み） | ja CER 1.40%、SSIM 0.775（社内セット） | 未記載 | https://huggingface.co/nvidia/magpie_tts_multilingual_357m |
| Supertonic 3 | 31 言語の 1 つ | 約 99M | OpenRAIL-M | ×（プリセットの声） | グラフのみ | 未確認 | https://huggingface.co/Supertone/supertonic-3 |

- ReazonSpeech は ASR とコーパスだけで、TTS は公開していない。
- CyberAgent・rinna・LY による日本語 zero-shot TTS の重みの公開は確認できなかった。

### 1.3 多言語の主要モデルの日本語対応

| モデル | 日本語 | パラメータ数（本体 / codec・ボコーダ） | ライセンス（コード / 重み） | zero-shot | ストリーミング・遅延 | 日本語の誤り率 / SIM（評価条件） | 速度 | 日本語データ |
|---|---|---|---|---|---|---|---|---|
| **CosyVoice 2-0.5B** | 公式 | LM 約 0.5B / flow とボコーダは未確認 | Apache-2.0 / Apache-2.0 | ○ | ○。Triton（L20）で初回 220ms | test-ja（CV 1,000 文、Whisper-large-v3）で **CER 18.79、SS 0.630**。CV3 ja で 9.13 | RTF 0.1237（L20） | **4,600h** |
| **Fun-CosyVoice3-0.5B** | 公式（漢字をかなに変換） | LM 0.5B（1.5B は非公開）、CFM 300M | Apache-2.0 / Apache-2.0 | ○ | 公称は最短 150ms。Triton（L20、同時 4）で 750ms | CV3 ja CER: 0.5B **10.4**（DiffRO で 5.15）、1.5B 7.57（5.27）。IndexTeam の測り直しで SS 76.36 | RTF 0.109（L20） | 図にしかなく未確認 |
| **F5-TTS** | 公式は非対応。コミュニティの Jmica 版がある | Base 335.8M / Vocos | MIT / CC-BY-NC | ○ | 非 AR。Triton で平均 253ms | 公開値なし。T5Gemma の表で JSUT CER 1.14（破綻） | RTF 0.15（NFE16、3090） | Jmica 版は約 7.1k h |
| **MaskGCT** | 論文の付録で日本語 2,500h を追加。公開の重みが日本語を含むかは未確認 | T2S 695M、S2A 353M、codec 214M | MIT / CC-BY-NC | ○ | × | Emilia テスト（Whisper-medium）で WER 3.903、SIM-O 0.678 | 未報告 | 2,500h |
| **Fish-Speech 1.5 / OpenAudio S1-mini** | 公式 | S1-mini 0.5B | / CC-BY-NC-SA | ○ | 1.5 は初回 150ms（報告値） | J-HARD（S1-mini）の平均 CER: short 15.59、SIM 0.644。JSUT CER 9.03 | 未確認 | 1.5 は 10 万 h 超 |
| **Fish Audio S2-Pro** | 公式 | 4B＋0.4B | 研究ライセンス | ○ | TTFA 約 100ms（H200） | MiniMax ja 2.76 / 0.796 | 未確認 | 未確認 |
| **IndexTTS 2.5**（1 と 2 は日本語非対応） | 公式 | 約 0.8B | bilibili 独自（他モデルの学習への利用禁止） | ○ | 記述なし | test-ja で WER 9.949、SS 0.833（正解音声の SS 0.611 より高い）。CV3 ja で 5.66 / 74.62 | T2S の RTF 0.119（A10） | **4.2 万 h** |
| **Kokoro-82M** | 公式（日本語 5 声、C+〜C−） | 82M（ボコーダ込み） | Apache-2.0 | **×** | 文単位 | JSUT CER 0.14（T5Gemma の表） | 未確認 | 1〜10h |
| **XTTS-v2** | 公式（cutlet でローマ字化） | GPT-2 443M＋HiFi-GAN 26M | MPL / **CPML（非商用）** | ○ | 公称 200ms 未満 | CER 5.37、SECS 0.521。J-HARD の平均 CER は short 14.33 | 未報告 | **57.3h** |
| **GPT-SoVITS** | 公式（pyopenjtalk） | 公式値なし | MIT / 未確認 | ○（5 秒） | streaming_mode あり | 公式値なし | v2ProPlus で RTF 0.014（4090） | 内訳なし |
| **Llasa 1B / 3B / 8B** | 公式は非対応。Anime-Llasa-3B（約 3.3 万 h で FT、評価値なし） | 1〜8B＋X-codec2 0.82B | / CC-BY-NC | ○ | 未確認 | なし | 未報告 | 0 |
| **Spark-TTS 0.5B** | **非対応** | 0.5B＋BiCodec | Apache / CC-BY-NC-SA | ○ | 初回 210ms（L20） | なし | RTF 0.136 | 0 |
| **Qwen3-TTS-12Hz 0.6B / 1.7B** | 公式（10 言語） | LM 0.6B / 1.7B＋トークナイザ 0.17B | Apache-2.0 / Apache-2.0 | ○（3 秒、書き起こしが必要） | **初回 97ms / 101ms** | MiniMax ja で 0.6B は **6.404 / 0.798**、1.7B は 3.823 / 0.788。J-HARD（0.6B）short 22.36、SIM 0.7298。JKYB 60.46% / 72.32% | RTF 0.288 / 0.313 | 未記載（全体 500 万 h 超） |
| **VibeVoice-Realtime-0.5B** | **実験的**（カードには「英語だけで学習」と明記） | LLM 0.5B＋拡散ヘッド約 40M＋デコーダ約 340M | MIT | **公式は不可**（エンコーダを外して配布） | 公称約 200〜300ms | なし | 未確認 | 未確認 |
| **VoxCPM2** | 30 言語 | 約 2B | Apache-2.0 | ○ | ○ | MiniMax ja WER 4.63 | 未確認 | 未確認 |
| **dots.tts** | 多言語 | 2B | 未確認 | ○ | 85ms | MiniMax ja WER 5.17〜5.28 | 未確認 | 未確認 |

出典:
- CosyVoice:
  - https://arxiv.org/html/2412.10117
  - https://arxiv.org/html/2505.17589
  - https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512
  - https://github.com/FunAudioLLM/CosyVoice/tree/main/runtime/triton_trtllm
- F5-TTS:
  - https://arxiv.org/html/2410.06885
  - https://huggingface.co/Jmica/F5TTS
- MaskGCT: https://arxiv.org/html/2409.00750v3
- Fish:
  - https://huggingface.co/fishaudio/openaudio-s1-mini
  - https://arxiv.org/html/2603.08823v2
- IndexTTS 2.5: https://arxiv.org/html/2601.03888v3
- Kokoro: https://huggingface.co/hexgrad/Kokoro-82M
- XTTS-v2:
  - https://arxiv.org/html/2406.04904v1
  - https://huggingface.co/coqui/XTTS-v2
- GPT-SoVITS: https://github.com/RVC-Boss/GPT-SoVITS
- Llasa:
  - https://arxiv.org/html/2502.04128
  - https://huggingface.co/NandemoGHS/Anime-Llasa-3B
- Spark-TTS: https://arxiv.org/abs/2503.01710
- Qwen3-TTS:
  - https://arxiv.org/html/2601.15621
  - https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base
- VibeVoice:
  - https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B
  - https://arxiv.org/abs/2508.19205
- VoxCPM2: https://huggingface.co/openbmb/VoxCPM2
- dots.tts: https://arxiv.org/html/2606.07080v2

数値の扱い:
- 数値は WebFetch の要約から取った。CosyVoice 3 の Table 7 は、HTML で表の見出しが崩れていた。論文に引用する前に、PDF の原表で照合する。
- CosyVoice 3 の CER は、Table 7 の 0.5B が 10.4、1.5B が 7.57。DiffRO の論文では、基準の値が少し違う。

### 1.4 日本語の共通ベンチマークと、載っているモデル

| ベンチ | 内容 | 載っているモデル | 出典 |
|---|---|---|---|
| **J-HARD-TTS-Eval**（Parakeet、Apache-2.0） | short / repetition / rhyme / continuation の 4 種。各 5 回生成。**CER は両辺を pyopenjtalk でかなにしてから計算**し、Whisper large-v3 と ReazonSpeech ESPnet v2 のうち低い方を採る。SIM は WavLM-Large ECAPA | XTTS-v2、CosyVoice2-0.5B、Fish S1-mini、Qwen3-TTS、MioTTS（作者による自己評価） | https://github.com/Parakeet-Inc/J-HARD-TTS-Eval |
| **JKYB**（Parakeet 版 13,536 文、Sarashina 版 13,095 文） | 常用漢字の読み正解率と Kana-CER（kana-whisper） | Irodori v5、Fish、Sarashina2.2、T5Gemma、Qwen3-TTS、pocket-tts-ja | https://github.com/sbintuitions/JoyoKanji-Yomi-Benchmark |
| **JSUT BASIC5000** | CER と Kana-CER | Sarashina、T5Gemma、Irodori、pocket-tts-ja | https://github.com/sarulab-speech/jsut-label |
| **JVS zero-shot SIM** | 100 話者（CAM++ / ERes2Net）、または 10 話者（ECAPA） | Irodori、pocket-tts-ja | — |
| **CV3-Eval ja** | 500 文、SV は ERes2Net | CosyVoice 2 / 3、IndexTTS 2.5、Fish S2、Sarashina | https://github.com/FunAudioLLM/CV3-Eval |
| **MiniMax ja** | 100 文・2 話者 | MiniMax、Qwen3-TTS、Fish S2、VoxCPM2、dots.tts | https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set |

### 1.5 ライセンスの要点

- **商用でも使えるもの**:
  - CosyVoice 2 / 3、Qwen3-TTS、Kokoro、VoxCPM2: Apache-2.0。
  - Irodori: MIT に倫理面の制限。v4-Large は除く。
  - pocket-tts-ja-cc: CC BY。
  - CuteTTS-jp の重み: CC BY-SA。
  - piper-plus: コードは MIT。
  - VibeVoice: MIT。
  - MioTTS 0.6B / 1.7B: Apache-2.0。
- **非商用・制限付きのもの**:
  - XTTS-v2: CPML。
  - F5-TTS、MaskGCT、Llasa: CC-BY-NC。
  - Spark-TTS、Fish 1.5 / S1-mini: CC-BY-NC-SA。
  - Fish S2 以降: 研究ライセンス。
  - Sarashina2.2-TTS: 非商用。
  - IndexTTS: bilibili 独自のライセンス。
  - pocket-tts-ja: NC 版。
  - Style-Bert-VITS2: AGPL。
  - MioTTS-0.1B: Falcon ライセンス。

---

## 2. 自己回帰＋連続潜在＋拡散・フローヘッド系の TTS と、新言語への適応

### 2.0 Hojo-TTS-Light V2 の論文の要点（arXiv 2612.20795）

出典: https://arxiv.org/abs/2612.20795 、https://arxiv.org/html/2612.20795

- **LM**: 86.5M。Qwen3-0.6B を枝刈りした 7 層（隠れ次元 1024）で、**CuteTTS の重みを枝刈りして初期化**している。
- **生成ヘッド**: 70.5M の DiT（4 層、1024 次元）。論文では「diffusion head」と呼ぶが、**実体は flow matching**。
- **話者**: 凍結した ECAPA の 256 次元の埋め込みを、話者トークンと DiT の AdaLN-Zero に入れる。
- **停止**: LM の隠れ状態の上に線形層を置き、フレームごとに予測する。
- **潜在**: DAC 型の畳み込み VAE を凍結して使う。24kHz、64 次元、12.5Hz。事後分布の平均を潜在にし、Whisper による意味的な損失を加えている（X-Codec 型）。1 ステップで 1 フレームを出し、patch にはまとめない。
- **データ**: すべて英語と中国語。
  - コーデック: 約 4.7 万 h（LEMAS、HiFiTTS-2、LibriTTS-R、FLEURS-R）。
  - 事前学習: 約 13.1 万 h（Emilia、MLS、LibriTTS-R）。
  - SFT: 約 2.5 万 h。
- **後段の学習**:
  - Stop-Aware RL は GROW がもと。報酬は 1−WER/CER と SIM。報酬で重み付けした FM 損失に、W2 型のペナルティを足す。終端での挿入・取りこぼし・超過に罰を与える。
  - その後、10 step＋CFG の教師から、平均速度を予測する 4・2・1 step の生徒へ蒸留する。
- **結果**:
  - RL の効果（事前学習→SFT→RL）: EN 4.52→2.25→1.85、ZH 1.94→1.65→1.19。
  - 1 step の生徒: EN 1.86 / SIM 0.688、ZH 1.13 / 0.725。
- **言語**: 日本語には触れていない。他言語への拡張を今後の課題に挙げている。
- **パラメータ数の表記ゆれ**: 3.5.2 節は約 157M、abstract と表 5 は「80M backbone」。
- 関連研究の独立した節はない。MELLE、VibeVoice、SALAD、ARDiT、MAR には触れていない。

### 2.1 手法の一覧

| 手法 | 潜在 | フレームレート | ヘッド | パラメータ数 | ストリーミング | 停止の判定 | 言語 | 日本語の値 | 出典 |
|---|---|---|---|---|---|---|---|---|---|
| **Hojo-TTS-Light V2** | 連続 VAE 64 次元 | 12.5Hz | FM の DiT（70.5M） | 157M（コーデックは別） | ○ 初回 11.9ms | 線形層＋Stop-Aware RL | 英中 | なし | https://arxiv.org/abs/2612.20795 |
| **CuteTTS**（OPPO。Hojo の初期値） | 因果 σ-VAE 64 次元 | 12.5Hz（patch=2 で LM は 6.25Hz） | 双方向 FM ヘッド 70.5M。1〜4 step に蒸留 | 228.6M（VAE は別に 127.9M） | ○ 初回 49ms（蒸留後 37.6ms） | 停止ヘッド | 英中（HF カードでは仏独西も。論文には記載なし） | 非対応 | https://arxiv.org/html/2608.08638 、https://huggingface.co/OPPOer/CuteTTS |
| **Pocket TTS / CALM**（Kyutai） | 連続 VAE 32 次元 | 12.5Hz | 1 step の LSD（consistency 系） | 約 100M | ○ CPU で約 200ms | 未確認 | 英仏独葡伊西 | 公式にはなし | https://github.com/kyutai-labs/pocket-tts 、https://arxiv.org/html/2509.06926v3 |
| **pocket-tts-ja**（コミュニティ） | 同上 | 同上 | LSD | 110M（6 層）/ 336M（24 層） | ○（CPU） | 6 層版は 0.1〜0.3% で止まらない | 日本語 | JSUT Kana-CER 2.28%、JVS 2.32%、SIM 0.577 | https://huggingface.co/takuma104/pocket-tts-ja |
| **VibeVoice 1.5B / 7B** | σ-VAE＋意味トークナイザ | 7.5Hz | 4 層の拡散ヘッド（10 step、CFG 1.3） | 1.5B / 7B | 長い音声向け | 未確認 | 英中 | なし | https://arxiv.org/html/2508.19205v1 |
| **VibeVoice-Realtime-0.5B** | σ-VAE | 7.5Hz | 拡散ヘッド（約 40M） | 0.5B | ○ 約 200〜300ms | 未確認 | 英語。日本語ボイスは実験的 | なし（「未検証」と明記） | https://github.com/microsoft/VibeVoice （docs/vibevoice-realtime-0.5b.md） |
| **DiTAR** | 連続 VAE 64 次元 | 40Hz、patch=4 | LocDiT（FM、NFE 10） | 0.6B / 1B | 明言なし | 二値分類器 | 英中 | なし | https://arxiv.org/html/2502.03930v4 |
| **MELLE** | メル | 62.5Hz | ガウスのサンプリング＋flux 損失 | 未確認 | 記述なし | BCE | 英 | なし | https://arxiv.org/html/2407.08551v2 |
| **FELLE** | メル | 未確認 | トークン単位の FM（約 18M） | 未確認 | 記述なし | BCE | 英 | なし | https://arxiv.org/html/2502.11128v2 |
| **StreamMel** | メル | 未確認 | MELLE 型 | 未確認 | ○ テキストも逐次 | BCE | 英 | なし | https://arxiv.org/html/2506.12570v1 |
| **SALAD** | 連続 β-VAE-GAN | 未確認 | トークンごとの拡散 MLP | 約 350M | 記述なし | 意味トークンの EOS | 英 | なし | https://arxiv.org/html/2410.16048v2 |
| **ARDiT** | メル AE 16 次元 | 約 23.5Hz | LM が FM を予測。DMD で 1 step | 未確認 | 記述なし | なし（総長を推定） | 英 | なし | https://arxiv.org/html/2406.05551v1 |
| **CLEAR** | 連続 VAE | 約 7.8Hz | rectified flow の MLP | 247M〜686M | ○ 96ms | BCE | 英 | なし | https://arxiv.org/html/2508.19098v1 |
| **KALL-E** | Flow-VAE | 12.5Hz | ガウス予測 | 約 1B | 記述なし | 終了用の分布 | 中英 | なし | https://arxiv.org/html/2412.16846v2 |
| **GMM-LM** | GMM-VAE | 未確認 | GMM | 51.5M（Mini） | 記述なし | 線形 | 英 | なし | https://arxiv.org/html/2502.01084v2 |
| **VoxCPM 0.5B / 1.5 / 2** | 連続 VAE を patch にまとめる | LM 12.5 / 6.25Hz | LocDiT（FM） | 0.5B〜約 2B | ○ | MLP＋BCE | 0.5B は中英、2 は 30 言語 | VoxCPM2: MiniMax ja WER 4.63 | https://arxiv.org/html/2509.24650v1 、https://arxiv.org/html/2606.06928 |
| **dots.tts** | 連続 VAE 128 次元 | LM 6.25Hz | AR FM の DiT | 2B | ○ 85ms | MLP（BCE） | 多言語 | MiniMax ja WER 5.17〜5.28、SIM 約 83 | https://arxiv.org/html/2606.07080v2 |
| **MiniMax-Speech** | AR は離散、Flow-VAE は連続 | 25Hz | AR＋FM | 未確認 | 未確認 | 未確認 | 32 言語 | ja WER 3.519、SIM 0.776 | https://arxiv.org/abs/2505.07916 |
| **Ming-UniAudio** | 連続 VAE | 未確認 | 拡散・FM ヘッド | 16.8B MoE | ○ | 二値 | 中英 | なし | https://arxiv.org/html/2511.05516v1 |
| **VoxMel** | 粗いメル | 未確認 | FM（2・4 step に蒸留） | 0.6B | 未確認 | 未確認 | 英中 | なし | https://arxiv.org/abs/2611.20254 |
| **Tenlai-TTS 2.0** | 連続 | 未確認 | AR-DiT | 未確認 | 未確認 | 未確認 | 中英 | なし | https://arxiv.org/abs/2611.29226 |
| 参考: Kyutai DSM-TTS | 離散（Mimi） | 12.5Hz | RQ-Transformer | 約 1.8B | ○ テキストも逐次 | 未確認 | 英仏 | なし | https://arxiv.org/html/2509.08753v2 |
| 参考: VoXtream | 離散（Mimi） | 12.5Hz | Depth Transformer | 471M | ○ 102ms | 未確認 | 英 | なし | https://arxiv.org/html/2509.15969v1 |
| 参考: Qwen3-TTS / IndexTTS 2.5 | 離散 | 12.5 / 25Hz | MTP / AR＋FM | 0.6〜1.7B / 0.8B | ○ | 未確認 / EOS | ja を含む | Qwen3: MiniMax ja WER 3.82。IndexTTS 2.5: test-ja WER 5.66（RL 版 5.30） | https://arxiv.org/html/2601.15621 、https://arxiv.org/html/2601.03888 |
| 参考: Irodori-TTS v5（日本語 NAR） | DACVAE 32 次元 | 25Hz | NAR の DiT（FM）、長さ予測器 | 1.19B | 記述なし | 長さ予測器 | 日 9.6 万 h＋英 2.7 万 h | JKYB 読み正解率 95.09%、Kana-CER 0.75%、CER 3.96% | https://arxiv.org/html/2612.20156 |

- MAR（masked AR＋トークンごとの拡散損失）を、そのまま TTS に持ち込んだ論文は見つからなかった。近いのは SALAD と https://arxiv.org/abs/2510.12995 。
- 連続潜在の AR では、停止のほとんどが「LM の隠れ状態の上に置いた二値分類器（BCE）」である。確認できた範囲では、停止を RL で直接扱うのは Hojo V2 の Stop-Aware RL だけだった。
- 未確認のもの: MELLE の後継（MELLE 2、FlowAR）、VALL-E X の詳細。

### 2.2 多言語化・新言語への継続学習の事例

| 事例 | 元モデル | 対象とデータ量 | 方法 | 品質 | 元の言語の忘却 | 出典 |
|---|---|---|---|---|---|---|
| **pocket-tts-ja** | Pocket TTS（英、連続潜在 AR） | 日本語 約 2,586h（Emilia-ja 1,531＋音量を変えたもの 227＋Irodori で合成した 828） | 24 層から FT。tokenizer を日本語 SentencePiece 4k に替え、テキスト埋め込みを初期化し直す。G2P は使わない。コーデックは decoder だけ FT。6 層に蒸留 | JSUT Kana-CER 2.28%、JVS 2.32%、SIM 0.577 | 記載なし | https://huggingface.co/takuma104/pocket-tts-ja |
| pocket-tts-ja-phase1 | 同上 | moe-speech-plus 85.5h（27 話者） | 15k step。テキスト埋め込みを初期化し直す | CER なし。検証損失は 7.5k step で最小、その後は過学習 | なし | https://huggingface.co/ayousanz/pocket-tts-ja-phase1 |
| VoxCPM の公式 FT ガイド | VoxCPM | 新言語一般 | 全体 FT は 500h 以上を推奨。中英を 10〜20% 混ぜる | — | 混ぜることを推奨 | https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html |
| VoxCPM2＋LoRA | VoxCPM2 | クメール語 3.3h、韓国語 22.2h | LM と DiT に LoRA | MOS はクメール語 3.85→4.23、韓国語 3.65→3.76（有意差なし） | なし | https://arxiv.org/html/2606.26618 |
| cosyvoice3-ja-delta | CosyVoice3-0.5B | 日本語 470h | LLM の FT | CER 8.5%（20 文、Whisper large-v3） | なし | https://huggingface.co/tts-dataset/cosyvoice3-ja-delta |
| UtterTune | CosyVoice2 | JSUT＋JVS の 1.5 万発話 | LoRA、アクセント付きのかな | アクセント 0.50→0.90 | 主張のみ | https://arxiv.org/html/2508.09767v2 |
| Vyvo JA-FT | Qwen3-0.6B＋Mimi | 日本語、単一話者 | 全体 FT | CER 0.395→0.338 | なし | https://huggingface.co/Vyvo/Vyvo-Multilingual-JA-FT-v0.1 |
| VibeVoice の多言語 FT | VibeVoice | 日本語の FT は見つからず（ヒンディー語の LoRA だけ） | LoRA | — | — | https://huggingface.co/tarun7r/vibevoice-hindi-lora |
| Pocket TTS 公式の多言語化 | Pocket TTS | 仏独西葡伊 | 方法と時間数は未確認。「新言語なら数百時間で使える」という発言は二次情報 | 未確認 | 未確認 | https://alphasignal.ai/news/kyutai-opens-pocket-tts-training-so-anyone-can-build-cpu-voice-cloning |

**コーデックが学習していない言語への汎化**: Hojo の VAE は英中で学習しているので、日本語での再構成品質を確かめる必要がある。
- 英語だけで学習したコーデックでも、スペイン語・ドイツ語の再構成はほとんど劣化しない（日本語は対象外）。https://arxiv.org/html/2601.12205v1
- FlexiCodec は英語だけで学習すると、日本語の WER が 58.5% だった。中国語を足すと 28.0% になった。https://arxiv.org/pdf/2510.00981

### 2.3 新言語への適応に必要なデータ量

| 事例 | 元モデル → 対象 | データ量 | 品質 | 出典 |
|---|---|---|---|---|
| IN-F5 | F5-TTS（英）→ インドの 11 言語 | 1 言語あたり 1 / 10 / 100h | WER-M 59.4 / 31.3 / 32.6% | https://arxiv.org/html/2505.20693 |
| ウズベク語 F5 | F5-TTS → ウズベク語（単一話者） | 1h / 30h | CER 1.96 / 1.44% | https://arxiv.org/abs/2612.07608 |
| Align2Speak | Koel-TTS → ポルトガル語など | 0.5 / 1 / 5h＋GRPO | ポルトガル語 0.5h で CER 33.0%→3.94% | https://arxiv.org/html/2509.21718v1 |
| F5-TTS-RO | F5-TTS → ルーマニア語 | 未確認 | WER: 全体 FT 3.62%、アダプタ 5.27% | https://arxiv.org/abs/2512.12297 |
| Cross-Lingual F5-TTS 2 | F5-TTS（英中） | SFT 1k / 2k / 5k / 95k h | Seed-zh WER はほぼ一定（1.55〜1.59） | https://arxiv.org/html/2609.15184 |
| Praxy Voice | Chatterbox-ML → テルグ語など | 約 1,220h、LoRA | 既存のヒンディー語が 0.025→0.334 に劣化（忘却） | https://arxiv.org/html/2604.25441 |
| viXTTS | XTTS v2 → ベトナム語 | 1,016h、tokenizer を拡張 | 数値なし | https://huggingface.co/capleaf/viXTTS |
| XTTS v2（日本語） | 最初から多言語で学習 | 日本語 57.3h（ローマ字） | CER 5.37、SECS 0.521 | https://arxiv.org/html/2406.04904v1 |
| Kokoro（日本語） | StyleTTS2 | 1〜10h | C+ 等級 | https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md |
| CosyVoice2 | 最初から学習 | 日本語 4,600h | test-ja CER 18.79%、SS 0.630 | https://arxiv.org/html/2412.10117 |
| T5Gemma-TTS | LLM から初期化 | 日本語 約 2 万 h | JSUT CER 12.6%、SIM 0.677 | https://arxiv.org/html/2604.01760v1 |
| Sarashina2.2-TTS | 日本語 LLM 0.5B＋CosyVoice2 の flow | 日 19.4 万 h＋英 16.7 万 h | JSUT Kana-CER 2.91%、CV3-Ja SIM 74.75 | https://arxiv.org/html/2606.25369 |
| MioTTS-0.1B | Falcon-H1-Tiny | 英日 約 10 万 h（内訳不明） | SS 0.539 | https://huggingface.co/Aratako/MioTTS-0.1B |

**データ量の目安**
- **0.5〜数時間**: 単一話者で、文字体系が近い言語なら CER 2〜4% まで届く。日本語のように文字体系が遠い言語や、多話者の zero-shot では足りない。
- **10〜数十時間**: IN-F5 では 10h でほぼ頭打ちになった。
- **数百〜数千時間**: 日本語の zero-shot が実用になる範囲。cosyvoice3-ja は 470h で CER 8.5%、pocket-tts-ja は約 2.6k h で Kana-CER 2.3%・SIM 0.58。VoxCPM は 500h 以上を推奨している。
- **数万時間以上**: 日本語を主に学習したモデルの領域。主に漢字の読みと SIM が伸びる。

**日本語データの量**
- ReazonSpeech は 35,000h（著作権法 30 条の 4 の範囲で利用）。https://huggingface.co/datasets/reazon-research/reazonspeech
- Emilia の ja は約 1,715h、Emilia-Large の ja は約 2.5k h。https://arxiv.org/html/2501.15907v1
- J-CHAT は 6.9〜7.6 万 h。https://arxiv.org/html/2407.15828v2
- JSUT は約 10h、JVS は 30h。Common Voice ja は未確認。

---

## 3. 日本語の入力表現（G2P・アクセント）

### 3.1 入力表現を比べた先行研究

**Kurihara ら（NHK）IEICE Trans. E104-D(2), 2021。博士論文の第 2 章も同じ内容。**
- データ: JSUT 約 10h（学習 7,596 文）。
- 比べた入力は 4 種。
  - KH: 漢字かな混じりの原文。
  - KT: アクセントなしのカタカナ。
  - PP(phon): ローマ字音素＋韻律記号。
  - PP(mora): カタカナ（モーラ）＋韻律記号。記号は `^ $ ? # [ ] _` 系で、ESPnet の `pyopenjtalk_g2p_prosody` の元になった方式。
- MOS（ボコーダは Griffin-Lim）:

  | モデル | KH | KT | PP(mora) |
  |---|---|---|---|
  | Tacotron2 | 1.27 | 2.23 | 3.20 |
  | DeepVoice3 | 1.06 | 1.30 | 3.56 |
  | Transformer | 1.11 | 2.27 | 3.31 |

- Tacotron2＋WaveNet での MOS: KH 1.42、KT 2.25、PP(phon) 2.98、PP(mora) 3.12。PP(mora) と PP(phon) の差は有意だった。
- F0 相関: KH 0.23、KT 0.27、PP(phon) 0.40、PP(mora) 0.38。
- OpenJTalk の自動ラベルと人手で直したラベルを比べた結果:
  - MOS は 2.91 対 3.52。選好は 0.30 対 0.70。誤読は 5/50 文対 0/50 文。
  - 文全体が人手ラベルと一致した率は、韻律記号つきで 1.68%、かなだけで 22.6%。アクセントの自動推定は、読みよりずっと難しい。
- 学習データ量と MOS: 3h で 2.29、7h で 2.67。
- 出典: https://www.jstage.jst.go.jp/article/transinf/E104.D/2/E104.D_2020EDP7104/_article 、https://tsukuba.repo.nii.ac.jp/record/2012966/files/DA11173.pdf

**Yasuda ら ICASSP 2019（ATR Ximera、46.9h、トリム後 33.5h）**
- 入力は音素＋アクセント型ラベル。
- MOS: アクセント型なし 2.63、あり 3.46。パイプライン方式のラベルを壊すと 3.27。
- 結論: アクセントは教師なしでは学べないので、入力で与える必要がある。
- 出典: https://arxiv.org/abs/1810.11960 。続報の https://arxiv.org/abs/2005.10390 では、文字入力との比較は英語だけで、日本語の原文入力は評価していない。

**Yasuda & Toda, Japanese PnG BERT（IEEE JSTSP 2022）**
- 事前学習: Wikipedia 1,849 万文。TTS の学習: JSUT basic5000。

  | 系 | アクセント正しさ MOS（4 段階） | 声調予測精度 | アクセント核の予測精度 |
  |---|---|---|---|
  | 音素のみの Tacotron | 1.89 | 66.0% | 20.9% |
  | PnG BERT | 2.41 | 73.1% | 22.6% |
  | PnG BERT＋声調予測 | 2.51 | 81.6% | 56.7% |
  | アクセントラベルを入力した Tacotron | 3.04 | 88.5% | 69.0% |

- 出典: https://arxiv.org/abs/2212.08321

**Hida ら（Sony）ICASSP 2022: 多音字の判定とアクセントの予測**
- 多音字の正解率（社内データ／JNAS）: MeCab 81.03%／96.27%、BERT＋明示的な特徴 94.34%／96.72%。
- アクセント予測（社内データ／JSUT）:
  - 文全体の完全一致率: ルールベース 17.34%／16.35%、最良 58.68%／26.98%。
  - モーラ単位の正解率: 最良 96.66%／97.33%。
- MOS（JSUT で学習した Tacotron2）: 正解ラベル 3.69、提案 3.67、明示的な特徴だけ 3.46、ルールベース 3.18。
- 出典: https://arxiv.org/abs/2201.09427

**Park ら（LINE）Interspeech 2022: marine**
- データ: 89,061 発話（116h）。韻律は人手で注記した。
- 文単位の正解率: アクセント句境界 90.96%、アクセント核 80.98%、両方 80.40%。従来の 2 段 CRF は 73.73%。
- FastSpeech2 での MOS: 提案 4.29〜4.32、従来 4.15、人手ラベル 4.47。
- 公開モデルは JSUT だけで学習しているので、論文の精度は出ない。
- 出典: https://www.isca-archive.org/interspeech_2022/park22b_interspeech.pdf 、https://github.com/6gsn/marine

**その他**
- tdmelodic: https://arxiv.org/abs/2009.09679 。合成した 20 文で UniDic と比べ、良い 10、悪い 2、同等 8。
- Ogura ら ICASSP 2025: 日本語 BERT からモーラ単位の F0 を予測する。数値は未確認。https://ast-astrec.nict.go.jp/demo_samples/bert_tts_icassp2025
- Yamauchi ら 2024: 多方言の PL-BERT でアクセントの潜在変数を予測する。https://arxiv.org/abs/2409.07265
- Kaiki ら（係り受け距離の記号）、Furukawa ら（https://arxiv.org/abs/2203.15276 ）: 数値は未確認。

### 3.2 大規模 LM 型 TTS での入力表現の比較

- **UtterTune**（CosyVoice2＋LoRA、15,097 発話）: https://arxiv.org/abs/2508.09767
  - カタカナに `'`（アクセント核）と `/`（句境界）を付けて、特殊トークンの区間に書く。
  - 難しい文の CER: 原文 0.1005、かな 0.0595、かな＋アクセント 0.0626。
  - アクセントの正しさ: かな 0.498、かな＋アクセント 0.899。一般文の MOS は 3.44 から 3.88 に上がった。
  - かなだけでも読みは直るが、アクセントは半分外れる、という直接の証拠になる。
- **Koriyama（CyberAgent）2026**: https://arxiv.org/abs/2606.22009
  - CosyVoice2 を CSJ で LoRA 学習し、かな入力の TTS にした。
  - CER: 正解のかなを与えると 2.10%、Gemini 3.1 Pro が作ったかなでは 2.38%。
  - 原文入力の TTS の CER: Gemini 2.5 Flash TTS 3.96%、Qwen3-TTS 1.7B 4.31%、CosyVoice2 12.08%、ElevenLabs v2 13.96%。

### 3.3 原文入力と大規模データで、読みはどこまで学べるか

- **Sarashina2.2-TTS**（SB Intuitions 2026）: https://arxiv.org/abs/2606.25369
  - 原文入力で、日本語 19.4 万 h と英語 16.7 万 h を学習した。常用漢字の全読みは合成データ（約 320h）で補った。
  - Joyo Kanji Yomi Benchmark の漢字部分の Kana-CER（クリップ版）:

    | 系 | Kana-CER |
    |---|---|
    | Sarashina2.2-TTS（合成データあり） | 5.45 |
    | Sarashina2.2-TTS（合成データなし） | 6.94 |
    | T5Gemma-TTS | 8.55 |
    | FireRedTTS-2 | 16.39 |
    | FishAudio S1-mini | 20.19 |
    | Qwen3-TTS | 21.70 |

  - 全 4,378 の読みのうち、完全に正しかった割合は最良で 81.5%。
  - プロンプト音声が日本語でないと、誤りが増える（Qwen3 +328%、FireRed +168%、S1-mini +113%、T5Gemma +18%）。
  - 内部では、`<|pron_start|>キョ]ー<|pron_end|>` のように、かなと Kurihara 式アクセント記号の制御区間を使う（約 4,000h に注記）。
- **Asano ら（Sakana AI）2026**: https://arxiv.org/abs/2611.37197
  - 難しい読みを覚えるには、1 語あたり約 500〜1,000 回の出現が要った。
  - 13.9 万 h の合成データを足すと、対象文の正解率が 52.9% から 92.3% に上がった。
- **T5Gemma-TTS**: https://arxiv.org/abs/2604.01760
  - 日本語は約 2 万 h。JSUT の CER は 0.126（比較対象は Kokoro 0.14、XTTS 0.18、CosyVoice2 0.21、F5-TTS 1.14）。
- **pocket-tts-ja**: https://huggingface.co/takuma104/pocket-tts-ja
  - 原文入力、約 2.5 千 h、110M。漢字読みベンチマークの文単位の正解率は 94.75%。アクセントは評価していない。
- **Irodori-TTS v4 Small**: ModernBERT-ja で文を符号化し、漢字部分の Kana-CER は 7.43%。https://huggingface.co/Aratako/Irodori-TTS-v4-Small

### 3.4 LM 型 TTS での日本語の読み誤り

**CosyVoice**
- CosyVoice2 の論文では、日本語テストの CER が 18.79%（韓国語は 7.98%）。中国語と文字が重なり、中国語の発音が混じるため、と説明している。日本語データは 4,600h。https://arxiv.org/abs/2412.10117
- CosyVoice3 は、日本語の文字をすべてかなに変えて入力する。それでも CER は約 9% で、漢字からかなへの変換誤りと多音字が原因とされる。https://arxiv.org/abs/2505.17589
- issue:
  - #303 はニュース文の誤読（選ぶ、9月、27日 など）。https://github.com/QwenAudio/CosyVoice/issues/303
  - #621 では「私」が中国語扱いになる。片仮名にすると、区切りなく一定の速さで読む。https://github.com/QwenAudio/CosyVoice/issues/621
  - #340 は「日本語はほぼ使えない」という報告。https://github.com/QwenAudio/CosyVoice/issues/340

**fish-speech**
- #1079: 物理、生物 を中国語で読む。https://github.com/fishaudio/fish-speech/issues/1079
- #911: 英語のプロンプトだと、文頭の漢字が中国語読みになる。https://github.com/fishaudio/fish-speech/issues/911
- #608: 即ち→ソクチ、沢山→ザワヤマ のような誤読。https://github.com/fishaudio/fish-speech/issues/608
- 公式は、読みとアクセントを指定する音素タグを案内している。https://docs.fish.audio/developer-guide/core-features/fine-grained-control/japanese.md

**F5-TTS**
- 保守者は、漢字を pyopenjtalk や pykakasi でかなに直してから入れるよう案内している。https://github.com/SWivid/F5-TTS/issues/693
- TKTO の論文（「辛い」の からい／つらい の読み分け）では、F5-TTS の正解率が約 0.50。https://arxiv.org/abs/2510.05799

**その他**
- Qwen3-TTS:
  - #401: 日本語のプロンプトにつられて、中国語文が日本語なまりになる。https://github.com/QwenLM/Qwen3-TTS/issues/401
  - #55: 出力が途中で切れる。https://github.com/QwenLM/Qwen3-TTS/issues/55
- T5Gemma-TTS: 難読語 160 項目のうち 45 項目を誤読した。https://arxiv.org/abs/2611.30927
- 金融分野の誤読（市場、大勢 など）: https://arxiv.org/abs/2610.39168

**G2P を入力に使う既存の LM 型 TTS（先行例）**
- XTTS: cutlet でローマ字にする。アクセントは落ちる。https://github.com/coqui-ai/TTS/blob/dev/TTS/tts/layers/xtts/tokenizer.py
- VALL-E X: pyopenjtalk でローマ字にし、↑↓ を付ける。https://github.com/Plachtaa/VALL-E-X/blob/master/utils/g2p/japanese.py
- GPT-SoVITS: `pyopenjtalk_g2p_prosody` を使う。https://github.com/RVC-Boss/GPT-SoVITS/blob/main/GPT_SoVITS/text/japanese.py
- MaskGCT: pyopenjtalk の音素と声調を使う（Style-Bert-VITS2 由来）。https://github.com/open-mmlab/Amphion/issues/446

### 3.5 G2P ツールの読み精度

| ツール | JVS 3,000 文のかな CER（Koriyama） | 常用漢字読み: 対象語の正解率 |
|---|---|---|
| OpenJTalk | 1.03% | 96.63% |
| MeCab＋UniDic | 1.54% | 96.66% |
| MeCab＋IPAdic | 1.78% | 未確認 |
| Sudachi | 1.83% | 97.32% |
| KyTea | 1.42% | 未確認 |
| Juman++ | 未確認 | 90.29% |
| Claude Opus 4.6（形態素解析をさせる） | 0.52% | 未確認 |
| Gemini 3.1 Pro（かなを直接出させる） | 0.53% | 99.78% |
| 小型 LLM（Qwen3-8B、Gemma3-4B など） | 28〜100% | 未確認 |
| Qwen3-0.6B（微調整） | 未確認 | 98.78% |
| CRF＋DeBERTa（LLM で注記した 200 万文で学習） | 未確認 | 99.62% |

- 出典: https://arxiv.org/abs/2606.22009 、https://arxiv.org/abs/2609.19805
- 同形異音語: yomikata は 130 語で 94%（https://github.com/passaglia/yomikata ）、Sato ら LREC 2022 は 93 語で 0.939（https://aclanthology.org/2022.lrec-1.770 ）。
- アクセント: 文全体での一致率は、OpenJTalk の自動ラベルで 1.68%（Kurihara）、marine で 80.4%（社内データ）、Sony の BERT で 27〜59%。
- 実装: pyopenjtalk-plus（辞書を拡張、marine も使える。https://pypi.org/project/pyopenjtalk-plus/ ）、ESPnet の `pyopenjtalk_g2p_prosody`（https://espnet.github.io/espnet/guide/espnet2/text/pyopenjtalk_g2p_prosody.html ）。

### 3.6 Hojo 日本語化への示唆

- **原文入力は不利。**
  - 読みを覚えるには、数万〜十数万時間のデータと、難読語ごとに数百回の出現が要る。
  - Hojo は英語と中国語で事前学習しているので、漢字が中国語読みに引っ張られやすい。CosyVoice2 と fish-speech で同じ現象が報告されている。
  - LM は 86.5M と小さく、容量の面でも不利。
  - Hojo のテキストトークナイザは独自の SentencePiece（`model/modeling/tokenizer.py`）。日本語のかなや漢字が語彙にどれだけ入っているかは、手元で確かめる必要がある（未確認）。
- **かなだけ**: 読みは直るが、アクセントが半分外れて平板になる（UtterTune 0.498、Kurihara の KT、CosyVoice #621）。
- **かな＋アクセント記号**: 10h 程度の少ないデータでも最良だった。課題は、学習ラベルの自動推定の誤り。
- **推奨する設計**:
  - 主入力は、モーラ単位のカタカナ＋韻律記号（Kurihara／ESPnet の `[ ] # ^ $ ? _` 系）。片仮名は中国語の漢字と文字が重ならない。
  - フロントエンドは、数字と記号の正規化 → pyopenjtalk-plus。学習データでは、かな出力の ASR で読みを照合する。
  - 補助として、原文と「かな＋アクセント」の区間を、学習時に確率的に混ぜる。利用者が読みを上書きできるようにするため。
- **新規性**: 入力表現そのものには先行例が多い（CosyVoice3、VALL-E X、GPT-SoVITS、UtterTune、Sarashina、Fish）。主張できるとすれば、次の点に限られる。
  - 150M 級のストリーミング型（連続潜在）で、同じモデル・同じデータのまま 4 つの入力表現を比べること。
  - 英語・中国語で事前学習したモデルを、少ないデータで日本語に移すときの効率。

---

## 4. TTS の強化学習と few-step 蒸留

**注意: Hojo-TTS-Light V2 そのものが、すでに Stop-Aware RL と few-step 蒸留（1 step の生徒モデル）を持っている（README）。** そのため、日本語化で主張できる新規性は、手法そのものではなく、日本語への適用、日本語特有の報酬、分析に限られる。

### 4.1 TTS の強化学習

| 手法 | モデル（表現） | 報酬 | 言語 | 結果 | 出典 |
|---|---|---|---|---|---|
| Seed-TTS の RL | AR 離散 | REINFORCE。SIM＋WER、または SER | zh/en | WER: zh 1.115→1.002、en 2.249→1.945。**WER 報酬で話速が落ち、過剰に明瞭になるハッキングを報告** | https://arxiv.org/html/2406.02430v1 |
| SpeechAlign | codec LM | 選好（DPO/PPO/BoN を反復） | en | 数値は未確認 | https://arxiv.org/abs/2404.05600 |
| UNO | ゼロショット TTS | 評価の不確かさを考慮した最適化 | 未確認 | MOS・WER・SIM が改善 | https://arxiv.org/abs/2406.00654 |
| Emo-DPO | LLM-TTS | 感情の DPO | en | 定性的な結果のみ | https://arxiv.org/html/2409.10157v1 |
| DiffRO（CosyVoice 3） | 離散トークン | 微分可能な Token2Text の報酬 | 多言語（**ja を含む**） | ja CER: CV3-1.5B 7.57→5.27、CV2 9.13→6.36。SIM が少し下がる | https://arxiv.org/abs/2507.05911 、https://arxiv.org/html/2505.17589v2 |
| RRPO | CosyVoice2＋DiffRO | SER 報酬を頑健にする | zh | DiffRO だけだと、アーチファクトで SER 報酬がハックされる | https://arxiv.org/html/2512.04552v3 |
| F5R-TTS | F5-TTS（NAR flow） | GRPO。1−WER＋SIM | zh | WER 2.10→1.48%、SIM 0.698→0.730 | https://arxiv.org/html/2504.02407v3 |
| DMOSpeech 2 | **duration 予測器**（NAR） | GRPO。CTC＋3×SIM | en/zh | en WER 3.750→1.752。1.5k step を超えると過最適化 | https://arxiv.org/html/2507.14988v1 |
| GRPO（CER＋NLL） | CosyVoice2 | GRPO。Whisper の CER と NLL | zh/en/**ja**/ko | **ja: 12.45→9.09、SIM 0.635→0.656** | https://arxiv.org/html/2509.18798v1 |
| Multi-Reward GRPO | LLaSA-8B | CER、SIM、**長さ報酬**、韻律 | zh/en | zh CER 1.59→1.10。長さ報酬で早すぎる停止と過長な生成を防ぐ | https://arxiv.org/html/2511.21270v1 |
| No Verifiable Reward for Prosody | Llasa 系 | GRPO と DPO | ko | **CER/NLL の GRPO で韻律が単調になる** | https://arxiv.org/html/2509.18531 |
| TKTO | CosyVoice2-0.5B | トークン単位の KTO | **ja** | 「辛い」の読みの正解率 0.683→0.949 | https://arxiv.org/html/2510.05799v2 |
| Kana-CER の GRPO | **Sarashina2.2-TTS**（離散） | GRPO。Kana-CER | **ja** | 漢字の誤り 9.65→7.17%。**β=0 だと出力長が 2 倍を超えて伸びる。KL で抑えた** | https://arxiv.org/html/2610.07575 |
| ARDM-DPO | **DiTAR**（連続 AR＋拡散） | DPO | 未確認 | 表現力と長文の頑健性が改善 | https://arxiv.org/abs/2509.18928 |
| GROW | **DiTAR** | FM 損失を群相対アドバンテージで重み付け。WER＋SIM | en/zh | WER 2.016→1.558、SIM 0.676→0.715 | https://arxiv.org/html/2608.03215 |
| VoxMel | LM＋flow ヘッド | GRPO。**ヘッドは凍結し backbone だけ更新** | en/zh | en WER 1.51→1.15。ヘッドも学習すると悪化（WER 3.21） | https://arxiv.org/html/2611.20254 |
| Tenlai-TTS 2.0 | 連続 LLM＋AR-DiT | 微分可能なフィードバック→RL | zh/en | hard-zh CER 6.29 | https://arxiv.org/abs/2611.29226 |
| **LongCat-AudioDiT2** | AR（連続 VAE 潜在、停止は EOP テンプレートとの L1 距離で判定） | DiffusionNFT。WER/SIM/UTMOS/DNSMOS | zh/en | **AR 特有のハッキングとして、遅い発話で長さが異常に伸びることを報告。二値の duration 報酬（±20%）で対策** | https://arxiv.org/html/2612.16022v1 |
| IndexTTS 2.5 | text-to-semantic | GRPO | 未確認 | WER と韻律が改善 | https://arxiv.org/html/2601.03888 |
| GOAT | LM-TTS | GFlowNet | 未確認 | 難しいケースで CER −50% 超 | https://arxiv.org/abs/2508.15442 |

- 確かめられなかったもの: MiniMax-Speech、VibeVoice、VoxCPM の RL。Llasa 公式の RL。UTMOS 報酬そのものがハックされた報告。
- **停止と長さ**:
  - 長さの暴走は、Seed-TTS（話速の低下）、LongCat（AR の長さ）、Kana-CER の GRPO（日本語で 2 倍超）で報告されている。
  - 対策は、長さの報酬（LongCat、Multi-Reward）、KL 正則化、duration 予測器を方策にする（DMOSpeech 2、NAR）。
  - **停止ヘッドの確率（Bernoulli）そのものを方策にして、方策勾配で直接学習する TTS 研究は見つからなかった。** DiTAR、VoxMel、dots.tts の停止ヘッドは、いずれも教師ありの BCE で学習している。

### 4.2 few-step 蒸留

| 手法 | 対象 | step 数 | 品質の変化 | 出典 |
|---|---|---|---|---|
| CoMoSpeech（consistency 蒸留） | Grad-TTS 系 | 50→1 | MOS 4.538→4.239 | https://arxiv.org/html/2305.06908 |
| FlashSpeech | 潜在 LCM | 1/2/4 | UTMOS 3.99/4.00/3.91 | https://arxiv.org/html/2404.14700v4 |
| DMOSpeech（DMD2） | NAR | 128→4 | WER 9.51→1.94。1 step では劣化（WER 5.93） | https://arxiv.org/html/2410.11097v2 |
| ARDiT（DMD/IKL） | **AR の連続 mel** | 16→1 | WER 1.83→1.88 | https://arxiv.org/html/2406.05551v1 |
| DiTAR（LocDiT） | **AR 連続** | NFE 10→2 | WER 1.623→1.666（蒸留なしで成り立つ） | https://arxiv.org/html/2502.03930v4 |
| VibeVoice | AR＋拡散ヘッド | 10 step（CFG 1.3） | step 数のアブレーションは未報告 | https://arxiv.org/html/2508.19205v1 |
| Model guidance（CFG を不要にする学習） | F5-TTS | 2 パス→1 パス | 9 倍速で同等 | https://arxiv.org/abs/2504.20334 |
| Fast F5-TTS（EPSS） | F5-TTS | 32→7 | en WER 1.70→1.74 | https://arxiv.org/abs/2505.19931 |
| IntMeanFlow | F5 / CosyVoice2 | 32→1〜3 | CV2: 32→1 で WER 2.17→2.18 | https://arxiv.org/html/2510.07979v1 |
| LFMD | FM-TTS | 32→1 | WER 1.76→1.80 | https://arxiv.org/abs/2609.36324 |
| **dots.tts**（CFG を考慮した MeanFlow） | **2B の連続 AR** | NFE20→4/3/2 | WER 2.95→2.94/3.21/3.43 | https://arxiv.org/html/2606.07080v2 |
| **VoxMel**（CFG を吸収するヘッド蒸留） | AR＋flow ヘッド | 96→4/2/1 | en WER 1.15→1.49/1.75/3.13 | https://arxiv.org/html/2611.20254 |
| **LongCat-AudioDiT2**（D-DMD＋Self-Forcing） | AR/NAR | 16→2 | **蒸留の前に教師へ RL をかけるほうが、生徒にかけるより効く** | https://arxiv.org/html/2612.16022v1 |
| ReFlow-TTS / VoiceFlow | NAR | 1 step・少数 step | 定性的な結果のみ | https://arxiv.org/abs/2309.17056 、https://arxiv.org/abs/2309.05027 |
| Shortcut models | TTS への適用は見つからなかった（VC・SE のみ） | — | 未確認 | https://arxiv.org/pdf/2506.01014 |
| MeanFlowSE / MeanAudio | 音声強調・汎用音響 | 1 step | TTS ではない | https://arxiv.org/abs/2509.14858 |

### 4.3 日本語への適用例

- **RL**: 日本語への適用例はあるが、どれも離散トークンの LM 型。Kana-CER の GRPO（Sarashina2.2-TTS）、TKTO、CER+NLL の GRPO、CosyVoice 3 の DiffRO。
  - 次のものは見つからなかった: 連続潜在 AR への日本語 RL、日本語の停止と長さの RL、ピッチアクセントの報酬。
- **few-step**: NAR 型の例がある。Irodori-TTS-v5-Small-MF は、MeanFlow で 4 step に蒸留し、CFG もモデルに吸収している。https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF
  - 読みの正解率: 40 step RF 95.09%、4 step RF 92.16%、MF 4 step 94.72%。
  - CAM++ の SIM: 0.7709 / 0.2398 / 0.7557。4 step RF では話者のクローンが崩れる。
  - 日本語の AR 拡散ヘッドの step 削減は見つからなかった。

---

## 5. 日本語 TTS 評価の慣行

### 5.1 ASR の日本語 CER（公開値、%）

| ASR | CV8 ja | JSUT b5000 | Reazon test | その他 | 出典 |
|---|---|---|---|---|---|
| whisper-large-v3 | 8.5 | 7.1 | 14.9 | CSJ 16.5–18.4 | https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0 、https://arxiv.org/pdf/2506.01439 |
| whisper-large-v3-turbo | 未確認 | 未確認 | 未確認 | 公式の議論に日本語の値はない | https://github.com/openai/whisper/discussions/2363 |
| kotoba-whisper-v2.0 | 9.2 | 8.4 | 11.6 | 正規化しないと 17.6 / 15.4 / 17.4 | 同上 |
| kotoba-whisper-v2.2 | 未確認 | 未確認 | 未確認 | v2.0 に話者分離と句読点を足したもの | https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2 |
| reazonspeech-nemo-v2 | 9.1 | 7.4 | 11.2 | | https://japanese-asr-readme.static.hf.space/ |
| reazonspeech-espnet / k2 | 未確認 | 未確認 | 未確認 | 混合テストで ESPnet 4.62、NeMo 5.24、K2 6.07 | https://arxiv.org/html/2412.10705v1 |
| parakeet-tdt_ctc-0.6b-ja | 7.1 | 6.4 | 未確認 | TEDxJP 9.0 | https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja |
| SenseVoice Small / Large | 11.96 / 9.19 | 未確認 | 未確認 | | https://arxiv.org/html/2407.04051 |
| Qwen3-ASR 1.7B / 0.6B | 11.64 / 14.96 | 未確認 | 未確認 | FLEURS ja 5.20 / 8.33 | https://arxiv.org/html/2601.21337 |
| kana-whisper（sbintuitions） | — | Kana-CER 0.979 | — | large-v3-turbo をカタカナ出力に微調整。MIT | https://huggingface.co/sbintuitions/kana-whisper |

- アニメ・ゲームの台詞での平均 CER: large-v3 16.5、turbo 16.9、parakeet 18.6、kotoba-v2.0 18.8、nemo-v2 23.6。https://huggingface.co/litagin/anime-whisper
- **ハルシネーション**:
  - Whisper turbo は、ときどき同じ文字を繰り返す。Sarashina は OWSM-CTC-v4 を副 ASR にして、2 つの書き起こしの差が大きいサンプルを捨てている（https://arxiv.org/pdf/2606.25369 §3.1.2）。
  - Kana-RL の論文は、同じ文字が 5 回以上続くサンプルを平均から除いている（https://arxiv.org/pdf/2610.07575 ）。
  - initial prompt を使うとハルシネーションが起きる（anime-whisper）。
- **出力の癖**: Parakeet は句読点つきで出す。kotoba v2.2 は句読点を後から足す。kana-whisper は言語モデルの補完がないので、くだけた発音で誤る。

### 5.2 日本語 TTS 論文が使っている ASR・SIM・テストセット

| システム | 日本語テストセット | ASR | SIM | 出典 |
|---|---|---|---|---|
| CosyVoice 2 | CommonVoice ja 1000 件 | Whisper-large-v3 | 明記なし | https://arxiv.org/html/2412.10117v3 |
| CosyVoice 3 / CV3-Eval | CV3 ja 500、to_ja 600 | 日本語は未確認 | ERes2Net（VoxCeleb） | https://arxiv.org/html/2505.17589v2 、https://github.com/FunAudioLLM/CV3-Eval |
| MiniMax-Speech | 自社の ja 100 文・2 話者 | Whisper-large-v3 | 未確認 | https://arxiv.org/pdf/2505.07916 |
| Qwen3-TTS / Fish Audio S2 | MiniMax ja、CV3 ja | 明記なし | 明記なし | https://arxiv.org/html/2601.15621 、https://arxiv.org/html/2603.08823 |
| Sarashina2.2-TTS | JSUT b5000、Joyo Kanji Yomi、CV3-Ja | Whisper-large-v3-turbo（CER）、kana-whisper（Kana-CER） | CAM++ | https://arxiv.org/pdf/2606.25369 |
| T5Gemma-TTS | JSUT b5000 から 100 件 | Whisper-large-v3 | ECAPA（speechbrain） | https://arxiv.org/html/2604.01760v1 |
| GRPO-TTS（CosyVoice2） | CommonVoice ja 1000 件 | Whisper-large-v3 | WavLM 系の SV | https://arxiv.org/html/2509.18798 |
| MaskGCT | Emilia 由来の ja | Whisper-medium | SIM-O | https://arxiv.org/pdf/2409.00750 |
| Seed-TTS-eval | **日本語なし** | — | — | https://github.com/BytedanceSpeech/seed-tts-eval |

公開されている日本語の参照値:
- CV3 ja の CER: CosyVoice2 9.13、CV3-1.5B 7.57、+DiffRO 5.27、Fish S2 3.96、S1 4.54。
- MiniMax ja の WER/SIM: MiniMax 3.519/0.776、ElevenLabs 10.646/0.738、Qwen3-TTS-1.7B 3.823/0.788、Fish S2 2.760/0.796。
- JSUT b5000 の CER(turbo)/Kana-CER: Sarashina 8.02/2.91、FireRedTTS-2 9.33/5.26、Fish S1-mini 9.03/5.16、T5Gemma 7.63/2.80、Qwen3-TTS 14.87/15.58。
- CV3-Ja の SIM（CAM++）: Sarashina 74.75、Qwen3-TTS 69.86、FireRed 66.20、Fish S1-mini 61.38、T5Gemma 50.59。

### 5.3 CER の正規化

| 実装例 | 手順 | 出典 |
|---|---|---|
| kotoba-whisper の評価 | Whisper の `BasicTextNormalizer` をかけ、空白を除く | https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0 |
| Joyo Kanji Yomi Benchmark | 全角化 → `[\p{P}\p{S}\s]` を除く → editdistance。数字の変換はしない | https://github.com/sbintuitions/JoyoKanji-Yomi-Benchmark |
| Kana-RL の論文 | 句読点・記号・空白を除く。ひらがなはカタカナに変換 | https://arxiv.org/pdf/2610.07575 |
| Parakeet-ja | 句読点を除き、num2words で数字を変換 | 前掲 |
| Lenient CER（Karita ら） | 表記ゆれを許すと CER が 2.4〜3.1pt 下がる | https://arxiv.org/pdf/2306.04530 |
| Kana-CER（読み CER） | かな出力の ASR と、検証済みのかなの参照を比べる。JSUT では標準 CER と約 5pt 差がある（8.02 対 2.91） | https://arxiv.org/pdf/2606.25369 |

- **落とし穴**: Whisper の `BasicTextNormalizer(remove_diacritics=True)` は、**濁点と半濁点を消す**（が→か）。既定の False なら問題ない。括弧の中身も消える。https://github.com/openai/whisper/blob/main/whisper/normalizers/basic.py
- **pyopenjtalk で両辺をかなにする方式**: J-HARD-TTS-Eval（https://github.com/Parakeet-Inc/J-HARD-TTS-Eval ）が使っている。Whisper large-v3 と ReazonSpeech ESPnet v2 のうち、CER の低い方を採る。この方式を明記した論文は見つからなかった。
  - 弱点: pyopenjtalk 自身の読み誤りが、参照と仮説の両方に入る。
  - kana-whisper の長音「ー」の表記と、pyopenjtalk の出力の形式がそろうかは、要確認。
- JSUT basic5000 には、人手のかな読みがある（https://github.com/sarulab-speech/jsut-label ）。
- 数字や英字を含む文の割合: CV3 ja は 13%（65/500）、MiniMax ja は 18%（18/100）。
- neologdn や jaconv を評価に使った例は未確認。

### 5.4 MOS 予測器の日本語への適用

| 予測器 | 学習データ | 日本語での報告 | 出典 |
|---|---|---|---|
| UTMOS（VMC2022） | BVCC（英語） | JVS を劣化させた音声で、発話 SRCC 0.784 | https://arxiv.org/html/2606.19951 |
| UTMOSv2（VMC2024） | 英語中心。日本語データの記載はない | 発話 SRCC 0.756 | https://arxiv.org/html/2409.09305v1 |
| DNSMOS / NISQA | 雑音・通話品質向け | 発話 SRCC 0.821 / 0.797 | https://arxiv.org/html/2606.19951 |

- **アクセントの誤りを捉えない。** アクセントを入れ替えると、人の MOS は 4.00 から 2.16 まで下がった。しかし、どの予測器も 0.1 以下しか動かなかった（https://arxiv.org/html/2606.19951 ）。
- **平均 F0 に強く偏る。** 平均 F0 との相関は、人は r=−0.059、UTMOSv2 は −0.722、DNSMOS は −0.788 だった。
- 合成音声のほうが、プロンプトの実音声より高い点になることがある（Sarashina の Table 8）。

### 5.5 話者類似度モデル

| モデル | 使っている例 | 日本語での妥当性 |
|---|---|---|
| WavLM-large＋ECAPA（UniSpeech） | Seed-TTS-eval、GRPO-TTS | 未確認 |
| ERes2Net（VoxCeleb） | CV3-Eval、Kana-RL の SIM-o | 未確認 |
| CAM++ | Sarashina、Irodori | 未確認 |
| ECAPA（speechbrain） | T5Gemma-TTS | 未確認 |

- 学習に含まれない言語では、ECAPA の点数が言語の近さと相関する（https://www.isca-archive.org/interspeech_2025/reuter25_interspeech.pdf ）。言語をまたぐ SIM は、分けて報告する。
- JVS は甘めのベンチになりうる。厳しい評価用に JIS コーパス（169 話者）が提案されている（https://arxiv.org/abs/2506.18296 ）。

### 5.6 日本語 Zero-shot TTS の公開テストセット

| セット | 規模 | 特徴 | 出典 |
|---|---|---|---|
| CV3-Eval ja | 500 件、to_ja 600 件 | 公開値が最も多い | https://github.com/FunAudioLLM/CV3-Eval |
| MiniMax TTS-Multilingual ja | 100 文・2 話者、CC-BY-SA-4.0 | MiniMax、Qwen3-TTS、Fish S2 の値がある | https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set |
| JSUT basic5000 | 5000 件、1 話者 | 人手のかな読みがあり、Kana-CER に向く | https://github.com/sarulab-speech/jsut-label |
| Joyo Kanji Yomi Benchmark | 13,095 件 | 漢字ごとに読み誤りを分析できる。MIT | https://github.com/sbintuitions/JoyoKanji-Yomi-Benchmark |
| JVS / JIS | 多話者 | SIM を厳しく見たいときの補助 | https://arxiv.org/abs/2506.18296 |

### 5.7 推奨する評価プロトコル

- **ASR**:
  - 主は Whisper-large-v3。`language="ja"`、temperature 0、initial prompt なし、`condition_on_previous_text=False` にする。CosyVoice 2、MiniMax、T5Gemma、GRPO-TTS と比べられる。Sarashina と比べるときは、large-v3-turbo の値も併記する。
  - 副 1 は kana-whisper による Kana-CER。読み誤りを測る中心の指標にする。
  - 副 2 は parakeet-tdt_ctc-0.6b-ja（または reazonspeech-nemo-v2）。自己回帰でない ASR なので、反復するハルシネーションを見つけるのに使う。
- **CER の正規化**:
  1. 両辺に NFKC をかける。
  2. `[\p{P}\p{S}\s]` を除く。
  3. 文字の編集距離で、micro 平均と macro 平均を出す。
  - 標準 CER（表記）と Kana-CER（読み）を必ず両方出す。数字や英字を含む文は別に集計する。`remove_diacritics=True` は使わない。
- **SIM**: 主は WavLM-large＋ECAPA（Seed-TTS-eval の実装）、副は ERes2Net（CV3-Eval と同じ）。Sarashina や Irodori と比べるときは CAM++ も出す。同じ話者の実音声どうし（上限）と、違う話者どうし（下限）の SIM も示す。
- **MOS**: UTMOSv2 と DNSMOS は補助にとどめ、男女を分けて集計する。アクセントは、日本語の聴取試験で確かめる。
- **テストセット**:
  - 主は CV3-Eval ja（500）と MiniMax ja（100）。
  - 読みは、JSUT basic5000 と Joyo Kanji Yomi（JKYB。Sarashina 版と Parakeet 版がある）で見る。
  - 難しい条件（短文、繰り返し、続き）は、J-HARD-TTS-Eval（https://github.com/Parakeet-Inc/J-HARD-TTS-Eval ）で見る。停止の失敗を調べるのに向いている。
  - 言語をまたぐ評価は to_ja を使う。
