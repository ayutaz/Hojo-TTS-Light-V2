# pocket-tts 日本語化の調査（利用者の過去の成果物と takuma104/pocket-tts-ja）

調査日: 2026-12-16。重みと音声はダウンロードしていない（モデルカード、ファイル一覧、設定、ログ、文書、凍結ソース 2.5 MB だけを読んだ）。

## 0. 最初に押さえること：「pocket-tts-ja」は 2 系統ある

関連研究の担当の報告にある「約 1.3k〜2.6k 時間、JSUT Kana-CER 約 2.2%、SIM 0.58〜0.65」は、**利用者の成果物ではなく、別の作者 takuma104 のモデルの値**である。HF のリポジトリを確かめた結果は次のとおり。

| リポジトリ | 作者 | 中身 | 状態 |
|---|---|---|---|
| `ayousanz/pocket-tts-ja-phase1` → 転送先 [`japanese-speech-models/pocket-tts-ja-phase1`](https://huggingface.co/japanese-speech-models/pocket-tts-ja-phase1) | **利用者** | MoeSpeech 85.5h・15k step の 24 層。パイプラインの検証 | 検証用。実用品質ではない |
| [`tts-dataset/pocket-tts-ja-experiments`](https://huggingface.co/tts-dataset/pocket-tts-ja-experiments) | **利用者** | GOL 723.5h の 24 層 teacher（2k/5k/10k/20k）、6 層 student 5k、SP8000、凍結ソース、評価記録 | 2026-10-15 に開発終了。手動承認つき公開 |
| GitHub [`ayutaz/pocket-tts`](https://github.com/ayutaz/pocket-tts) ブランチ `japanese-model-training` | **利用者** | 上の 2 つのコードと文書（kyutai-labs/pocket-tts の fork、84 commit） | 2026-10-15 で終了 |
| [`takuma104/pocket-tts-ja`](https://huggingface.co/takuma104/pocket-tts-ja) | takuma104 | Emilia 1,531h＋gain 変更 227h＋Irodori 合成 828h、teacher 700k step | 公開。CC BY-NC 4.0 |
| [`takuma104/pocket-tts-ja-cc`](https://huggingface.co/takuma104/pocket-tts-ja-cc) | takuma104 | YODAS3 556h＋Emilia-YODAS 305h＋48h＋合成 367h、teacher 580k step | 公開。CC BY 4.0 |

- `ayousanz/pocket-tts-ja-cc` と `ayousanz/pocket-tts-ja` は存在しない（API で 404）。
- 利用者は takuma104 版の公開を受けて、2026-10-15 に自分の日本語化を終えている（`docs/Japanese Model/research/2026-10-15-project-end-and-released-model-check.md`）。
- `docs/research/related-work.md` の 15 行目と 80 行目は、すでに takuma104 のものとして正しく書いている。110 行目の「`ayousanz/pocket-tts-ja-phase1` は関係者のものかもしれない」は、**関係者（利用者本人）のものと確定**した。

以下、1〜5 章は利用者の成果物、6 章は takuma104 版、7 章は今回のプロジェクトへの示唆。

---

## 1. 利用者の pocket-tts 日本語化：構成と段階

出典は特に断らない限り `ayutaz/pocket-tts` の `japanese-model-training` ブランチ（clone 先: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/pocket/gh-pocket-tts`）の `docs/Japanese Model/` 以下。

### 1.1 構成

| 項目 | 内容 | 出典 |
|---|---|---|
| ベース | Kyutai pocket-tts の英語 24 層（`english_2026-04_24l.yaml`、revision `4925226…`）から継続学習。scratch は採らない | `training-strategy.md` 17-72 行、HF phase1 の `args.yaml` |
| codec | Mimi（12.5Hz、32 次元の連続潜在）。**凍結**。学習するのは FlowLM だけ | `research/2026-10-07-gol-only-m2a-preparation.md`、experiments の README |
| 生成ヘッド | LSD（consistency 系、1 step） | `args.yaml` の `flow.type: lsd` |
| tokenizer | **自前の SentencePiece 8,000（SP8000）**。`character_coverage 1.0`、`normalization_rule identity`。GOL＋MoeSpeech の 140 万発話で学習 | `training/tokenizers/README.md`、`training-strategy.md` 283-328 行 |
| 語彙の差し替え | 英語の tokenizer（4,000）を捨て、`reset_text_embedding: true` で text embedding を作り直す（8,001×1,024） | `args.yaml`、`gol-only-m2a-training-results.md` 28 行 |
| 入力表現 | **漢字かな混じりの文をそのまま**（G2P なし）。前処理は NFKC。ただし `…` `‥` と単独の濁点 `゛゜` は NFKC から外す（`pocket_tts/utils/text_normalization.py`） | 同ファイルの docstring |
| アライメント | 学習データの単語区切りのため、MeCab/UniDic で形態素→文節にまとめ、かな読みを `wav2vec2-large-xlsr-japanese-hiragana` の CTC で強制アライメント | `training-strategy.md` 131-146 行 |
| 精度 | 学習は CUDA 上で `torch.autocast(bfloat16)`（`training/train.py` 184-185 行）。評価の生成は float32、ASR は float16 | `train.py`、`japanese-reading-evaluation.md` |

**語彙 4,000 では学習が落ちる**という実測がある。正規化後の異なり字が 4,092 字あり、`character_coverage 1.0` だと SentencePiece が `Vocabulary size is smaller than required_chars` で止まる。0.9995 に下げると 1,516 字が `<unk>` になる。圧縮率は 6000 で 1.658 字/token、8000 で 1.805、12000 で 1.961（held-out 2 万発話）。

### 1.2 段階

| 段階 | 日付 | データ | 学習 | 結果 | 出典 |
|---|---|---|---|---|---|
| Phase 1 | 2026-08-29 | MoeSpeech 28 話者 → 87.1h 選定、学習は 27 話者 85.5h・49,200 発話（valid は 1 話者 1.6h） | 24 層、15k step、実効 batch 64（16×4）、lr 2e-4 定数・warmup 1k、RTX PRO 6000 Blackwell Max-Q で約 1.2 it/s | 実測 **$4.59・5.15 時間**（前処理込み）。日本語の音韻は耳で確認。valid loss は 7.5k で最小（0.1018）、15k で 0.2123 | HF phase1 README、`args.yaml`、`logs/train_20260829-035331.log`、`training-strategy.md` 107 行 |
| GPU 試運転 | 2026-10-06 | GOL＋MoeSpeech の小規模 subset（train 34 分・3 話者） | 0→200→220 step、保存と再開の確認 | 144 条件の評価で CER 96〜122%（読めない）。配管の確認だけ | `research/2026-10-07-japanese-reading-evaluation-results.md` |
| M2a（teacher） | 2026-10-07 | **GOL のみ**：train 723.5h・447,090 行・327 話者 ID グループ、valid 22.3h・12,951 行・106 グループ | 24 層、20k step、実効 batch 64、lr 2e-4、warmup 1k、EMA 0.999 | 主要条件の CER：5k 26.37% → **10k 12.24%** → 20k 15.01% | `research/2026-10-07-gol-only-m2a-training-results.md` |
| 蒸留（student） | 2026-10-07 | 同上 | 6 層（teacher 10k の層 0,1,2,21,22,23 で初期化）、CFG2 を蒸留、5k step、lr 4e-4、warmup 1k、batch 64 | CER **51.22%**。実用にならない | `research/2026-10-07-japanese-distillation-and-cpu-results.md` |
| 終了 | 2026-10-15 | — | — | takuma104 版の公開を受けて終了。全 6 モデルを experiments に保存。Vast.ai インスタンスと GOL の生音声・latents は削除 | `index.md` |

### 1.3 計算資源と費用（実測）

- M2a の箱: Vast.ai の RTX PRO 6000 Blackwell（約 96 GB）、ディスク 4,000 GB、GPU＋ストレージで約 **2.10 USD/h**（`gol-only-m2a-preparation.md`）。
- GOL 18 作品の取得: 21 アーカイブ、約 656.7 GB。展開・連結を含めるとディスク使用は約 2.0 TiB。
- 全量の連結・アライメント・整合性確認: 4,838 秒（約 81 分）。GPU メモリの最大観測は 65.6 GB。
- Mimi latents の事前計算（447,090 行）: 644 秒、キャッシュ約 4.2 GB。
- 学習速度: 本番 batch で **5.8 step/s**（中央値）。40k step の純学習は約 1.9 時間・約 4 USD と外挿。学習時の peak は約 16 GiB。最長 batch の負荷試験では 22.3 GB。
- 3,024 条件の評価 1 回: 約 50〜60 分・約 1.7〜2.1 USD（`research/2026-10-07-gol-m2a-*-full-resources.json`）。
- checkpoint 1 本は 2.56 GB、optimizer も 2.56 GB。
- 総費用の台帳は文書に無い（「表示料金は請求総額ではない」と繰り返し書いてある）。準備・学習・評価を合わせても数十 USD の規模と読めるが、**推測**である。

---

## 2. データの判断

### 2.1 使ったコーパス

| | MoeSpeechPlus（`ayousanz/moe-speech-plus`） | GOL（`midralab/gol-dataset`） |
|---|---|---|
| 全体 | 約 623h、473 キャラ、44.1 kHz | **約 10,654h**、7,405,094 発話、19,349 話者ラベル、48 kHz、7 TB |
| 転写 | ASR 2 系統（anime-whisper と parakeet） | 1 系統（`metadata.tsv` の text） |
| ドメイン | アニメ・ギャルゲのキャラクター演技 | ビジュアルノベルの演技 |
| 利用条件（8 月の記録） | 著作権法 30 条の 4、情報解析目的のみ。**再配布禁止** | README が空。公開前に再確認が必要と記録 |

出典: `datasets.md`。

- **GOL の 2k サブセット（`midralab/gol-dataset-2k-ljspeech`）は使っていない。** 22.05 kHz で話者ラベルが無く、3 列目の正規化テキストの 44.6% で `……` が `。。。。。。` に化けている。生データの GOL は 48 kHz で話者ラベルもある。8 月 29 日まで、この 2 つを取り違えていた（`datasets.md` の warning）。
- GOL の話者分布は極端に偏っている。1 話者あたりの中央値は 0.6 分で、1 時間以上の話者 2,095 人が全体の 89% を持つ。
- GOL の話者 ID は作品をまたいで一意ではないので、`game_id:speaker` を複合キーにする。

### 2.2 フィルタ（実測で閾値を決めた）

- **MoeSpeech**（`training-strategy.md` 148-197 行）: 28 話者・74,612 クリップを実測した。speechMOS（UTMOS v2）の中央値は **2.281**、2 系統の ASR の相互 CER の中央値は 0.154。`--min-mos 3.0` で切ると 124h が 16h になるので、MOS では切らない。`--max-cer 0.2 --min-mos 0.0` にして **87.1h（67%）** を残した。UTMOS は朗読音声で較正されているので、演技音声で中央値が低いのは指標とドメインのずれ、という判断。
- **GOL**（`gol-only-m2a-preparation.md`）:
  1. 話者の下限は 50 発話・600 秒。
  2. **元音声の中に、同じ PCM の長い区間が丸ごと複製されたクリップ**がある。2 作品の 49,512 件・97.2h を除外した（`training/scripts/audio_quality.py`。ずれ 30〜65%、有音 0.25 秒以上、有音の 50% 以上が一致する場合に丸ごと除外）。
  3. ASR が 1 系統しか無いので、アライメントの token あたり対数確率を品質の代わりに使い、**−8 以上**を採った。66 本の標本では、表記 CER が 60.42% から 15.19% に下がった。
  4. 同じ PCM の重複 241 行と、転写が矛盾する 8 行を除外。train と valid の間で同じ PCM は 0 件。
  5. 30 秒を超える行は単語境界で分割した。時刻の無い 11 行は除外。
  6. ファイル名の大小文字・全角半角の揺れ（21,784 行）は NFKC＋casefold で照合。44.1k と 48k が混ざるので、連結の前に 24 kHz モノラルへそろえる。
- **短いクリップの扱い**（リスク 3）: pocket-tts の dataloader は、1 本のクリップを切って前半を voice prompt、後半を target にする。切る場所が無いと、同じクリップから prompt を取ってしまう（リーク）。そこで同じ話者のクリップを連結し、長い疑似音声を作った。

### 2.3 ライセンスの判断

- MoeSpeech は再配布禁止なので、サンプル音声も参照音声も同梱しない。重みの公開は可とした（phase1 の README）。
- 重みは Kyutai の CC BY 4.0 を継ぐ。GOL の権利は「独立性を主張しない」と明記している（experiments の README）。
- tokenizer はテキスト由来の語彙であって本文のコピーではない、として同梱した（`training/tokenizers/README.md`）。

---

## 3. 評価の方法と数値

### 3.1 方法（`docs/Japanese Model/japanese-reading-evaluation.md`、凍結ソースの `training/eval/japanese.py`）

- **ASR**: M2a 以降は `Systran/faster-whisper-large-v3`（revision `edaa852…`）。CUDA fp16、beam 5、temperature 0。前文による条件付け、VAD、initial prompt はいずれも使わない。220 step の試運転では kotoba-whisper-v2.0-faster を使った。
- **CER**: Whisper の `BasicTextNormalizer`（濁点は残す）にかけて空白を除き、`jiwer.process_characters` で計算する（`japanese.py` 61-76 行）。参照文字数で重みを付けた corpus CER。**表記に対する CER**なので、漢字とかなの違いや数字の表記違いも誤りに数える。**Kana-CER ではない。**
- **評価文**: 固定の 12 文（`training/eval/japanese_m2a_cases.json`）。日常、日時、地名、数字（`1,234円`）、依頼、長文、固有名詞、桁（`2026年10月7日`）、単位（`23.5度`）、外来語、短い疑問、手順の長文。
- **参照音声**: valid の話者 ID グループから 20、train から 1。5〜10 秒の音声を固定 seed で選び、合成結果は選定に使わない。
- **条件**: trainer と public API の 2 経路 × raw/EMA × CFG1/2 × EOS 閾値 −4/−1 の 12 profile。合計 20+1 参照 × 12 文 × 12 profile = **3,024 条件**。
- 終了の判定を 4 種類に分けた（`eos`、`max_length_without_eos`、`max_length_after_eos`、`incomplete`）。1 秒未満の出力も数える。
- 同じ ASR で実音声 6 本を転写した CER は **14.17%**（M2a、GOL の演技音声）。これは ASR 側の床にあたるが、補正には使わない。
- **SIM（話者類似度）は測っていない。** 人手の試聴も 1 組だけ。

### 3.2 数値（主要条件 = trainer / EMA / CFG2 / EOS−4、valid 参照 240 本・7,220 文字）

| モデル | CER | 長文 | 手順の長文 | EOS で終了 | 出典 |
|---|---:|---:|---:|---:|---|
| teacher 5k | 26.37% | 18.21% | 29.26% | 240/240 | `gol-only-m2a-training-results.md` 107-118 行 |
| **teacher 10k** | **12.24%** | 4.29% | 7.56% | 240/240 | 同 167-190 行 |
| teacher 20k | 15.01% | 12.50% | 14.60% | 240/240 | 同 241-266 行 |
| student 5k（6 層） | 51.22% | 45.36% | 65.06% | 235/240 | `japanese-distillation-and-cpu-results.md` |

- teacher 10k の文章別 CER: 日常・依頼・短い疑問は 0%。日付 29.6%、桁 31.4%、数字 23.5%、固有名詞 28.8%、単位 23.6%。**誤りの大半は数字・日付・固有名詞**（表記の違いを含む）。
- CPU（Vast.ai の Ryzen 9 9950X3D、1 スレッド）の RTF 中央値: teacher FP32 0.521、teacher INT8 0.183、student FP32 0.156、student INT8 0.069。peak RSS は 24 層 4.3 GiB、6 層 1.7 GiB。

### 3.3 CuteTTS-jp や takuma104 版と比べられるか

**直接は比べられない。** 違いは次のとおり。

| | 利用者の pocket-tts-ja | CuteTTS-jp（`docs/research/cutetts-jp-review.md`） | takuma104/pocket-tts-ja |
|---|---|---|---|
| ASR | faster-whisper-large-v3 | kotoba-whisper-v2.0 | kana-whisper（JKYB）、ほか ASR（6 章） |
| 指標 | 表記 CER（Basic 正規化、文字数で重み） | 素 CER と読み CER（pyopenjtalk で平仮名化）、文ごとの平均 | Kana-CER、JKYB の正解率、ECAPA の SIM |
| 評価セット | 固定 12 文 × 20 valid 話者 | GOL の in-domain 600 文（1 文 1 話者） | JSUT 1,000 文、JVS 10 話者 × 10 文、JKYB 13,536 文 |
| ASR の床 | 実音声 6 本で 14.17% | 人間の録音で読み CER 5.59%、素 CER 10.42% | JVS の録音で Kana-CER 3.3% |

- 利用者の 12 文は数字・日付・単位が 12 文中 5 文を占め、表記 CER なので、Kana-CER や読み CER より大きく出る。
- CuteTTS-jp とは「GOL 由来の演技データ」「kotoba/whisper 系の ASR」までは共通だが、文も正規化も集計も違う。

---

## 4. 失敗事例と教訓

| # | 事例 | 教訓 | 出典 |
|---|---|---|---|
| 1 | **valid が 1 話者だった。** valid loss は 7.5k で最小になり、15k で 2.08 倍に上がった。一方、サンプル（学習話者の声）は耳で聞くと 15k の方が良かった | 未知話者の valid は**複数話者**にする。学習中のサンプルは学習話者の声なので、汎化の指標にならない | phase1 README、`training-strategy.md` 770-790 行 |
| 2 | `num_ckpt_keep: 3` のせいで、valid 最良の 7.5k が消えた | 最良の保存点は別に退避する。M2a では保持数 40 にし、停止点ごとに optimizer も別に保存した | 同上 |
| 3 | **10k → 20k で主要条件の CER が 12.24% → 15.01% に悪化。** 12 profile 中 10 は改善した。長文で挿入が 24 → 132 と増え、ASR 上では末尾の句が繰り返されていた | valid loss（0.183 → 0.162）は下がっても、反復や挿入は増えうる。loss だけで止める時点を決めない。**長文の挿入と反復を個別に診断する** | `gol-only-m2a-training-results.md` 227-262 行 |
| 4 | **6 層への蒸留を 5k step で打ち切ると CER 51%。** 人手でも「ですね」が「っすね」になり、文末に余分な「きっ」が出た | 蒸留には十分な step が要る（takuma104 は 160k step）。蒸留の valid MSE が下がっても、音声の品質は保証されない | `japanese-distillation-and-cpu-results.md`、`2026-10-08-…-listening-notes.json` |
| 5 | 220 step・34 分のデータでは、推論設定（CFG、EOS 閾値、raw/EMA）をどう変えても読めない（CER 96〜122%）。EOS −4 だと 0.7 秒ほどで止まる | 少量のデータで推論設定を詰めても無駄。EMA 0.999 は 220 step では初期値の重みが 0.80 残る | `2026-10-07-japanese-reading-evaluation-results.md` |
| 6 | **停止の問題**: EOS 閾値 −1 で上限まで止まらない例が出る。public API（EOS は 6 frame 目から、EOS の後に 5 frame）と trainer の経路で終わり方が違う | 停止の評価は生成経路ごとに分けて測る。takuma104 は「EOS の後の数 frame を学習で見せない」ことが原因と特定し、無音 6 frame を学習させて解決した（6 章） | `japanese-reading-evaluation.md` |
| 7 | **漢字の読みと数字**: 10k でも日付・桁・数字・固有名詞・単位の CER が 23〜31% | G2P を使わない漢字入力では、数字や固有名詞が弱点として残る。takuma104 は珍しい読みを合成データで補った（6 章） | `gol-only-m2a-training-results.md` 188 行 |
| 8 | 単語 WER は日本語では文単位の誤り率になる。`EnglishTextNormalizer` は濁点を消す（「が」が「か」になる） | 日本語は CER で測り、正規化は濁点を残すものにする | `training-strategy.md` 256-262 行 |
| 9 | NFKC と SentencePiece 既定の `nmt_nfkc` は、`…` を `...` に、単独の `゛` を空白＋結合文字に書き換える。全角の `？！` は正規化しないと `<unk>` になる | tokenizer の学習、学習時の転写、推論時の入力に**同じ正規化**をかける。SentencePiece は `identity` で学習する | `text_normalization.py`、`training-strategy.md` 232-264 行 |
| 10 | 日本語を空白で分割すると 1 文が 1 単語になり、切る場所が消えて prompt のリークが黙って起きる。MeCab は空白を捨てる。小書きかなや `ー` に UniDic の読みが無い | 文節単位で区切り、読みが無ければ表層形に戻す。数字やラテン文字は隣の語に結合しない | `training-strategy.md` 131-146 行 |
| 11 | MoeSpeech の UTMOS 中央値は 2.28。MOS 3.0 で切るとデータが 1/8 になる | 閾値は**測ってから**決める。既定値を埋め込まない | `training-strategy.md` 175-197 行 |
| 12 | Windows の 16 GB GPU（4070 Ti SUPER）では、15k step が 13.8 時間以上かかり、断片化で 0.06 it/s まで落ちた | 学習は Linux で、24 GB 以上の GPU で回す | `training-strategy.md` 604-606 行 |
| 13 | 原因を分けられない設計：Phase 1 から M2a へ、エポック数と話者数を同時に変えた | 比較は 1 変数ずつ | `training-strategy.md` 794 行 |
| 14 | 運用：生音声と latents を外部に退避せずにインスタンスを消したので、再実験にはデータの取り直しが要る | データの再取得手順（revision、フィルタ、ハッシュ）を残す。重い中間物の退避方針を先に決める | `index.md` |

精度設定（bf16 と fp32 の差）で事故が起きた記録は、利用者側には無い。学習は bf16 の autocast、評価は fp32。

---

## 5. 自動化と再利用できるコード

利用者のコードは MIT（kyutai 本家を継ぐ）。git に入っているものと、凍結ソース `source/stage4-source.tar`（HF の experiments、2.5 MB。展開先 `/private/tmp/claude-1518468357/s/561026675884/scratchpad/pocket/stage4/x`）にだけあるものがある。

| ファイル | 内容 | Hojo への転用 |
|---|---|---|
| `pocket_tts/utils/text_normalization.py` | 日本語の NFKC（`…` `‥` `゛` `゜` を保護） | **そのまま使える。** Hojo の tokenizer 学習と推論の前処理を一本にそろえる |
| `training/scripts/prepare_ja_text.py`、`train_tokenizer.py`、`training/tokenizers/README.md` | GOL＋MoeSpeech の転写から SP を学習。語彙の大きさの実測つき | Hojo の SentencePiece を拡張するか作り直すときの手順と数値 |
| `training/scripts/prepare_gol.py`（1,614 行）、`prepare_moespeech.py`（1,404 行）、テスト約 6,000 行 | GOL / MoeSpeech の選定（`metadata.tsv` と `info.csv` だけで決める）、取得の再開、展開、話者ごとの連結、valid 話者の分離、アライメントスコアでのフィルタ | GOL を使うなら**大部分を流用できる**。出力の形式（pocket-tts の jsonl manifest）だけ Hojo に合わせる |
| `training/scripts/align_data.py`（`--segmenter japanese`） | MeCab 文節＋かな読み CTC の強制アライメント、token あたりのスコアを出力 | Hojo が単語の時刻を要らなければ、スコアによる転写フィルタとしてだけ使える |
| `training/scripts/audio_quality.py`（凍結ソース） | 元音声内の PCM 複製を検出 | **GOL を使うなら必須**。2 作品で 97h の不良が出た |
| `training/scripts/japanese_data_audit.py`（凍結ソース） | 分割間の重複、長さ、語彙の監査 | 流用できる |
| `training/eval/japanese.py`、`japanese_merge.py`、`japanese_review.py`（凍結ソース） | 生成→faster-whisper→CER、shard 並列と統合、終了の 4 分類、試聴用 HTML | 評価の骨組みとして使える。指標は Kana-CER と SIM に足す必要がある |
| `training/scripts/vast_auth.py`、`run_ja_smoke.sh`（凍結ソース）、`docs/Japanese Model/vastai-gpu-smoke.md` | Vast.ai の API キーを `.env` から読む、GPU 試運転の手順と合格条件 | 運用の手順書として参考になる。インスタンスの作成・停止・削除の自動化コードは公開されていない（`runs/m2a-control/` は Git の対象外で、ローカルにだけある） |

運用で効いた決まり（`japanese-reading-evaluation.md`、`index.md`）:
- 計算はすべて Vast.ai、ローカルは操作・転送・閲覧だけ。
- 評価のたびに設定・入力・ソースのハッシュを `evaluation_context.json` に保存し、条件が一致する保存点だけを比較する。
- Vast.ai の CLI は exit 0 でも JSON を返さないことがある。停止や削除は API の再照会で確かめる。

---

## 6. takuma104/pocket-tts-ja（数値の出どころ）

出典は HF のモデルカード 2 本と、GitHub [`takuma104/pocket-tts-ja`](https://github.com/takuma104/pocket-tts-ja)（MIT、© 2026 Takuma Mori。clone 先は `/private/tmp/claude-1518468357/s/561026675884/scratchpad/pocket/takuma/repo`）。
- R = `docs/report/report_ja.tex`（PDF は `pocket_tts_ja_report_ja.pdf`、5 ページ）
- P = `docs/plans/ja_finetune_plan.md`（計画と実験ログ）

主要な数値（76 時間・2.5 step/s、tokenizer 4k と 8k の比較、無音 6 フレームの効果）は、原文で確かめた。

### 6.1 構成と学習

| 項目 | NC 版（`pocket-tts-ja`） | CC BY 版（`pocket-tts-ja-cc`） |
|---|---|---|
| ベース | 英語 24 層の pocket-tts | 同左 |
| tokenizer | SentencePiece **4,000**（常用漢字を必須文字に含める。`scripts/train_tokenizer_ja.py`）、text embedding は作り直す | 同左 |
| 入力 | 漢字かな混じりのまま、G2P なし | 同左 |
| Mimi | 学習中は凍結。最後に **decoder だけ**日本語で微調整（10M パラメータ） | 同左（4 run の重みを平均した decoder） |
| teacher | 700k step。lr 2e-4 定数、600k→660k を cosine で減衰、660k→700k に短文の段 | 580k step（lr 1e-4、EOS の後の無音を入れた run） |
| 蒸留 | CFG 2.0 を焼き込む。24 層は 50k step、6 層は 42k＋120k step（lr 4e-4 cosine、EMA 0.9999） | 6 層は 160k step |
| 機材 | **RTX 5090 を 1 枚**、2.5 step/s。teacher 700k step に **76 時間**（R の 226 行）。2 台目の 5090 で合成と非同期の評価 | 同左 |
| 精度 | 学習は bf16 の autocast。配布は 6 層が bf16、24 層が fp32 | 同左 |
| batch | 16×4（実効 64）、AdamW（weight decay 0.1）、warmup 1k、EMA 0.999 | 同左 |

- クラウドも費用の金額も書かれていない。自宅の 2 台を Tailscale と ssh で動かす構成。
- 参考までの**推測**: 5090 が 1 時間あたり約 0.5 USD なら、teacher だけで 40 USD 前後になる。

### 6.2 データ

| データ | NC 版 | CC BY 版 |
|---|---:|---:|
| Emilia 日本語（Emilia＋Emilia-YODAS） | 1,531 h | Emilia-YODAS だけ 305 h |
| 同じクリップのゲインを変えたもの | 227 h | 48 h |
| YODAS3 日本語 | — | 556 h |
| Irodori-TTS の合成（ASR で読みを確認） | 828 h | 367 h |
| **合計** | **約 2,586 h** | **約 1,276 h** |

関連研究の担当が書いた「約 1.3k〜2.6k 時間」はこの合計にあたり、正しい。

前処理（R §3、P 513-722 行）:
- **Emilia**: 重複除去、1 秒あたり 1.5〜15 文字、DNSMOS OVRL 3.0 以上、話者あたり 2 発話以上、ECAPA で見た話者の重心とのコサイン 0.35 以上。これで 1,709 h が残る。
- **ASR による再確認**: 学習で使う latent そのものをデコードして kana-whisper にかける。カナの挿入が max(3, 0.2n) 以上、CER 0.3 超、ASR のループ、のいずれかなら除外。1,531 h が残り、**短文の後の余計な発話が 25.8% から 3.0% に減った**。
- **YODAS3**: silero VAD で 3〜20 秒に切り、whisper-large-v3-turbo で書き起こす。字幕と比べ、読みに直した CER が 0.10 以下なら残す。DNSMOS 3.0 以上。量産された TTS の声は ECAPA のクラスタで除外。8,311 h のうち 559 h が残る。
- **句読点の復元**: 句読点のないラベルが 72% から 1.3% に減った。
- **合成データ**: Irodori-TTS-v4.1-Small-Yomi で約 3,000 話者の声を使う。対象語の読みが完全に一致し、文全体の Kana-CER が 0.08 以下なら採る。
  - QC で落ちた文の多くは Irodori 自身の誤読で、難しい語ほど捨てられる偏りがあった。不合格になった語をカタカナにして合成し直し（S5）、取り戻した。
  - JKYB の正解キーは使わず、JKYB の文とその近い重複は除いている。

### 6.3 評価の方法（`scripts/eval_tts.py`、`src/pocket_tts_ja/kana.py`）

- **Kana-CER**: kana-whisper（JKYB-Parakeet の `jkyb-eval tts` と同じ ASR）で書き起こし、JKYB の `canonicalize_yomi` で正規化する。
  - 正規化の中身: NFKC、記号と空白の削除、ひらがなをカタカナに、ヂヅヲヰヱをジズオイエに、長音を直前の母音に、オ段＋ウをオに、エ段＋イをエに。
  - 参照の読み: JVS は音素ラベル、JSUT は確認済みのカナ、短文は pyopenjtalk。
- **SIM**: `speechbrain/spkrec-ecapa-voxceleb` のコサイン類似度。比べる相手は、その話者が**同じ文を読んだ録音**（Seed-TTS-eval の WavLM-large＋ECAPA とは別物）。
- **評価セット**:
  - JVS: 男女 5 人ずつ × parallel100 の 10 文。プロンプトはその話者の nonpara30 の最初の発話。
  - JSUT: BASIC5000 から 1,000 文。
  - 短文: 172 件。
  - JKYB-Parakeet: 13,536 文。抜粋版の mini は 1,500 文。
- **生成条件**: temperature 0.3、LSD 1 step、EOS 閾値 −4、EOS の後 5 フレーム、seed 0。

### 6.4 数値（6 層 `japanese`、公式パッケージを CPU で、モデルカードから）

| | NC 版 | CC BY 版 |
|---|---:|---:|
| JSUT Kana-CER | 2.15%（GPU では 2.28%） | 2.23%（GPU では 2.14%） |
| JVS Kana-CER | 1.70% | 2.09% |
| JVS SIM（ECAPA） | 0.575 | 0.650 |
| JKYB 全文の正解率（4 話者を交代） | 94.75% | 94.77% |
| 短文で止まらない／余計な発話 | 1/1 | 0/1 |
| 録音を Mimi に通しただけの Kana-CER（JVS） | 4.7%（元の decoder なら 5.4%、録音そのものは 3.3%） | 同左 |

関連研究の担当の「JSUT Kana-CER 約 2.2%、SIM 0.58〜0.65」は、6 層の CPU 値（2.15〜2.23%、0.575〜0.650）と一致する。

SIM の 0.58 と 0.65 の差の大半は、**decoder の微調整**による。CC BY 版でも、元の decoder だと 0.560 だった。

### 6.5 takuma104 の失敗と教訓（R、P）

1. **読みはステップ数ではなくデータで伸びた。** JKYB-mini の推移は次のとおり。
   - Emilia だけの 50k step で 71.0%。
   - 合成を 10% 入れた 105k step で 79.1%。
   - 合成を 15% にした 260k step で 87.2%。
   - 合成の種類を足した 380k〜480k step で 89.5→91.8%。
   - 減衰の後の 660k step で 93.2%。

   正解率は、その読みが学習データに出てくる回数で決まる。1〜9 文なら 32%、100〜299 文なら 89%、それより多ければ 95〜96%。
2. **短文で止まらない。** 660k step では 172 件中、止まらないものが 22 件、余計な発話が 58 件だった。
   - 原因: Emilia の最短クリップが 3.04 秒で、短い文の学習例が無かった。
   - 2〜8 トークンの合成短文（S9）を 1% 混ぜると、両方 1 件に減った。
3. **文末のフィラー（「うん」「えー」）。** データ側の対策では 7〜11% から下がらなかった。
   - 効いたのは、**目標の後ろに無音の Mimi latent を 6 フレーム足し、flow の損失だけをかける**方法。EOS の目標は発話の終わりのまま置く。これで 10.9% が 0.9% になった（`src/pocket_tts_ja/post_eos.py`）。
   - 原因: 推論では EOS の後も数フレーム生成するのに、学習ではその区間をモデルに見せていなかった。
4. **tokenizer は 4k の方が 8k より良かった。** 15k step の JKYB-mini で 65.3% と 63.4%（McNemar p=0.031、`docs/reports/A5_pilot.md`）。ただし JVS の CER は 8k の方が約 1pt 良い。
   - 利用者は「異なり字 4,092 字なので 4k では作れない」と 8k を選んだ。takuma104 は常用漢字を必須にしつつ 4k に収めている。おそらく coverage を 1.0 未満にしたと思われる（**推測**）。
5. **蒸留した生徒は教師より読みが良い。** JKYB で 94.15% と 92.97%。一方で止まらない文は増えた（13,536 文中 43 文、教師は 6 文）。
6. **decoder の微調整**: 指標が良くても、試聴で金属的な音として却下されたものがあった。4 kHz より上を元の decoder の出力に合わせて解決した。
7. **運用のトラブル**:
   - 停電で 485k step から再開した。
   - ssh の fd 上限で `Too many open files` になり、3.5 時間空転した。
   - ASR の 128 トークン打ち切りで、長い発話を誤って除外していた。

### 6.6 利用者の M2a と takuma104 版の差（両方の記録から読める範囲）

| | 利用者 M2a teacher 10k | takuma104 teacher |
|---|---|---|
| データ | GOL 723h（ビジュアルノベルの演技） | Emilia などの自然な発話 1.3〜2.6k h ＋ 読みを補う合成 |
| 学習の量 | 10k〜20k step × 実効 batch 64 | 580k〜700k step × 実効 batch 64（**約 35〜70 倍**） |
| 停止の工夫 | なし | 無音 6 フレーム、短文の合成 |
| 蒸留 | 5k step（CER 51%） | 160k step（教師より良い） |

利用者の CER 12% と takuma104 の 2% は指標も評価文も違うので、**数値は比べられない**。

それでも、差の主因は次の 3 つと考えられる（**推測**）。
- step 数が 1 桁以上違う。
- 読みを補う合成データの有無。
- 演技データだけを使ったこと。

利用者の 10k→20k の悪化は、数十万 step 規模の学習曲線から見れば、ごく初期の揺らぎにすぎない可能性がある。

---

## 7. Hojo-TTS-Light-V2 日本語化への示唆

Hojo の前提は 12.5Hz、64 次元の VAE latent、LM＋flow-matching DiT、157M、SentencePiece BPE 16,384。語彙の調べは `docs/research/checkpoint-and-tokenizer.md` を参照。

### 7.1 データ量の目安

- **24 層の pocket-tts での目安**（takuma104）: 日本語の読み上げが JSUT Kana-CER 約 2% に届いた。条件は、自然な発話 1.3〜2.6k h ＋ 読みを補う合成 0.4〜0.8k h、実効 batch 64 で 60〜70 万 step、5090 1 枚で約 3 日。
- **数百時間の演技データで 1〜2 万 step**（利用者の M2a）: 通常の文は読めるが、数字・日付・固有名詞の誤りが多く残る。
- CuteTTS-jp の結論は「325.9h・30k step で読み CER 7.1%。データを 18 倍にしても有意に改善しない」。takuma104 の「読みはデータで伸びる（ただし珍しい読みが出てくる回数で決まる）」と食い違って見える。
  - 実際には、CuteTTS-jp は読み方を片仮名で与えているので、漢字の読みの問題を避けている。食い違いではなく、入力表現の違い。
- Hojo の提案：
  - 最初の比較は **300〜700h × 2〜3 万 step**。
  - 漢字をそのまま入力する系統を本気でやるなら、**1.5k h 級と数十万 step、それに読みを補う合成**まで必要になる、と見込む。

### 7.2 入力表現

- **漢字をそのまま入力（G2P なし）**: pocket-tts の系統では成立する（takuma104）。ただし珍しい読みは合成データでしか直らない。
- **Hojo の語彙では、漢字をそのまま入れるのは厳しい**。
  - 仮名は 1 文字 1 ピースだけ。JIS 第 1 水準のカバー率は 66%。駅・円などは byte fallback で 3 トークンになる（`checkpoint-and-tokenizer.md`）。
  - 両方の実測から、日本語を本気で入れるなら語彙を作り直す必要がある。
    - 利用者: 異なり字 4,092 字なので 8k。
    - takuma104: 4k でも 8k より読みが良かった。
  - 作り直すときの注意:
    - text embedding を作り直す。pocket-tts の `reset_text_embedding` と同じ扱い。
    - 正規化を 3 か所（tokenizer の学習、学習時の転写、推論時の入力）でそろえる。そのために `text_normalization.py` を流用する。
- **比較実験の候補**:
  - (a) 漢字かなのまま＋日本語の SP 4k/8k。
  - (b) CuteTTS-jp と同じく、片仮名（＋アクセント記号）で入力。
  - 少ない予算で読み CER を下げやすいのは (b)。CuteTTS-jp が 30k step で読み CER 7.1% に届いている。
  - (a) は長い学習と合成データが要る。

### 7.3 学習設定でそのまま使える知見

- 英語からの**継続学習**。text embedding を作り直すなら **lr 2e-4**（チェコ語の PR #254 では 2e-5 は遅かった）。warmup 1k、実効 batch 64、EMA 0.999。
- **停止**: 目標の後ろに**無音 latent を数フレーム足し、生成側の損失だけをかける**。EOS の目標は動かさない。Hojo の LM＋DiT でも、EOS の後に生成するフレームがあるなら、そのまま試す価値がある。短文の学習例（2〜8 トークン）も 1% 混ぜる。
- **valid は複数の未知話者**で取る。学習中のサンプルを汎化の指標にしない。valid 最良の保存点を別に退避する。
- **10k→20k のような短い区間での悪化だけで打ち切らない。** 長文の挿入と反復は別に診断する。
- **6 層へ小さくする蒸留は 10 万 step 級が要る。** 5k step では壊れる。Hojo は 157M のままで小さくする予定がなければ、この段は要らない。
- **codec の decoder の微調整で SIM が上がる**（0.56 → 0.65）。Hojo の VAE decoder を日本語で調整する段の、根拠になる。
- 精度は bf16 の autocast で問題なし（両者とも）。

### 7.4 比較の基準として使えるか

- **takuma104/pocket-tts-ja-cc（CC BY、6 層 110M、CPU で動く）が、同じ系統の外部の基準として最も適する。**
  - JSUT 1,000 文の Kana-CER、JVS 10 話者の ECAPA SIM、JKYB、短文 172 件の停止。takuma104 の評価手順は MIT で公開されている（`scripts/eval_tts.py`、`src/pocket_tts_ja/kana.py`）。
  - これと同じ手順で Hojo を測れば、数値を直接並べられる。
  - Hojo 側の評価にも、takuma104 の Kana-CER（kana-whisper＋canonicalize_yomi）と ECAPA SIM（同じ文の録音と比べる）を加えることを勧める。
- **利用者の M2a や experiments の teacher は基準にしない。** 実用品質ではなく、評価も表記 CER の 12 文だけ。
  - 例外として、「GOL 723h・2 万 step だとこの程度」という自前の内部の参考値には使える。

### 7.5 データとライセンス

- **利用者の GOL 処理の知見はそのまま効く。** 中でも次の 2 つ。
  - 元音声内の PCM 複製（2 作品で 97h）。
  - ASR が 1 系統しか無いので、アライメントのスコア −8 で転写をフィルタ。
- ただし **GOL のライセンスは不明**。`docs/datasets/dataset-survey.md` は、VisualNovel_Dataset（商用禁止）の再パッケージの可能性を指摘している。利用者自身も「権利からの独立は主張しない」と書いている。
- takuma104 の CC BY 版は、YODAS3＋Emilia-YODAS＋合成で約 1.3k h を作り、商用可にしている。**ライセンスをきれいにしたいなら、takuma104 の YODAS3 の処理（VAD→Whisper→字幕との一致→DNSMOS→TTS の声の除外→句読点の復元）が手本になる。**
  - ただし Emilia-YODAS の gate の同意文は非商用に限られる（`dataset-survey.md`）。この点は別に確かめる。
- MoeSpeech は再配布禁止。サンプル音声や参照音声に使わない。

### 7.6 再利用できるコード（優先順）

1. `pocket_tts/utils/text_normalization.py`（利用者、MIT）: 日本語の正規化。
2. `training/scripts/audio_quality.py`（利用者、凍結ソース）と `prepare_gol.py`: GOL を取り込むときの複製検出、選定、分割。
3. takuma104 の `src/pocket_tts_ja/kana.py`、`scripts/eval_tts.py`、`src/pocket_tts_ja/dnsmos.py`、`scripts/recheck_asr.py`（MIT）: Kana-CER、SIM、DNSMOS、ASR による再確認。
4. takuma104 の `src/pocket_tts_ja/post_eos.py`: 無音フレームでの停止の学習。Hojo の損失に合わせて移植する。
5. 利用者の `training/eval/japanese.py` 系（凍結ソース）: shard の並列、終了の 4 分類、試聴用の HTML。
6. Vast.ai の自動化について、利用者の公開コードは `vast_auth.py` と手順書だけ。インスタンスの制御スクリプトは非公開のローカルにある。Hojo は自前の `docs/vastai/automation.md` を基にするのがよい。

### 7.7 CuteTTS-jp との関係

- 時期:
  - 利用者の pocket-tts 日本語化: 2026-08-27〜10-15。
  - CuteTTS-jp: 2026-08-30〜09 月（`cutetts-jp-review.md`）。
  
  2 つはほぼ並行していた。
- どちらも GOL 由来の演技データを使い、英語（＋中国語）の事前学習モデルから日本語へ継続学習している。
- 違い:

  | | 入力 | 評価 |
  |---|---|---|
  | CuteTTS-jp | 片仮名＋アクセント | 600 文の読み CER、文ごとの平均、ブートストラップの CI |
  | pocket-tts-ja（利用者） | 漢字かなのまま | 12 文の表記 CER |

- CuteTTS-jp は、評価の統計（対応ありの CI）と入力表現の比較で先に進んでいる。Hojo の評価の枠組みは CuteTTS-jp を基にし、そこに takuma104 の Kana-CER、SIM、短文の停止を足す形がよい。

---

## 付録：確認した URL とパス

- HF: https://huggingface.co/japanese-speech-models/pocket-tts-ja-phase1 （`README.md`、`args.yaml`、`cutoffs.json`、`progress.jsonl`、`logs/train_20260829-035331.log`）
- HF: https://huggingface.co/tts-dataset/pocket-tts-ja-experiments （`README.md`、`source/stage4-source.tar`）
- HF: https://huggingface.co/takuma104/pocket-tts-ja 、https://huggingface.co/takuma104/pocket-tts-ja-cc （`README.md`）
- GitHub: https://github.com/ayutaz/pocket-tts/tree/japanese-model-training （`docs/Japanese Model/`、`training/`、`pocket_tts/utils/text_normalization.py`）
- GitHub: https://github.com/takuma104/pocket-tts-ja （`docs/report/`、`docs/plans/ja_finetune_plan.md`、`docs/reports/A5_pilot.md`、`scripts/`、`src/pocket_tts_ja/`）
- ローカルの clone（scratchpad）: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/pocket/`（`gh-pocket-tts/`、`takuma/repo/`、`stage4/x/`、`hf/`）
