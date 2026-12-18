# 日本語音声データセット調査（Hojo-TTS-Light V2 日本語化）

調査日: 2026-12-16。調査者のアカウント: HF `ayousanz`（認証済み）。

## 0. この文書の読み方

- **【実測】**: HF API のファイル一覧、HTTP Range による先頭の読み出し、メタデータの集計で確かめた値です。
- **【カード】**: dataset card や規約の記載です。
- **【推測】**: 調査者の解釈です。
- データや規約への同意操作は、一切していません。

前提として、本モデルのコーデックは 24 kHz です（`model/runtime.py` の既定値 `sample_rate=24000`）。また、ゼロショット声質複製のモデルなので、学習には「同じ話者の参照音声と目的音声の組」が要ります。このため、話者ラベルの有無を重視して評価しました。

---

## 1. 結論の要約

| データ | 実在の構成【実測】 | 時間 | 話者 | SR・形式 | アクセス（ayousanz） | 学習 | モデル公開 | データ・latent の再配布 |
|---|---|---|---|---|---|---|---|---|
| midralab/gol-dataset | ゲームごとの tar 602 本（平均 11.7 GB）、計 7.02 TB。ほかに metadata.tsv / .json | 10,654 h（未索引の 1 本を足すと 10,693 h） | 19,349 種のハッシュ。ただし後述のとおりキャラクター名由来 | 44.1 kHz、mono、PCM **32bit** の WAV | **取得可**（206 を確認） | 条件付きで可【推測】。ライセンスの記載なし | **不明**。元データとみられる VisualNovel_Dataset には「商用禁止・モデルのオープンソース化が必須」の表記がある（§7.3） | **不可**とみなす |
| ayousanz/moe-speech-plus | キャラクターごとの zip 473 本、計 151.6 GB。各 zip は WAV と JSON（＋.bak） | 621.4 h | 473 キャラクター | 44.1 kHz、mono、PCM16 | **取得可** | 30条の4 の範囲で可 | 可（規約が明記） | **不可**（音声1つでも再配布扱い） |
| Thomcles/YodaLingua-Japanese | parquet 3 本、計 1.39 GB | 96 h、37,449 件 | 2,124 | MP3、24 kHz | **未承認（403）**。承認はメールで依頼 | 表記上は可（CC BY 4.0） | 表記上は可（商用も） | 表記上は可。ただし出典が不明 |
| reazon-research/reazonspeech | HF には読み込みスクリプトだけ。本体は corpus.reazon-research.org の tar 4,096 本（約 2.3 TB） | 35,000 h | **ラベルなし** | 16 kHz FLAC | HF の gate は auto。本体サーバーは**この Mac から接続タイムアウト** | 30条の4 の範囲で可 | 可（明文の禁止なし） | CDLA-Sharing の継承義務あり。避けるのが無難 |
| JVS | 公式サイトの zip | 約 30 h | 100（男 49・女 51） | 24 kHz WAV | gate なし | 学術・非営利なら可。商用は要連絡 | 不明（商用は要連絡） | 不可（約 10 ファイルまでは掲載可） |
| JSUT | 公式サイトの zip | 約 10 h | 1（女性） | 48 kHz WAV | gate なし | 同上 | 同上 | 不可（約 100 ファイルまでは掲載可） |
| FLEURS ja | `data/ja_jp/audio/{train,dev,test}.tar.gz`、計 1.96 GB | 10.7 h（train 7.4 h）【実測】 | 少数（性別ラベルあり） | 16 kHz | gate なし | 可（CC BY 4.0） | 可 | 可（出典表示） |
| Common Voice ja（v17） | fsicoli ミラーの tar。validated 124.3 h【実測】 | validated 124 h / other 335 h | 3,320（男 42.6k 件・女 32.4k 件） | 48 kHz MP3（低ビットレート） | gate なし（公式は MDC へ移った） | 可（CC0） | 可 | 話者の再識別は禁止。MDC 経由なら再ホストも禁止 |

**初期案（gol 500 h + moe 300 h + Yoda 80 h + Reazon 120 h）について**: 方向はおおむね妥当ですが、次の4点を直す必要があります（詳しくは §8）。

1. gol と moe は同じ「PC ゲーム音声」が出典で、**重複の可能性が高い**です。
2. 全体の 80% がアニメ調・女性中心の演技音声になり、**男性の声と平読みが足りません**。
3. Reazon は **16 kHz で話者ラベルがありません**。
4. Yoda は**まだアクセスできません**。

もう1つ重要な点として、**gol は OOPPEENN/VisualNovel_Dataset（GPL-3 系、商用禁止、モデルのオープンソース化が必須という表記あり）の再パッケージである可能性が高い**です（§7.3）。平読みの補強としては、Emilia/JA（1.7k h、NC）、Emilia-YODAS/JA（1.1k h）、JA_Emilia_Yodas_266h（CC BY、gate なし）が有力です。

---

## 2. midralab/gol-dataset

### 2.1 構成【実測】

| 項目 | 値 |
|---|---|
| gate | manual。ayousanz はアクセス済み（tar の Range GET が 206） |
| ファイル | tar 602 本で 7,015 GB（最小 2.6 GB、平均 11.7 GB、最大 24.6 GB）、`metadata.tsv` 1.68 GB、`metadata.json` 2.43 GB、`audit/*.json` |
| 単位 | 1 tar ＝ 1 ゲーム（597 ゲーム。そのうち 5 ゲームは `_part1/_part2` に分割） |
| tar の中身 | 先頭が `index.json`（`Speaker`, `Text`, `FilePath`, `Duration`）。続いて `{speaker_hash}/{元のファイル名}.wav`。**話者ごとのディレクトリが連続して並ぶ**ので、1 話者分は tar の中で連続した範囲にある。一般的な WebDataset の形式（同じキーの組）ではない |
| metadata.tsv の列 | `game_id, speaker, text, file_path, duration`（7,405,094 行。テキストに改行を含む行が 69 行あり、素朴な TSV パースは失敗する） |
| 音声 | 44,100 Hz、mono、PCM 32bit（整数）。下位 16bit も非ゼロなので、ロッシー音源をデコードして 32bit で書き出したものと推測。1 時間あたり約 635 MB |
| テキスト | ゲームスクリプトの原文（漢字かな交じり。「……」「！？」「ー」が多い）。読みは無い。ルビ記法 `@ruby` 112 行、改行が抜けた疑い 21,848 行、テキスト欠損 1,055 行、日本語を含まない行 157,661 行（「…………」だけの行など） |
| 発話長 | 中央値 4.55 秒。0〜1 秒が 32.5 万件（4.4%）、20 秒以上が 1.1 万件 |
| テキスト長 | 5 文字未満が 53 万件（7%）、40 文字以上が約 100 万件 |
| 未索引のゲーム | `FD8F9FE1…DB03.tar`（24.6 GB、38.7 h、59 話者）は metadata に無い。`index.bak.json` から復元できる（カード記載の監査結果） |

### 2.2 話者の分布【実測、metadata.tsv を全行集計】

- 話者ハッシュは 19,349 種ですが、(game_id, speaker) の組では **30,193 組**になります。
- **同じハッシュが複数のゲームに現れます**。3,522 種のハッシュが 2 ゲーム以上に出ており、合計 6,532 h です。最多のハッシュは 115 ゲームに出ています。
  - このことから、**話者ハッシュは声優ではなくキャラクター名（表示名）から作られている**と推測します。「？？？」「男子生徒」「女の子」のような汎用名は、ゲームをまたいで同じ ID になります。
  - 一方で、同じゲーム内の「？？？」には、別々の声優が混ざります。
- **学習で使う話者 ID は `game_id/speaker` の組にすること**。さらに、多くのゲームに出るハッシュ（例: 20 ゲーム以上の 61 種、計 155 h）は、汎用名として除外か要検査にします。
- 逆に、同じ声優が別のゲームや別のキャラクターでは別の ID になります（エロゲでは名義も変わります）。話者の数は実際より多く見えます。

| 指標（`game_id/speaker` 単位） | 値 |
|---|---|
| 話者あたり時間の中央値 | 0.009 h（約 32 秒）。端役が非常に多い |
| 0.1 h 以上の話者 | 7,086 人（計 10,351 h） |
| 0.5 h 以上の話者 | 4,022 人（計 9,602 h） |
| 1 h 以上の話者 | 2,819 人（計 8,745 h） |
| 5 h 以上の話者 | 367 人（計 2,428 h） |
| 最多の話者 | 18.1 h |
| 1 話者あたり 0.5 h で頭打ちにした場合 | 3,063 h |
| 1 話者あたり 1 h で頭打ちにした場合 | 4,729 h |
| 1 ゲームあたり時間 | 中央値 17.4 h、最大 93 h |
| 1 ゲームあたり話者数 | 中央値 35 |

- **性別ラベルはありません**。ギャルゲの性質上、女性キャラクターが多いと推測します（主人公の男性は声無しが多い）。
- 音質: ゲームのボイストラックなので BGM と効果音は基本的に無く、スタジオ収録です。ただし、電話越しやエコーなどの加工音声、喘ぎや息だけの発話、成人向けの台詞が含まれます（年齢制限のあるタイトルが多いと推測）。

### 2.3 利用条件

- **ライセンスは記載がありません**。現在のカード（2026-09-22、監査版）自身が、次のように書いています。
  > Access approval is not a license; maintainers must document the lawful use and redistribution basis
- 収録タイトル、権利者、抽出の手順も書かれていません。
- 出典は OOPPEENN/VisualNovel_Dataset の再パッケージである可能性が高いです（§7.3）。そうであれば、元データの「GPL-3・商用禁止・学習モデルのオープンソース化が必須」という表記も考慮が要ります。
- 学習: 30条の4（情報解析）に当たる可能性はあります【推測】。ただし、データ提供者との契約上の根拠はありません。
- モデル公開: **不明**です。特定のキャラクター（声優）の声を再現できる形で公開すると、文化庁の考え方（享受目的の併存）と、法務省のパブリシティ権の指針から高リスクです。
- データ・latent・特徴量の再配布: **不可とみなします**。

---

## 3. ayousanz/moe-speech-plus

### 3.1 構成【実測】

| 項目 | 値 |
|---|---|
| gate | manual（具体的な用途の記述と、規約への同意が必要）。ayousanz はアクセス可（所有者） |
| ファイル | ルートに `{uuid8}.zip` が 473 本、計 151.6 GB（最小 53 MB、中央値 213 MB、最大 1.65 GB）。ほかに `info.csv`, `LICENSE.md`, `finished_uuids.txt`, `stats.png` |
| zip の中身 | `data/{uuid}/wav/{uuid}_{NNN}.wav` と、同名の `.json`（moe-speech-plus で追加した付加情報）。古い `*.bak.json` / `*.json.*.bak` も混ざっていて、wav の数のおよそ 2 倍。読み込み時は除外が必要 |
| 音声 | 44.1 kHz、mono、PCM16。発話は 2〜15 秒。1 時間あたり約 244 MB（zip の deflate 後） |
| JSON の列 | `parakeet_jp_transcription`, `anime_whisper_transcription`, `duration`, `speechMOS`（UTMOS v2）, `DeBERTa_Sentiment`, `Audio_Emotion_Scores`（Sexual1/2 を含む）, `Qwen2_Emotion_Label` ほか |
| テキスト | **原文の台本は無く、ASR による文字起こしが 2 種類**。anime-whisper は句読点と「…」あり。parakeet は句読点が少ない。2 つの一致度で選別できる |
| 選択的な取得 | zip の中央ディレクトリを Range で読めば、1 ファイル単位で取り出せる（53 MB の zip で 7 リクエスト・1.6 MB で一覧と 2 ファイルを取得できた） |

### 3.2 話者と音質【実測、info.csv】

| 指標 | 値 |
|---|---|
| キャラクター数 / ファイル数 / 時間 | 473 / 395,170 / 621.4 h |
| キャラクターあたり時間 | 最小 0.24 h、中央値 0.89 h、最大 7.15 h |
| 平均 F0 < 180 Hz（男性声の目安） | 84 キャラクター、73.5 h（**全体の 12%**） |
| F0 の分位（10/25/50/75/90%） | 141 / 223 / 290 / 338 / 381 Hz |

- 同じ声優が別のキャラクター ID になることは、カードが明記しています。
- サンプルの UTMOS は 2.3〜3.0 でした。アニメ演技音声では UTMOS が低めに出るので、閾値は話者ごとに相対的に決めるのが無難です。
- サンプル 2 件の 99.9% エネルギー帯域は 11〜16 kHz でした。24 kHz 学習なら問題ありません。

### 3.3 利用条件（MoeSpeech LICENSE、日本語版が優先）

- 利用は**30条の4 の範囲に限ります**。禁止事項は次のとおりです。
  - 特定の識別名を享受目的で使うこと
  - シナリオ順に並べること
  - 声優名・キャラクター名・出典を明らかにすること
- **モデルの公開は「再配布とみなさない」**と明記されており、商用・非商用の区別もありません。ただし、少数の識別名だけで学習し特徴が再現される共有物では、使った識別名を公開してはいけません。
- **再配布は改変の有無を問わず禁止**です。音声ファイル1つでも違反になります。latent や特徴量の公開も「改変を含む一部の公開」に当たる可能性が高いです【推測】。
- ⚠ **moe-speech-plus そのものの位置づけ**: 元の litagin/moe-speech は、2024-01-25 以降「改変の有無にかかわらず再配布禁止」で、gated でも一部の人が取得できる状態を「公開」に含めています。moe-speech の音声を HF に置いた moe-speech-plus は、litagin 氏の個別許諾がなければ、この条項と衝突する可能性があります【推測】。**学習には、元の litagin/moe-speech から取得した音声を使い、moe-speech-plus の JSON（ASR と感情）は自前で作り直す**のが、権利関係の面で最も素直です。

---

## 4. Thomcles/YodaLingua-Japanese

| 項目 | 値 |
|---|---|
| gate | manual。**ayousanz は未承認**（parquet と viewer の API がともに 403/404）。承認は作者へのメール（カードに記載）で依頼する |
| ファイル【実測】 | `data/train-0000{0,1,2}-of-00003.parquet`、計 1.39 GB（449 / 479 / 466 MB） |
| 列【カード】 | `__key__`, `mp3`（Audio, 24 kHz）, `text`, `language`, `speaker_id`, `dnsmos`（P.835 OVRL） |
| 規模【カード】 | 37,449 件、96 h（平均 9.2 秒）、2,124 話者（1 話者あたり平均約 2.7 分） |
| 処理【カード】 | 24 kHz 化、−20 dBFS への正規化、**ノイズ除去**、話者ダイアライゼーション、VAD で 3〜30 秒にまとめる、ASR による文字起こし、DNSMOS > 2.4 で選別 |
| 1 時間あたりのサイズ | 約 14.5 MB（MP3） |
| 出典 | **カードに記載なし**。名前と手順から、YODAS（YouTube の CC 動画）系と推測 |
| ライセンス | カードの表記は CC BY 4.0、「commercial use allowed」 |

- 注意点:
  - ノイズ除去の副作用（アーティファクト）が残ります。
  - テキストは ASR です。
  - 話者 ID は動画内のダイアライゼーション由来と推測され、動画をまたいで同じ人物でも別 ID になる可能性があります。
  - 出典が不明なので、CC BY の表示義務の連鎖を確かめられません。
- 量が小さい（全量で 1.4 GB）ので、承認されれば全件取得して問題ありません。

---

## 5. ReazonSpeech

| 項目 | 値 |
|---|---|
| HF の本体 | `reazon-research/reazonspeech` は README と `reazonspeech.py` だけ。gate は auto（同意文は「30条の4 の目的に限る」）。音声は `https://corpus.reazon-research.org/reazonspeech-v2/data/{000..fff}.tar` の 4,096 本と、`tsv/{tiny,small,medium,large,all}.tsv` |
| 本体サーバー | **この Mac からは TCP 接続がタイムアウト**（IP は 150.249.236.89 に解決できる）。Vast.ai から届くかは要確認 |
| HF のミラー | ① `litagin/reazon-speech-v2-clone`: gate auto、tar 4,096 本で 2.49 TB（平均 608 MB、FLAC 16 kHz）、`all.tsv` 2.1 GB、`metadata.csv` 2.3 GB。**ayousanz は未同意（403）**。② `litagin/reazon-speech-v2-denoised`: UVR で BGM とノイズを除去したもの。3,674 / 4,096 本、4.76 TB、文字起こし無し。**未同意（403）**。③ `japanese-asr/ja_asr.reazon_speech_all`: **gate なし**。parquet 5,598 本、2.79 TB。列は `audio{bytes,path}`（16 kHz PCM16 WAV）, `transcription`, `transcription/en_gpt3.5`【実測】 |
| 品質スコア | `seastar105/denoised-reazonspeech-v2-dnsmos`（denoised 版の DNSMOS、TSV 1 GB）、`ayousanz/reazon-speech-v2-all-speechMOS-analyze`（UTMOS、JSON 4.5 GB）、`japanese-data-analyze/reazon-speech-v2-all-WAND-SNR-analyze`（WADA-SNR、JSON 5 GB）。いずれも gate なし |
| 音声 | 16 kHz mono。テレビ放送が出典で、BGM・効果音・同時発話を含む。1 時間あたり約 71 MB（FLAC）、約 115 MB（WAV parquet） |
| テキスト | 字幕に由来する書き起こし。漢字かな交じりで、**逐語とは限らない**（要約字幕や言い間違いの省略がある） |
| 話者 | **ラベルなし**。1 クリップの中に複数の話者が入ることがある |
| 利用条件 | CDLA-Sharing-1.0 に、30条の4 の目的限定が付く。学習とモデル公開は可。データや Enhanced Data（加工データ）を公開する場合は同じライセンスの継承義務があるうえ、目的限定との関係が不明。latent の再配布は避ける |

- TTS（24 kHz、ゼロショット）での弱点:
  - 16 kHz なので、8 kHz 以上の帯域がありません。混ぜると、出力が帯域の狭い音になりやすいです。
  - 話者ラベルが無いので、参照音声と目的音声の組は、同じクリップ内を分割して作るしかありません。
- 使うなら、次の手順を推奨します。
  - denoised 版または DNSMOS・SNR の上位だけを使う。
  - 「16 kHz 由来」というフラグを条件として与えるか、学習の前半だけに使う。

---

## 6. JVS / JSUT / FLEURS / Common Voice

| データ | 規模【実測／カード】 | 特徴 | 条件 |
|---|---|---|---|
| JVS | 100 話者（男 49・女 51）、約 30 h、24 kHz | プロ話者による朗読（JSUT の文の一部）。parallel 100 文と nonparallel 30 文、ささやき声と裏声つき。**男性の声と平読みを補える** | 音声は独自の条件。学術・非営利・個人なら無償。商用は東大 TLO か高道氏へ連絡。再配布は不可。テキストは CC BY-SA |
| JSUT | 女性 1 話者、約 10 h、48 kHz | 高品質な朗読 | JVS と同じ |
| FLEURS ja | train 7.42 h（女 1,925 件・男 367 件）、dev 0.94 h、test 2.36 h。16 kHz。tsv には原文と正規化文の 2 列 | Wikipedia 文の朗読。話者は少数 | CC BY 4.0。評価用には有用だが、学習用としては量が少ない |
| Common Voice ja（v17、fsicoli ミラー） | validated 124.3 h、3,320 話者、男 42.6k 件・女 32.4k 件・不明 18k 件。上位 1 話者が 10%。other（未検証）335 h | 48 kHz MP3、マイクと環境の質がばらばら。朗読 | CC0。ただし話者の再識別は禁止。公式配布は Mozilla Data Collective へ移り、MDC 経由では再ホスト禁止 |

---

## 7. そのほかの候補

HF API（gate、README、HEAD、parquet フッタや tar 先頭の Range 読み）で約 40 件を確認しました。SR は実ファイルの値です。

### 7.1 有力な候補

| データ | 構成 | 時間・話者 | SR・テキスト | アクセス | 条件（学習／モデル公開／再配布） | 有用度 |
|---|---|---|---|---|---|---|
| amphion/Emilia-Dataset `Emilia/JA` | WebDataset（mp3+json）70 tar、84.5 GB | 約 1.7k h。話者は**動画ごとのダイアライゼーション ID**（`JA_B00000_S00000`） | 24 kHz MP3。Whisper 系 ASR（漢字かな）。dnsmos 付き | gate auto、**アクセス済み** | CC BY-NC 4.0。学習は可、**商用モデルは不可**、非商用なら再配布可 | 高 |
| amphion/Emilia-Dataset `Emilia-YODAS/JA` | 30 tar、30.9 GB | 約 1.1k h。話者は動画ごとの ID | 24 kHz MP3。ASR。phone_count 付き | 同上 | **CC BY 4.0。非商用の限定は無い。** gate の同意文は「the Emilia dataset under the CC-BY-NC license and the Emilia-YODAS dataset under the CC-BY license」で、NC は YODAS でない Emilia にだけかかる（2026-12-18 訂正。docs/deployment/license-review.md 4 章）。帰属表示は Emilia の論文と espnet/yodas2 | 高 |
| MrDragonFox/JA_Emilia_Yodas_266h | parquet 96 本、45 GB | 266 h | 24 kHz WAV。`text_scribe`（ElevenLabs Scribe で書き起こし直したもの）、`text_emilia`、`events_scribe`、Audiobox Aesthetics、dnsmos、speaker | gate なし | CC BY 4.0（学習・公開・再配布とも帰属表示つきで可） | 中〜高（テキストの質がよい） |
| OOPPEENN/56697375616C4E6F76656C5F44617461736574（VisualNovel_Dataset。旧 Galgame_Dataset） | 暗号化 7z 597 本、478.6 GB（パスワードは README に記載） | 10,588 h、30,331 話者（ゲームごとのキャラクター単位） | ogg・opus・wav。44.1 kHz と 48 kHz が中心。ゲームの原文テキスト | gate auto、アクセス済み | README は MIT だが、旧版と派生は「GPL-3.0、商用禁止、学習モデルのオープンソース化が必須」で**食い違う**。市販ゲーム音声 | 高（権利リスクも高い） |
| litagin/VisualNovel_Dataset_Metadata | 対応表 | 6,541 キャラクター → vndb の声優 1,012 人 | — | 公開 | MIT | **話者統合に有用** |
| NandemoGHS/Japanese-Eroge-Voice-V2 | parquet 520 本、240.7 GB | 2,657 h、103 万件。`char_id` は約 85% の行に入っている | 44.1k が 64%、48k が 21%、22.05k が 10%、32k が 5% と混在。text は原文 83%・ASR 17%（`text_source` 列） | gate なし | MIT 表記。ただし「教育・学術研究が主目的」。成人向け | 高（NSFW と女性への偏りに注意） |
| litagin/moe-speech（元データ） | フォルダ単位の WAV、184 GB。テキストは gated の litagin/moe-speech-metadata | 623 h、473 キャラクター | 44.1 kHz PCM16 | manual、**アクセス済み** | moe-speech-plus と同じ規約 | 高（moe-speech-plus の代わりにこちらを使う） |
| NandemoGHS/Galgame_Gemini_Captions | parquet 55 本、26 GB | 37.7 万件。話者 ID なし | 44.1 kHz OGG。Gemini が作ったスタイル記述 | 公開 | CC BY-NC 4.0。Gemini と競合する用途は禁止 | 中（スタイル制御用） |
| espnet/yodas（ja000 / ja100） | 16 kHz、発話ごとに分割済み | 手動字幕 1,094 h / 自動字幕 2,930 h。話者 ID なし | 字幕テキスト | 公開 | CC BY（学習・公開・再配布とも可） | 中 |
| espnet/yodas2 ja | 24 kHz、動画単位の長尺と時刻情報 | ja000 は 278 GB、ja100 は 434 GB | — | 公開 | CC BY | 中（自分で切り出しと精選が必要） |
| litagin/jvnv_corpus_v1_no_nv | 2.4 GB | 4 話者の感情音声 | — | 公開 | CC BY-SA 4.0 | 中（感情の補強用） |

### 7.2 低評価・対象外

| データ | 理由 |
|---|---|
| litagin/Galgame_Speech_ASR_16kHz / _SER_16kHz（5,354 h） | 16 kHz で話者なし。作成者自身が TTS 不向きと明記。GPL-3・商用禁止 |
| joujiboi/japanese-anime-speech v1 / v2 | 話者なし。v2 は GPL |
| joujiboi/Galgame-VisualNovel-Reupload（486 GB） | 話者列なし、ライセンス unknown |
| NandemoGHS/Japanese-Eroge-Voice（V1） | テキストが全件 ASR で、話者なし |
| OOPPEENN/OnlineGame_Dataset | 多言語が混在、CRIWARE の hca 形式、GPL-3 |
| SynDataLab-JA/irodori-clones-3m-v2-no-emoji、WTFO/ja_tts | 合成音声。アーティファクトを受け継ぐ |
| asahi417/j-tube-speech | テキスト無し（話者エンコーダー用ならあり得る） |
| deryana/nekopara-jp-en-speech、joujiboi/kuroyukihime-speech、Lami/Lux-Japanese-Speech-Corpus | 小規模、または単一キャラクター |
| Coco-Nut、CPJD、JMD、ITA コーパス、Kokoro-Speech-Dataset | HF に無い。配布元での確認が別途必要 |

### 7.3 gol-dataset の出典について【推測、重要】

OOPPEENN/VisualNovel_Dataset と gol は、次のようにほぼ一致します。

| 項目 | VisualNovel_Dataset | gol |
|---|---|---|
| 作品数・tar 数 | 597 作品 | 597 の tar ゲーム ID |
| 時間 | 10,588 h | 10,654 h |
| 話者 | 30,331（ゲームごとのキャラクター） | `game_id/speaker` で 30,193 組 |

- gol の `game_id` と `speaker` は 32 桁の 16 進数で、MD5 と同じ長さです。
- このことから、**gol は VisualNovel_Dataset を WAV に変換し、名前をハッシュ化したものである可能性が高い**と考えます。
- そうであれば、元データの「商用禁止・モデルのオープンソース化が必須（GPL-3 系）」という表記が、gol にも実質的に及ぶと見るべきです。
- また、litagin の対応表（キャラクター → 声優）とハッシュを照合できれば、**ゲームをまたいだ声優単位の話者統合**ができます（未検証）。

---

## 8. 初期案の評価と代案

### 8.1 初期案（gol 500 h + moe 300 h + Yoda 80 h + Reazon 120 h = 1,000 h）の問題点

1. **gol と moe の重複**
   - 両方とも「正規に購入した PC ゲーム」の音声です。moe の 473 キャラクターの多くは、gol の 596 ゲームに含まれていると推測します。
   - 同じ音声が別の話者 ID で 2 回入ると、話者の分離学習が壊れます。評価データにも漏れます。
   - 対策: moe の anime-whisper の文字起こしと長さ（±10 ms）を gol の text・duration と照合します。さらに、話者埋め込みのコサイン類似度で、近い (moe キャラクター, gol 話者) の組を検出して統合するか、片方を落とします。
2. **ドメインの偏り**
   - 800 h（80%）がアニメ調の演技音声です。ゼロショットの利用場面（音声エージェントなど）で多い平読み、会話、男性の声が足りません。
   - moe では男性声とみられるキャラクターが 12% しかいません。gol も同じ傾向と推測します。
3. **Reazon 120 h**: 16 kHz で話者ラベルが無いため、ゼロショット学習の「参照音声と目的音声の組」を作りにくいです。量の割に効果が小さいと見込みます。
4. **Yoda**: 未承認です。届かなければ 80 h が空きます。
5. **権利**
   - gol はライセンスがありません。
   - moe-speech-plus は元の規約と衝突する可能性があります。
   - 学習済みモデルの公開を前提にするなら、この 2 つで 80% を占める構成は、公開判断のリスクが集中します。

### 8.2 代案（1,000 h 規模）

| 区分 | データ | 時間 | 狙い |
|---|---|---|---|
| 演技音声（キャラクター） | gol（`game_id/speaker` で 0.5 h 以上の話者、各話者 0.25 h までで頭打ち、汎用名ハッシュは除外、moe と重複するものは除外） | 400 h | 話者の数（1,500〜2,000 人程度）を優先する |
| 演技音声（高品質） | litagin/moe-speech（各キャラクター 0.5 h まで頭打ち、男性声のキャラクターは全量） | 200 h | 選別済みの高品質な声。男性声を全部入れる |
| 平読み・会話（広い話者分布） | MrDragonFox/JA_Emilia_Yodas_266h（全量 266 h。テキストの質がよく CC BY）と、Emilia/JA の dnsmos 上位、Yoda（承認されれば） | 250 h | 自然な話し方、男性の声、録音環境の多様性。動画内の話者 ID で参照音声と目的音声の組を作る |
| 朗読（高品質） | JVS 全量（30 h）、JSUT（10 h）、Common Voice ja の validated から上位品質（約 60 h） | 100 h | 男性の声、平読み、数字や読み上げ文 |
| 放送音声 | ReazonSpeech の denoised 版、DNSMOS 上位 | 50 h | 語彙の多様性（16 kHz フラグを付ける） |

- 評価用には、JSUT・JVS・FLEURS の一部と、gol・moe の held-out 話者（ゲーム単位で分ける）を学習から外して確保します。
- 公開モデルを作る場合は、gol を入れた版と、入れない版（moe + Emilia-YODAS + CV + JVS 等）の 2 系統で比較することを勧めます。権利面で差し替えられる余地を残すためです。

### 8.3 Vast.ai での shard 単位の処理と転送量の見積もり

| データ | 取得の単位 | 1 h あたりの転送量 | 想定の取り出し量 → 転送量 | ストリーミング |
|---|---|---|---|---|
| gol | ゲームごとの tar（平均 11.7 GB） | 約 0.66 GB（PCM32 WAV） | 500 h を tar ごと → **最低 330 GB**。頭打ちや選別で使用率を 50% にすると **約 660 GB**。オフセット索引を作って Range で必要分だけ取れば **約 330〜350 GB** | tar の中が話者ごとに連続しているので、ヘッダを Range で順に読めばオフセット索引を作れる（1 メンバーにつき 512 B のリクエスト。全 740 万件を並列で数時間）。一般的な `datasets` の streaming には非対応 |
| moe-speech(-plus) | キャラクターごとの zip（中央値 213 MB） | 約 0.24 GB | 300 h → 約 75 GB。頭打ちで全キャラクターに触ると、Range の部分取得で約 75 GB、zip を丸ごとなら 151.6 GB | zip の中央ディレクトリを Range で読めば 1 ファイル単位で取れる |
| Yoda | parquet 3 本 | 約 0.015 GB | 全量で 1.4 GB | parquet の行グループ単位で可 |
| Reazon（ja_asr の parquet） | parquet（約 500 MB、約 3,400 件） | 約 0.115 GB | 120 h を無作為 → 約 14 GB。品質上位 10% を選ぶ → 約 140 GB（先に品質スコアの表で選び、対象の shard だけ取る） | parquet の行グループ単位で可。**gate なし** |
| Reazon（clone tar / denoised） | tar（608 MB / 1.36 GB） | 約 0.071 GB / 約 0.14 GB | 50 h を DNSMOS 上位から → 500 h 分の tar（35〜70 GB） | tar を逐次読み（要同意） |
| CV ja | tar（約 0.2〜1.8 GB） | 約 0.06 GB | 124 h → 約 8 GB | 可 |
| Emilia/JA と Emilia-YODAS/JA | WebDataset の tar（約 1 GB） | 約 0.03〜0.05 GB（MP3） | 200 h を dnsmos 上位から → 1k h 分の tar で約 50 GB。全量でも 115 GB | 可（json を先に読んで選別） |
| JA_Emilia_Yodas_266h | parquet（約 470 MB） | 約 0.17 GB（WAV） | 全量で 45 GB | 可 |

- 合計（代案の場合）: gol が約 400 GB、moe が約 50 GB、Emilia 系が約 60 GB、そのほかが約 30 GB で、**およそ 0.5 TB の転送**になります。
- 処理したら、24 kHz・16bit の FLAC か、コーデックの latent に変換して元のファイルを捨てる方式にします。こうすると Vast.ai のディスクは常時 100〜200 GB で回せます。
- HF から Vast.ai への転送速度は 100〜300 MB/s 程度と想定しています【推測】。その場合、0.5 TB で 1〜2 時間です。

### 8.4 注意点（共通）

- **データ・latent・特徴量は、どのデータセットでも公開しないこと**。例外は CC0・CC BY 系（CV、FLEURS、Emilia-YODAS、表記どおりなら Yoda）だけです。gol・moe・Reazon の latent キャッシュを HF に置く場合も、private で自分だけが使う運用に限ります。
- **特定のキャラクター・声優の声を再現する目的の学習や、話者 ID の公開はしないこと**。文化庁の考え方で「享受目的の併存」に当たり得ます。法務省の指針（令和8年8月版）でも、声のパブリシティ権侵害の論点になります。不特定多数の話者で学習し、参照音声で声を決める汎用 TTS として公開する設計が前提です。
- moe の規約により、モデル公開時にも識別名（uuid）を記載しないこと。
- gol と moe には成人向けの発話（喘ぎ、性的な台詞）が含まれます。moe-speech-plus の `Audio_Emotion_Scores.Sexual*` などで除外することを勧めます。
- 同意が必要な操作（未実施）:
  - Yoda: メールで承認を依頼
  - litagin/reazon-speech-v2-clone と -denoised: HF で同意（auto）
  - reazon-research/reazonspeech: HF で同意（auto）
  - Emilia: ayousanz はアクセス済み。同意した条件は「Emilia は CC BY-NC、Emilia-YODAS は CC BY」（補償・雇用主も拘束される旨の条項あり）。Emilia-YODAS に非商用の限定は無い（2026-12-18 訂正。docs/deployment/license-review.md 4 章。以前は「非商用の研究と教育」限定と誤って書いていた）
  - OOPPEENN/VisualNovel_Dataset、litagin/moe-speech: アクセス済み（moe-speech のテキストは gated の litagin/moe-speech-metadata にある）
  - JVS / JSUT の商用利用: 東大 TLO へ連絡
