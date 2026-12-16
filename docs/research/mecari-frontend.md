# 日本語フロントエンド調査: Google Mecari と既存資産

調査日: 2026-12-16。対象: Hojo-TTS-Light V2 の日本語化で使う、テキスト → 読み・アクセント表記の前処理。

## 0. 要約

- **Mecari**（google/mecari、Apache-2.0、コードもモデルも）は、構造化パーセプトロンで「短単位の区切り＋発音＋アクセント句境界＋アクセント核」を同時に予測する。品詞は出さない。数字・日付・時刻・金額・助数詞の読み上げ（semiotic）と、英字 → かな変換を内蔵している。
- TTS には **`prons_pitch`** を使う（発音形 `とーきょー`、助詞 `わ`/`え`/`お`、アクセント付き）。`readings*` はふりがな形（`とうきょう`、`は`）なので TTS 入力には向かない。
- 利用者の **pymecari**（Python、ctypes で公式 C++ を呼ぶ）は、機能も文書も完成度が高い。ただし **PyPI には未公開**（`pypi.org/pypi/pymecari` は 404）。ローカルに macOS arm64 の dylib と `models-20261212` の 4 モデルがあり、そのまま動いた。**uMecari**（Unity）は v0.1.0-preview.2 を公開済みで、WebGL での実推論まで確認されている。
- **Hojo-TTS-Light-V2 の文字 tokenizer は Qwen3 の BPE ではない。** 語彙 16,384 の SentencePiece（BPE、byte_fallback あり、NFKC）で、`extended_vocab_size: 16385`。Qwen3 の語彙 151,936 は LM 本体の設定に残っているだけ。かなは 1 文字ずつの piece しかなく、**片仮名 20 字・平仮名 19 字が語彙に無い**（ヤ・ユ・ヨ・ホ・ヘ・ザ・ゼ・ゾ・ヲ・ヴなど。byte fallback で 1 字 3 トークンになる）。
- 推奨する初期の入力は **D 案「片仮名の発音＋アクセント核の直後に `'`＋句境界 `/`＋ポーズ `|`」**。CuteTTS-jp で実績のある形（核の `'`）に、Mecari が出す句境界を足したもの。足りない片仮名は tokenizer に追加する（埋め込みを数十行増やす）ことを推奨する。
- 前処理は「Mecari の解析結果（JSON）を保存し、表記はそこから純関数で生成する」設計にする。学習時と推論時で同じ関数を通す。

## 1. Google Mecari

### 1.1 概要（README と上流ソースから）

| 項目 | 内容 |
|---|---|
| リポジトリ | https://github.com/google/mecari （C++20、Bazel、clang 専用。スター 481、最終 push 2026-12-15） |
| 方式 | 辞書・semiotic・OOV 生成器から作ったラティス上の構造化パーセプトロン（AROW+FOBOS のオンライン学習）。アクセント句境界と核は trellis 上の Viterbi で予測 |
| 作者 | Taku Kudo、Gleb Mazovetskiy ほか（2019〜2020 年の開発）。アクセント素性は Yide Liu |
| 出力 | ひらがな（片仮名化は `japanese_util::ToKatakana`）。特殊な発音として `sil-s/m/l`（ポーズ）、`∅`（無音）、`*`（不明） |
| 機能 | 短単位（SUW）の区切りと発音、アクセント句境界と核、数・日付・時刻・分数・比・金額・助数詞の読み上げ、外国文字 → かな |
| 品詞・原形 | 出さない（形態素解析器ではない） |
| 対象 | 東京の標準語 |
| 追加学習 | 公開モデルから独自データで続けて学習できる（学習データ自体は非公開） |
| ライセンス | コード Apache-2.0、学習済みモデル Apache-2.0 |
| Web デモ | https://google.github.io/mecari/ （WASM、クライアント側だけで動く） |

### 1.2 モデル（リリース `models-20261212`）

| ファイル | xz サイズ | 展開後 | 表記 | アクセント | 用途 |
|---|---|---|---|---|---|
| `mecari_readings.bin` | 15.0 MB | 17.3 MB | 読み（とうきょう、は） | なし | ふりがな |
| `mecari_readings_pitch.bin` | 25.9 MB | 29.5 MB | 読み | あり | ふりがな＋アクセント |
| `mecari_prons.bin` | 15.0 MB | 17.3 MB | 発音（とーきょー、わ） | なし | TTS（アクセント不要の場合） |
| `mecari_prons_pitch.bin` | 25.9 MB | 29.4 MB | 発音 | あり | **TTS の第一候補** |
| `mecari_tenji.bin` | 12.6 MB | — | 点字向け | なし | 対象外 |

補助モデルとして `mecari_pron_aligner.bin`（漢字と発音の細かい対応）と `mecari_foreign_to_kana.bin`（外国文字 → かな。tenji 以外のモデルには埋め込み済み）がある。4 モデルの xz 合計は約 82 MB。今回はダウンロードせず、pymecari のキャッシュにある検証済みの xz を scratchpad に複製して使った。

表記の違い（README より）:

| 原文 | readings | prons |
|---|---|---|
| 東京 | とうきょう | とーきょー |
| 平成 | へいせい | へーせー |
| は（助詞） | は | わ |
| へ（助詞） | へ | え |
| を（助詞） | を | お |

### 1.3 アクセントの表し方

上流の出力は、トークンごとの発音パート（PronPart）に「句の始まり（phrase_start）」と「パート内の核の位置（accent_type）」が付く形である。pymecari はこれを次の 2 段にまとめる。

- `PronPart.accent_type`: パートの先頭から数えた核のモーラ位置（1 始まり）。0 は「このパートの中で下がらない」の意味で、句として平板とは限らない。
- `AccentPhrase.accent_type`: 句の先頭から数えた核の位置（1 始まり）。**0 は平板、None は不明**（上流のアクセント上限を超えた語など）。
- ポーズ（`sil*`、`*`）は句を終わらせ、どの句にも属さない。`∅` は句を切らない。句境界がトークンの内部に来ることもある（例: `2026` → `にせん`／`に`＋`じゅー`／`ろく` の 3 句）。

実例（`2026年12月16日の…`、`prons_pitch` のトークン）:

```text
surface='2026' semiotic=INTEGER parts=[('にせん', 句頭, 核2), ('に', 句頭, 核1), ('じゅー', 続き, 0), ('ろく', 句頭, 核2)]
surface='年'                     parts=[('ねん', 続き, 0)]
surface='-'                      parts=[('まいなす', 句頭, 0)]
surface='2.5' semiotic=DECIMAL   parts=[('にー', 句頭, 核1), ('てん', 続き, 0), ('ご', 句頭, 核1)]
surface='℃'                      parts=[('ど', 続き, 0)]
surface='、'                     parts=[('sil-m', ポーズ)]
```

**アクセント核と句境界は取れる。** 取れないのは、無声化、句頭の高低以外の F0 の形、イントネーション句（大きな句）の階層、疑問の上昇（文末記号から判定するしかない）。

### 1.4 Python からの使い方

公式の Python バインディングは無い。選択肢:

1. **pymecari**（利用者のもの、後述）: `pymecari.analyze(text, model="prons_pitch")` で構造化された結果が得られる。
2. prj-beatrice/pymecari-readings: `readings` モデルだけを埋め込んだ CPython 拡張（アクセントなし）。
3. kofuk/mecari-go（WASM を wazero で実行）、nmori/mecari-csharp（C# への全面移植）。

### 1.5 依存とビルド

- 上流のビルドは Bazel＋clang（Gloop に依存するため gcc は不可）。abseil、ICU、protobuf、marisa、xz などを静的リンクする。
- pymecari の dylib（macOS arm64）は 5.2 MB。モデルは実行時に読み込み、メモリ上で xz を展開する。

## 2. 実行結果（pymecari、`models-20261212`）

### 2.1 環境と方法

- 環境: Apple M4 Max、macOS、uv で作った Python 3.12 の一時環境（`/private/tmp/claude-1518468357/s/561026675884/scratchpad/mecari/`）。
- pymecari: `/Users/s19447/Desktop/pymecari/src` を scratchpad に複製し、ビルド済みの `libmecari_capi.dylib` を使った（リポジトリには何も書いていない）。`PYMECARI_OFFLINE=1`。
- 比較対象: pyopenjtalk 0.4.1（PyPI）。
- スクリプト: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/mecari/run_eval.py`。生の出力は同じ場所の `out.json`。
- 速度: 各文を 200 回解析した平均（ウォームアップ後、1 スレッド）。

### 2.2 速度と読み込み

| 処理 | 初期化（xz 展開込み） | 1 文の平均 | 15 文中で最も遅い文 |
|---|---|---|---|
| Mecari `readings` | 682 ms | 0.36 ms | 0.80 ms |
| Mecari `readings_pitch` | 594 ms | 0.73 ms | 1.58 ms |
| Mecari `prons` | 357 ms | 0.38 ms | 0.77 ms |
| Mecari `prons_pitch` | 588 ms | 0.72 ms | 1.53 ms |
| pyopenjtalk `g2p(kana=True)` | — | 0.03 ms | 0.06 ms |
| pyopenjtalk `extract_fullcontext` | — | 0.12 ms | 0.25 ms |

- Mecari は pyopenjtalk より 6〜12 倍遅い。それでも 1 文 1 ms 前後で、学習データの前処理（数十万文でも数分）にも推論にも十分速い。
- pymecari の CI ベンチマーク（Linux x86_64）では `prons_pitch` の p50 が 0.77 ms、初期化 0.9〜1.0 s。uMecari の計測では、読み込み後のメモリ増が `prons` 約 103 MiB、pitch モデル約 148 MiB。

### 2.3 15 文の出力

表記の凡例:

- `prons_pitch(D)`: 片仮名、核の直後に `'`、句境界 `/`、ポーズ（句読点）`|`。平板は印なし。`?` は核が不明な句。
- `prons_pitch(D')`: 句内の上昇を `^`、下降を `]` で書いたもの。
- `readings_pitch`: 同じ記法を readings 系に適用したもの（助詞「は」「を」が表記のまま）。
- `F(piper-plus)`: `pymecari.phonemes.to_prosody_symbols`（piper-plus と同じ記号規則）。
- `pyopenjtalk`: NJD の chain_flag で句を作り、句頭語の acc を核とした D 記法（参考用。実装は簡易版）。

#### 1. 普通の文: `今日はいい天気ですね。`

```text
readings        : きょうはいいてんきですね
prons           : きょーわいーてんきですね
prons_pitch(D)  : キョ'ーワ/イ'ー/テ'ンキデスネ
prons_pitch(D') : キョ]ーワ/イ]ー/テ]ンキデスネ
readings_pitch  : キョ'ウハ/イ'イ/テ'ンキデスネ
F(piper-plus)   : ^ ky o ] [ o w a i ] [ i t e ] [ N_ng k i d e s u n e $
pyopenjtalk     : キョ'ーワ/イ'イ/テ'ンキデスネ
```

#### 2. 数字・日付・時刻: `2026年12月16日の午後3時45分に、気温は-2.5℃でした。`

```text
readings        : にせんにじゅうろくねんじゅうにがつじゅうろくにちのごごさんじよんじゅうごふんにきおんはまいなすにーてんごどでした
prons           : にせんにじゅーろくねんじゅーにがつじゅーろくにちのごごさんじよんじゅーごふんにきおんわまいなすにーてんごどでした
prons_pitch(D)  : ニセ'ン/ニ'ジュー/ロク'ネン/ジューニガツ/ジューロクニチ'ノ/ゴ'ゴ/サ'ンジ/ヨ'ンジュー/ゴ'フンニ|キオンワ/マイナス/ニ'ーテン/ゴ'ドデシタ
prons_pitch(D') : ニ^セ]ン/ニ]ジュー/ロ^ク]ネン/ジュ^ーニガツ/ジュ^ーロクニチ]ノ/ゴ]ゴ/サ]ンジ/ヨ]ンジュー/ゴ]フンニ|キ^オンワ/マ^イナス/ニ]ーテン/ゴ]ドデシタ
readings_pitch  : ニセ'ン/ニ'ジュウ/ロク'ネン/ジュウニガツ/ジュウロクニチ'ノ/ゴ'ゴ/サ'ンジ/ヨ'ンジュウ/ゴ'フンニ|キオンハ/マイナス/ニ'ーテン/ゴ'ドデシタ
F(piper-plus)   : ^ n i [ s e ] N_n n i ] [ j u u r o [ k u ] n e N_uvular j u [ u n i g a ts u j u [ u r o k u n i ch i ] n o g o ] [ g o s a ] [ N_uvular j i y o ] [ N_uvular j u u g o ] [ f u N_n n i _ k i [ o N_uvular w a m a [ i n a s u n i ] [ i t e N_ng g o ] [ d o d e sh i t a $
pyopenjtalk     : ニセ'ン/ニ'ジュー/ロク'ネン/ジューニガツ'/ジュー/ロク'ニチノ/ゴ'ゴ/サン'ジ/ヨ'ンジュー/ゴ'フンニ|キオンワ|ニ'ーテン/ゴ'ドシーデシタ
```

#### 3. 数字・単位・金額: `会議は10:30から、参加費は1,500円、距離は3.2kmです。`

```text
readings        : かいぎはじゅうじさんじゅっぷんからさんかひはせんごひゃくえんきょりはさんてんにきろめーとるです
prons           : かいぎわじゅーじさんじゅっぷんからさんかひわせんごひゃくえんきょりわさんてんにきろめーとるです
prons_pitch(D)  : カ'イギワ/ジュ'ージ/サンジュ'ップンカラ|サンカ'ヒワ/セ'ン/ゴヒャク'エン|キョ'リワ/サ'ンテン/ニキロメ'ートルデス
prons_pitch(D') : カ]イギワ/ジュ]ージ/サ^ンジュ]ップンカラ|サ^ンカ]ヒワ/セ]ン/ゴ^ヒャク]エン|キョ]リワ/サ]ンテン/ニ^キロメ]ートルデス
readings_pitch  : カ'イギハ/ジュ'ウジ/サンジュ'ップンカラ|サンカ'ヒハ/セ'ン/ゴヒャク'エン|キョ'リハ/サ'ンテン/ニキロメ'ートルデス
F(piper-plus)   : ^ k a ] [ i g i w a j u ] [ u j i s a [ N_uvular j u ] cl p u N_ng k a r a _ s a [ N_ng k a ] h i w a s e ] [ N_ng g o [ hy a k u ] e N_ng _ ky o ] [ r i w a s a ] [ N_n t e N_n n i [ k i r o m e ] e t o r u d e s u $
pyopenjtalk     : カ'イギワ/ジュ'ー|サ'ンジューカラ|サンカ'ヒワ/セ'ン/ゴヒャク'エン|キョ'リワ/サンテン/ニキロメ'ートルデス
```

#### 4. 数字・大きな数・%: `第3四半期の売上は前年比120%増の4億5千万円。`

```text
readings        : だいさんしはんきのうりあげはぜんねんひひゃくにじゅっぱーせんとぞうのよんおくごせんまんえん
prons           : だいさんしはんきのうりあげわぜんねんひひゃくにじゅっぱーせんとぞーのよんおくごせんまんえん
prons_pitch(D)  : ダイサンシハ'ンキノ/ウリアゲワ/ゼンネ'ンヒ/ヒャクニジュッパーセント'ゾーノ/ヨ'ンオク/ゴセンマ'ンエン
prons_pitch(D') : ダ^イサンシハ]ンキノ/ウ^リアゲワ/ゼ^ンネ]ンヒ/ヒャ^クニジュッパーセント]ゾーノ/ヨ]ンオク/ゴ^センマ]ンエン
readings_pitch  : ダイサンシハ'ンキノ/ウリアゲハ/ゼンネ'ンヒ/ヒャクニジュッパーセント'ゾウノ/ヨ'ンオク/ゴセンマ'ンエン
F(piper-plus)   : ^ d a [ i s a N_uvular sh i h a ] N_ng k i n o u [ r i a g e w a z e [ N_n n e ] N_uvular h i hy a [ k u n i j u cl p a a s e N_n t o ] z o o n o y o ] [ N_uvular o k u g o [ s e N_m m a ] N_uvular e N_uvular $
pyopenjtalk     : ダイサンシハ'ンキノ/ウリアゲワ/ゼンネン'ヒ/ヒャク'/ニジュッパーセント'ゾーノ/ヨ'ンオク/ゴセ'ン/マン'エン
```

#### 5. 住所・電話番号: `〒100-0001 東京都千代田区千代田1-1、電話は03-1234-5678です。`

```text
readings        : ゆうびんばんごういちれいれいのれいれいれいいちとうきょうとちよだくちよだいちのいちでんわはれいさんのいちにーさんよんのごーろくななはちです
prons           : ゆーびんばんごーいちれーれーのれーれーれーいちとーきょーとちよだくちよだいちのいちでんわわれーさんのいちにーさんよんのごーろくななはちです
prons_pitch(D)  : ユービンバ'ンゴー/イチレ'ー/レ'ーノ/レーレーレ'ーイチ/トーキョートチヨダ'ク/チヨダ/イチ'ノ/イチ'/デンワワ/レーサ'ンノ/イチニ'ー/サン/ヨ'ンノ/ゴーロ'ク/ナナ'/ハチ'デス
prons_pitch(D') : ユ^ービンバ]ンゴー/イ^チレ]ー/レ]ーノ/レ^ーレーレ]ーイチ/ト^ーキョートチヨダ]ク/チ^ヨダ/イ^チ]ノ/イ^チ/デ^ンワワ/レ^ーサ]ンノ/イ^チニ]ー/サ^ン/ヨ]ンノ|ゴ^ーロ]ク/ナ^ナ/ハ^チ]デス
readings_pitch  : ユウビンバ'ンゴウ/イチレ'イ/レ'イノ/レイレ'イレイイチ/トウキョウトチヨダ'ク/チヨダ/イチ'ノ/イチ'/デンワハ/レイサ'ンノ/イチニ'ー/サンヨ'ンノ/ゴーロ'ク/ナナハ'チデス
F(piper-plus)   : ^ y u [ u b i N_m b a ] N_ng g o o i [ ch i r e ] e r e ] [ e n o r e [ e r e e r e ] e i ch i t o [ o ky o o t o ch i y o d a ] k u ch i [ y o d a i [ ch i ] n o i [ ch i d e [ N_uvular w a w a r e [ e s a ] N_n n o i [ ch i n i ] i s a [ N_uvular y o ] [ N_n n o _ g o [ o r o ] k u n a [ n a h a [ ch i ] d e s u $
pyopenjtalk     : イチゼ'ロ/ゼ'ロ|ゼロゼ'ロ/ゼロイ'チ|トーキョー'ト/チヨダ'ク/チヨダ'イチ|イチ'|デンワワ/ゼロサ'ン|イチニ'ー/サンヨ'ン|ゴーロ'ク/ナナハ'チデス
```

#### 6. 固有名詞: `宮崎駿監督と羽生結弦選手が渋谷区神宮前で会った。`

```text
readings        : みやざきはやおかんとくとはにゅうゆずるせんしゅがしぶやくじんぐうまえであった
prons           : みやざきはやおかんとくとはにゅーゆずるせんしゅがしぶやくじんぐーまえであった
prons_pitch(D)  : ミヤ'ザキ/ハヤオカントクト/ハニューユズルセ'ンシュガ/シブヤクジングーマ'エデ/ア'ッタ
prons_pitch(D') : ミ^ヤ]ザキ/ハ^ヤオカントクト/ハ^ニューユズルセ]ンシュガ/シ^ブヤクジングーマ]エデ/ア]ッタ
readings_pitch  : ミヤ'ザキ/ハヤオカントクト/ハニュウユズルセ'ンシュガ/シブヤクジングウマ'エデ/ア'ッタ
F(piper-plus)   : ^ m i [ y a ] z a k i h a [ y a o k a N_n t o k u t o h a [ ny u u y u z u r u s e ] N_uvular sh u g a sh i [ b u y a k u j i N_ng g u u m a ] e d e a ] [ cl t a $
pyopenjtalk     : ミヤ'ザキ/シュンカ'ントクト/ハニュー/ユズルセ'ンシュガ/シブヤ'ク/ジングーマ'エデ/ア'ッタ
```

#### 7. 英数字混在: `iPhone 15とGPT-4oをUSB-Cで接続し、Wi-Fi 6Eを使う。`

```text
readings        : あいふぉんじゅうごとじーぴーてぃーふぉーおーをゆーえすびーしーでせつぞくしわいふぁいしっくすいーをつかう
prons           : あいふぉんじゅーごとじーぴーてぃーふぉーおーおゆーえすびーしーでせつぞくしわいふぁいしっくすいーおつかう
prons_pitch(D)  : ア'イフォン/ジュ'ーゴト/ジーピーティ'ー/フォーオ'ーオ/ユーエスビーシ'ーデ/セツゾクシ|ワイファイシ'ックス/イ'ーオ/ツカウ
prons_pitch(D') : ア]イフォン/ジュ]ーゴト/ジ^ーピーティ]ー/フォ^ーオ]ーオ/ユ^ーエスビーシ]ーデ/セ^ツゾクシ|ワ^イファイシ]ックス/イ]ーオ/ツ^カウ
readings_pitch  : ア'イフォン/ジュ'ウゴト/ジーピーティ'ー/フォーオ'ーヲ/ユーエスビーシ'ーデ/セツゾクシ|ワイファイシ'ックス/イ'ーヲ/ツカウ
F(piper-plus)   : ^ a ] [ i f o N_uvular j u ] [ u g o t o j i [ i p i i t i ] i f o [ o o ] o o y u [ u e s u b i i sh i ] i d e s e [ ts u z o k u sh i _ w a [ i f a i sh i ] cl k u s u i ] [ i o ts u [ k a u $
pyopenjtalk     : アイフォ'ーン|ジュー/ゴ'ト/ジーピーティ'ー|ヨ'ン/ヲ/ユーエスビ'ー|デ'/セツゾク/シ|ワイファイ|ロク'/ヲ/ツカウ
```

#### 8. 長音・促音・撥音: `ちょっと待って、コーヒーを買ってきます。`

```text
readings        : ちょっとまってこーひーをかってきます
prons           : ちょっとまってこーひーおかってきます
prons_pitch(D)  : チョ'ット/マ'ッテ|コーヒ'ーオ/カッテキマ'ス
prons_pitch(D') : チョ]ット/マ]ッテ|コ^ーヒ]ーオ/カ^ッテキマ]ス
readings_pitch  : チョ'ット/マ'ッテ|コーヒ'ーヲ/カッテキマ'ス
F(piper-plus)   : ^ ch o ] [ cl t o m a ] [ cl t e _ k o [ o h i ] i o k a [ cl t e k i m a ] s u $
pyopenjtalk     : チョ'ット/マ'ッテ|コーヒ'ーヲ/カッテ/キマ'ス
```

#### 9. 無声化しやすい語: `菊池さんは北口から出発し、明日の試験に備えた。`

```text
readings        : きくちさんはきたぐちからしゅっぱつしあしたのしけんにそなえた
prons           : きくちさんわきたぐちからしゅっぱつしあしたのしけんにそなえた
prons_pitch(D)  : キクチサンワ/キタグチカラ/シュッパツシ|アシタノシ'ケンニ/ソナ'エタ
prons_pitch(D') : キ^クチサンワ/キ^タグチカラ/シュ^ッパツシ|ア^シタノシ]ケンニ/ソ^ナ]エタ
readings_pitch  : キクチサンハ/キタグチカラ/シュッパツシ|アシタノ'/シケ'ンニ/ソナ'エタ
F(piper-plus)   : ^ k i [ k u ch i s a N_uvular w a k i [ t a g u ch i k a r a sh u [ cl p a ts u sh i _ a [ sh i t a n o sh i ] k e N_n n i s o [ n a ] e t a $
pyopenjtalk     : キクチサンワ/キタグチカラ/シュッパツ/シ|アシタ'ノ/シケ'ンニ/ソナエ'タ
```

#### 10. 同形異音語(方・生): `この方法は、あの方が考えた生ビールの生産方法です。`

```text
readings        : このほうほうはあのかたがかんがえたなまびーるのせいさんほうほうです
prons           : このほーほーわあのかたがかんがえたなまびーるのせーさんほーほーです
prons_pitch(D)  : コノホーホーワ|アノカ'タガ/カンガ'エタ/ナマビ'ールノ/セーサンホ'ーホーデス
prons_pitch(D') : コ^ノホーホーワ|ア^ノカ]タガ/カ^ンガ]エタ/ナ^マビ]ールノ/セ^ーサンホ]ーホーデス
readings_pitch  : コノホウホウハ|アノカ'タガ/カンガ'エタ/ナマビ'ールノ/セイサンホ'ウホウデス
F(piper-plus)   : ^ k o [ n o h o o h o o w a _ a [ n o k a ] t a g a k a [ N_ng g a ] e t a n a [ m a b i ] i r u n o s e [ e s a N_uvular h o ] o h o o d e s u $
pyopenjtalk     : コノ/ホーホーワ|アノ/ホ'ーガ/カンガ'エタ/ナマビ'ールノ/セーサンホ'ーホーデス
```

#### 11. 同形異音語(辛い・市場・大人気): `辛いカレーが市場で大人気だが、仕事は辛い。`

```text
readings        : からいかれーがしじょうでだいにんきだがしごとはつらい
prons           : からいかれーがしじょーでだいにんきだがしごとわつらい
prons_pitch(D)  : カラ'イ/カレーガ/シジョーデ/ダイニ'ンキダガ|シゴトワ/ツライ'
prons_pitch(D') : カ^ラ]イ/カ^レーガ/シ^ジョーデ/ダ^イニ]ンキダガ|シ^ゴトワ/ツ^ライ
readings_pitch  : カラ'イ/カレーガ/シジョウデ/ダイニ'ンキダガ|シゴトハ/ツライ'
F(piper-plus)   : ^ k a [ r a ] i k a [ r e e g a sh i [ j o o d e d a [ i n i ] N_ng k i d a g a _ sh i [ g o t o w a ts u [ r a i $
pyopenjtalk     : ツラ'イ/カレーガ/シ'ジョーデ/ダイニ'ンキダガ|シゴトワ/ツラ'イ
```

#### 12. 同音異アクセント: `橋の端で箸を使う。雨と飴。`

```text
readings        : はしのはしではしをつかうあめとあめ
prons           : はしのはしではしおつかうあめとあめ
prons_pitch(D)  : ハシノ/ハシデ/ハ'シオ/ツカウ|ア'メト/アメ
prons_pitch(D') : ハ^シノ/ハ^シデ/ハ]シオ/ツ^カウ|ア]メト/ア^メ
readings_pitch  : ハシノ/ハシデ/ハ'シヲ/ツカウ|ア'メト/アメ
F(piper-plus)   : ^ h a [ sh i n o h a [ sh i d e h a ] [ sh i o ts u [ k a u _ a ] [ m e t o a [ m e $
pyopenjtalk     : ハシ'ノ/ハシデ/ハ'シヲ/ツカウ|ア'メト/アメ
```

#### 13. 句読点・感嘆符: `本当に？　すごい！信じられない…。`

```text
normalized_text : 本当に? すごい!信じられない…。
readings        : ほんとうにすごいしんじられない
prons           : ほんとーにすごいしんじられない
prons_pitch(D)  : ホントーニ'|スゴ'イ/シンジラレ'ナイ
prons_pitch(D') : ホ^ントーニ|ス^ゴ]イ/シ^ンジラレ]ナイ
readings_pitch  : ホントウニ|スゴ'イ/シンジラレ'ナイ
F(piper-plus)   : ^ h o [ N_n t o o n i _ s u [ g o ] i sh i [ N_uvular j i r a r e ] n a i $
pyopenjtalk     : ホントーニ'|スゴ'イ|シンジラレ'ナイ
```

#### 14. 話し言葉: `えーっと、なんか、マジでヤバくない？`

```text
normalized_text : えーっと、なんか、マジでヤバくない?
readings        : えーっとなんかまじでやばくない
prons           : えーっとなんかまじでやばくない
prons_pitch(D)  : エーット|ナ'ンカ|マ'ジデ/ヤバ'クナイ
prons_pitch(D') : エ^ーット|ナ]ンカ|マ]ジデ/ヤ^バ]クナイ
readings_pitch  : エーット|ナ'ンカ|マ'ジデ/ヤバ'クナイ
F(piper-plus)   : ^ e [ e cl t o _ n a ] [ N_ng k a _ m a ] [ j i d e y a [ b a ] k u n a i ?
pyopenjtalk     : エーット|ナ'ンカ|マ'ジデ/ヤバ'クナイ
```

#### 15. 引用・かぎ括弧: `「はい、そうです。」と彼女は小声で言った。`

```text
readings        : はいそうですとかのじょはこごえでいった
prons           : はいそーですとかのじょわこごえでいった
prons_pitch(D)  : ハ'イ|ソ'ーデス|ト/カ'ノジョワ/コゴエデ/イッタ
prons_pitch(D') : ハ]イ|ソ]ーデス|ト/カ]ノジョワ/コ^ゴエデ/イ^ッタ
readings_pitch  : ハ'イ|ソ'ウデス|ト/カ'ノジョハ/コゴエデ/イッタ
F(piper-plus)   : ^ h a ] [ i _ s o ] [ o d e s u _ t # o # k a ] [ n o j o w a k o [ g o e d e i [ cl t a $
pyopenjtalk     : ハ'イ|ソーデス|ト/カ'ノジョワ/コゴエデ/イッタ'
```


### 2.4 観察

**Mecari が明らかに良い点**

- 数字・記号: `10:30` → じゅーじさんじゅっぷん、`-2.5℃` → まいなすにーてんごど、`〒100-0001` → ゆーびんばんごーいちれーれーのれーれーれーいち、`03-1234-5678` → れーさんのいちにーさんよんのごーろくななはち、`1-1` → いちのいち。pyopenjtalk は `:` を残し、`℃` を「ドシー」、`-` を落とし、0 を「ゼロ」と読んだ。
- 英字: `GPT-4o` → じーぴーてぃーふぉーおー、`USB-C` → ゆーえすびーしー、`6E` → しっくすいー（英語読みの数字は `DIGITS_EN`）。pyopenjtalk は `ｏ`、`Ｃ`、`Ｅ` が読めずに残った。
- 同形異音語: 「あの**方**」→ かた（pyopenjtalk は ホー）、「**辛い**カレー」→ からい／「仕事は**辛い**」→ つらい（pyopenjtalk は両方ツライ）、「宮崎**駿**」→ はやお（pyopenjtalk は シュン）。
- 「箸」ハ'シ、「雨」ア'メ、「飴」アメ（平板）は正しい。

**Mecari の誤り・気になる点**

- 「**橋**の」を平板（ハシノ）と予測した（正しくは尾高のハシ'ノ。pyopenjtalk は正解）。
- 長い句: 「ハヤオカントクト」（平板）、「ハニューユズルセ'ンシュガ」、「シブヤクジングーマ'エデ」のように、固有名詞の連続が 1 句にまとまり、核の位置も怪しい。
- 数字の句が細かく割れる: 「ニセ'ン/ニ'ジュー/ロク'ネン」。読み上げとしては不自然な可能性がある（pyopenjtalk も同様）。
- 「本当に？」が「ホントーニ'」（句末核）。疑問の上昇は表現されない（pyopenjtalk も同じ）。
- 「「はい、そうです。」と」で「ト」が 1 モーラの句として独立し、piper-plus 形式では `t # o #` という不自然な列になる（piper-plus の `#` の条件の癖。pymecari の文書にも記載あり）。
- 無声化（キクチ、デス の U など）は予測しない。
- pymecari のベンチマーク: JSUT basic5000 の文完全一致は 91%（pyopenjtalk 72%、pyopenjtalk-plus 76%）だが、自作の難読 165 文では 87% で最下位（pyopenjtalk-plus 92%）。Mecari の学習データは非公開なので、JSUT の値には学習データとの重複が含まれている可能性がある。アクセント（JSUT、句単位一致）は 94% 対 60% / 68%。

## 3. 入力方式 A〜F の作り方

例文「今日はいい天気ですね。」（Mecari `prons_pitch` の結果: 句 3 つ、キョ'ーワ（核 1）／イ'ー（核 1）／テ'ンキデスネ（核 1））。

| 方式 | 作り方（pymecari） | 例 |
|---|---|---|
| A 原文 | `result.text`（必要なら `result.normalized_text`: 全角？→?、全角空白→半角） | 今日はいい天気ですね。 |
| B 読み仮名 | `readings` モデルの `result.pron`、または片仮名化 | きょうはいいてんきですね |
| C 発音表記 | `prons` / `prons_pitch` の `result.pron` を片仮名化 | キョーワイーテンキデスネ |
| D 発音＋アクセント | `result.accent_phrases` の `moras` と `accent_type` から組み立てる。句の間がポーズ（`sil*`）なら `|`、そうでなければ `/` | キョ'ーワ/イ'ー/テ'ンキデスネ |
| D' 上昇・下降記号 | `pymecari.phonemes.mora_prosody` の `high` の変化に `^`（低→高）と `]`（高→低）を入れる | キョ]ーワ/イ]ー/テ]ンキデスネ |
| E モーラ単位 | `result.moras`（片仮名化）。高低を付けるなら `mora_prosody` の `high` | キョ ー ワ イ ー テ ン キ デ ス ネ／H L L H L H L L L L L |
| F 音素＋アクセント | `pymecari.phonemes.to_prosody_symbols(result)` | `^ ky o ] [ o w a i ] [ i t e ] [ N_ng k i d e s u n e $` |

句読点は、D・E では原文の記号を残す（`、`→`|`、文末の `。` `？` `！` は文末に 1 つ付ける）方が、疑問・感嘆の抑揚の手がかりになる。`result.tokens` の `sil-s/m/l` はポーズの長さの目安として使える。

D の組み立て（今回使った関数の要点。`/private/tmp/claude-1518468357/s/561026675884/scratchpad/mecari/run_eval.py` の `accent_notation`）:

```python
for k, ph in enumerate(result.accent_phrases):
    if k > 0:
        between = range(prev.token_indices[-1] + 1, ph.token_indices[0])
        out.append("|" if any(tok_is_pause(i) for i in between) else "/")
    m = [to_kata(x) for x in ph.moras]
    a = ph.accent_type          # 0=平板, None=不明
    out.append("".join(m[:a]) + "'" + "".join(m[a:]) if a else "".join(m))
```

注意: `accent_type is None` の句をどう書くかを決めておく（今回は末尾に `?`。学習では印なし＝平板と区別できる別記号にするか、その文を除く）。

## 4. tokenizer に載せる表記の案

### 4.1 Hojo-TTS-Light-V2 の tokenizer の実態

`HojoAI/Hojo-TTS-Light-V2` の `tokenizer/tokenizer.model`（`model/modeling/tokenizer.py` の `HojoSentencePieceTokenizer`）を調べた。

| 項目 | 値 |
|---|---|
| 種類 | SentencePiece、model_type=BPE、byte_fallback=True、正規化 nmt_nfkc、add_dummy_prefix=True |
| 語彙 | 16,384（＋追加トークン `<|endofprompt|>` で 16,385。config の `extended_vocab_size: 16385` と一致） |
| CJK を含む piece | 8,888（中国語中心と思われる。「産」「渋」「駿」「監」も無い） |
| かな | 1 文字の piece のみ。2 文字以上のかな piece は 0 |
| 無い片仮名 | ゥ ォ ザ ゼ ゾ ヂ ヅ ヌ ヘ ホ ヤ ユ ヨ ヮ ヰ ヱ ヲ ヴ ヵ ヶ（20 字） |
| 無い平仮名 | ぃ ぅ ぉ ぢ づ ぬ ぴ ぷ ぺ ぼ ぽ ゅ ゆ ゎ ゐ ゑ ゔ ゕ ゖ |
| 記号 | `' / | # ^ ] [ _ $ ?` はすべて語彙にある（byte fallback にならない）。`↑ ↓` は byte fallback |
| ASCII | `a i u e o k ky sh ch ts N cl ny hy my ry gy` は piece がある（`py` は無い） |

15 文での比較（合計トークン数と byte fallback の割合）:

| 表現 | 合計トークン | 1 文平均 | byte 片の割合 |
|---|---|---|---|
| A 原文 | 375 | 25.0 | 11.2% |
| B 読み（平仮名） | 545 | 36.3 | 10.5% |
| C 発音（片仮名） | 553 | 36.9 | 12.5% |
| D 片仮名＋`'`＋`/` `|` | 713 | 47.5 | 9.7% |
| D' 片仮名＋`^` `]`＋`/` `|` | 777 | 51.8 | 8.9% |
| E モーラを空白区切り | 1,007 | 67.1 | 6.9% |
| F 音素＋韻律（空白区切り） | 1,240 | 82.7 | 0% |

分割の例（D）: `▁ キ ョ ' ー ワ / イ ' ー / テ ' ン キ デ ス ネ`。ヤ・ユ・ヨ・ホを含む語は `ミ <0xE3><0x83><0xA4> ' <0xE3><0x82><0xB6> キ`（ミヤ'ザキ）のように崩れる。

### 4.2 表記の案

| 案 | 内容 | 長所 | 短所 |
|---|---|---|---|
| **D（推奨）** | 片仮名発音＋核の直後 `'`＋句境界 `/`＋ポーズ `|`（または原文の `、`）＋文末記号 | 短い（原文の約 1.9 倍）。CuteTTS-jp で核 `'` の効果（同音異義語のアクセント区別 0% → 75%）を確認済み。記号は全部語彙にある | 片仮名 20 字が byte fallback。句境界 `/` の効果は未検証 |
| D' | `^`（上昇）`]`（下降） | 高低の変化が明示的 | D より 9% 長い。句頭の上昇は規則で決まるので冗長 |
| E | モーラ単位（空白区切り） | モーラと音声の対応が明確 | 2.7 倍長い。`▁` が増える |
| F | piper-plus の音素＋韻律記号 | byte fallback 0。既存資産（piper-plus、pymecari、uMecari）とそろう | 3.3 倍長い。ASCII 1 字の piece が英語テキストの piece と同じ ID になり、多言語の性能と干渉するおそれ |
| A＋D の併記 | 原文と D を区切りトークンで並べる | 読み誤りを原文で補える可能性 | 長い。推論時に D を手で直しても原文に引っ張られる |

推奨:

1. **初期は D。** `/` と `|` は ASCII の 1 文字 piece なので扱いやすい。句読点は `、`→`|` に変えず、原文の `、` をそのまま残す案も比べる（`、` も語彙にある）。
2. **足りない片仮名を tokenizer に追加する。** 20 字（必要なら平仮名 19 字も）。埋め込み表（16,385 行）を 20〜30 行増やすだけで、文あたり平均 4〜5 トークンの byte 片が消える。既存の 16,384 個の ID は変えない（追加分を末尾に足す）。新しい行は近い文字の埋め込み（例: ヤ ← や の byte 列の平均）で初期化する。追加しない場合でも byte fallback で表現自体はできる。
3. **アクセントの記号は「核のみ」から始める。** 句頭の上昇は東京式の規則（1 モーラ目と 2 モーラ目は核 1 以外で上がる）で決まるため、記号を増やす必要は薄い。
4. **F は第 2 候補として残す。** piper-plus と同じ形なので、比較実験や、将来の音素入力モデルとの共通化に使える。

### 4.3 学習時と推論時の前処理をそろえる設計

1. **解析結果を中間表現として保存する。** 1 発話ごとに次を JSONL で持つ。

   ```json
   {"id": "...", "text": "原文", "frontend": {"name": "mecari", "model": "prons_pitch", "release": "models-20261212",
    "model_sha256": "43c1a8…", "binding": "pymecari@e0b0e55"},
    "analysis": {"normalized_text": "...", "tokens": [{"surface": "...", "start": 0, "end": 2, "pron_parts": [{"pron": "きょー", "phrase_start": true, "accent_type": 1, "special": false}]}]},
    "overrides": []}
   ```

   `AnalysisResult.to_dict()` がこの形をほぼそのまま出す。

2. **表記は純関数で作る。** `render(analysis, style="D", punct="keep", unknown_accent="mark")` のように、A〜F のどれでも、保存した解析結果から後で作り直せる形にする。学習のデータローダーと推論の両方がこの 1 つの関数を呼ぶ。表記の規則を変えても再解析は要らない。
3. **バージョンを固定する。** モデルの SHA256、pymecari（または上流）のコミット、`render` の版をメタデータに入れる。推論時に違う版が来たら警告する。
4. **読みの修正を差分で持つ。** `overrides` に「文字範囲 → 発音・核」を記録し、`render` の前に当てる。Mecari にはユーザー辞書がまだ無いので、固有名詞の誤読や話者固有の読みはこの層で直す。ASR で読みを確かめるパイプラインを作る場合も、結果をここに書く。
5. **テキストの前正規化は最小限にする。** Mecari 自身が NFKC 系の正規化（`normalize`）と数字の読み上げをするので、前段で数字を漢数字に変えたりしない（Mecari の semiotic 処理が使えなくなる）。前段でするのは制御文字の除去、改行の扱い、長文の分割くらいにする。

## 5. 利用者の既存資産

### 5.1 pymecari（`/Users/s19447/Desktop/pymecari`）

- 公式 C++ コアを小さな C ABI＋`ctypes` で呼ぶ（再実装なし）。Apache-2.0。上流は submodule `third_party/mecari` で固定。最新コミット `e0b0e55`。
- API: `reading` / `pronunciation` / `accent` / `g2p` / `analyze`、`Analyzer`（スレッド安全、`analyze_batch` は GIL を解放）、`normalize` / `split_moras` / `count_moras`。結果は frozen dataclass で `to_dict()` / `to_json()` がある。文字位置（コードポイントと UTF-8 バイト）が原文と正規化後の両方に付く。
- `pymecari.phonemes`: OpenJTalk 風の音素、piper-plus と同じ韻律記号、モーラごとの A1/A2/A3（`mora_prosody`）。標準ライブラリのみ。無声化は経験則のオプション（既定ではオフ）。
- モデル: 初回にリリースから取得し、SHA256 を照合してキャッシュ。`PYMECARI_CACHE_DIR`、`PYMECARI_OFFLINE`、`model_path=` に対応。
- ビルドとテスト: GitHub Actions で 6 プラットフォームの wheel をビルドし、Python 3.11〜3.14 のインストールテストが通っている（README と docs/PLATFORMS.md）。公式 CLI との一致は Linux x86_64 で確認済み。
- **未解決**: PyPI 未公開（wheel は Actions の成果物で、14 日で消える）。ユーザー辞書なし。tenji と補助モデルは未対応。
- 本調査での判断: **そのまま使える。** 学習用の Linux サーバーでは Actions の `wheel-linux-x86_64` を取得するか、ソースからビルドする必要がある。PyPI への公開を待つか、プロジェクト内に wheel を固定して置くのが確実。

### 5.2 uMecari（`/Users/s19447/Desktop/uMecari`）

- v0.1.0-preview.2（2026-12-16、Pre-release）。Git URL `#upm/v0.1.0-preview.2` と tgz で配布。OpenUPM は未公開。Apache-2.0。
- API: `MecariAnalyzer.CreateAsync(MecariModel.PronsPitch)` → `Analyze` / `AnalyzeAsync` / `AnalyzeBatchAsync`。`MecariAccentPhrase.AccentType`（0=平板、null=不明）と `GetPitchPattern()`。`UMecari.Phonemes` は pymecari の phonemes の C# 移植（Python 側と 1,584 件一致）。
- プラットフォーム: WebGL（wasm の静的アーカイブ約 19 MB、headless Chrome で 1 文 8〜10 ms）、iOS シミュレーター、Android エミュレーター（arm64）、macOS、Windows x64、Linux x86_64。**実機（iOS、Android）は未確認。** WebGL はスレッドが無いのでモデル読み込み中にフレームが止まる。
- モデルはパッケージに同梱せず、初回取得か StreamingAssets。pitch モデルで約 148 MiB のメモリ増。
- テスト: .NET 2,139/2,141 成功（2 件スキップ）、Unity EditMode 11/11・PlayMode 34/34、4 モデル × 391 文の golden 一致、公式 CLI と 411/411 一致。Unity の CI はライセンス未設定のため GitHub 上では未実行。

### 5.3 関連リポジトリ（`gh repo list ayutaz` から）

| リポジトリ | 内容 | この用途での評価 |
|---|---|---|
| ayutaz/mecari | google/mecari の fork。京阪式アクセント（`--keihan`）を追加。東京式の出力は上流と同一 | 東京式だけなら上流と同じ。京阪式の変換器の重みは Wiktionary 由来で **CC BY-SA 4.0** なので、使うなら注意 |
| ayutaz/piper-plus | 多言語 VITS。日本語 G2P は OpenJTalk のラベル → 記号列（5.4 節） | 記号規則と「ん」の異音規則は再利用できる |
| ayutaz/uPiper | piper-plus の Unity 版。日本語は DotNetG2P（MeCab 辞書） | Unity で OpenJTalk 系を使う場合の代替 |
| ayutaz/dot-net-g2p | 純 C# の OpenJTalk 互換 G2P（Apache-2.0、naist-jdic が必要） | 同上 |
| ayutaz/openjtalk-native | OpenJTalk の C API 共有ライブラリ（各 OS 向け） | OpenJTalk 系の比較用 |
| ayutaz/beam-ja-yomi | 人手承認の読みベンチマーク 300 文（7 カテゴリ、HF `ayousanz/beam-ja-yomi-bench`）。データ CC BY 4.0（一部 CC BY-SA 3.0） | **Mecari と pyopenjtalk-plus の読みの比較に使える。** アクセントのラベルは無い |
| ayutaz/tts-trend（private） | NAR DiT にアクセントを 4ch で注入する PoC。4 系統の G2P を JSUT 1000 文で比較 | アクセントの条件付けの参考 |
| ayutaz/voice-mora-accent-viewer（private） | 音声の F0 をモーラごとに表示し、辞書のアクセントと重ねる | 合成音声のアクセント評価の道具として使える |
| ayutaz/yomi-linter（private） | 誤読しそうな語の範囲を検出（読みは付けない） | 前段のチェックに使える可能性 |
| ayutaz/sanoTTS-jp | ESP32 上の超小型 TTS（端末内 G2P とアクセント推定）。重みは MIT ではない | 参考程度 |
| ayutaz/modern-bert-g2p、cc-g2pnp、LatticeG2P-JP、nn-g2p-model | NN G2P の研究実装。cc-g2pnp と nn-g2p-model は LICENSE 無し | 再利用には向かない |
| ayutaz/kotoba-guard | WASM の誤字検出拡張 | 無関係（WASM 同梱配布の参考程度） |

### 5.4 piper-plus の日本語 G2P（`/Users/s19447/Desktop/piper-plus`）

- 本質は「OpenJTalk のフルコンテキストラベル → 記号付き音素列」の薄い層。正本は `src/python/g2p/piper_plus_g2p/japanese.py`（`_phonemize_core`、`_apply_n_phoneme_rules`、`_get_question_type`）。推論用 `src/python_run/piper_plus/phonemize/japanese.py`、C++（`src/cpp/openjtalk_phonemize.cpp`）、Rust（`src/rust/piper-plus-g2p/src/japanese.rs`、jpreprocess）、WASM（`src/wasm/g2p/src/ja/phoneme-extract.js`）、C# ほかに同じ規則の移植がある。
- 依存: Python は pyopenjtalk-plus（なければ pyopenjtalk）。pyopenjtalk-plus は辞書を wheel に同梱し約 109 MB、sudachipy にも依存する。
- 音素: a i u e o、無声化 A I U E O、N（N_m / N_n / N_ng / N_uvular）、cl、拗音子音など OpenJTalk の体系。記号: `^ $ ? ?! ?. ?~ _ # [ ]`。`]` は `a1==0 and a2_next==a2+1`、`[` は `a2==1 and a2_next==2`、`#` は `a2==a3 and a2_next==1`（1 モーラ句でしか成り立たず、ほとんど出ない）。
- テキスト正規化: **日本語向けの独自処理はほぼ無い。** 制御文字の除去と長さ上限（`base.py` の `_sanitize_input`）、疑問の種類の判定、表層文字列の置換辞書（`custom_dict.py` の `CustomDictionary`、JSON、同梱は IT 用語など約 1,100 件、アクセントは指定できない）だけ。数字・単位・英字は OpenJTalk 任せで、`¥1,000` や英字のスペル読みが崩れる。
- WASM: Rust 版は辞書を埋め込むと wasm が約 60 MB（96% が辞書）。JS 版は辞書 tar.gz 23 MB（展開 103 MB）を IndexedDB にキャッシュ。
- ライセンス: piper-plus MIT、pyopenjtalk(-plus) MIT、OpenJTalk 修正 BSD、NAIST-JDIC BSD-3-Clause。
- 再利用: **正規化として使えるものは無い。** 使えるのは「ん」の異音規則、疑問の判定、置換辞書の仕組み。pymecari の `phonemes` は既にこれらを Mecari 向けに移植済み。

### 5.5 CuteTTS-jp の読み表記（簡単な確認のみ）

- pyopenjtalk-plus のフルコンテキストラベルから、全文を片仮名にし、アクセント核の直後に `'` を置く（平板は印なし）。長音は `ー`、読点は pau から、文末記号は原文から復元。例: 「箸を持つ手と、橋を渡る足。」→「ハ'シオモ'ツテ'ト、ハシ'オワタルアシ。」（`src/cutetts/training/accent.py`）。漢数字の展開と、byte fallback になる語だけを片仮名にする処理もある。
- tokenizer は拡張していない。読み CER の改善の大部分（-4.40pt）は全文片仮名化によるもの。`'` は読み CER には効かなかったが、外すと同音異義語のアクセント区別が 75% → 0% に落ちたので残している。句境界の記号は使っていない。
- 本提案の D 案は、この形に句境界 `/` と Mecari の読みを足したもの。CuteTTS-jp と同じ形にそろえれば、学習の知見をそのまま持ち込める。

## 6. pyopenjtalk / piper-plus の G2P との比較

| 観点 | Mecari（pymecari / uMecari） | pyopenjtalk / pyopenjtalk-plus（piper-plus） |
|---|---|---|
| 読みの精度 | JSUT 文完全一致 91%（学習データとの重複の可能性あり）。数字・記号・英字・同形異音語に強い。難読 165 文では 87% | JSUT 72% / 76%。難読 165 文では 89% / 92%。数字の記号（`:`、`℃`、`-`）や英字に弱い |
| アクセント | 文脈から予測。JSUT 句単位一致 94%。今回の例では「橋の」を誤り、固有名詞の連続で長すぎる句 | 辞書と規則。60% / 68%。今回の例では「橋の」は正解 |
| 無声化 | 予測しない | 規則で出す |
| ユーザー辞書 | 無い（追加学習は可能） | MeCab 辞書・置換辞書で対応しやすい |
| 速度 | 0.4〜0.7 ms/文、初期化 0.4〜1.0 s | 0.03〜0.12 ms/文 |
| メモリ | 約 100〜150 MiB | 小さい（pyopenjtalk-plus は辞書 109 MB を同梱） |
| 依存 | C++20＋Bazel＋clang でビルド。pymecari は PyPI 未公開 | PyPI の wheel ですぐ入る |
| ライセンス | コード・モデルとも Apache-2.0 | MIT / 修正 BSD / BSD-3-Clause（NAIST-JDIC） |
| 配布サイズ | モデル xz 26 MB（prons_pitch）＋ライブラリ 4〜6 MB（WASM 静的 19 MB） | 辞書 tar.gz 23 MB（展開 103 MB）、WASM 埋め込みで約 60 MB |
| Unity / WASM | uMecari が WebGL・iOS・Android で動作確認済み（実機は未確認） | uPiper / dot-net-g2p が OpenUPM で公開済み・実績あり |

**将来の Unity / WASM を見た選択**: Mecari を推奨する。理由は (1) Apache-2.0 で、モデルを同梱しても表記だけで済む、(2) uMecari が WebGL まで動いており、Python（学習）と C#（推論）で同じ C++ コアを使うので前処理が完全に一致する（golden 一致済み）、(3) 数字・英字の正規化が内蔵されていて、別の正規化層を各言語で作らなくてよい。弱点（固有名詞のアクセント、ユーザー辞書なし、無声化なし）は、§4.3 の `overrides` 層と、モデル側（無声化は音響モデルに任せる）で補う。

## 7. 懸念点と次の作業

1. **pymecari の配布**: PyPI 未公開。学習サーバー（Linux x86_64）用の wheel を固定して置く必要がある。
2. **tokenizer**: 片仮名 20 字が語彙に無い。追加するなら埋め込みの拡張と初期化方法を決める。追加しない場合は byte fallback の影響（長さと学習のしにくさ）を測る。
3. **評価データ**: Mecari の JSUT の値は学習データとの重複の可能性がある。beam-ja-yomi（300 文）と pymecari の hard_readings（165 文）で、読みを Mecari と pyopenjtalk-plus で比べる。アクセントは JSUT の e2e_symbol 以外の正解データが乏しい。
4. **アクセントの誤り**: 固有名詞の連続、数字の細切れ、1 モーラ句（「と」）。句境界 `/` を入れるか、核の `'` だけにするかは、実験で決める。
5. **無声化**: Mecari は出さない。音響モデルが学ぶと仮定する（D 案は無声化記号を持たない）。
6. **京阪式**: ayutaz/mecari の京阪式は CC BY-SA 4.0 の重みを含むので、使う場合はライセンスを別途確認する。
7. **リアルタイム推論**: Mecari の初期化（0.4〜1.0 s、WebGL ではフレーム停止）は起動時に 1 回だけ行う。

## 付録: 再現手順

```bash
S=/private/tmp/claude-1518468357/s/561026675884/scratchpad/mecari
mkdir -p $S/models/models-20261212 $S/pysrc
cp /Users/s19447/Desktop/pymecari/.cache/models/models-20261212/*.xz $S/models/models-20261212/
rsync -a --exclude __pycache__ /Users/s19447/Desktop/pymecari/src/pymecari $S/pysrc/
cd $S && uv venv -p 3.12 .venv && uv pip install -p .venv pyopenjtalk sentencepiece protobuf
PYMECARI_CACHE_DIR=$S PYMECARI_OFFLINE=1 PYTHONPATH=$S/pysrc .venv/bin/python run_eval.py $S/out.json
.venv/bin/python -I tok_probe.py <HF キャッシュの tokenizer/tokenizer.model> $S/out.json
```
