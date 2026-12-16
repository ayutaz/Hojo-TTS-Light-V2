# jsut_basic5000

JSUT basic5000（女性話者 1 名、5000 文）の文に、jsut-label の**人手で確認された読み（かな）**を付けた評価セットを作る取得スクリプトです。実装は `hojo_jp/eval/sets/jsut.py`、このディレクトリの `fetch.py` は実行の入口です。

## 目的

- 読みの正解が人手で確かめられた文で、Kana-CER（`EvalItem.reading`）を測る。変換器（pyopenjtalk など）の読み誤りが参照側に入らない。
- `target_audio` に JSUT の実録音を指すので、ASR の下限（録音そのものの CER）や F0・長さの参照にも使える。

## テキストをこのリポジトリに置かない理由

basic5000 の文とかなは、次のライセンスで配布されています（jsut-label `LICENCE.txt`）。

- jsut-label: 「CC-BY-SA 4.0 など」。basic5000 の文の出典は Wikipedia（CC-BY-SA 3.0）、田中コーパス（CC-BY 2.0）、JSUT（CC-BY-SA 4.0）。jsut-label が文を修正し、発音情報を加えたもの。
- JSUT の音声（このセットは参照するだけで含まない）: 東京大学 猿渡研究室。学術機関での研究、非商用目的の研究（営利団体での研究を含む）、個人での利用に限る。再配布は不可。商用利用は作成者または東大 TLO に問い合わせる。引用: Sonobe, Takamichi, Saruwatari, "JSUT corpus", arXiv:1711.00354 (2017)。

このリポジトリは Apache-2.0 で、CC-BY-SA（継承あり）の文を混ぜると条件が揃わなくなります。そのため、文とかなは利用者が実行時に取得し、git の管理外の `data/` に書き出します。生成される JSON の `license` 欄に、上の表記が入ります。

## 取得コマンド

```sh
# 全 5000 文 → data/eval/jsut_basic5000.json
.venv/bin/python eval_sets/jsut_basic5000/fetch.py

# 一部だけ: seed を固定した無作為の 200 文（id の順に並ぶ）
.venv/bin/python eval_sets/jsut_basic5000/fetch.py --limit 200 --seed 0 \
    --out data/eval/jsut_basic5000_200.json

# --seed を付けないと先頭の N 文。ネットワークを使わず、手元のファイルから作る場合
.venv/bin/python eval_sets/jsut_basic5000/fetch.py --input path/to/basic5000.yaml
```

- 取得元: `https://raw.githubusercontent.com/sarulab-speech/jsut-label/1978271ca6212e1ea742da8f149160f5679e8971/text_kana/basic5000.yaml`
  - コミット `1978271c…` は CHANGELOG の v0.0.4（2021-09-02、`master` の最新）。
- 期待する sha256: `9879f4157f057630e095d6397a10ecbd7b459231b5eb009b7f64a4e7c8caef70`（4,263,120 バイト）。一致しなければ `ChecksumError` で止まり、出力は書き出しません。`--input` で渡したファイルも同じ値で検証します。
- キャッシュ: `data/cache/jsut-label/<commit>/basic5000.yaml`。検証に通ればキャッシュを使い、通らなければ取り直します。`--no-cache` を付けると、常にダウンロードし、コピーを残しません。
- 出力先: 既定は `data/eval/jsut_basic5000.json`（`.gitignore` の `/data/`）。JSON は `save_eval_set` で書くので、`load_eval_set` が `content_sha256` を検証します。
- 音声は含みません。JSUT ver1.1 を各自で取得し、データのルートの下に `jsut_ver1.1/basic5000/wav/BASIC5000_0001.wav` が来るように置いてください。

## 期待する結果

- 件数: 5000（`BASIC5000_0001`〜`BASIC5000_5000`）。`--limit` を付けずに 5000 件にならなければ、警告を出します。
- カテゴリ: normal 4747 / number 253。
- 全件の `content_sha256`: `199cfae2ecf4e34928dd8f5c7cafe0b4ed49c1527b86a25cf9e10379969c5ff8`。
- `--limit 200 --seed 0` の場合: 200 件（normal 188 / number 12）、`981855fa6e0b080c759b69e4a3c376fb928f89f9df02f936e6e011ff9d21feff`。

## jsut-label の各フィールドと、EvalItem への対応

| フィールド | 意味（jsut-label `text_kana/README.md`） | 使い方 |
| --- | --- | --- |
| `text_level0` | JSUT の文の文法の誤りを直したもの | 使わない |
| `kana_level0` | `text_level0` に対応するひらがな | 使わない |
| `text_level1` | JSUT の元の文（`transcript_utf8.txt`） | `text_level2` と違うとき（142 文）`meta.jsut_transcript` に残す |
| `text_level2` | 話者が実際に読んだ文 | **`text`** |
| `kana_level2` | `text_level2` に対する正しいひらがな | 正規化して **`reading`** |
| `kana_level3` | 話者が実際に発音したひらがな（「、」はポーズ） | 正規化した結果が `reading` と違うとき（91 文）`meta.kana_level3` に残す |
| `phone_level3` | `kana_level2` から作った音素列 | 使わない |
| `comment` | 注記（2 文だけにある） | `meta.comment` に残す |

`text` を `text_level2` にしたのは、録音（`target_audio`）と文と読みの三つを揃えるためです。JSUT の元の文（`text_level1`）とは 142 文で違います。

その他の項目: `id` は発話 id（`BASIC5000_0001`）、`subset` は `basic5000`、`speaker` は `jsut`、`source` は `jsut_ver1.1/basic5000 + jsut-label`、`target_audio` は `jsut_ver1.1/basic5000/wav/<id>.wav`。セットの `meta` には、取得元の URL・リポジトリ・コミット・ファイルの sha256・全件数・選び方（limit / seed）を入れます。

## かなの正規化規則（`normalize_jsut_kana`）

jsut-label のかなは、表記形ではなく**発音形のひらがな**です。助詞の「は」「へ」は「わ」「え」、長音は「ー」（きょーわ）、「を」は「を」、ヴは「ゔ」と書かれています。ひらがなと「ー」以外の文字は「、」（ポーズ）、「？」（疑問）、半角スペース 1 つだけです。アクセント記号は含みません（アクセント記号は `e2e_symbol/` にありますが、使っていません）。

プロジェクト共通の reading の表記（Kana-CER が使う `hojo_jp.eval.textnorm.normalize_kana` と同じ規則）に、次のように揃えます。

1. NFKC で正規化し、ひらがなをカタカナにする（ゔ → ヴ）。
2. 句読点・記号・空白（「、」「？」など）を消す。「ー」は残す。
3. 書き換えはしない。jsut-label のかなは、すでに発音どおりになっている。ヲとヴもそのまま残す（pyopenjtalk の `g2p(kana=True)` もヲ・ヴと書く）。
   - `hojo_jp/text/kana.py` の `normalize_kana`（ヲ → オ、ヴ → バ行）はフロントエンド用で、ここでは使わない。
4. カタカナと「ー」以外が残るか、空になったときは `ValueError` にする（形式が変わったことに気づくため）。

例: `きょーわ、とーきょーですか？` → `キョーワトーキョーデスカ`、`ゔぁいおりん` → `ヴァイオリン`。規則は `tests/eval/test_sets_jsut.py` で固定しています。

## カテゴリの判断

`text` に算用数字（半角 `0-9` か全角 `０-９`）を含む文を `number`（253 文）、それ以外を `normal` にしました。数字の読み（「１週間」→いっしゅーかん）は TTS が誤りやすく、カテゴリ別の CER で分けて見たいためです。漢数字は数えません（「一緒」「万一」のように普通の語に多く、機械的に判定すると誤りが多いため）。

## YAML の読み方

PyYAML は `.venv` にありますが、transformers などから入る間接依存で、プロジェクトの依存としては宣言されていません。そこで、このファイルの形式（字下げなしの `id:` の行と、2 字下げの `field: 値` の行だけで、引用符なし）に限った小さなパーサを自前で持っています。それ以外の書き方は `ValueError` にします。実ファイルで `yaml.safe_load` と結果が完全に一致することを確かめ、フィクスチャでも同じことをテストしています。

## 未解決点

- jsut-label にはタグもリリースもないため、`master` のコミットで固定しています。上流が更新されても、このスクリプトは古いコミットを取り続けます。更新に追随するときは、コミットと sha256 の定数を一緒に変えてください。
- `target_audio` が実在するか（JSUT ver1.1 の配置）や、音声ファイルの sha256 は検証していません。
- `kana_level3`（実際の発音）が `kana_level2` と違う 91 文では、録音が `reading` と一致しません。ASR の下限を測るときに、これらを除くか `meta.kana_level3` を参照側に使うかは決めていません。
- JSUT 本体のライセンス表記は、配布サイト（https://sites.google.com/site/shinnosuketakamichi/publication/jsut ）の Terms of use の要約です。JSUT の zip に入っている LICENCE ファイルの原文とは照合していません。
