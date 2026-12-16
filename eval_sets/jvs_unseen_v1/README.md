# jvs_unseen_v1: 未学習話者の参照音声セット（JVS）

## 目的

ゼロショット話者再現（参照音声から声を写す）を、学習に使っていない話者で評価するための参照音声の一覧。
男女同数の話者について、参照長 short / mid / long を 1 本ずつ固定で選ぶ。
これにより、話者類似度や CER を「参照の長さ」「性別」の別に比べられる。

このディレクトリに置くのは、選択規則とマニフェスト（JSON）だけ。**JVS の音声は置かない**（再配布不可）。

## JVS の取得と利用規約

1. 公式配布ページ <https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus> から
   `jvs_ver1.zip`（約 3.5 GB、Google Drive）を各自で取得する。
2. 規約の要点（2026-12 時点の配布ページによる。利用前に同梱の README / LICENCE で再確認する）:
   - 音声: 学術研究、非商用研究（企業内の研究を含む）、個人利用に使ってよい。商用利用は配布元（東大 TLO）に問い合わせる。
   - **再配布は不可**（ウェブページやブログに約 10 ファイル程度を載せる例外だけがある）。
     リポジトリ・モデルカード・評価結果の添付などに JVS の音声やその劣化版を含めない。
   - テキスト: JSUT コーパス由来（parallel100 = 声優統計コーパスの VOICEACTRESS100 文）。JSUT は「CC-BY-SA 4.0 等。詳細は LICENCE」と案内している。
   - タグ（性別・F0 範囲など）: CC BY-SA 4.0。
   - 論文や記事で使うときは Takamichi et al., "JVS corpus: free Japanese multi-speaker voice corpus", arXiv:1908.06248 (2019) を引用する。
3. 置き場所: リポジトリの `data/` は `.gitignore` 済み。次の形に展開する。

   ```
   data/raw/jvs/jvs_ver1/gender_f0range.txt
   data/raw/jvs/jvs_ver1/jvs001/parallel100/transcripts_utf8.txt
   data/raw/jvs/jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav
   ...
   ```

   `--jvs-root` には `jvs_ver1/` を渡す。1 つ上（`data/raw/jvs/`）を渡しても、`gender_f0range.txt` を持つ子ディレクトリを見つける。

## 生成

```bash
.venv/bin/python eval_sets/jvs_unseen_v1/build.py --jvs-root data/raw/jvs/jvs_ver1
# 出力: eval_sets/jvs_unseen_v1/jvs_unseen_v1.json
```

オプション: `--speakers-per-gender`（既定 10）、`--clips-per-bucket`（既定 1）、`--seed`（既定 20261216）、
`--exclude-speaker jvsNNN`（何度でも指定可）、`--no-text`（テキストを入れない）、`--out`。
選択の中身は `hojo_jp/eval/sets/jvs.py` にあり、`build.py` はそれを呼ぶだけ。

**手元に JVS が無いので、JSON はまだ生成していない。** 選択規則は、偽の JVS ツリーを使ったテスト
（`tests/eval/test_sets_jvs.py`）で確かめてある。初回の生成時に、出力された `content_sha256` を
このファイルに書き足し、以後は `load_reference_set(..., expected_sha256=...)` で固定する。

### マニフェストに入るもの

| フィールド | 値 |
|---|---|
| `id` | `jvs001-VOICEACTRESS100_001`（話者-発話） |
| `path` | `jvs_ver1/` からの相対パス（例 `jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav`） |
| `audio_sha256` | 音声ファイルのバイト列の SHA-256（手元の JVS が配布物と同じかを確かめる） |
| `text` | `transcripts_utf8.txt` の発話テキスト（`--no-text` で外せる） |
| `duration_s` / `duration_bucket` | wav ヘッダの `frames / samplerate`、およびそのバケット |
| `quality` / `source` | `studio` / `jvs_ver1` |
| `meta` | `utterance_id`、`subset`、`sample_rate`、`f0_range_hz` |

セット全体の `meta` には、seed、選択規則、バケット境界、選ばれた話者、飛ばした話者とその理由（足りないバケット）を入れる。

テキストの扱い: マニフェストに含めるのは parallel100 の文で、1 話者あたり 3 文、計 60 文程度。
テキストは CC-BY-SA 4.0 等の表示・継承の条件に従うものとして、出典（JVS / JSUT / 声優統計コーパス）をこの README と
マニフェストの `license` に書いたうえで、リポジトリに置いてよいと判断した。
同梱の LICENCE を確かめて再配布できないと分かった場合は、`--no-text` で生成するか、`--out` でリポジトリの外に出す。

## 選択規則（決定的）

1. **話者**: `gender_f0range.txt` の性別ごとに、`sha256(f"{seed}:{speaker}")`（16 進文字列）の昇順に並べる。
   この順に見ていき、条件（3）を満たす話者を `speakers_per_gender` 人ずつ取る。
   Python の `random` やファイルシステムの列挙順には依存しない。
2. **長さのバケット**（ちょうど 3.0 s と 6.0 s は **mid** に入る）:
   - `short`: d < 3.0 s
   - `mid`: 3.0 s ≤ d ≤ 6.0 s
   - `long`: d > 6.0 s
3. **バケットが欠ける話者**: wav と書き起こしの両方がある parallel100 の発話を対象とする（JVS には欠けたファイルがある）。
   このうえで、いずれかのバケットが `clips_per_bucket` 本に満たない話者は使わず、順位が次の話者に繰り上げる。
   飛ばした話者は `meta.skipped_speakers` に `{話者: [足りないバケット]}` の形で残す。
   適格な話者が足りなければ `ValueError` を出す（件数を黙って減らさない）。
4. **発話**: バケットごとに `sha256(f"{seed}:{speaker}:{utterance_id}")` の昇順に並べ、先頭から `clips_per_bucket` 本を取る。
5. **並び**: 話者 ID 順、その中で short → mid → long の順。

**期待する件数**: 女性 10 名 + 男性 10 名、各 3 本で **60 本**（女性 30・男性 30、short/mid/long 各 20）。

## 録音品質の幅を出すための追加案

- **studio**: このセット（JVS）。
- **crowd**: Common Voice ja は CC0 なので、音声の再配布も含めて扱いやすい。
  `source="common_voice_ja"`、`quality="crowd"` とし、clip id（例 `common_voice_ja_12345678`）と
  データセットのバージョンを `meta` に入れて指定する。選択規則は同じ形（話者 = client_id のハッシュ順、長さのバケット）で別のセットにする。
- **degraded**: `hojo_jp/eval/sets/degrade.py` で studio の clip から決定的に作る。
  - プリセット: `noise_snr20` / `noise_snr10` / `noise_snr5`（白色ガウスノイズ。実測 SNR が指定値に一致する）、
    `telephone`（300–3400 Hz の帯域制限と 8 kHz への往復）、`telephone_noise_snr15`、`clipping`（ピークの 25% でクリップ）。
  - `degraded_clip(clip, preset, seed=...)` は `quality="degraded"`、id に `--{preset}-s{seed}` を付けた新しい clip を作る。
    `meta.degrade` には、preset、seed、手順、元 clip の id、path、audio_sha256、quality が入る。
  - `materialize_degraded(clip, preset, seed=..., src_root=..., dst_root=...)` は、元音声の SHA-256 を照合する。
    そのうえで劣化させ、16-bit PCM WAV で書き出し、書いたファイルの `audio_sha256` を埋めた clip を返す。
    同じ seed なら同じバイト列になる。
  - JVS から作った劣化音声も JVS の派生物なので、**再配布しない**（`data/` 以下に書く）。

## 未解決点

- **JVS が学習データに入っていないかは不明**。Hojo-TTS-Light V2 の事前学習データの内訳が公開されていないため、JVS が「未学習」かどうかを確かめられない。
  入っていると分かった場合は、このセットを「既学習話者」として扱うか、別のコーパスに差し替える必要がある。
  一部の話者だけが入っていると分かった場合は、`--exclude-speaker` で外して作り直す。
  日本語の追加学習（hojo_jp）で JVS を使う場合は、選ばれた 20 名を学習から外す。
- JSON はまだ生成していない（手元に JVS が無い）。初回の生成時に `content_sha256` を記録する。
- テキストのライセンス: VOICEACTRESS100 文の元である声優統計コーパスの条件を、同梱の LICENCE で確かめていない。
- 欠けているファイルがある話者が、実物で何人「飛ばされる」かは、実物で生成するまで分からない（`meta.skipped_speakers` で確認する）。
