# 技術的な意思決定の記録（ADR）

新しい決定は末尾に足す。覆したときは元の項目を消さず、「状態」を「置き換え（ADR-xxx）」にする。

| ID | 日付 | 決定 | 状態 |
|---|---|---|---|
| ADR-001 | 2026-12-16 | VAE latent は Hojo の VAE で作り直す。CuteTTS-jp の話者埋め込みと manifest は再利用する | 採用 |
| ADR-002 | 2026-12-16 | 初期の入力表現は D 案（Mecari の発音片仮名＋アクセント記号）。A・C と比べる | 採用（実験で見直す） |
| ADR-003 | 2026-12-16 | 欠けている仮名 43 字を SentencePiece に直接追記して語彙を 16428 にする | 採用 |
| ADR-004 | 2026-12-16 | 学習対象のパラメータは fp32 で持つ（bf16 のまま AdamW で更新しない） | 採用 |
| ADR-005 | 2026-12-16 | GPU は RTX 4090 を既定とし、終了時は destroy、チェックポイントは HF private repo へ退避 | 採用 |
| ADR-006 | 2026-12-16 | gol・moe・Reazon の音声、latent、話者 ID と声の対応は公開しない | 採用 |
| ADR-007 | 2026-12-16 | 蒸留版 DiT の学習方法 | **未決**（学習 1 step の検証結果を待つ） |

---

## ADR-001 VAE latent の作り直しと部分的な再利用

- 根拠: [research/vae-compatibility.md](../research/vae-compatibility.md)。Speaker Encoder は CuteTTS と SHA256 が一致し、実音声の cos は 1.0000。Audio VAE は形状とキー名が同じだが、幅が違う別物（encoder 82.1M→42.6M、同一テンソル 0、latent の cos 0.74〜0.79）。CuteTTS の latent を Hojo の decoder で復号すると、こもった音になり speaker cos が 0.60〜0.80 に落ちる。
- 決定: cutetts-ja-latents の `speaker-v2` と `manifests-v2/all_clustered.jsonl` は再利用する。latent は元の gol 音声から Hojo の VAE で作り直す（CuteTTS-jp の実績で約 9 時間・$2.8）。出力形式は shard-v1（`.bin` float16 連結＋`.idx`）に揃える。
- 代案: CuteTTS decoder で復号して Hojo encoder で再 encode（直接 encode との cos 0.96、speaker cos 0.892）。元音声が取れないときだけ使う。

## ADR-002 初期の入力表現

- 根拠: [research/mecari-frontend.md](../research/mecari-frontend.md)、[research/cutetts-jp-review.md](../research/cutetts-jp-review.md)、[research/pocket-tts-ja-review.md](../research/pocket-tts-ja-review.md)。tokenizer の漢字カバー率は JIS 第1水準で 66%、しかも中国語の読みで学習されている。漢字のまま入れるなら 1.5k 時間級と数十万 step が要る見込み。CuteTTS-jp でも片仮名化で読み誤りが大きく減った。
- 決定: Mecari（`prons_pitch`）で解析し、D 案（例「キョ'ーワ/イ'ー/テ'ンキデスネ」）を既定にする。解析結果を JSONL で保存し、表記は `render(analysis, style)` で作るので、A〜F を後から比べられる。
- 学習と推論の表記の食い違い（CuteTTS-jp R-045/R-062）を防ぐため、frontend 識別子をデータのメタに保存し、推論時に照合する。

## ADR-003 Tokenizer の拡張

- 根拠: [research/checkpoint-and-tokenizer.md](../research/checkpoint-and-tokenizer.md)、[architecture/tokenizer.md](../architecture/tokenizer.md)。語彙 16385 に片仮名 24 字・平仮名 19 字が無く、1 字が UTF-8 の 3 バイトに分解されていた。
- 決定: HF の `add_tokens` は既存の分割を崩す（`'` が `▁'` になる）ので使わず、SentencePiece モデルに直接追記する。新しい行は近い仮名の行で初期化する（`related`）。`config.json` の `extended_vocab_size` を 16428 にする。embedding は ONNX に含まれないので ONNX の作り直しは不要。

## ADR-004 精度設定

- 根拠: CuteTTS-jp R-020（bf16 のまま AdamW で更新し backbone の 91% が動かず、19 回の学習が無効）。Hojo も LM が bf16、音響部が fp32 で同じ条件。
- 決定: 学習対象は fp32 master で持ち、autocast は任意。モジュール別の更新割合を毎ログで確かめ、学習対象なのに動いていなければ止める。書き出し時に元の dtype に戻す。

## ADR-005 GPU と退避先

- 根拠: [vastai/vastai-survey.md](../vastai/vastai-survey.md)。4090 の中央値 $0.47/h、DLPerf/$ が良い。stop してもディスク課金が続く。volume はマシン固定。
- 決定: 4090 を既定、評価の生成は 3090 でも可。終了は destroy。チェックポイントは HF private repo。操作は label `hojo-v2-` のインスタンスだけ（アカウントを他プロジェクトと共用している可能性があるため）。

## ADR-006 データの公開範囲

- 根拠: [datasets/dataset-survey.md](../datasets/dataset-survey.md)、CuteTTS-jp の判断（D-014 ほか）。
- 決定: gol・moe・Reazon の音声、復元できる latent、話者 ID と声の対応は一般公開しない。学習済みモデルの公開は別途利用者に確認する（gol が VisualNovel_Dataset 由来なら、元の条件「GPL-3、商用禁止、学習モデルのオープンソース化」を確認する必要がある）。
