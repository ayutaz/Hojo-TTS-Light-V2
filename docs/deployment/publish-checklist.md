# モデル公開の前に決めること・確かめること

- 作成: 2026-12-17、更新: 2026-12-18（利用者の決定と [license-review.md](license-review.md) の結論を反映）
- 対象: **NJ4（`nj4_stop_step15000`）** の HF への公開。J4（`j4_stop_step15000`）は JSUT を含むので公開しない（2026-12-18 利用者の決定）。
- HF に置くファイル: [hf/](hf/)（`README.md` がモデルカード、`LICENSE.md`・`LICENSE-APACHE-2.0.txt`・`NOTICE.md`）。評価の数値は NJ4 の評価で埋めた（EXP-014）。J4 の下書きは [model-card-draft.md](model-card-draft.md)。
- 公開（HF への upload、リポジトリの public 化）は、この一覧を全部埋めて**利用者の承認を得てから**行う（AGENTS.md「確認が要る操作」）。

## 1. ライセンス

| # | 項目 | 結論（2026-12-18） | 残ること |
|---|---|---|---|
| 1-1 | 上流の重みのライセンス | **Apache 2.0 として再配布・改変してよい（表記上）。** HF の `license: apache-2.0` は最初の版から一貫している。GitHub の README の License 節は `TODO` のまま（license-review.md 1 章） | 公開の直前に、上流の HF・GitHub の表記をもう一度見る。使った revision `5a9774bb…` をカードに書いた |
| 1-2 | 上流の NOTICE・帰属 | 上流に NOTICE は無いので、§4(d) の引き継ぎは要らない。§4(a)・(b) のため、Apache 2.0 の全文（[hf/LICENSE-APACHE-2.0.txt](hf/LICENSE-APACHE-2.0.txt)）を同梱し、改変を [hf/NOTICE.md](hf/NOTICE.md) とカードの冒頭に書いた | — |
| 1-3 | このモデルのライセンス | **2026-12-19 に変更: Apache License 2.0（商用利用可）・gate なし**（末尾の追記）。当初は非商用の独自の条件（`LICENSE.md`、削除済み）で公開した | — |
| 1-4 | 上流の学習データの条件 | 上流は Emilia（CC BY-NC）で学習しながら重みを Apache 2.0 としている。一次的には上流の責任で、こちらは上流の表記に従う。非商用で出すので、実害は小さい（license-review.md 1.3 節・12.3 節） | — |

## 2. 学習データの条件

| # | データ | 確かめること・結論（2026-12-18、license-review.md） |
|---|---|---|
| 2-1 | **gol（293 h、日本語の 4 割）** | ライセンスの記載が無い。元データとみられる VisualNovel_Dataset の「GPL-3・商用禁止・学習モデルのオープンソース化が必須」の表記が及ぶか。及ぶなら次を決める: ①モデルを非商用で出す、②学習コードを含めて公開する義務の範囲、③GPL-3 をモデルに付けるか。④gol を抜いて学び直した版を出すか（dataset-survey §8.2 の 2 系統案）<br>**結論:** 権利の根拠が無く、学習の根拠は著作権法 30 条の 4 だけ。旧 Galgame_Dataset の規約（商用禁止・モデル公開必須）が及ぶ場合に備え、**非商用で出し、重みとコードを公開する**（利用者が決めた 1-3 と 5-4 で満たす）。GPL-3 は付けない。gol の出どころ（VisualNovel_Dataset と旧 Galgame_Dataset のどちらか）は未確定。カードでは「日本のゲーム音声（gol-dataset）」と書き、作品名・話者は書かない |
| 2-2 | gol の成人向け発話 | `configs/data/p2_gol.yaml` には、moe のような成人向けの除外の設定が無い。gol には成人向けの発話が含まれうる。公開前にカードの記載で足りるか、除外して学び直すかを決める<br>**未決。** NJ 系も除外していない。カード（hf/README.md 4 節の 8、5.1 節）には「含まれうる」と書いた。これで足りるかを利用者が決める |
| 2-3 | moe-speech-plus | 元の litagin/moe-speech の規約（2024-01-25 以降、改変の有無を問わず再配布禁止）と、moe-speech-plus 自体の位置づけが衝突しないか。モデル公開は規約上「再配布とみなさない」が、識別名（uuid・キャラクター名）をカード・ファイルに書かないこと<br>**結論:** モデルの公開は規約が明文で認める（再配布とみなさない。クレジット不要）。カードに識別名は書いていない。moe-speech-plus と元の規約の再配布の禁止が衝突しないかは、データ側の問題として残る（litagin 氏の許諾の有無） |
| 2-4 | JSUT | **学習から除外（NJ 系）。** 利用者の決定（2026-12-18）により、公開するモデルは JSUT を学習に使わない。NJ1〜NJ4 は上流の公開重みから学び直し（`configs/train/nj*.yaml` の `exclude_sources: [jsut, …]`）、J 系の重みを引き継がない。評価文にも JSUT 由来の文は無い（license-review.md 11 章） |
| 2-5 | **Emilia-YODAS（EN・ZH）の gate の文言** | 文書が食い違っている。dataset-survey.md は「同意文は非商用の研究と教育に限る」、replay-en-zh.md（2026-12-17 の確認）は「その文言は無い。CC BY で使う」としている。HF の gate の現在の文言を読み、どちらが正しいかを記録する。非商用に限られるなら 1-3 に響く<br>**結論: replay-en-zh.md が正しい。** 同意文は「Emilia-YODAS は CC BY」で、非商用の限定は YODAS でない Emilia（CC BY-NC）にだけかかる。このモデルは Emilia-YODAS だけを使った。dataset-survey.md §7.1・§8.4 の誤りは直した（license-review.md 4 章） |
| 2-6 | JA_Emilia_Yodas_266h | CC BY 4.0 の帰属表示の書式。元の YouTube 動画（YODAS）への帰属の連鎖をどう書くか<br>**結論:** CC BY 4.0。「JA_Emilia_Yodas_266h（MrDragonFox）← Emilia-YODAS（Amphion）← YODAS（espnet）」と書いた（hf/NOTICE.md）。NC の時刻データは使っていない。ElevenLabs Scribe の出力の利用条件は未確認 |
| 2-7 | Common Voice ja | 取得はミラー（fsicoli）経由。CC0 だが話者の再識別は禁止。カードの記載で足りるか<br>**結論:** CC0 で制約なし。再識別の禁止は、カードと LICENSE.md の禁止事項に入れた。ミラーと公式 v17 の同一性は未確認 |
| 2-8 | LibriTTS-R・AISHELL-3 | CC BY 4.0・Apache 2.0 の帰属表示の書式<br>**結論:** 論文の引用とライセンスを hf/NOTICE.md とカード 8 節に書いた |
| 2-9 | 評価の参照（つくよみちゃんコーパス） | 評価に使ったこと・カードに名前を書くことが利用条件に合うか。デモ音声に使うなら、合成音声の公開が許されるか<br>**結論:** 評価の参照に 1 発話を使っただけで、声を外に出していないので制限なし（配布元の区分 ①）。名前はクレジットの書式で添えた。**デモ音声には使わない**（使うなら配布元に問い合わせる） |
| 2-10 | FLEURS | CC BY 4.0。評価に使ったことの帰属表示<br>**結論:** 学習には使っていない。カード 8 節と hf/NOTICE.md で引用した |

## 3. 上げないものの確認

| # | 確かめること | 方法 |
|---|---|---|
| 3-1 | 学習データの音声（gol・moe・Reazon・JSUT ほか）を含めない | 上げるファイルの一覧（4 章）以外を上げない。`*.wav`・`*.flac`・`*.mp3` が無いことを確かめる |
| 3-2 | 復元できる latent（VAE の mu）・話者埋め込み・manifest を含めない | 同上。`latents/`・`speaker/`・`manifest/` が無いこと |
| 3-3 | 話者 ID と声の対応、gol・moe の識別名を含めない | カードと `hojo_jp_export.json` に話者・キャラクターの名前や ID が無いこと |
| 3-4 | 非公開の評価データを含めない | 評価結果のディレクトリ（FLEURS・gol の文と声）、評価に使った音声を上げない |
| 3-5 | 学習の checkpoint を上げない | `step-*.pt` は optimizer・乱数の状態を持つ。上げるのは書き出したパッケージだけ |
| 3-6 | 秘密情報を含めない | `.env`・トークン・鍵が無いこと。カード・JSON に個人の名前・メールアドレス・アカウント名が無いこと |
| 3-7 | **書き出しの中の HF のキャッシュ** | `j4_stop_step15000/.cache/huggingface/` がある（ダウンロードの lock と metadata）。上げない |
| 3-8 | `hojo_jp_export.json` の中身 | `base.path`・`extra.state` に作業機のパス（`/workspace/...`）、`files` に `.cache/` のエントリーがある。`training.git_commit` が `null`。そのまま上げるか、整えてから上げるか（書き直すなら `files` の sha256 も作り直す） |

## 4. 上げるファイル（NJ4 の書き出し `nj4_stop_step15000/`。表の大きさは J4 で測った値）

| ファイル | 大きさ | 案 | 確かめること |
|---|---:|---|---|
| `README.md` | 6 KB | **差し替える**（今は上流のカードのコピー） | [hf/README.md](hf/README.md) で置き換える（`--card`）。`{{` の印を全部埋めてから |
| `LICENSE.md`、`LICENSE-APACHE-2.0.txt`、`NOTICE.md` | — | **足す**（`--extra`） | [hf/](hf/) のものをそのまま |
| `config.json` | 4.5 KB | 上げる | 上流から引き継いだ `variant: distill`、`export.publisher: hojoai`、`export.source: HojoAI Guidance-Step`、`inference_defaults.cfg_strength: 2.0` を残すか。公式の配布物と誤解されないか。書き換えると上流のローダで読めるかの確認が要る |
| `export_meta.json` | 342 B | 上げる | `publisher: hojoai`、`model: Hojo-TTS-Light-V2` を残すか（同上） |
| `hojo_jp_export.json` | 12 KB | 3-8 を決めてから | 由来の記録として有用。パスとキャッシュのエントリーを整える |
| `tokenizer/`（5 ファイル） | 480 KB | 上げる | 仮名 43 字の追加の記録（`hojo_jp_tokenizer_extension.json`）を含む |
| `cuda/llm/`（`model.safetensors`・`online_adapters.safetensors`） | 約 174 MB | 上げる | 学習した重み |
| `cuda/dit/model.safetensors` | 約 294 MB | 上げる | 学習した重み |
| `cuda/audio_vae/`、`cuda/speaker_encoder/` | 約 367 MB | 上げる | 上流と同じ凍結した重み。上流の再配布の条件（1-1）に従う |
| `cuda/locenc/model.safetensors` | 約 124 MB | 要確認 | V2 の推論経路では使わない（export.md）。上流のローダが無いと読めないかを確かめ、要らなければ外す |
| `onnx/`（11 ファイル） | 約 1.4 GB | 上げる（CPU で使うなら） | J4 の重みから作り直した ONNX。CPU の経路（`onnx/infer.py`）で 1 文合成できることを確かめてから上げる |
| `.gitattributes` | 1.5 KB | 上げる | LFS の対象（`*.safetensors`・`*.onnx`）が入っていること |
| `.cache/` | — | **上げない** | 3-7 |

- デモ音声を付けるかを決める。付けるなら、合成の公開が許される参照（利用者自身の声、または利用条件が明確な声）を使い、gol・moe・JSUT の声を参照にしない。
- アップロードの前に、上げる予定のディレクトリを別に作り、そこから `onnx/infer.py` と `infer.py` で 1 文ずつ合成できることを確かめる。

## 5. 名前とリポジトリ

| # | 決めること | 決定（2026-12-18、利用者） |
|---|---|---|
| 5-1 | モデル名 | **Hojo-TTS-Light-V2-ja。** カードの冒頭に「HojoAI の公式の配布物ではない」「上流の重みを改変した」と書いた |
| 5-2 | HF のリポジトリ名と公開範囲 | **ayousanz/Hojo-TTS-Light-V2-ja**（個人アカウント）。**public**。最初に private で上げて中身を確かめてから public にするかは、上げる手順で決める |
| 5-3 | gated にするか | **gated（自動承認）。** 同意の文言と入力欄（非商用・同意の無い声の複製をしない・学習データの話者や声優を特定しない・合成の明示・LICENSE.md）はカードの front matter（`extra_gated_*`）に書いた。gate そのものは HF の設定画面（または `update_repo_settings(gated="auto")`）で有効にする |
| 5-4 | 学習・推論のコードの公開先 | **GitHub の fork（ayutaz/Hojo-TTS-Light-V2、ブランチ `dev/japanese-adaptation`）に push して公開する。** Apache 2.0。カードの使い方の例は、上流の `infer.py`・`onnx/infer.py` の形と、fork の `hojo_jp`（`hojo_jp.eval.adapters`、`chunk_max_chars="auto"`）の形の両方を載せた |
| 5-5 | 最終にするモデル | **NJ4（`nj4_stop_step15000`）。** J4 と同じ手順で、JSUT を除いて学び直したもの。推論の推奨設定は EXP-013 のとおり（`chunk_max_chars: auto`、`stop_threshold` 0.3、未知の録音には `ref_denoise`） |

## 6. カードの数値の確認

- hf/README.md の NJ4 の数値は、NJ4 の評価がまだ無いので `{{NJ4_...}}` の印にした（2026-12-19 に埋め、印の一覧は消した）。`make_hf_upload.py` は印が残っていると失敗する。
- 「学習前」「VAE で再構成」「公開重み」の値は EXP-006・EXP-013 から写した。公開前に、もう一度元の表と照らす。
- 以下は J4 の下書き（model-card-draft.md）での注記。
- 下書きで「要確認」にした点:
  - FLEURS の J4 の値は `stop_threshold` 0.3。0.8 では止まらない失敗が 58.9% になるため、推奨は 0.3 に改めた（EXP-012）。
  - 速さは J1 の値。J4 で測り直すか。
  - 英中と FLEURS（雑音除去なし）の一部に信頼区間が無い。

## 7. 承認

- [ ] 1〜6 章を埋めた結果を利用者に示した
- [x] ライセンス（1-3）について、利用者が決めた（2026-12-18: 非商用に限る。license-review.md 12 章の案）
- [ ] gol の扱い（2-1）について、利用者が決めた（非商用で出すことで旧規約に備える、という結論を示した。出どころの記録は未）
- [ ] gol の成人向け発話（2-2）を、カードの記載で足りるとするか、利用者が決めた
- [x] JSUT（2-4）について、利用者が決めた（2026-12-18: 学習から除外し、NJ 系で学び直す）
- [ ] 上げるファイルの一覧（4 章）を利用者が確かめた
- [x] モデル名・リポジトリ名・公開範囲（5 章）を利用者が決めた（2026-12-18: ayousanz/Hojo-TTS-Light-V2-ja、public + gated（自動承認）、コードは fork に push）
- [x] NJ4 の評価の数値をカードに埋めた（2026-12-19。FLEURS は学習に入っていたので、未学習話者は Common Voice ja test に替えた。EXP-014）
- [x] 利用者から、公開の承認を得た（2026-12-18「公開をして」「終わったら公開をしてインスタンスも消してください」。2026-12-19 に公開済み、status.md と EXP-014 に記録）

## 8. 公開の記録

- 2026-12-19: `ayousanz/Hojo-TTS-Light-V2-ja` に NJ4（`nj4_stop_step15000`、学習 commit 4e197f7）を上げた。33 ファイル、約 2.4 GB。private で上げて HF の中身を staging と照合（一覧・大きさ・LFS の sha256 が一致）し、gated（auto）を有効にしてから public にした。
- 未決のまま残した項目: gol の出どころの記録（2-1）、gol の成人向け発話の扱い（2-2。カードには「含まれうる」と記載）。
- 2026-12-19: 利用者の指示で、モデルカードを簡潔にした（概要・使い方・推奨設定・評価・学習データ・制限・禁止事項）。詳しい評価は EXP-014 へのリンクにした。

## 追記（ライセンスの変更）

- 2026-12-19: 利用者の判断で、gol と MoeSpeech の扱い（license-review.md 2・3 章）は問題ないとし、**モデル全体を Apache License 2.0（商用利用可）にし、gate も外した**。`LICENSE.md`（非商用の条件）は消した。カードの「利用上の注意」は、法的な拘束力の無いお願い。
- 残るリスク: 上流の README のライセンス節が未確定（TODO）であること、上流の学習データに非商用の Emilia が含まれること（license-review.md 1 章）。
