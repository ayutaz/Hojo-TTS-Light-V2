# 公開モデルのライセンスの確認（上流・学習データ・評価データ）

- 確認日: 2026-12-18（以下の出典はすべてこの日に読んだ）
- 対象: 公開を予定している NJ 系（NJ1 → NJ4。`configs/train/nj*.yaml`）。J1〜J4 と違い、学習に JSUT を使っていない（`exclude_sources: [jsut]`）。JVS も入っていない。
- 方法: HF の API（`/api/datasets/<repo>`・`/api/models/<repo>` の `cardData`・`gated`、コミットの履歴）と README の原文、GitHub の API（`gh api`）、配布元のページを読んだ。読み取りだけで、同意・投稿・アップロードはしていない。
- 関連: [publish-checklist.md](publish-checklist.md)（1 章・2 章）、[model-card-draft.md](model-card-draft.md)（5 節）
- **法的な判断ではない。** 表記の確認と、そこから引ける結論と、残るリスクをまとめたものである。

## 0. 結論の要約

| # | 対象 | 表記（原文） | モデルの公開 | 商用 | 帰属表示 |
|---|---|---|---|---|---|
| 1 | 上流の重み（HojoAI/Hojo-TTS-Light-V2） | HF: `license: apache-2.0`。GitHub: LICENSE は Apache 2.0、README の License 節は `TODO` | 可（Apache 2.0 の条件に従う） | 可（表記上） | LICENSE の同梱・変更の明示 |
| 2 | gol（midralab/gol-dataset） | **現在はライセンスの記載なし**。「Access approval is not a license」 | 不明 | **不可とみなす** | — |
| 3 | moe-speech-plus（MoeSpeech LICENSE） | 30 条の 4 の範囲に限る。モデルの公開は再配布とみなさない | 可（識別名を出さない） | 明文の区別なし | 不要（規約が明記） |
| 4 | Emilia-YODAS EN・ZH（gate あり） | 「the Emilia-YODAS dataset under the CC-BY license」 | 可 | **可（非商用の限定は無い）** | 要 |
| 5 | JA_Emilia_Yodas_266h | `cc-by-4.0` | 可 | 可 | 要 |
| 6 | Common Voice ja（fsicoli のミラー） | `cc0-1.0` | 可 | 可 | 不要（任意で引用） |
| 7 | LibriTTS-R | CC BY 4.0 | 可 | 可 | 要 |
| 8 | AISHELL-3 | Apache License v.2.0 | 可 | 可 | 要（引用・ライセンスの写し） |
| 9 | FLEURS（評価だけ） | CC BY 4.0 | — | — | 要（評価に使ったことの引用） |
| 10 | つくよみちゃんコーパス（評価の参照 1 発話だけ） | 独自の規約 | 学習していないので無関係 | — | 名前を出すならクレジットを添える |
| 11 | 評価文に JSUT 由来の文が無いか | — | **無い**（11 章） | — | — |

**ライセンス案（12 章）: 非商用に限る独自ライセンス（`license: other`）。** 学習した重みは CC BY-NC 4.0 相当の条件に声の悪用の禁止を足したものにし、上流から変えずに配る部分（VAE・話者エンコーダー）は Apache 2.0 のままとする。Apache 2.0 にできない主な理由は gol である。権利の根拠が無く、元データの規約が商用を禁じている可能性がある。

---

## 1. 上流 HojoAI/Hojo-TTS-Light-V2（publish-checklist 1-1・1-2・1-4）

### 1.1 HF のモデルカード

- 出典: https://huggingface.co/HojoAI/Hojo-TTS-Light-V2 （API: `/api/models/HojoAI/Hojo-TTS-Light-V2`。最新の revision は `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`、2026-12-16。学習で固定した `hojo_jp/train/model_builder.py` の `HF_REVISION` と同じ）
- 原文:
  - front matter: `license: apache-2.0`。最初のコミット（`3c485286e0e3`、2026-12-11）から今の版まで、5 版すべてで同じ。
  - 本文の HTML コメント: 「`Release edit: Add the public report URL and citation once confirmed. Set the Hub license metadata for the exact checkpoints being published.`」
  - 学習データ: 「`The report lists LEMAS, HiFiTTS-2, LibriTTS-R, and FLEURS-R for acoustic codec training, and Emilia, MLS, and LibriTTS-R for TTS training.`」
  - 使い方: 「`Use reference audio with the speaker's permission. Disclose synthetic speech where listeners might mistake it for a real recording.`」
- HF のリポジトリには、LICENSE・NOTICE のファイルが無い（ファイル一覧は README・config・`cuda/`・`onnx/`・`tokenizer/` だけ）。

### 1.2 GitHub（このリポジトリの upstream）

- 出典: https://github.com/HojoAI/Hojo-TTS-Light-V2 （`gh api repos/HojoAI/Hojo-TTS-Light-V2`。最終の push は 2026-12-15 の `80f43bd`）。この fork（`ayutaz/Hojo-TTS-Light-V2`）の親である。
- 原文:
  - GitHub が判定したライセンス: `Apache-2.0`（`LICENSE`）。この fork の `LICENSE` と差分なし。Apache License 2.0 の原文そのままで、著作権者の行は付録のひな形（`Copyright [yyyy] [name of copyright owner]`）のまま。
  - README: 「`## License` / `TODO`」。その上に HTML コメント「`Release edit: ... Confirm license coverage for this V2 code and its model weights and add the applicable license link(s).`」
  - README の「Prohibited use」: 「`Prohibited uses include, without limitation, voice impersonation or cloning without explicit and lawful consent; misinformation, disinformation, or deception ...`」
  - NOTICE のファイルは無い（ルートは `LICENSE, README.md, assets, download_model_from_hf.sh, infer.py, model, onnx, requirements.txt, utils`）。
- 参考: 上流のコードの借用元は、CuteTTS（OPPO-Mente-Lab/CuteTTS、Apache-2.0）と X-Codec-2.0（zhenye234/X-Codec-2.0、MIT）。どちらも GitHub の判定。旧版の HojoAI/Hojo-TTS-Light の README には「`This project is open-sourced under the Apache 2.0 License, which can be freely used for academic research, personal projects, and commercial secondary development.`」とある（V2 のものではない）。

### 1.3 結論

- **重みは Apache 2.0 として再配布・改変してよい（表記上）。** HF の `license: apache-2.0` は、最初の版から一貫している。
- ただし、上流は**まだ確定させていない**。HF・GitHub の両方に「チェックポイントごとにライセンスを確かめる」という編集用のコメントが残り、GitHub の License 節は `TODO` のままである。公開の直前に、もう一度確かめる。上流が後でライセンスを変えても、それまでに Apache 2.0 で受け取った版（revision `5a9774bb…`）の許諾は取り消されない。そのため、使った revision をカードに書いておく。
- **NOTICE の要否**: 上流に NOTICE のファイルが無いので、Apache 2.0 §4(d) の「NOTICE を引き継ぐ」義務は生じない。§4(a)（ライセンスの写しを渡す）と §4(b)（変更したファイルに変更の旨を目立つように書く）は要る。
  - 配布物に `LICENSE`（Apache 2.0 の全文）を入れる。
  - カードと `config.json`・`hojo_jp_export.json` などで「HojoAI の重みを継続学習で改変した」ことを示す。
  - 自前の `NOTICE` を置くのが分かりやすい（任意）。
- **1-4（上流の学習データ）**: 上流は Emilia（CC BY-NC）を TTS の学習に使ったと書きながら、重みを Apache 2.0 としている。この食い違いの責任は一次的には上流にあり、こちらは上流の表記に従う。ただし、「非商用のデータを含むモデル」と見られるリスクは、この派生物にも残る（12.3 節）。

---

## 2. gol（midralab/gol-dataset、293 h、日本語の約 4 割）（publish-checklist 2-1）

### 2.1 今のカード

- 出典: https://huggingface.co/datasets/midralab/gol-dataset （API の `gated: manual`、`cardData` に `license` が無い、タグにも無い。revision `3548e28b35705caf2b9b8abd8f5b791ed040cfed`、2026-09-22）
- gate の同意文（`extra_gated_prompt`）: **無い**（manual の承認だけ）。
- 原文: 「`the source card does not identify the included titles, rights holders, extraction procedure, or license. Access approval is not a license; maintainers must document the lawful use and redistribution basis before downstream use.`」
- 末尾: 「`Until then, do not infer authorization from the repository gate or from the existence of a download.`」

### 2.2 カードの履歴（API の commits）

| revision | 日付 | ライセンスの表記 |
|---|---|---|
| `7f8f288ce7`（initial commit） | 2025-08-17 | `license: cc-by-nc-sa-4.0` |
| `b99345c006` | 2025-08-19 | 本文の「`## License`」に「`CC BY-NC 4.0`」 |
| `a2fa6bd4d0`・`b7d1a35466` | 2025-08-19 | `license: other` |
| `d3d2d09334`〜`4b43743fbe` | 2025-08-19〜08-27 | 記載なし |
| `3548e28b35`（今） | 2026-09-22 | 記載なし。上の「Access approval is not a license」 |

- 全コミットの作者は `ayousanz`（このプロジェクトの調査に使っている HF アカウント。dataset-survey.md の冒頭）。gol は、利用者自身が midralab organization に上げたデータである。
- カードには、元データ（収録タイトル・権利者・取得の手順）が書かれていない。

### 2.3 元データとみられるもの

dataset-survey.md §7.3 は、gol を OOPPEENN/VisualNovel_Dataset の再パッケージと推測している（597 作品、10,588 h。gol は 597 ゲーム、10,654 h）。今回の確認:

- **OOPPEENN/56697375616C4E6F76656C5F44617461736574（VisualNovel_Dataset）**
  - 出典: https://huggingface.co/datasets/OOPPEENN/56697375616C4E6F76656C5F44617461736574 （`gated: auto`、`license: mit`、最終 2025-07-05）
  - 原文: 「`## Terms of Use` / `You are free to use it however you like.`」。最初のコミット（`162864283d`、2025-06-13）から `license: mit`、「你想怎么用就怎么用」（好きに使ってよい）。
  - **このリポジトリの履歴には、「GPL-3・商用禁止・学習モデルのオープンソース化」の表記は無い。**
- **その表記の出どころは、旧版の OOPPEENN/Galgame_Dataset。**
  - 旧版そのもの（`/api/datasets/OOPPEENN/Galgame_Dataset`）は 404 で、読めない。
  - その派生物の litagin/Galgame_Speech_ASR_16kHz（https://huggingface.co/datasets/litagin/Galgame_Speech_ASR_16kHz 、`license: gpl-3.0`）が、旧版の規約を引用している:
    - 「`You must comply with all the terms of the GNU General Public License v3.0!`」
    - 「`Commercial use is prohibited. This dataset and any model trained using this dataset cannot be used for any commercial purposes. If you wish to use it for commercial purposes, please obtain authorization from all the providers listed in the dataset (LOL).`」
    - 「`Models trained using this dataset must be open-sourced. Whether to cite this dataset in the README is left to the discretion of the user and is not mandatory.`」
- gol が新しい VisualNovel_Dataset（MIT）と旧い Galgame_Dataset（GPL-3＋商用禁止）のどちらから作られたかは、**確かめられなかった**。gol を上げた利用者なら分かるはずなので、記録しておくとよい。

### 2.4 結論

- **権利の根拠が無い。** 中身は市販ゲームの音声（権利はゲーム会社と実演家にある）。MIT でも GPL-3 でも、再配布した第三者は、音声の権利を持っていない。そのため、どちらの表記も、権利者からの許諾にはならない。学習の根拠になりうるのは、日本の著作権法 30 条の 4（情報解析）だけである。
- 元データの規約が及ぶとすれば、旧 Galgame_Dataset の「学習したモデルの商用禁止」と「モデルのオープンソース化」が効く。
  - 非商用で出し、重みを公開すれば、両方を満たす。
  - 「GPL-3 の全条項に従う」は、モデルの重みにどう当てはまるかがはっきりしない。また GPL-3 は追加の制限を禁じるので、「商用禁止」と組み合わせると、それ自体が矛盾している。GPL-3 をモデルに付けることは勧めない（12.2 節）。
- gol のカードの最初の 2 版は、上げた本人が NC（CC BY-NC-SA 4.0、CC BY-NC 4.0）を付けていた。これも非商用で扱う方向に沿う。
- 「データ・latent・特徴量を再配布しない」（AGENTS.md）は、そのまま守る。
- **残るリスク**: 特定の声優・キャラクターに似た声を出せる形で公開すると、権利者からの申し立てを受けうる。また、成人向けの発話を除いていない（publish-checklist 2-2）。

---

## 3. moe-speech-plus と litagin/moe-speech（217.6 h）（publish-checklist 2-3）

### 3.1 規約

- 出典:
  - https://huggingface.co/datasets/ayousanz/moe-speech-plus （`gated: manual`、`license: other`、`license_link: LICENSE.md`、最終 2026-10-24）
  - https://huggingface.co/datasets/litagin/moe-speech （同じ gate。最終 2026-04-17）
  - 規約: https://huggingface.co/spaces/litagin/moe-speech-license 。両リポジトリの `LICENSE.md` は同一（7,527 バイト）。
- gate の同意文（`extra_gated_prompt`、両方同じ）: 「`You agree to the terms of the [LICENSE](https://huggingface.co/spaces/litagin/moe-speech-license) when using this dataset.`」。用途の具体的な記述を求める欄がある。
- 規約の原文（日本語版が優先）:
  - 「**再配布**: このデータセットの全体または一部を公開すること（…）。ただし、このデータセットを用いて機械学習モデルを作成した場合、そのモデルを公開することは再配布とみなしません。」
  - 「このデータセット内のデータは、日本の著作権法（…）第三十条の四による利用のみが可能です（ただし、『当該著作物の種類及び用途並びに当該利用の態様に照らし著作権者の利益を不当に害する』ような利用は禁止されています）。」
  - 「このデータセットを利用することで得られた情報や機械学習モデルや成果物等については、（…）自由に公開・共有することができ、このデータセットを使用したことへの言及やクレジット表記は必要ありません。ただしこのデータセットへ言及する際には、（…）少数の識別名のみを使用しその特徴が再現されているような共有物については、使用した識別名を公開しないようにしてください。」
  - 禁止行為: 「このデータセットに含まれる音声データについて、その実際のキャラクター名や声優の名前や出典元を明らかにし公開すること」ほか。
  - 「このデータセットは、改変の有無に関わらず、再配布することはできません。」
- litagin/moe-speech の更新履歴: 「2024-01-25: **ライセンスのアップデート**（…）、**再配布を禁止**に変更」
- moe-speech-plus のカードは、元データとの関係を「MoeSpeechのデータセットに以下のデータ処理を行ったデータセット」と書くだけで、litagin 氏の許諾には触れていない。

### 3.2 結論

- **モデルの公開は、規約が明文で認めている。** 商用・非商用の区別は無い。クレジットも要らない（データの名前を書くのは任意）。
- 守ること:
  - カード・ファイル・`hojo_jp_export.json` に、uuid・キャラクター名・声優名・出典を書かない（publish-checklist 3-3）。
  - 音声・latent・話者埋め込みを公開しない。
- 「著作権者の利益を不当に害する利用」の禁止は、商用利用で問題になりやすい。非商用に限る案（12 章）と矛盾しない。
- **残るリスク（モデルの公開とは別）**: moe-speech-plus は、moe-speech の音声を HF に置いている。これが元の規約の「改変の有無に関わらず再配布禁止」（2024-01-25 以降）と衝突するかは、カードからは分からない。litagin 氏の許諾の有無を、利用者が確かめておくとよい。

---

## 4. Emilia-YODAS EN・ZH（Amphion/Emilia-Dataset）（publish-checklist 2-5）

### 4.1 gate の文言

- 出典: https://huggingface.co/datasets/Amphion/Emilia-Dataset （`gated: auto`、`license: cc-by-4.0`、最終 2025-02-28。API の `cardData.extra_gated_prompt`）
- 同意文の全文（要所）:
  > Terms of Access: The researcher has requested permission to use the Emilia dataset, the Emilia-Pipe preprocessing pipeline, and the Emilia-Yodas dataset. In exchange for such permission, the researcher hereby agrees to the following terms and conditions:
  > 1. The researcher shall use the Emilia dataset under the CC-BY-NC license and the Emilia-YODAS dataset under the CC-BY license.
  > 2. The authors make no representations or warranties regarding the datasets, (…)
  > 3. The researcher accepts full responsibility for their use of the datasets and shall defend and indemnify the authors of Emilia, Emilia-Pipe, and Emilia-Yodas, (…)
  > 4. The researcher may provide research associates and colleagues with access to the datasets, provided that they first agree to be bound by these terms and conditions.
  > 5. The authors reserve the right to terminate the researcher's access to the datasets at any time.
  > 6. If the researcher is employed by a for-profit, commercial entity, the researcher's employer shall also be bound by these terms and conditions, (…)
- 入力欄: Name・Email・Affiliation・Position・Supervisor/manager/director・同意のチェック。
- 本文の Notes: 「`Users are permitted to use Emilia dataset only for non-commercial purposes under the CC BY-NC-4.0 license.`」「`For data in Emilia-YODSA, we download the raw data from espnet/yodas2, and use the same license family: CC BY 4.0.`」

### 4.2 結論（食い違いの決着）

- **replay-en-zh.md（「非商用の研究と教育に限る」という文言は無い）が正しい。** dataset-survey.md の「同意文が『非商用の研究と教育』限定」（§7.1 の表の Emilia-YODAS/JA の行と、§8.4 の同意の項）は、今の文言に合わない。Emilia-YODAS は CC BY で使ってよく、非商用の限定は無い。
  - 非商用の限定が付くのは、YODAS でない Emilia（CC BY-NC）だけ。このモデルは Emilia（YODAS でない方）を使っていない（`configs/data/p4_emilia_yodas_*.yaml` の subset は `Emilia-YODAS/EN`・`Emilia-YODAS/ZH`）。
  - カードの最終更新は 2025-02-28 で、dataset-survey.md の調査（2026-12-16）より前である。調査の時点でも、文言は今と同じだったはずである。
- 同意文の 3（補償）と 6（雇用主も拘束される）は、商用を禁じるものではない。ただし、権利の申し立てがあれば、利用者が責任を負う。
- 帰属表示（CC BY 4.0）: Emilia の論文（He et al., SLT 2024、arXiv:2501.15907）と、元の YODAS（espnet/yodas2）を挙げる。
- **残るリスク**: espnet/yodas2 のカードには「`The original content was released under CC BY 3.0.`」「`We made sure that our dataset only consisted of videos with CC licenses during our downloading.`」とある。元の YouTube 動画の投稿者ごとの帰属表示は、事実上できない。データセットへのリンクで代える（CC BY は「合理的な方法」での表示を認めている）。

---

## 5. JA_Emilia_Yodas_266h（MrDragonFox、178.5 h）（publish-checklist 2-6）

- 出典: https://huggingface.co/datasets/MrDragonFox/JA_Emilia_Yodas_266h （`gated: False`、`license: cc-by-4.0`、最終 2025-04-14）
- 原文: 「`the dataset is 266h out of the japanese part from https://huggingface.co/datasets/amphion/Emilia-Dataset ( Emilia Yodas - cc by 4.0)`」「`audio event classified via scribe v1 (elevenlabs stt/asr)`」「`if you want full transaction timestamps as they come from scribe v1 - they are cc by 4.0 NC and can be found here https://huggingface.co/datasets/MrDragonFox/JN_Emilia_Yodas_266h_raw_timestamps`」
- 学習には `text_scribe` の列を使った（`configs/data/p2_emilia_yodas_266h.yaml`）。NC と書かれた時刻のデータ（別リポジトリ）は使っていない。
- **結論**: CC BY 4.0。帰属表示の連鎖は「JA_Emilia_Yodas_266h（MrDragonFox）← Emilia-YODAS（Amphion）← YODAS（espnet、YouTube の CC 動画）」と書く（13 章の文例）。
- 残るリスク: 書き起こしは ElevenLabs Scribe の出力である。カードはそれを含めて CC BY 4.0 としているが、ElevenLabs の利用規約が出力の利用をどう制限するかは確かめていない。

---

## 6. Common Voice ja（fsicoli/common_voice_17_0、9.0 h）（publish-checklist 2-7）

- 出典: https://huggingface.co/datasets/fsicoli/common_voice_17_0 （`gated: False`、`license: cc0-1.0`、最終 2024-08-08）
- 原文: 「`This dataset is an unofficial version of the Mozilla Common Voice Corpus 17. It was downloaded and converted from the project's website https://commonvoice.mozilla.org/.`」「`### Licensing Information` / `Public Domain, CC-0`」
- 公式（https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0 ）の今のカード: 「`Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective.`」。旧版の gate の文言は、履歴ごと消えていて読めない。
- 「話者の身元を特定しようとしない」という条件:
  - 旧公式の HF の gate にあった（「`you also agree to not attempt to determine the identity of speakers in the Common Voice dataset`」）ことを、検索結果で見た。
  - ただし、原文のページ（HF の blame）は 401 で読めなかった。Mozilla Data Collective の今の規約も**確かめられなかった**。
  - fsicoli のミラーには gate が無く、この条件への同意も求められない。
- **結論**: CC0 なので、学習・モデルの公開・商用に制約は無く、帰属表示も要らない。それでも、出典として論文（Ardila et al., LREC 2020）を挙げ、ミラー経由で v17 を取得したことを書く。話者の再識別をしないことは、カードの禁止事項に入れておく（無害で、旧条件にも沿う）。
- 残るリスク: 非公式のミラーの中身が、公式の v17 と同じかは確かめていない。

---

## 7. LibriTTS-R（mythicinfinity/libritts_r、46 h）（publish-checklist 2-8）

- 出典:
  - https://huggingface.co/datasets/mythicinfinity/libritts_r （`gated: False`、`license: cc-by-4.0`。カード: 「`**License:** CC BY 4.0`」）
  - https://www.openslr.org/141/ （「`License: CC BY 4.0`」「`If you use the LibriTTS-R corpus in your work, please cite the dataset paper [1] where it was introduced.`」）
- 注: HF のカードの BibTeX にある `copyright = "http://creativecommons.org/licenses/by-nc-nd/4.0/"` は、arXiv の**論文**のライセンスである。データは CC BY 4.0 である。
- **結論**: CC BY 4.0。Koizumi et al. 2023（arXiv:2305.18802）を引用し、CC BY 4.0 であることとリンクを書く。

## 8. AISHELL-3（OpenSLR SLR93、39.4 h）（publish-checklist 2-8）

- 出典: https://www.openslr.org/93/ （「`Apache License v.2.0`」）。HF の AISHELL/AISHELL-3 も `license: apache-2.0`。ただし、取得は OpenSLR の tgz から（`configs/data/p4_aishell3_zh.yaml`）。
- 引用の書式（OpenSLR の原文のまま。`year={2015}` は原文の誤りとみられ、論文は 2020 年）:
  ```
  @inproceedings{AISHELL-3_2020,
    title={AISHELL-3: A Multi-speaker Mandarin TTS Corpus and the Baselines},
    author={Yao Shi, Hui Bu, Xin Xu, Shaoji Zhang, Ming Li},
    year={2015},
    url={https://arxiv.org/abs/2010.11567}
  }
  ```
- **結論**: Apache 2.0。データそのものは配らないので、Apache の配布の条件はモデルに直接はかからない。カードに、引用と「Apache 2.0 のデータで学習した」ことを書けば足りる。

## 9. FLEURS ja（評価だけ）（publish-checklist 2-10）

- 出典: https://huggingface.co/datasets/google/fleurs （`gated: False`、`license: cc-by-4.0`。カード: 「`All datasets are licensed under the Creative Commons license (CC-BY).`」）
- 引用: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", arXiv:2205.12446, 2022。
- **結論**: 学習には使っていない（EXP-004: 「評価専用、split を test に固定」）。カードの評価の節で引用する。評価の音声（参照・生成）は上げない（publish-checklist 3-4）。

## 10. つくよみちゃんコーパス（評価の参照 1 発話だけ）（publish-checklist 2-9）

- 出典: https://tyc.rei-yumesaki.net/material/corpus/ （ページの更新日の表示は 2026.12.14）。手元の音声は、HF の `ayousanz/tsukuyomi-chan-ljspeech`（private、`license: cc-by-nc-4.0`）の `VOICEACTRESS100_001`。
  - HF のミラーの CC BY-NC 4.0 は、ミラーを作った人の表記である。配布元の規約ではない。従うのは配布元の規約。
- 配布元の規約の原文（要所）:
  - 「個人・法人、営利・非営利、研究用・開発用を問わずご利用いただけます。」
  - 区分 ①「研究・開発に使うが、声質は表に出さない」: 「本品や、本品の声質を用いて合成された音声を外部に公開しない場合は、何の制限もありません。」
  - 区分 ②「研究・開発に使い、動画等で音声を公開する」。成果の発表なら「動画・講演等の中で、本品そのものを数文サンプルとして公開することが可能です。」とある。クレジットの文例は「音声合成（…）には、フリー素材キャラクター『つくよみちゃん』が無料公開している音声データを使用しています。」＋「■つくよみちゃんコーパス（CV.夢前黎）」＋配布ページの URL。
  - 区分 ③「声質を使用した音声合成ソフト等を公開する」: 音響モデルの形での公開も含む。「その音響モデルからつくよみちゃんの声質を持つ音声を生成できる場合は③」。
  - 「本品の声質を用いて合成された音声を、素材として配布・販売することも、原則的には禁止です。」「本品そのものの再配布は原則的には禁止です。」
  - 台本: 「声優統計コーパス（JVSコーパス準拠）」。JSUT の文ではない。
- **結論**:
  - このモデルは、つくよみちゃんの声を学習していない。参照音声として 1 発話を評価に使っただけで、声も外部に出していない。これは区分 ① で、制限は無い。モデルの公開は ③ に当たらない（ゼロショットの参照として使う場合を、規約は直接扱っていない）。
  - カードに名前と評価の数値を書くことを禁じる記述は無い。名前を書くなら、②のクレジットの書式に倣って添える（13 章の文例）。
  - **デモ音声に、つくよみちゃんを参照にした合成音声を使わない。** 「合成音声の素材としての配布」の禁止に当たりうる。また、HF のカードは②の「動画・講演」の例外に当てはまるかが分からない。使うなら、配布元に問い合わせる。
  - 参照の wav そのものも上げない（再配布の禁止）。

---

## 11. 評価文に JSUT 由来の文が無いか（依頼 3）

- `data/eval/hojo_ja_cat_v1_{C,D,kana}.json` と `eval_sets/hojo_ja_cat_v1/hojo_ja_cat_v1.json`（どれも 120 文）:
  - 全 120 文の `source` は `handwritten`、セットの `license` は `CC0-1.0`。
  - 作り方は `hojo_jp/eval/sets/hojo_cat.py` の `SENTENCES`（手書き）。冒頭に「`Six categories x 20 original sentences (none copied from JSUT / JVS / ITA / CuteTTS-jp)`」とある。`scripts/vast_jobs/make_kana_eval_set.py` は、入力（`synth_text`）を読みの片仮名に置き換えるだけで、文は足さない。
  - **照合**: 手元の `data/eval/jsut_basic5000.json`（5,000 文）と、句読点・空白を除いて比べた。
    - 完全一致は 0 文。
    - 12 字以上の共通部分は 0 文。
    - 10 字の共通部分は 2 文で、どちらも決まった言い回し（「しか残っていなかった」「を教えてもらえますか」）。
    - 文全体の類似度の最大は 0.67（`normal-011`）。
  - **JSUT 由来の文は含まれていない。**
- 英中の評価文（`hojo_jp/eval/sets/en_zh.py`、`hojo_en_zh_v1`）は自作（docs/evaluation/j1-final.md）。同じ言語の参照には、学習データの LibriTTS-R・AISHELL-3 の 1 発話を使った（CC BY 4.0・Apache 2.0 で問題なし）。
- `jsut_basic5000*.json` が**評価に使われた記録は無い**。
  - docs/experiments/ に `jsut_basic5000` の言及は無い。docs/evaluation/README.md の評価セットの一覧に名前があるだけ。
  - 学習の設定（`configs/train/*.yaml`）の途中評価は、すべて `data/eval/hojo_ja_cat_v1_D.json`。
  - 手元の `outputs/` と `~/hojo-vast-runs` にも、JSUT の評価の出力は無い。
  - 例外: docs/evaluation/chunked-synthesis.md は、分割の句末の記号を決める参考に、JSUT の学習テキスト（D 案、6,907 文）の文末の分布を数えた。これは評価ではない。また、決めた規則（`chunk_max_chars: auto`）は推論の設定で、重みには入らない。
- 公開する NJ 系は、上流の公開重みから学び直している（`configs/train/nj1_prod.yaml` の `hf_dir: null`、`exclude_sources: [jsut, …]`）。J1〜J4 の重みを引き継いでいないので、JSUT の影響は残らない。

---

## 12. このモデルのライセンスの案（依頼 4、publish-checklist 1-3）

### 12.1 案: 非商用に限る独自ライセンス（推奨）

- HF の front matter:
  ```yaml
  license: other
  license_name: hojo-tts-light-v2-ja-nc   # 名前は要決定
  license_link: LICENSE.md
  ```
- 中身（`LICENSE.md` に書く）:
  1. **学習した重み**（`cuda/llm/`・`cuda/dit/`・`onnx/` の LM と DiT・tokenizer の拡張）: CC BY-NC 4.0 に準じた非商用の条件。帰属表示（13 章）を求める。
  2. **上流から変えずに配る部分**（`cuda/audio_vae/`・`cuda/speaker_encoder/`、ONNX の VAE、使うなら `cuda/locenc/`）: Apache License 2.0 のまま（上流の条件。こちらで制限を足しても、上流から同じものが Apache 2.0 で手に入る）。Apache 2.0 の全文を `LICENSE-APACHE` として同梱する。
  3. **利用の禁止事項**（上流の「Prohibited use」を引き継ぐ）:
     - 本人の同意の無い声の複製・なりすまし
     - 偽情報
     - 学習データの話者・キャラクター・声優を特定しようとすること、その声の再現を目的にすること
  4. HojoAI の公式の配布物ではないこと、HojoAI の重みを改変したこと（Apache 2.0 §4(b)）。
- 学習・推論のコード（`hojo_jp`）は Apache 2.0 で公開する。gol の元データの規約（旧 Galgame_Dataset）が求める「モデルのオープンソース化」に、重みとコードの公開で応える。
- gated にするか（publish-checklist 5-3）: 非商用と禁止事項への同意を求める gate（auto）を付けると、条件を相手に示しやすい。

### 12.2 その理由

| 条件 | 非商用の案 | Apache 2.0 | GPL-3 |
|---|---|---|---|
| 上流（Apache 2.0） | 可。改変物に別の条件を付けることを §4 が認める | 可 | 可 |
| gol（根拠なし、旧規約は商用禁止・モデル公開必須） | **合う**（非商用＋重みの公開） | **合わない**。商用を許すと、旧規約が及ぶ場合に違反する。権利者の許諾も無い | 「商用禁止」と両立しない（GPL は追加の制限を禁じる）。重みに GPL を当てはめる意味も曖昧 |
| moe（30 条の 4、著作権者の利益を不当に害さない） | 合う | 明文の禁止は無いが、商用はリスクが高い | — |
| Emilia-YODAS・266h（CC BY 4.0） | 合う（帰属表示を付ける） | 合う | 合う |
| CV（CC0）・LibriTTS-R（CC BY）・AISHELL-3（Apache） | 合う | 合う | 合う |
| 上流の学習データ（Emilia の CC BY-NC） | 合う（リスクを下げる） | 上流と同じリスクを負う | — |

- **Apache 2.0 にできない主な理由は gol と moe である。** どちらも市販のゲーム・アニメの音声で、権利者の許諾が無い。gol の元データの規約は、学習したモデルの商用利用を禁じている可能性がある。
- gol を抜いても、moe が残る限り、商用は「著作権者の利益を不当に害する」に当たるリスクが残る。

### 12.3 残るリスク

1. **gol の出どころが確定していない。**
   - 旧 Galgame_Dataset の規約（GPL-3＋商用禁止＋モデル公開必須）が及ぶかは、gol の作り方による（2.3 節）。
   - 利用者が出どころを記録しておくこと。
   - GPL-3 の「すべての条項に従う」の扱いは、非商用の案でも解消しない（規約自体の矛盾）。
2. **ゲーム・アニメの声に似た声を出せること。**
   - 非商用でも、特定の声優の声を再現できると、権利者・実演家から申し立てを受けうる（パブリシティ、実演家の権利）。
   - 対策: 識別名を出さない、デモにゲームの声を使わない、カードと gate で特定の声の再現を禁じる。
3. **成人向けの発話。** gol の成人向けの発話は除いていない（publish-checklist 2-2）。カードに書くか、除いて学び直すかを決める。
4. **上流のライセンスが確定していない。**
   - 上流の README の License は `TODO`。上流が後で重みのライセンスを変える可能性がある。
   - 使った revision（`5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`）をカードに書く。
5. **上流の学習データ（Emilia、CC BY-NC）。** 上流の Apache 2.0 の表記に頼っている。非商用にすれば、実害は小さい。
6. **moe-speech-plus の位置づけ。** 元の規約の再配布の禁止と衝突しうる（3.2 節）。これはデータの問題で、モデル公開の可否には直接響かない。
7. **Common Voice の再識別の禁止と、ミラーの同一性**は確かめられなかった（6 節）。
8. **ElevenLabs Scribe の出力の利用条件**は確かめていない（5 節）。

### 12.4 Apache 2.0 で出したい場合（参考）

dataset-survey.md §8 の 2 系統の案のとおり、**gol と moe を除いて**学び直した版を別に作る。データは JA_Emilia_Yodas_266h・CV・英中の replay になる。

- それでも残るリスク:
  - 上流の Emilia（NC）
  - YouTube の CC BY の帰属の連鎖
  - Scribe の書き起こし
- 日本語の量は 188 h 程度に減り、演技音声も無くなる。

---

## 13. モデルカードに書く帰属表示の文例

カードの「学習データとライセンス」の節（model-card-draft.md 5 節）に、次をそのまま、または整えて載せる。

```markdown
## License

The fine-tuned weights in this repository (LM, DiT, their ONNX exports and the
tokenizer extension) are released for **non-commercial use only** under the terms in
[LICENSE.md](LICENSE.md). Components copied unchanged from the upstream model
(audio VAE, speaker encoder) remain under the Apache License 2.0
([LICENSE-APACHE](LICENSE-APACHE)).

This model is a modified version of
[HojoAI/Hojo-TTS-Light-V2](https://huggingface.co/HojoAI/Hojo-TTS-Light-V2)
(revision `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`, Apache License 2.0).
We continued training its weights for Japanese and extended the tokenizer with 43 kana.
It is not an official HojoAI release.

## Training data and attribution

- **Emilia-YODAS (EN, ZH)** from [Amphion/Emilia-Dataset](https://huggingface.co/datasets/Amphion/Emilia-Dataset),
  CC BY 4.0. He et al., "Emilia: A Large-Scale, Extensive, Multilingual, and Diverse
  Dataset for Speech Generation", arXiv:2501.15907. Source audio: YODAS
  ([espnet/yodas2](https://huggingface.co/datasets/espnet/yodas2), Creative Commons-licensed YouTube videos;
  Li et al., ASRU 2023).
- **JA_Emilia_Yodas_266h** by MrDragonFox
  ([MrDragonFox/JA_Emilia_Yodas_266h](https://huggingface.co/datasets/MrDragonFox/JA_Emilia_Yodas_266h)), CC BY 4.0,
  a Japanese subset of Emilia-YODAS with transcripts re-generated by ElevenLabs Scribe.
- **LibriTTS-R** (train-clean-100, via [mythicinfinity/libritts_r](https://huggingface.co/datasets/mythicinfinity/libritts_r)),
  CC BY 4.0. Koizumi et al., "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus", arXiv:2305.18802.
- **AISHELL-3** ([OpenSLR SLR93](https://www.openslr.org/93/)), Apache License 2.0.
  Shi et al., "AISHELL-3: A Multi-speaker Mandarin TTS Corpus and the Baselines", arXiv:2010.11567.
- **Common Voice Corpus 17.0, Japanese** (via the unofficial mirror
  [fsicoli/common_voice_17_0](https://huggingface.co/datasets/fsicoli/common_voice_17_0)), CC0 1.0.
  Ardila et al., "Common Voice: A Massively-Multilingual Speech Corpus", LREC 2020.
- **MoeSpeech** (via moe-speech-plus), used under the
  [MoeSpeech LICENSE](https://huggingface.co/spaces/litagin/moe-speech-license)
  (Japanese Copyright Act Art. 30-4 only).
- **Japanese game speech** (gol-dataset), used under Japanese Copyright Act Art. 30-4.
  No audio, features or speaker identities from these datasets are distributed.

Evaluation only (not used for training):
- **FLEURS** (ja_jp test), CC BY 4.0. Conneau et al., arXiv:2205.12446.
- **つくよみちゃんコーパス**: one utterance used as the reference voice in evaluation.
  ■つくよみちゃんコーパス（CV.夢前黎）https://tyc.rei-yumesaki.net/material/corpus/

## Prohibited use

Do not use this model for voice cloning without the speaker's explicit consent,
impersonation, fraud, misinformation, or any use prohibited by the upstream model.
Do not attempt to reproduce or identify any specific speaker, character or voice actor
in the training data, or to identify Common Voice contributors.
```

- moe の行では、データの名前を書くのは任意（規約はクレジットを求めない）。識別名・キャラクター名・声優名は書かない。gol の行も同じく、作品名・話者を書かない。
- gol を「gol-dataset」と名指しするか、「日本のゲーム音声（非公開）」とぼかすかは、利用者が決める。gated の非公開に近いデータで、権利の根拠が無いため。
- 日本語のカードにも同じ内容を載せる。

---

## 14. 確かめられなかったこと

| 項目 | 状態 |
|---|---|
| gol の元データ（VisualNovel_Dataset と旧 Galgame_Dataset のどちらか） | 不明。旧 Galgame_Dataset は 404 で、規約は派生物の引用でしか読めない |
| Common Voice の「話者を特定しない」条件の原文と、Mozilla Data Collective の今の規約 | 原文を読めなかった（HF の blame は 401、公式の HF カードは履歴ごと置き換え） |
| fsicoli のミラーが公式の v17 と同じか | 未確認 |
| ElevenLabs Scribe の出力の利用条件 | 未確認 |
| 上流の重みの最終的なライセンス | 上流が未確定（`TODO`） |
| moe-speech-plus に litagin 氏の許諾があるか | カードに記載なし |
| つくよみちゃんを参照にしたゼロショット合成の扱い | 規約は直接扱っていない。デモに使うなら、配布元への問い合わせが要る |
| 上流のコーデックの学習データ（LEMAS・HiFiTTS-2・FLEURS-R）の条件 | 調べていない（上流の責任の範囲。重みは Apache 2.0 として受け取る） |

## 追記（ライセンスの変更）

- 2026-12-19: 利用者の判断で、gol と MoeSpeech の扱い（license-review.md 2・3 章）は問題ないとし、**モデル全体を Apache License 2.0（商用利用可）にし、gate も外した**。`LICENSE.md`（非商用の条件）は消した。カードの「利用上の注意」は、法的な拘束力の無いお願い。
- 残るリスク: 上流の README のライセンス節が未確定（TODO）であること、上流の学習データに非商用の Emilia が含まれること（license-review.md 1 章）。
