# Hojo-TTS-Light-V2-ja 利用条件（非商用） / Non-Commercial License

- ライセンス名 / License name: `hojo-tts-light-v2-ja-nc`
- 版 / Version: 1.0（2026-12-18）
- 許諾者 / Licensor: ayousanz（Hugging Face のアカウント / Hugging Face account）
- 対象のリポジトリ / Repository: https://huggingface.co/ayousanz/Hojo-TTS-Light-V2-ja

日本語の本文と英語の本文は同じ内容を定めます。両者が食い違うときは、英語の本文を優先します。
The Japanese and English texts below set out the same terms. If they differ, the English text prevails.

---

## 日本語

### 1. 対象

このリポジトリのファイルを、次の 2 つに分けます。

1. **学習した部分**（この条件の対象）:
   - `cuda/llm/`・`cuda/dit/` の重み
   - ONNX の LM と DiT（`onnx/hojo_qwen_*`・`onnx/hojo_dit_*`）
   - tokenizer の拡張（`tokenizer/` の 43 字の追加と、その記録）
   - 上の重みに付く設定・メタ情報（`config.json`・`export_meta.json`・`hojo_jp_export.json`）
2. **上流から変えずに含めている部分**（Apache License 2.0）:
   - `cuda/audio_vae/`・`cuda/speaker_encoder/`（含める場合は `cuda/locenc/`）
   - ONNX の音響 VAE（`onnx/audio_vae_*`）

   これらは HojoAI/Hojo-TTS-Light-V2 の重みそのもので、Apache License 2.0（`LICENSE-APACHE-2.0.txt`）に従います。この利用条件は、これらに制限を足しません。

以下、「本モデル」は 1 の学習した部分を、「出力」は本モデルで生成した音声を指します。

### 2. 許諾

許諾者は、本モデルを、[Creative Commons 表示 - 非営利 4.0 国際（CC BY-NC 4.0）](https://creativecommons.org/licenses/by-nc/4.0/legalcode.ja)の条項に準じて利用することを許諾します。CC BY-NC 4.0 の条項（定義、許諾の範囲、表示の条件、保証の否認と責任の制限、終了を含む）は、この利用条件に組み込まれます。ただし、3 章の禁止事項が加わり、CC BY-NC 4.0 と 3 章が食い違うときは 3 章を優先します。

この利用条件は CC BY-NC 4.0 そのものではありません。Creative Commons は、この利用条件と関係がありません。

### 3. 禁止事項（追加の条件）

本モデルと出力を、次のことに使ってはいけません。

1. **商用の目的。** 「非営利」は CC BY-NC 4.0 の定義（主として商業上の利益や金銭的な対価を目的としない）に従います。本モデルで作った音声を、有償の製品・サービス・広告・販売用の素材に使うことは、商用の目的に当たります。
2. **同意の無い声の複製・なりすまし。** 本人の明示的で適法な同意を得ていない人の声の複製、本人を装うこと、詐欺。
3. **偽情報・欺く目的の利用。** 偽情報・誤情報の作成と拡散、聞き手を欺くこと、違法な内容・他人の権利を侵す内容・有害な内容の生成。
4. **学習データの話者の特定と再現。** 学習データ（ゲーム音声、MoeSpeech、Common Voice ほか）の話者・キャラクター・声優を特定しようとすること、特定の話者の声の再現を目的に使うこと、Common Voice の話者を再識別しようとすること。
5. **上流の禁止事項に当たる利用。** HojoAI/Hojo-TTS-Light-V2 が禁じる利用（同意の無い声の複製・なりすまし、偽情報・欺く目的の利用など）。

また、聞き手が実際の録音と取り違えうる場面では、合成音声であることを示してください。

### 4. 再配布と派生物

1. 本モデル、またはその改変物（継続学習・量子化・形式の変換などで作ったもの）を配布するときは、この利用条件と同じ条件（2 章と 3 章）で配布し、この利用条件の写しか URL を添えてください。受け取る人に、3 章より緩い条件を付けてはいけません。
2. 5 章の表示を残してください。改変したときは、改変したことを示してください。

### 5. 表示

本モデルを使った成果を公開するときは、次を示してください。

- 「Hojo-TTS-Light-V2-ja（ayousanz）を使用。HojoAI/Hojo-TTS-Light-V2 を継続学習で改変したもの」と、このリポジトリへのリンク
- この利用条件へのリンク

学習データの帰属表示は、`NOTICE.md` と `README.md` の 5 章・8 章にあります。

### 6. 上流と公式性

本モデルは HojoAI の公式の配布物ではありません。HojoAI は本モデルに関与しておらず、本モデルを保証も推奨もしていません。HojoAI の名前・商標を、本モデルの推奨を示すために使ってはいけません。上流の重みは Apache License 2.0 で受け取り、改変しました（`NOTICE.md`）。

### 7. 保証の否認

本モデルと出力は「現状のまま」提供します。許諾者は、明示・黙示を問わず、何の保証もしません。本モデルと出力の利用によって生じた損害について、許諾者は、法の許す限り責任を負いません。出力の利用が第三者の権利（声の権利、パブリシティ権、著作権、実演家の権利など）を侵さないことは、利用者が確かめてください。

### 8. 終了

3 章に違反したときは、この利用条件による許諾は自動的に終了します。終了の扱いは CC BY-NC 4.0 の第 6 条に準じます。

### 9. コード

学習・推論のコード（`hojo_jp`、https://github.com/ayutaz/Hojo-TTS-Light-V2 のブランチ `dev/japanese-adaptation`）は Apache License 2.0 で公開しており、この利用条件の対象ではありません。

---

## English

### 1. Scope

The files in this repository fall into two groups.

1. **Fine-tuned components** (covered by this license):
   - the weights in `cuda/llm/` and `cuda/dit/`
   - the ONNX exports of the LM and DiT (`onnx/hojo_qwen_*`, `onnx/hojo_dit_*`)
   - the tokenizer extension (the 43 added kana in `tokenizer/` and its record)
   - the configuration and metadata that accompany these weights (`config.json`, `export_meta.json`, `hojo_jp_export.json`)
2. **Unchanged upstream components** (Apache License 2.0):
   - `cuda/audio_vae/`, `cuda/speaker_encoder/` (and `cuda/locenc/`, if included)
   - the ONNX audio VAE (`onnx/audio_vae_*`)

   These are the HojoAI/Hojo-TTS-Light-V2 weights as released and are governed by the Apache License 2.0 (`LICENSE-APACHE-2.0.txt`). This license adds no restrictions to them.

Below, "the Model" means the fine-tuned components in group 1, and "Output" means audio generated with the Model.

### 2. Grant

The Licensor grants you permission to use the Model on terms based on the [Creative Commons Attribution-NonCommercial 4.0 International Public License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/legalcode). The terms of CC BY-NC 4.0 (including its definitions, scope, attribution conditions, disclaimer of warranties and limitation of liability, and termination) are incorporated into this license by reference, with the additional use restrictions in Section 3. Where CC BY-NC 4.0 and Section 3 conflict, Section 3 prevails.

This license is not CC BY-NC 4.0 itself, and Creative Commons is not affiliated with it.

### 3. Use restrictions (additional terms)

You must not use the Model or its Output:

1. **For commercial purposes.** "NonCommercial" has the meaning given in CC BY-NC 4.0 (not primarily intended for or directed towards commercial advantage or monetary compensation). Using Output in a paid product or service, in advertising, or as material for sale is a commercial purpose.
2. **To clone or impersonate a voice without consent**: reproducing the voice of a person who has not given explicit and lawful consent, impersonating any person, or fraud.
3. **For misinformation or deception**: creating or spreading disinformation or misinformation, deceiving listeners, or generating unlawful, infringing or harmful content.
4. **To identify or reproduce speakers in the training data**: attempting to identify any speaker, character or voice actor in the training data (including the game speech, MoeSpeech and Common Voice data), using the Model with the aim of reproducing a specific speaker's voice, or attempting to re-identify Common Voice contributors.
5. **For any use prohibited by the upstream model** HojoAI/Hojo-TTS-Light-V2 (including voice impersonation or cloning without explicit and lawful consent, misinformation, disinformation and deception).

Disclose synthetic speech where listeners might mistake it for a real recording.

### 4. Redistribution and derivatives

1. If you distribute the Model or a modified version of it (including by continued training, quantization or format conversion), you must do so under these same terms (Sections 2 and 3) and include a copy or the URL of this license. You must not offer recipients terms less restrictive than Section 3.
2. Keep the notices in Section 5, and indicate if you modified the Model.

### 5. Attribution

When you publish work made with the Model, state:

- "Uses Hojo-TTS-Light-V2-ja (ayousanz), a modified version of HojoAI/Hojo-TTS-Light-V2 by continued training", with a link to this repository
- a link to this license

Attribution for the training data is given in `NOTICE.md` and in sections 5 and 8 of `README.md`.

### 6. Upstream and non-endorsement

The Model is not an official HojoAI release. HojoAI is not involved in, and does not endorse or warrant, the Model. You must not use HojoAI's names or marks to suggest endorsement of the Model. The upstream weights were received under the Apache License 2.0 and modified (`NOTICE.md`).

### 7. Disclaimer

The Model and its Output are provided "AS IS", without warranties of any kind, express or implied. To the extent permitted by law, the Licensor is not liable for any damages arising from the use of the Model or its Output. You are responsible for making sure that your use of Output does not infringe the rights of others (including rights in a person's voice, publicity rights, copyright and performers' rights).

### 8. Termination

Your rights under this license terminate automatically if you violate Section 3. Termination is otherwise handled as in Section 6 of CC BY-NC 4.0.

### 9. Code

The training and inference code (`hojo_jp`, https://github.com/ayutaz/Hojo-TTS-Light-V2, branch `dev/japanese-adaptation`) is released under the Apache License 2.0 and is not covered by this license.
