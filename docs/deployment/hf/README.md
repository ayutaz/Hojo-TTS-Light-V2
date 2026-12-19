---
license: other
license_name: hojo-tts-light-v2-ja-nc
license_link: LICENSE.md
language:
- ja
- en
- zh
pipeline_tag: text-to-speech
base_model: HojoAI/Hojo-TTS-Light-V2
base_model_relation: finetune
tags:
- japanese
- streaming
- voice-cloning
- zero-shot
- flow-matching
- speech-synthesis
- continued-pretraining
- non-commercial
extra_gated_heading: "利用条件への同意 / Acknowledge the license"
extra_gated_description: "非商用に限るモデルです。下の条件に同意すると、すぐにダウンロードできます（自動承認）。 / Non-commercial model. Access is granted automatically after you agree."
extra_gated_prompt: >-
  このモデルの学習した重みは、非商用に限って利用できます（[LICENSE.md](LICENSE.md)、CC BY-NC 4.0 に準じた条件と追加の禁止事項）。
  上流から変えずに含めている部分（音響 VAE・話者エンコーダー）は Apache License 2.0 です。
  This model's fine-tuned weights are licensed for non-commercial use only under the terms in
  [LICENSE.md](LICENSE.md) (based on CC BY-NC 4.0, with additional use restrictions).
  Components copied unchanged from the upstream model (audio VAE, speaker encoder) remain under the Apache License 2.0.
  This is not an official HojoAI release.
extra_gated_fields:
  "利用目的 / Intended use":
    type: select
    options:
    - "研究 / Research"
    - "教育 / Education"
    - "個人の非商用の利用 / Personal non-commercial use"
    - label: "その他（非商用） / Other (non-commercial)"
      value: other
  "非商用の目的に限って使う / I will use this model and its outputs for non-commercial purposes only": checkbox
  "本人の明示的な同意の無い声の複製・なりすまし・詐欺・偽情報に使わない / I will not use it to clone or impersonate any voice without the speaker's explicit and lawful consent, or for fraud or misinformation": checkbox
  "学習データの話者・キャラクター・声優を特定しようとせず、その声の再現を目的にしない / I will not try to identify, or aim to reproduce the voice of, any speaker, character or voice actor in the training data": checkbox
  "聞き手が実際の録音と取り違えうる場面では、合成音声であることを示す / I will disclose synthetic speech where listeners might mistake it for a real recording": checkbox
  "LICENSE ファイルの条件に同意する / I agree to the terms in the LICENSE file": checkbox
extra_gated_button_content: "同意してアクセスする / Agree and access"
---

# Hojo-TTS-Light-V2-ja

[HojoAI/Hojo-TTS-Light-V2](https://huggingface.co/HojoAI/Hojo-TTS-Light-V2) を、日本語を話せるように継続学習したモデルです。参照音声の声で読み上げます（ゼロショット）。英語・中国語も話せます。

- **HojoAI の公式の配布物ではありません。** 上流の重み（Apache 2.0）を改変したものです。
- **非商用に限ります**（[LICENSE.md](LICENSE.md)）。上流から変えていない VAE・話者エンコーダーは Apache 2.0 です。
- 構成は上流と同じです。上流の `infer.py`（CUDA）と `onnx/infer.py`（CPU）でそのまま読めます。
- 学習・評価のコード: [ayutaz/Hojo-TTS-Light-V2（dev/japanese-adaptation）](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation)

> A community continued-training of HojoAI/Hojo-TTS-Light-V2 for Japanese (not an official HojoAI release). Non-commercial use only. Japanese text must be converted to katakana + accent notation with the Mecari frontend (`hojo_jp.text`). Use only voices you are authorized to clone.

## 使い方

日本語の文は、Mecari で読みとアクセントを付けた表記（D 案）にしてから渡します。英語・中国語はそのまま渡します。

```bash
git clone -b dev/japanese-adaptation https://github.com/ayutaz/Hojo-TTS-Light-V2
cd Hojo-TTS-Light-V2
uv sync --extra jp --extra eval
hf auth login   # 利用条件に同意したアカウント
hf download ayousanz/Hojo-TTS-Light-V2-ja --local-dir ../Hojo-TTS-Light-V2-ja
```

```python
import soundfile as sf
from hojo_jp.eval.adapters import hojo_torch  # CPU は hojo_onnx（同じ引数）
from hojo_jp.eval.synth import collect_audio
from hojo_jp.text import analyze, render_tagged

synth = hojo_torch.create(
    model_dir="../Hojo-TTS-Light-V2-ja",
    reference_audio="ref.wav",
    chunk_max_chars="auto",  # 言語に合わせて短く分けて合成する
    stop_threshold=0.3,
)
text = render_tagged(analyze("今日はいい天気ですね。"), "D").text  # キョ'ーワ/イ'ー/テ'ンキデスネ。
sf.write("out.wav", collect_audio(synth(text)), synth.sample_rate)  # 24 kHz
```

**推奨設定**
- `chunk_max_chars="auto"`: 日本語 40 字、中国語 10 字、英語 30 字で分けて合成します。分けないと、長い文や英中で読み落としや止まらない失敗が増えます。
- 参照は、合成する文と同じ言語の話者にします。
- 参照に背景雑音があるときだけ `ref_denoise=True` を付けます。きれいな録音に付けると、声の似かたが下がります。

## 評価

| 項目 | このモデル | 学習前 / 公開重み |
|---|---|---|
| 日本語の読み CER（自作 120 文、40 字で分割） | 4.8% | 83.1%（学習前） |
| 未学習の話者（Common Voice ja test、69 文）の読み CER / 話者類似度 | 5.2% / 0.914 | 86.8% / 0.937（学習前） |
| 英語 WER（41 文、`auto`） | 2.1〜2.8% | 0.2%（公開重み） |
| 中国語 CER（35 文、`auto`） | 5.4〜5.8% | 0.7〜1.1%（公開重み） |

- ASR: 日本語 kotoba-whisper-v2.0（読みに変換して比較）、英中 whisper-large-v3。話者類似度は wavlm-base-plus-sv。
- 速さは上流と同じです（構成が同じで、語彙が 43 字増えただけ）。
- 評価の詳細: [EXP-014](https://github.com/ayutaz/Hojo-TTS-Light-V2/blob/dev/japanese-adaptation/docs/experiments/EXP-014-nj-no-jsut.md)

## 学習

- 上流の公開重み（revision `5a9774bb`）から 4 段で継続学習しました（日本語 → 英中を少し混ぜる → 英中を 20% に → 無音を足さずに止める学習）。H100 1 枚で約 8.6 時間です。
- tokenizer に、上流に無かった仮名 43 字を足しました。

**学習データ**（音声・特徴量・話者の対応は配布しません。**JSUT・JVS は使っていません**）

| データ | 時間 | 利用条件 |
|---|---:|---|
| 日本のゲーム音声（gol-dataset） | 293 h | 著作権法 30 条の 4 の範囲で利用 |
| MoeSpeech（moe-speech-plus 経由） | 218 h | [MoeSpeech の規約](https://huggingface.co/spaces/litagin/moe-speech-license) |
| [JA_Emilia_Yodas_266h](https://huggingface.co/datasets/MrDragonFox/JA_Emilia_Yodas_266h) | 179 h | CC BY 4.0 |
| Common Voice 17.0 ja | 9 h | CC0 1.0 |
| FLEURS ja | 1.3 h | CC BY 4.0 |
| Emilia-YODAS EN・ZH（[Amphion/Emilia-Dataset](https://huggingface.co/datasets/Amphion/Emilia-Dataset)） | 71 h | CC BY 4.0 |
| LibriTTS-R | 46 h | CC BY 4.0 |
| AISHELL-3 | 38 h | Apache 2.0 |

帰属表示の詳細は [NOTICE.md](NOTICE.md) にあります。

## 制限

- 中国語は公開重みより劣ります（35 文中 6〜7 文に、止まらない部分が残る）。
- 日本語話者の声で英語を読ませるなど、言語をまたいだ参照には弱いです。
- 日本語の学習データの約 7 割は、ゲーム・アニメ調の演技音声です。ゲーム音声のデータには、成人向けの発話が含まれている可能性があります。
- 読みは Mecari の解析に依存します。

## 禁止事項

- 本人の明示的で適法な同意の無い声の複製・なりすまし、詐欺、偽情報への利用。
- 学習データの話者・キャラクター・声優を特定すること、その声の再現を目的にすること。
- 商用の利用。上流が禁じる利用。

聞き手が実際の録音と取り違えうる場面では、合成音声であることを示してください。

## 引用

- Hojo-TTS-Light V2（HojoAI）: [Technical Report](https://arxiv.org/pdf/2612.20795)
- 日本語の解析: Mecari（pymecari）
- 評価の参照音声: ■つくよみちゃんコーパス（CV.夢前黎） https://tyc.rei-yumesaki.net/material/corpus/
