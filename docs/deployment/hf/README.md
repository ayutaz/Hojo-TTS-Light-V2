---
license: apache-2.0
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
---

# Hojo-TTS-Light-V2-ja

[HojoAI/Hojo-TTS-Light-V2](https://huggingface.co/HojoAI/Hojo-TTS-Light-V2) を、日本語を話せるように継続学習したモデルです。参照音声の声で読み上げます（ゼロショット）。英語・中国語も話せます。

- **HojoAI の公式の配布物ではありません。** 上流の重み（Apache 2.0）を改変したものです。
- **Apache License 2.0** です（商用利用できます。[LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt)）。
- 構成は上流と同じです。上流の `infer.py`（CUDA）と `onnx/infer.py`（CPU）でそのまま読めます。
- 学習・評価のコード: [ayutaz/Hojo-TTS-Light-V2（dev/japanese-adaptation）](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation)

> A community continued-training of HojoAI/Hojo-TTS-Light-V2 for Japanese (not an official HojoAI release). Apache License 2.0; commercial use is allowed. Japanese text must be converted to katakana + accent notation with the Mecari frontend (`hojo_jp.text`). Use only voices you are authorized to clone.

## 使い方

日本語の文は、Mecari で読みとアクセントを付けた表記（D 案）にしてから渡します。英語・中国語はそのまま渡します。

```bash
git clone -b dev/japanese-adaptation https://github.com/ayutaz/Hojo-TTS-Light-V2
cd Hojo-TTS-Light-V2
uv sync --extra jp --extra eval
hf download ayousanz/Hojo-TTS-Light-V2-ja --local-dir ../Hojo-TTS-Light-V2-ja
```

```python
import soundfile as sf
from hojo_jp.eval.adapters import hojo_torch  # CPU は hojo_onnx（同じ引数）
from hojo_jp.eval.synth import collect_audio
from hojo_jp.text import to_synth_text

synth = hojo_torch.create(
    model_dir="../Hojo-TTS-Light-V2-ja",
    reference_audio="ref.wav",
    chunk_max_chars="auto",  # 言語に合わせて短く分けて合成する
    stop_threshold=0.3,
)
text = to_synth_text("今日はいい天気ですね。")  # 文ごとに解析して D 案にする: キョ'ーワ/イ'ー/テ'ンキデスネ。
sf.write("out.wav", collect_audio(synth(text)), synth.sample_rate)  # 24 kHz
```

**推奨設定**
- `chunk_max_chars="auto"`: 日本語は 1 文ずつ（長い文は 40 字まで）、中国語は 10 字、英語は 30 字で分けて合成します。分けないと、長い文や英中で読み落としや止まらない失敗が増えます。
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

学習データの帰属表示は [NOTICE.md](NOTICE.md) にあります。

## 利用上の注意

- 本人の明示的で適法な同意の無い声の複製・なりすまし、詐欺、偽情報に使わないでください。
- 学習データの話者・キャラクター・声優を特定したり、その声の再現を目的にしたりしないでください。
- 上流（HojoAI/Hojo-TTS-Light-V2）の利用上の注意にも従ってください。

聞き手が実際の録音と取り違えうる場面では、合成音声であることを示してください。

## 引用

- Hojo-TTS-Light V2（HojoAI）: [Technical Report](https://arxiv.org/pdf/2612.20795)
- 日本語の解析: Mecari（pymecari）
- 評価の参照音声: ■つくよみちゃんコーパス（CV.夢前黎） https://tyc.rei-yumesaki.net/material/corpus/
