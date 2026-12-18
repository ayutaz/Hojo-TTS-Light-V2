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
  "LICENSE.md の条件に同意する / I agree to the terms in LICENSE.md": checkbox
extra_gated_button_content: "同意してアクセスする / Agree and access"
---

# Hojo-TTS-Light-V2-ja（Hojo-TTS-Light V2 の日本語版）

> **HojoAI の公式の配布物ではありません。** 公開重み [HojoAI/Hojo-TTS-Light-V2](https://huggingface.co/HojoAI/Hojo-TTS-Light-V2)（revision `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`、Apache License 2.0）を、日本語を話せるように**継続学習で改変した**ものです。HojoAI はこのモデルに関与していません。
> 学習した重みは**非商用に限ります**（[LICENSE.md](LICENSE.md)）。

> **English summary.** A community continued-training of the public [HojoAI/Hojo-TTS-Light-V2](https://huggingface.co/HojoAI/Hojo-TTS-Light-V2) weights for Japanese. It is **not** an official HojoAI release; the upstream weights were modified.
> The fine-tuned weights are for **non-commercial use only** ([LICENSE.md](LICENSE.md)); unchanged upstream components stay under Apache 2.0.
> The tokenizer is extended with 43 kana, and Japanese input must first be converted to a katakana + accent notation ("D-style") with the Mecari frontend.
> Japanese reading CER is {{NJ4_JA_CER_CHUNK40}} on our 120-sentence set (83.1% before training). With language-aware chunking, English WER is {{NJ4_EN_WER_AUTO_S42}} / {{NJ4_EN_WER_AUTO_S43}} and Mandarin CER {{NJ4_ZH_CER_AUTO_S42}} / {{NJ4_ZH_CER_AUTO_S43}} (seed 42 / 43; the original model: 0.2% / 0.2% and 1.1% / 0.7%).
> JSUT was **not** used for training. Recommended inference: `chunk_max_chars: auto` (Japanese 40 chars, Chinese 10 chars, English 30 letters split at word boundaries), `stop_threshold` 0.3 (the upstream default), and reference denoising for unknown recordings. Use only voices you are authorized to clone.
> Code: [ayutaz/Hojo-TTS-Light-V2 (dev/japanese-adaptation)](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation).

公開重み（HojoAI/Hojo-TTS-Light-V2）から、日本語を話せるように継続学習したモデルです。

- 参照音声の声で、日本語のテキストを読み上げます（ゼロショットの声の複製）。英語・中国語も話せます。
- モデルの構成・重みの形式は上流と同じです。上流の `infer.py`（CUDA）と `onnx/infer.py`（CPU）で、このリポジトリをそのまま読めます。
- 日本語の入力は、漢字かな交じり文ではなく、Mecari で作った「D 案」の表記で渡します（2 節）。
- **学習に JSUT を使っていません。** JVS も使っていません。

| 項目 | 内容 |
|---|---|
| 元のモデル | HojoAI/Hojo-TTS-Light-V2（公開されている 1-step の蒸留後の重み。revision `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`） |
| 学習 | 継続学習 NJ1 → NJ2 → NJ3 → NJ4（このリポジトリの重みは NJ4 の step 15,000） |
| 言語 | 日本語（主）。英語・中国語 |
| 入力 | 日本語は D 案（発音の片仮名＋アクセント核の `'`＋句境界 `/`＋ポーズ `|`）。英語・中国語は生テキスト |
| tokenizer | 上流の語彙 16,385 に仮名 43 字を足して 16,428 |
| 出力 | 24 kHz の音声 |
| 推論の形式 | 上流と同じ PyTorch の safetensors（`cuda/`）と ONNX（`onnx/`、DiT は 1-step） |
| ライセンス | 学習した重み: 非商用（[LICENSE.md](LICENSE.md)）。上流から変えていない部分: Apache 2.0（[LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt)） |
| コード | [ayutaz/Hojo-TTS-Light-V2](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation)（ブランチ `dev/japanese-adaptation`、Apache 2.0） |

## 1. 何をしたか

### 1.1 継続学習の段階

どの段階も、学習データから JSUT を除いています（設定の `exclude_sources`）。

| 段階 | 出発点 | step | データ（時間の割合） | 主な変更 | 設定 |
|---|---|---:|---|---|---|
| NJ1 | 公開重み＋拡張 tokenizer | 120,000 | 日本語のみ | 日本語の読みを学ぶ。LR 3e-5、batch 16 | `configs/train/nj1_prod.yaml` |
| NJ2 | NJ1 | 30,000 | 日本語 85%・英語 7.5%・中国語 7.5% | 英中の replay。中国語は AISHELL-3 だけ。LR 2e-5 | `configs/train/nj2_replay.yaml` |
| NJ3 | NJ2 | 30,000 | 日本語 60%・英語 20%・中国語 20% | 英中の replay を強める。LR 2e-5 | `configs/train/nj3_replay.yaml` |
| NJ4 | NJ3 | 15,000 | NJ3 と同じ | 発話の後ろに無音を足さず、自然な終わりで止める（`pad_silence_frames: 0`）。LR 1e-5 | `configs/train/nj4_stop.yaml` |

- 学習の損失は flow matching と停止の予測です。蒸留後の DiT を、`dt=0`・`cfg=0` の flow matching でそのまま学習しました。教師モデルを使った蒸留や、CFG での学習はしていません。
- 凍結したもの: 音響 VAE と話者エンコーダー（ECAPA）。どちらも上流と同じ重みです。
- 学習の参照音声は、同じ声のまとまりの別の発話（同じ言語）です。
- 学習に使った commit: `{{NJ4_TRAIN_GIT_COMMIT}}`（`hojo_jp_export.json` の `training.git_commit` と同じ）。

### 1.2 tokenizer の拡張（仮名 43 字）

上流の tokenizer には、日本語の片仮名・平仮名のうち 43 字（`ゥ ォ ザ ゼ ゾ ヂ ヅ ヌ ヘ ホ ヤ ユ ヨ ヴ` など）がありません。SentencePiece のモデルに直接この 43 字を足し、語彙を 16,385 → 16,428 にしました。新しい行の埋め込みは、関連する既存の字から初期化しました。追加した字と ID は `config.json` の `hojo_jp.tokenizer_extension` と `tokenizer/hojo_jp_tokenizer_extension.json` にあります。

### 1.3 日本語の入力（D 案）

日本語の文は、形態素解析器 Mecari（pymecari 0.1.0、Apache-2.0）で読みとアクセントを付け、次の形にしてから渡します。

```
今日はいい天気ですね。 → キョ'ーワ/イ'ー/テ'ンキデスネ。
```

- `'` はアクセント核の直後、`/` はアクセント句の境界、`|` はポーズです。
- 学習データも同じ変換で作りました。推論で別の変換（別の版の Mecari、別の記号）を使うと、学習と表記が食い違って読みが崩れます。

## 2. 使い方

### 2.1 推奨設定

| 設定 | 推奨 | 理由 |
|---|---|---|
| 分割 | `chunk_max_chars: auto`。日本語は 40 字、中国語は 10 字（句の末尾に `。`）、英語は 30 字（単語の切れ目でも分ける）で分けて合成し、つなぐ | 20 秒を超える発話を学習していません。英中は、長い句の後半を読み落としやすく、言い終えた後に止まりにくい。短く分けると直ります（3.4 節） |
| `stop_threshold` | 0.3（上流の既定） | 上げると、短い文が途中の間で止まることは減ります。ただし、未学習の話者で止まらない失敗が大きく増えます（同じ手順の前の版で確認） |
| 参照の雑音除去（`ref_denoise`） | 未知の録音（スタジオ録音でないもの）を参照にするときは使う | 参照に背景雑音があると、止まらずに生成を続けます。雑音を除くと直ります（3.3 節） |
| 参照の言語 | 合成する文と同じ言語の話者 | 日本語話者の声で英語を読ませると崩れやすい（4 節） |

### 2.2 ダウンロード

利用条件（gate）に同意したアカウントでログインしてから取得します。

```bash
hf auth login
hf download ayousanz/Hojo-TTS-Light-V2-ja --local-dir Hojo-TTS-Light-V2-ja
```

### 2.3 上流のコードだけで使う

上流の推論のコードで、このリポジトリをそのまま読めます。分割と参照の雑音除去は無いので、長い文は自分で分けてください（日本語は 40 字まで）。

```bash
git clone https://github.com/HojoAI/Hojo-TTS-Light-V2
cd Hojo-TTS-Light-V2
pip install -r requirements.txt

# CUDA
python infer.py \
  --hf_model ../Hojo-TTS-Light-V2-ja \
  --text "キョ'ーワ/イ'ー/テ'ンキデスネ。" \
  --reference_audio ref.wav \
  --output_path out.wav \
  --stop_threshold 0.3

# CPU（ONNX Runtime。DiT は 1-step のみ）
cd onnx
python infer.py \
  --hf_model ../../Hojo-TTS-Light-V2-ja \
  --text "キョ'ーワ/イ'ー/テ'ンキデスネ。" \
  --reference_audio ../ref.wav \
  --output_path ../out.wav \
  --stop_threshold 0.3
```

日本語の文を D 案にするには、下の fork の `hojo_jp.text` を使います（要 pymecari）。

```bash
python -c "from hojo_jp.text import analyze, render_tagged; print(render_tagged(analyze('今日はいい天気ですね。'), 'D').text)"
# キョ'ーワ/イ'ー/テ'ンキデスネ。
```

### 2.4 日本語化のコード（`hojo_jp`）で使う

学習・評価に使ったコードは、GitHub の fork [ayutaz/Hojo-TTS-Light-V2](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation)（ブランチ `dev/japanese-adaptation`）にあります。上流のコードを含むので、この checkout だけで動きます。言語に合わせた分割（`chunk_max_chars="auto"`）と参照の雑音除去が使えます。

```bash
git clone -b dev/japanese-adaptation https://github.com/ayutaz/Hojo-TTS-Light-V2
cd Hojo-TTS-Light-V2
uv sync --extra jp --extra eval   # Python 3.11。jp: pymecari、eval: noisereduce ほか
```

```python
import soundfile as sf

from hojo_jp.eval.adapters import hojo_torch  # CPU は hojo_onnx（同じ引数）
from hojo_jp.eval.synth import collect_audio
from hojo_jp.text import analyze, render_tagged

synth = hojo_torch.create(
    model_dir="../Hojo-TTS-Light-V2-ja",
    reference_audio="ref.wav",
    stop_threshold=0.3,
    chunk_max_chars="auto",  # 日本語 40 字・中国語 10 字・英語 30 字（単語の切れ目でも）で分ける
    ref_denoise=True,  # 未知の録音を参照にするとき
)

text = render_tagged(analyze("今日はいい天気ですね。"), "D").text  # 日本語は D 案にする
wav = collect_audio(synth(text))
sf.write("out.wav", wav, synth.sample_rate)  # 24 kHz

wav_en = collect_audio(synth("The weather is nice today, so let's take a walk in the park."))  # 英中はそのまま
```

- 英語・中国語の文は Mecari を通さず、そのまま渡します。参照も、その言語の話者にするのが安全です（4 節）。
- `hojo_jp.eval.adapters` は評価に使った合成器です。引数の一覧は fork の `hojo_jp/eval/adapters/hojo_torch.py`・`hojo_onnx.py` にあります。

## 3. 評価

### 3.1 評価の条件

- 合成: 上流の CUDA 経路（`infer.py` と同じ StreamingEngine、bf16 の LM、DiT 1 step、seed 42）。`max_audio_seconds` 20。`stop_threshold` 0.3。
- 日本語の ASR: kotoba-whisper-v2.0。読み CER は、両辺を pyopenjtalk-plus で読み（平仮名）にしてから比べます。
- 英語: whisper-large-v3 の WER。中国語: whisper-large-v3（`language=zh`）の CER。ASR の出力は簡体字にそろえて採点しました。中国語の Seed-TTS-eval（Paraformer-zh）とは ASR が違うので、絶対値を公開の値と比べないでください。
- SIM: `microsoft/wavlm-base-plus-sv` の埋め込みの cos 類似度。上流のカードの SIM（WavLM-large + ECAPA）とは直接比べられません。
- 停止の失敗: 停止の予測で終わらなかった文の割合（分割合成では、止まらなかった塊が 1 つでもある文）。
- 信頼区間: 文ごとの値のブートストラップによる 95% 信頼区間。
- 比較の相手: 「学習前」は公開重み＋拡張 tokenizer（新しい行は初期化しただけ）。「公開重み」は上流の重みそのもの。
- 評価文はすべて自作です。JSUT・JVS の文は含みません。

### 3.2 日本語の読み（自作の 120 文、参照はスタジオ録音の 1 話者）

評価セット `hojo_ja_cat_v1`（120 文。normal・number・proper_noun・long・alnum_mixed・short のカテゴリ）。入力は D 案。参照はつくよみちゃんコーパスの 1 発話です（学習には使っていません）。

| モデル | 分割 | 読み CER（95% CI） | short | 停止の失敗 |
|---|---|---|---:|---:|
| 学習前 | 40 字 | 83.1%（78.8〜87.4%） | 57.0% | 5.8% |
| **NJ4** | **40 字（`auto`）** | **{{NJ4_JA_CER_CHUNK40}}（{{NJ4_JA_CER_CHUNK40_CI}}）** | {{NJ4_JA_SHORT_CHUNK40}} | {{NJ4_JA_STOPFAIL_CHUNK40}} |
| NJ4 | なし | {{NJ4_JA_CER_NOCHUNK}}（{{NJ4_JA_CER_NOCHUNK_CI}}） | {{NJ4_JA_SHORT_NOCHUNK}} | {{NJ4_JA_STOPFAIL_NOCHUNK}} |

- short の値のうち 2〜3 文は採点の癖によります（句点の無い「そうですね」「え?」が、読みの変換でフィラーとされて空になる）。

### 3.3 未学習の話者（FLEURS ja test、158 文、40 字分割）

参照は、同じ話者の別の発話です（FLEURS には話者 ID が無いので、話者埋め込みでまとめた 28 の疑似話者）。

| モデル | 参照 | 読み CER（95% CI） | SIM | 停止の失敗 |
|---|---|---|---:|---:|
| 目的の音声そのもの（VAE で再構成） | — | 4.8%（3.8〜6.0%） | 0.964 | — |
| 学習前 | そのまま | 88.3%（86.5〜90.1%） | 0.946 | 8.9% |
| NJ4 | そのまま | {{NJ4_FLEURS_CER_RAW}} | {{NJ4_FLEURS_SIM_RAW}} | {{NJ4_FLEURS_STOPFAIL_RAW}} |
| **NJ4** | **雑音除去** | **{{NJ4_FLEURS_CER_DENOISE}}（{{NJ4_FLEURS_CER_DENOISE_CI}}）** | **{{NJ4_FLEURS_SIM_DENOISE}}** | **{{NJ4_FLEURS_STOPFAIL_DENOISE}}** |

- 1 行目は、ASR の誤りの床と、SIM の上限の目安です。
- 学習前の SIM が高いのは、読めない音声でも参照の声質をよく写すためです。
- FLEURS の参照の多くには背景雑音があります。雑音のある参照では、文を言い終えた後も小さな声で生成を続けやすくなります。

### 3.4 英語・中国語（自作、英 41 文・中 35 文）

参照は、同じ言語の話者の 1 発話（学習データの中の LibriTTS-R・AISHELL-3）です。未学習の話者の評価ではありません。

| 指標 | 公開重み（分割なし、seed 42 / 43） | NJ4 `auto`（seed 42 / 43） | NJ4 分割なし（seed 42） |
|---|---|---|---:|
| 英 WER | 0.2% / 0.2% | {{NJ4_EN_WER_AUTO_S42}} / {{NJ4_EN_WER_AUTO_S43}} | {{NJ4_EN_WER_NOCHUNK_S42}} |
| 中 CER | 1.1% / 0.7% | {{NJ4_ZH_CER_AUTO_S42}} / {{NJ4_ZH_CER_AUTO_S43}} | {{NJ4_ZH_CER_NOCHUNK_S42}} |

- 分割しないと、英語は長い句の後半を読み落とし、中国語は言い終えた後に止まりにくくなります。句と単語の切れ目で短く分けると直ります。
- 英語の単語の切れ目の規則は、この評価の英文の一部を見て決めました。ほかの英文での値は確かめていません。
- 文の数が少なく、信頼区間は付けていません。

### 3.5 速さ

構成と重みの形式は上流と同じで、違いは語彙の 43 行だけです。同じ手順の前の版で測ったとき、速さは公開重みと差がありませんでした。参考に、公開重みの値を載せます。

| 経路 | モデル | 文 | RTF 中央値 | 初回音声 中央値 |
|---|---|---|---:|---:|
| CUDA `infer.py`（H100） | 公開重み | 英 3 文 | 0.115 | 7.9 ms |
| CPU `onnx/infer.py`（Apple M4 Max、ORT 4 スレッド） | 公開重み | D 案 12 文 | 0.167 | 72.3 ms |

- H100 はほかの処理と GPU を分け合って測ったので、上流の公表値（RTX 4090 で RTF 0.032）より遅く出ています。

## 4. 制限

1. **英語・中国語は、分割しないと大きく劣化します。** 同じ言語の参照で、分割しないと英 WER {{NJ4_EN_WER_NOCHUNK_S42}}・中 CER {{NJ4_ZH_CER_NOCHUNK_S42}}。`chunk_max_chars: auto` で短く分けてください。評価文は英 41・中 35 文と少ない。
2. **言語をまたいだ参照に弱い。** 日本語話者の声で英語を読ませると、英 WER {{NJ4_EN_WER_JAREF}}、中国語は CER {{NJ4_ZH_CER_JAREF}}（`auto` の分割。公開重みは分割なしで 0.2%・0.9%）。言語をまたいだ参照は学習で見ていません。
3. **雑音のある参照では止まりにくい。** 参照に背景雑音があると、文を言い終えた後も小さな声で生成を続けます（FLEURS で停止の失敗 {{NJ4_FLEURS_STOPFAIL_RAW}}）。定常雑音の除去（`ref_denoise`）で {{NJ4_FLEURS_STOPFAIL_DENOISE}} になります。音楽や人の声のような非定常の雑音には、推論側の除去が効かない可能性があります（未検証）。
4. **長い文は分割が前提です。** 20 秒を超える発話を学習していません。
5. **短い文が途中の間で止まることがあります。** short のカテゴリで {{NJ4_JA_SHORT_CHUNK40}}。
6. **蒸留・CFG をしていません。** 公開の教師モデルが無いので、上流の 1-step の生徒をそのまま学習しました。上流の論文にある 10-step の教師の品質や、CFG での調整は使えません。上流の Stop-Aware RL に当たる学習もしていません。
7. **学習データの声は演技音声に偏ります。** 日本語の約 7 割がゲーム・アニメ調の演技音声です。平読み・男性の声・電話などの収録条件は少ない。
8. **学習データに成人向けの発話が含まれうる。** ゲーム音声のデータには、成人向けの発話を除く処理をしていません。
9. **評価の範囲が狭い。** 日本語の読みは 120 文・1 話者の参照、未学習話者は FLEURS の 158 文です。アクセント・抑揚・自然さは、自動の指標で測っていません。
10. **読みは Mecari に依存します。** Mecari の解析の誤りは、そのまま読みの誤りになります。

## 5. 学習データとライセンス

学習に使ったデータと、その利用条件を記します。利用条件は各データの公開ページ・規約の記載によります（2026-12-18 に確認）。**法的な判断ではありません。**

学習データの音声・テキスト・latent・話者の対応は、このリポジトリに含めません。

### 5.1 日本語（合わせて約 698 時間・42.7 万発話。重複除外の前）

| データ | 発話 | 時間 | 話者 | 利用条件 |
|---|---:|---:|---:|---|
| 日本のゲーム音声（gol-dataset） | 202,694 | 293.3 h | 2,104 | ライセンスの記載なし。日本の著作権法 30 条の 4（情報解析）の範囲で使った |
| MoeSpeech（moe-speech-plus 経由） | 140,160 | 217.6 h | 473 | [MoeSpeech の規約](https://huggingface.co/spaces/litagin/moe-speech-license)（著作権法 30 条の 4 の範囲に限る。モデルの公開は再配布とみなさない） |
| [JA_Emilia_Yodas_266h](https://huggingface.co/datasets/MrDragonFox/JA_Emilia_Yodas_266h)（MrDragonFox） | 76,208 | 178.5 h | 6,531 | CC BY 4.0 |
| Common Voice 17.0 ja（[fsicoli/common_voice_17_0](https://huggingface.co/datasets/fsicoli/common_voice_17_0) 経由） | 8,052 | 9.0 h | 1,878 | CC0 1.0 |

- **JSUT は学習に使っていません**（このモデルの全段階で除外）。JVS も使っていません。
- MoeSpeech からは、成人向けとみられる発話を感情スコアで除きました。ゲーム音声のデータには、その除外をしていません。
- ゲーム音声・MoeSpeech の話者・キャラクター・作品の名前は公開しません。

### 5.2 英語・中国語（NJ2〜NJ4 の replay）

| データ | 言語 | 時間 | 利用条件 |
|---|---|---:|---|
| Emilia-YODAS/EN（[Amphion/Emilia-Dataset](https://huggingface.co/datasets/Amphion/Emilia-Dataset)） | 英 | 48 h | CC BY 4.0（gate の同意文でも、Emilia-YODAS は CC BY。非商用の限定は YODAS でない Emilia にだけかかり、このモデルはそれを使っていない） |
| LibriTTS-R train-clean-100（[mythicinfinity/libritts_r](https://huggingface.co/datasets/mythicinfinity/libritts_r)） | 英 | 46 h | CC BY 4.0 |
| AISHELL-3（[OpenSLR SLR93](https://www.openslr.org/93/)） | 中 | 38 h | Apache License 2.0 |
| Emilia-YODAS/ZH（Amphion/Emilia-Dataset。NJ3・NJ4 のみ） | 中 | 23 h | CC BY 4.0 |

### 5.3 評価だけに使ったもの（学習には使っていない）

| データ | 用途 | 利用条件 |
|---|---|---|
| FLEURS ja（test） | 未学習話者の評価 | CC BY 4.0 |
| つくよみちゃんコーパス（1 発話） | 日本語の評価の参照音声 | 配布元の規約（声を外部に出さない研究・開発の利用） |
| 自作の評価文（日本語 120 文、英 41・中 35 文） | 読み・英中の評価 | — |

評価の音声（参照・生成）は、このリポジトリに含めません。

### 5.4 このモデルのライセンス

- **学習した重み**（`cuda/llm/`・`cuda/dit/`、ONNX の LM と DiT（`onnx/hojo_qwen_*`・`onnx/hojo_dit_*`）、tokenizer の拡張）: **非商用に限る**独自の条件（[LICENSE.md](LICENSE.md)）。CC BY-NC 4.0 に準じ、声の悪用の禁止などを足したものです。
- **上流から変えずに含めている部分**（`cuda/audio_vae/`・`cuda/speaker_encoder/`、ONNX の VAE（`onnx/audio_vae_*`））: Apache License 2.0（[LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt)）。
- **学習・推論のコード**（`hojo_jp`）: Apache License 2.0（[GitHub の fork](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation)）。
- 改変の内容と帰属表示は [NOTICE.md](NOTICE.md) にまとめています。

非商用に限る主な理由は、学習データのゲーム音声・MoeSpeech に権利者の許諾が無く、情報解析（著作権法 30 条の 4）の範囲でしか使えないことです。上流の学習データにも、非商用の Emilia（CC BY-NC）が含まれます。

## 6. 禁止事項と悪用への注意

このモデルは、数秒の参照音声から、その人の声に似せた音声を作れます。次のことに使ってはいけません（[LICENSE.md](LICENSE.md) 3 章）。

- **本人の明示的で適法な同意の無い声の複製・なりすまし。** 詐欺の電話、偽の発言の作成を含みます。
- **偽情報・誤情報・欺く目的の利用**、違法・有害な内容の生成。
- **学習データの話者・キャラクター・声優を特定しようとすること、その声の再現を目的にすること。** Common Voice の話者の再識別も含みます。
- 上流（HojoAI/Hojo-TTS-Light-V2）が禁じる利用。

聞き手が実際の録音と取り違えうる場面では、合成音声であることを示してください。

## 7. 計算資源

- 学習: {{NJ_TRAIN_COMPUTE}}
- 費用（Vast.ai、学習と評価）: {{NJ_TRAIN_COST}}

## 8. 謝辞・引用

- 元のモデル: Hojo-TTS-Light V2（HojoAI）。[Technical Report (arXiv PDF)](https://arxiv.org/pdf/2612.20795)。上流のコードは CuteTTS と X-Codec-2.0 を元にしています。
- 日本語の解析: Mecari（pymecari）。
- 学習データ:
  - Emilia-YODAS: He et al., "Emilia: A Large-Scale, Extensive, Multilingual, and Diverse Dataset for Speech Generation", arXiv:2501.15907。元の音声は YODAS（[espnet/yodas2](https://huggingface.co/datasets/espnet/yodas2)、Creative Commons の YouTube 動画。Li et al., ASRU 2023）。
  - JA_Emilia_Yodas_266h（MrDragonFox）: Emilia-YODAS の日本語の部分集合。書き起こしは ElevenLabs Scribe で作り直したもの。
  - LibriTTS-R: Koizumi et al., "LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus", arXiv:2305.18802。
  - AISHELL-3: Shi et al., "AISHELL-3: A Multi-speaker Mandarin TTS Corpus and the Baselines", arXiv:2010.11567。
  - Common Voice: Ardila et al., "Common Voice: A Massively-Multilingual Speech Corpus", LREC 2020。
  - MoeSpeech: [litagin/moe-speech](https://huggingface.co/datasets/litagin/moe-speech)。
- 評価: FLEURS（Conneau et al., arXiv:2205.12446）。
- 評価の参照音声: ■つくよみちゃんコーパス（CV.夢前黎） https://tyc.rei-yumesaki.net/material/corpus/

## English

**Hojo-TTS-Light-V2-ja** is a continued-training of [HojoAI/Hojo-TTS-Light-V2](https://huggingface.co/HojoAI/Hojo-TTS-Light-V2) (revision `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`, Apache 2.0) for Japanese. **It is not an official HojoAI release**; we modified the upstream weights by continued training (NJ1 → NJ4) and extended the tokenizer with 43 kana.

- **Usage.** The repository loads with the upstream `infer.py` (CUDA) and `onnx/infer.py` (CPU) as is. Japanese text must be converted to the D-style katakana + accent notation with `hojo_jp.text` (Mecari). For chunking and reference denoising, use `hojo_jp` from the [fork](https://github.com/ayutaz/Hojo-TTS-Light-V2/tree/dev/japanese-adaptation) (section 2).
- **Recommended settings.** `chunk_max_chars: auto`, `stop_threshold` 0.3, `ref_denoise` for references that are not studio recordings.
- **Training data.** Japanese: game speech (gol-dataset) and MoeSpeech (both used under Japanese Copyright Act Art. 30-4), JA_Emilia_Yodas_266h (CC BY 4.0), Common Voice 17.0 ja (CC0). English/Chinese replay: Emilia-YODAS EN/ZH (CC BY 4.0), LibriTTS-R (CC BY 4.0), AISHELL-3 (Apache 2.0). **JSUT and JVS were not used.** No audio, features or speaker identities from the training data are distributed.
- **License.** Fine-tuned weights (LM, DiT, their ONNX exports, the tokenizer extension): **non-commercial use only** under [LICENSE.md](LICENSE.md) (based on CC BY-NC 4.0 with additional use restrictions). Unchanged upstream components (audio VAE, speaker encoder): Apache License 2.0 ([LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt)). Code: Apache 2.0. See [NOTICE.md](NOTICE.md) for attribution.
- **Prohibited use.** Voice cloning or impersonation without the speaker's explicit and lawful consent, fraud, misinformation, identifying or reproducing any speaker, character or voice actor in the training data (including re-identifying Common Voice contributors), and any use prohibited by the upstream model. Disclose synthetic speech where listeners might mistake it for a real recording.
