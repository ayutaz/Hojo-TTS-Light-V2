# Hojo-TTS-Light V2 公開チェックポイントの構成と Tokenizer の日本語対応

調査日: 2026-12-16
対象: Hugging Face `HojoAI/Hojo-TTS-Light-v2`（`download_model_from_hf.sh` が指定する repo id）
スナップショット: `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`

## 0. 結論（要点）

- `HojoAI/Hojo-TTS-Light-v2` と `HojoAI/Hojo-TTS-Light-V2` は同じリポジトリ（大文字小文字違いはリダイレクト）。`HojoAI/Hojo-TTS-Light` は **別モデル（V1）** で、構成も Tokenizer も V2 と互換性はない。
- 公開されているのは **蒸留済みの生徒モデル 1 つだけ**（`variant: "distill"`、export は `guidance_step`、guidance 2.0、既定の diffusion_steps は 1）。論文にある 10-step の教師モデルは公開されていない。
- パラメータ数（要素数）: LM（Qwen3 の backbone）は **86.53M**、DiT は **73.62M**（蒸留で追加された cfg/step embedding の 3.15M を除くと **70.47M**）。どちらも論文値 86.5M / 70.5M と一致する。
- ONNX は 6 個あり、CPU 推論（`onnx/infer.py`）に必要なものはすべてそろっている。ただし DiT の ONNX は 1-step 版だけ。また CPU 経路でも Torch の重み（`cuda/*`）を読むため、リポジトリ全体が必要になる。
- Tokenizer は SentencePiece の **BPE で、語彙は 16384**。byte_fallback は有効で、`<|endofprompt|>` を 1 個追加して計 16385 になる。これは text embedding の行数 16385 と **一致する**。
- 日本語への対応は **不十分**。仮名は単一文字のピースしかなく、平仮名は 86 字中 67 字、片仮名は 91 字中 67 字しか語彙にない（ホ・ヲ・ヤ・ユ・ヨ・ヘ・ヌ・ザ・ゼ・ゾ・ヴ などが欠けている）。漢字は簡体字中心で、JIS 第1水準のカバー率は 66.3%。欠けているのは主に日本の新字体（駅・円・広・県・絵 など）。未知の文字は `<unk>` にはならず、UTF-8 の 3 バイトに分解される（byte fallback）。
- 推奨方針: **片仮名読みを入力とし、欠けている仮名を added token として追加する**。追加した行は既存の仮名の埋め込みから初期化する。詳細は §5。

## 1. 重みのローカル保存場所とサイズ

- 既定の HF キャッシュに全量をダウンロード済み（`hf download HojoAI/Hojo-TTS-Light-v2`、`--local-dir` なし）。
  - スナップショット（他の担当もここを参照できる）:
    `/Users/s19447/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3/`
  - macOS の APFS は大文字小文字を区別しないので、`...-v2` と `...-V2` は同じディレクトリを指す。
  - 実体のブロブは新しいキャッシュレイアウトの共有ストア `~/.cache/huggingface/blobs/` にあり、スナップショットからシンボリックリンクで参照している。
- 合計は約 **2.41 GB**（2.2 GiB）。内訳は `cuda/` の safetensors が 0.96 GB、`onnx/` が 1.45 GB、その他は小さなファイル。
- ダウンロード後のディスク空きは約 21 GiB。
- `infer.py` に `--hf_model` で渡すときは、上のスナップショットのパスをそのまま使える（`./exported` にコピーする必要はない）。

### ファイル一覧

| パス | サイズ | 内容 |
|---|---:|---|
| `config.json` | 3.3 KB | アーキテクチャ設定。`variant: distill`、`inference_defaults`、`export.split_weights` |
| `export_meta.json` | 342 B | `variant: guidance_step`、`guidance: 2.0`、各部のテンソル数と要素数 |
| `cuda/llm/model.safetensors` | 173.6 MB | Qwen3 の backbone（7 層）、speaker linear、stop head、scalar。BF16 |
| `cuda/llm/online_adapters.safetensors` | 0.27 MB | `vae_to_lm`（64→1024）と `vae_input_norm`。F32 |
| `cuda/dit/model.safetensors` | 294.5 MB | flow-matching DiT ヘッド（4 層）。F32 |
| `cuda/locenc/model.safetensors` | 124.0 MB | local encoder（2 層）と `locenc_to_lm_proj`。F32 |
| `cuda/audio_vae/{model.safetensors,config.json,latent_stats.json}` | 262.4 MB | 音響 VAE（DAC 系、64 次元、12.5 Hz、24 kHz）。F32 |
| `cuda/speaker_encoder/{model.safetensors,config.json}` | 104.8 MB | Fbank ECAPA-TDNN（16 kHz、出力 256 次元）。F32 |
| `onnx/hojo_qwen_prefill.onnx` + `.json` | 279.1 MB | LM の prefill（入力は `inputs_embeds`、seq 長は可変） |
| `onnx/hojo_qwen_decode_{256,512,1024}.onnx` + `.json` | 279.4〜279.5 MB ×3 | LM の 1 フレーム decode。KV キャッシュは静的容量 |
| `onnx/hojo_dit_frame_cached_1.onnx` | 240.0 MB | DiT の 1-step サンプラ（1 フレーム分） |
| `onnx/audio_vae_decode_chunk.onnx` + `.json` | 92.2 MB | VAE デコーダのストリーミング版（状態 18 個、1 フレームで 1920 サンプル） |
| `tokenizer/tokenizer.model` | 0.47 MB | SentencePiece BPE |
| `tokenizer/{tokenizer_config,special_tokens_map,added_tokens}.json` | 小 | `HojoSentencePieceTokenizer`、`<|endofprompt|>`=16384 |

model card の要点: ライセンスは apache-2.0、言語は en/zh、24 kHz、64 次元の潜在を 12.5 Hz で扱う。構成は Qwen3 を枝刈りした LM、flow-matching DiT、stop head、別建ての speaker encoder、凍結した DAC 系コーデック。学習データは Emilia / MLS / LibriTTS-R で、日本語は評価にも明示的な学習データにも含まれていない。

## 2. パラメータ数の内訳

safetensors のヘッダ（全テンソルの shape）から集計した。全テンソルの一覧は付録 A にある。

| 区分 | 該当テンソル | 要素数 | dtype | 論文値との照合 |
|---|---|---:|---|---|
| **LM**（Qwen3 backbone） | `qwen_backbone.*`（7 層、hidden 1024、FFN 1536、16 heads / KV 4、head_dim 128） | **86.526M** | BF16 | 論文 86.5M と一致 |
| └ うち text embedding | `qwen_backbone.embed_tokens.weight` [16385, 1024] | 16.778M | BF16 | lm_head は tie（テンソルなし） |
| └ うち Transformer 層 | 1 層あたり 9.964M ×7 と final norm | 69.748M | BF16 | ONNX の prefill/decode の初期化子（69.75〜69.82M）と一致 |
| **DiT** | `head.*`（4 層、hidden 1024、FFN 4096、16 heads / KV 2、speaker AdaLN-Zero） | **73.615M** | F32 | 下の 2 行を除くと 70.467M で、論文 70.5M と一致 |
| └ 蒸留で追加された部分 | `head.cfg_strength_embedding.*`（1.05M）と `head.step_size_embedding.*`（2.10M） | 3.149M | F32 | 論文値に含まれていない |
| └ うち speaker AdaLN | `head.decoder.layers.*.speaker_adaln.weight` [6144, 256]×4 | 6.291M | F32 | |
| **stop head** | `stop_predictor`（Linear 1024→2、2 クラス） | 2,050 | BF16 | |
| **VAE encoder** | `encoder.block.*` と `encoder.fc_mu/fc_logvar` | 42.566M | F32 | 論文の 157M には含まれない（凍結コーデック） |
| **VAE decoder** | `decoder.model.*` | 23.030M | F32 | 同上 |
| **speaker encoder** | ECAPA-TDNN（channels 1152、emb 256、`num_batches_tracked` は I64） | 26.192M | F32 | 論文の 157M には含まれない |
| その他: locenc | `locenc.*`（2 層、hidden 1024、FFN 4096）と `locenc_to_lm_proj` | 31.007M | F32 | 論文の 157M には含まれない |
| その他: LM 入力アダプタ | `lm_speaker_linear`（256→1024、0.262M）、`vae_to_lm`（64→1024）、`vae_input_norm`（計 0.068M） | 0.330M | BF16/F32 | |
| その他: scalar | `speech_scaling_factor`、`speech_bias_factor` | 2 | F32 | `latent_stats.json` と同じ値 |
| **合計** | | **約 283.3M** | | 論文の「157M」は LM と DiT の合計 |

`export_meta.json` の値（llm 86.79M = backbone + speaker linear + stop + scalar、dit 73.615M、locenc 31.007M、adapter 0.068M）とも一致した。

補足: locenc の扱い
- `cuda/locenc` は `config.json` の `split_weights` に載っているが、公開推論経路では読まれていない。
  - `infer.py` → `model/hf_load.py` → `utils/infer_qwtts_rvq.py`（OnlineWavTts）は、llm + dit + online_adapters だけを結合してロードする。この経路では参照音声の潜在を `vae_to_lm` と `vae_input_norm` で LM に入れており、locenc は使わない（grep でも、この経路から locenc への参照はない）。
- locenc を使うのは `model/runtime.py` / `model/modeling/model.py`（HojoModel）の経路だけ。
  - この経路は `weights/tts/model.safetensors` という別のレイアウトを前提にしており、HF パッケージの `cuda/` 構成とはそのまま合わない。

## 3. 蒸留前か蒸留後か

**蒸留後（few-step の生徒）だけが公開されている。** 根拠は次のとおり。

- `config.json`: `"variant": "distill"`、`inference_defaults.diffusion_steps = 1`、`cfg_strength = 2.0`。`diff_dit_cfg_strength_embedding_enabled` と `diff_dit_step_size_embedding_enabled` はどちらも true。
- `export_meta.json`: `"variant": "guidance_step"`、`"guidance": 2.0`。`config.json` の `export.source` は "HojoAI Guidance-Step"。
- `model/hf_load.py`: `variant != "distill"` ならエラーにする。`--diffusion_steps` は 1/2/4 だけを受け付ける。CFG は embedding に焼き込んで（`distilled_cfg_strength`）、実行時の CFG は 0 にしている。
- DiT に step-size embedding と cfg-strength embedding（計 3.15M）があり、論文の 70.5M はそれを除いた値（教師の構成）と一致する。
- つまり 1 つの生徒の重みで 1/2/4 step に対応する（step-size 条件付き）。ただし ONNX は 1-step 版（`hojo_dit_frame_cached_1.onnx`）だけで、CPU 経路では `--diffusion_steps` は 1 しか選べない。
- 10-step の教師（model card では Seed-EN WER 1.85% / Seed-ZH CER 1.19% の構成）の重みは公開されていない。

## 4. ONNX の入出力

すべて opset 17、FLOAT32。数値は `onnx.load(load_external_data=False)` で取得した。

| ファイル | 入力 | 出力 | 初期化子 |
|---|---|---|---:|
| `hojo_qwen_prefill.onnx` | `inputs_embeds[1, seq, 1024]` | `hidden[*,1024]`、`present_k_i` / `present_v_i`（i=0..6）`[1,4,seq,128]` | 69.75M |
| `hojo_qwen_decode_{256,512,1024}.onnx` | `latent[1,64]`、`position[1]:INT64`、`past_k_i` / `past_v_i`（i=0..6）`[1,4,C,128]` | `hidden[1,1024]`、`present_k_i` / `present_v_i`（i=0..6） | 69.82M |
| `hojo_dit_frame_cached_1.onnx` | `noise[1,64]`、`hidden[1,1024]`、`previous[1,64]`、`times[1,1024]`、`delta[1,1024]`、`strength[1,1024]`、`step_condition[1,1024]`、`modulation[4,1,6144]` | `scaled_latent[1,64]` | 59.98M（time/delta/cfg/step の MLP と speaker AdaLN は Torch 側で前計算して入力で渡す） |
| `audio_vae_decode_chunk.onnx` | `latent[1,1,64]`、`state_in_0..17` | `pcm`（1 フレームで 1920 サンプル）、`state_out_0..17` | 23.02M（VAE decoder） |

日本語化への影響:
- prefill は `inputs_embeds` を受け取るので、**text embedding 表は ONNX に含まれていない**（Torch 側で引く）。
  - したがって語彙を追加しても、embedding を拡張するだけなら ONNX の作り直しは不要。
  - ただし LM 本体を fine-tune した場合は、qwen の prefill / decode の ONNX を作り直す必要がある。DiT を更新した場合は DiT の ONNX も作り直す必要がある。
- decode の入力は 64 次元の `latent` で、`vae_to_lm` を ONNX の中に含んでいる。

## 5. Tokenizer の日本語対応

### 5.1 仕様

- 種類: SentencePiece **BPE**（`model_type=2`）。`vocab_size=16384`、`byte_fallback=True`、`character_coverage=0.99995`。
  - 正規化は `nmt_nfkc`（全角の「！？（）」は半角に、「…」は「...」になる）。`add_dummy_prefix=True`、`split_by_unicode_script=True`、`split_digits=False`。
- ピースの種類: NORMAL 16113、BYTE 256（`<0x00>`〜`<0xFF>`、id 15〜270）、USER_DEFINED 11、CONTROL 3、UNKNOWN 1。UNUSED は 0。
- 特殊トークン:
  - id 0〜3: `<unk>`、`<s>`、`</s>`、`<pad>`
  - id 4〜14（user-defined）: `<|im_start|>`、`<|im_end|>`、`<|audio_start|>`、`<|audio_end|>`、`<|vision_pad|>`、`<|video_pad|>`、`<|vision_start|>`、`<|vision_end|>`、`<|audio_pad|>`、`<user_inst>`、`</user_inst>`
  - id 16384（HF の added token）: `<|endofprompt|>`
- 実際にプロンプトで使われる特殊トークンは `<|im_start|>`、`<|im_end|>`、`<|endofprompt|>` だけ（`model/modeling/processor.py`）。
  - プロンプト: `Transform the text into speech output, utilizing the distinct voice of the provided speech sample.\nvoice reference:\n<|im_start|>`、speaker、`<|im_end|>\n<|im_start|>`、参照音声の潜在、`<|im_end|>\ntext input:\n{target}\n<|endofprompt|>`
  - 推論時にテキスト正規化はかけていない（`text_normalization.py` は学習データ用で、NeMo / lingua に依存する）。
- 語彙の構成（NORMAL ピースの文字種）: ラテン 5535、CJK 8888（うち単漢字 5064）、平仮名 67、片仮名 67（どちらも単一文字だけで、仮名の多文字ピースはない）、混在 563、その他 915。
- **embedding の行数 16385 = SP の 16384 + `<|endofprompt|>` 1 個。ちょうど一致し、余りの行はない。**
  - `config.extended_vocab_size=16385`。
  - `model/tts/core/modeling.py::_construct_model` は、tokenizer 長が 16385 と違うと `resize_token_embeddings(len(tokenizer))` を自動で呼ぶ。トークンを追加すれば行も自動で増える（transformers 4.57 では平均値で初期化される）。

### 5.2 日本語文のトークン化結果

| 種類 | 文 | 文字数 | トークン数 | 比 | byte トークン | unk | byte に落ちた文字 |
|---|---|---:|---:|---:|---:|---:|---|
| ひらがな | きょうはとてもいいてんきですね。 | 16 | 17 | 1.06 | 0 | 0 | |
| カタカナ | コンピューターとインターネットのセキュリティ。 | 23 | 24 | 1.04 | 0 | 0 | |
| 漢字混じり | 東京駅から新幹線で大阪へ向かいました。 | 19 | 24 | 1.26 | 6 | 0 | 駅 幹 |
| 長音・促音 | ちょっと待ってー！すっごくおいしいケーキだよ。 | 23 | 24 | 1.04 | 0 | 0 | （「！」は NFKC で「!」になる） |
| 数字 | 2024年12月16日、午後3時45分に会議があります。 | 28 | 24 | 0.86 | 0 | 0 | （`▁202`、`4`、`12`、`16`、`4`、`5` のように分割が不規則） |
| 英数字混在 | iPhone 15 ProでYouTubeを見ながらGPT-4oを試した。 | 37 | 24 | 0.65 | 0 | 0 | |
| 国字・日本固有字 | 込み合う畑の峠道で、辻を曲がり枠の外へ匂いが漂う栃木県。 | 28 | 43 | 1.54 | 21 | 0 | 畑 峠 辻 枠 匂 栃 県 |
| 新字体 | 渋谷の広場で歩く様子を写真に撮り、気楽に楽しむ。 | 24 | 31 | 1.29 | 9 | 0 | 渋 広 歩 |
| 拗音・小書き | ヴァイオリンとフィギュアスケート、ジェットコースターでぴゃっと驚く。 | 34 | 39 | 1.15 | 6 | 0 | ヴ ぴ |
| 記号 | 「本当に？」と彼は言った…（笑）〜♪ | 18 | 23 | 1.28 | 6 | 0 | 〜 ♪ |
| 片仮名読み1 | キョーワ テンキガ イイデスネ。 | 16 | 17 | 1.06 | 0 | 0 | |
| 片仮名読み2 | トーキョーエキカラ シンカンセンデ オーサカエ ムカイマシタ。 | 31 | 32 | 1.03 | 0 | 0 | |
| 片仮名読み3 | ワタシワ ニホンゴノ オンセーゴーセーヲ ケンキューシテイマス。 | 32 | 37 | 1.16 | 6 | 0 | ホ ヲ |
| 参考: 中国語 | 下一班列车将在七点四十五分从二号站台出发。 | 21 | 19 | 0.90 | 0 | 0 | |
| 参考: 英語 | The next train leaves at 7:45 from platform two. | 48 | 14 | 0.29 | 0 | 0 | |

- **未知トークン（`<unk>`）は一度も出なかった**。byte_fallback により、語彙にない文字は UTF-8 の 3 バイト（`<0xE3><0x83><0x9B>` など）に分解される。
- decode の往復は、NFKC 正規化の差（！→!、…→...、（）→()）を除いて一致した。
- 仮名はすべて 1 文字 1 トークンで、BPE の結合は効かない。トークン数/文字数の比は、仮名だけの文で約 1.0〜1.16。
- 語彙にない仮名（26/86 + 24/91 字）:
  - 平仮名: ぃ ぅ ぉ ぢ づ **ぬ ぴ ぷ ぺ ぼ ぽ** ゅ **ゆ** ゎ ゐ ゑ ゔ ゕ ゖ
  - 片仮名: ゥ ォ **ザ ゼ ゾ** ヂ ヅ **ヌ ヘ ホ ヤ ユ ヨ** ヮ ヰ ヱ **ヲ ヴ** ヵ ヶ ヷ ヸ ヹ ヺ
  - 片仮名読みで頻出する **ホ・ヤ・ユ・ヨ・ヘ・ザ・ゼ・ゾ・ヌ・ヲ・ヴ** が欠けているので、片仮名読み入力ではこれらが毎回 byte 3 個になる。

### 5.3 漢字（簡体字と共通する字の扱い）

- JIS 第1水準漢字のうち、語彙にあるのは **1965/2965（66.3%）**、第2水準は 1089/3390（32.1%）。
- 第1水準で語彙にある 1965 字のうち 1815 字は GB2312（簡体字の文字集合）にもある。つまり **語彙にある漢字は、ほぼ「日中で字形が同じ字」**。
- 第1水準で欠けている 1000 字のうち、GB2312 で表せるのは 65 字だけ。欠けているのは、日本の新字体や旧字形（駅 円 広 県 絵 図 売 読 黒 歩 薬 鉄 単 総 権 歳 館 漢 観 額 など。中国語では驿 圆 广 县 绘 などの簡体字）と国字（畑 峠 辻 枠 匂 栃 働 など）が中心。
- 語彙の単漢字 5064 字のうち 2010 字は JIS X 0208 にない簡体字。日本語では使われない枠になる。
- 同じ字形の漢字（東 京 大 阪 新 線 年 月 日 会 議 など）は 1 トークンになるが、その埋め込みは **中国語の読みで学習されている**。漢字をそのまま入力すると中国語読みに引っ張られるおそれが強く、TTS の入力としては読みに変換すべき。

### 5.4 embedding の行の学習状態（未使用の予約枠があるか）

embedding の行の L2 ノルムで判定した。全体の平均は 1.136、中央値は 1.141。

| 群 | 行数 | 平均ノルム | 判定 |
|---|---:|---:|---|
| `<|im_start|>` / `<|im_end|>` / `<|endofprompt|>` | 3 | 1.43 / 1.46 / 1.37 | 学習済み |
| `<|audio_start|>`〜`</user_inst>`（id 6〜14） | 9 | 0.62〜0.66 | **未学習（使われていない予約枠）** |
| `<unk>` `<s>` `</s>` `<pad>` | 4 | 0.63〜0.83 | ほぼ未使用 |
| byte 256 | 256 | 0.86（`<0x00>` などは 0.63、`<0xE3>` 1.26、`<0xE5>`〜`<0xE9>` 1.35〜1.42、継続バイト `<0x80>`〜 1.3 前後） | 多バイト文字のバイトは学習されている。制御文字のバイトは未学習 |
| 仮名ピース | 134 | 1.18（0.96〜1.45） | 学習済み（Emilia などに混じった日本語由来と見られる） |
| 単漢字 | 5064 | 1.01 | 学習済み（ただし中国語として） |

- ノルムが 0.67 未満の「未学習らしい」行は 852 行。主に予約枠、制御バイト、出現の少ない BPE ピース。
- **すぐ流用できる予約枠は id 6〜14 の 9 個**。ただし欠けている仮名（実用上 17〜26 字）を収めるには足りない。
- SentencePiece 側に UNUSED のピースはない。embedding にも余りの行はない（16385 行ちょうど）。

### 5.5 推奨方針

1. **入力は片仮名読み（CuteTTS-jp 方式）を基本にする。** 漢字入力は、語彙のカバー率（第1水準で 66%）の点でも、中国語読みに引っ張られる点でも不利なので避ける。読みの付与には pyopenjtalk などを使う。
2. **欠けている仮名を added token として追加する**（`tokenizer.add_tokens([...])` で id 16385 以降になる）。
   - 最低限: ホ ヤ ユ ヨ ヘ ザ ゼ ゾ ヌ ヲ ヴ ゥ ォ ヂ ヅ。平仮名も使うなら ぬ ゆ ぼ ぽ ぴ ぷ ぺ ぃ ぅ ぉ ぢ づ ゔ も追加する。
   - `_construct_model` は tokenizer 長に合わせて embedding を自動で拡張する。`config.extended_vocab_size` は strict load のために 16385 のまま置いておき、ロードした後で拡張される。
   - 初期化: transformers の平均値初期化より、既存の仮名行の平均、または清音と濁点の対応（ホ←ボの行、ヤ←ャの行 など）から作るほうが望ましい。
   - added token は SentencePiece の NFKC を通らない。半角カナなどは前処理で NFKC 正規化しておく。
   - SP モデル自体を作り直す（.model の ModelProto に USER_DEFINED を追記する）方法もある。ただし HF の added token で足りる。
3. 予約枠の id 6〜14（9 個）は、アクセント句の境界や上昇・下降のマーカーなど **韻律記号の枠に流用** するのが有望。新しく行を足さずに済む。
4. byte fallback のままでも動作はするが、欠けている片仮名 1 字が 3 トークンになる。バイトの組み合わせが中国語の漢字（E3〜E9 系）と共有され、意味が曖昧になるので、日本語の fine-tune では避けるのが望ましい。
5. 語彙の構成を大きく変える（日本語専用の SentencePiece を作り直して embedding を初期化し直す）のは、データ量が十分にある場合の選択肢とする。ONNX の prefill は `inputs_embeds` を受け取るので、語彙の変更は ONNX の作り直しとは独立に扱える。

## 6. CPU（ONNX）推論の前提条件（実行はしていない）

- `onnx/infer.py` は `$HF_MODEL/onnx` から、`hojo_dit_frame_cached_1.onnx`、`audio_vae_decode_chunk.onnx`（+ .json）、`hojo_qwen_decode_{256,512,1024}.onnx`（+ .json）、`hojo_qwen_prefill.onnx`（+ .json）を読む。**これらはすべてリポジトリにある。**
- CPU 経路でも、まず `load_model_from_hf` で Torch のモデル全体を組み立てる。llm/dit/online_adapters は一時ファイルに結合する。
  - 読み込みでは `cuda/llm`、`cuda/dit`、`cuda/llm/online_adapters`、`cuda/audio_vae`、`cuda/speaker_encoder`、`tokenizer/`、`config.json` を使う。**ONNX だけでは動かない。**
  - すべてダウンロード済み。`--hf_model` にはスナップショットのパスを指定すればよい。
- 必要なパッケージ（`requirements.txt`）: torch 2.7.1 / torchaudio、onnxruntime 1.23.2、transformers 4.57.3、sentencepiece 0.2.1、soundfile、absl-py、peft、lightning、cattrs、wandb、loguru など。
  - onnxruntime の Provider は `CPUExecutionProvider` に固定されている（Mac の arm64 wheel がある）。
  - `utils/infer_qwtts_rvq.py` は CUDA がなければ CPU にフォールバックする。flash_attn も任意。
- 推論時に引数で読むのは参照音声だけ。参照音声の書き起こしはプロンプトに含まれない（`processor.py` の `_reference_prompt_segments` に参照テキストを入れる欄がない）。
  - model card には「reference transcript を与える」とあるが、公開コードでは使っていない。

## 7. 参考: `HojoAI/Hojo-TTS-Light`（V1）

- ONNX 4 つ（llm / encoder / decoder / speaker）と `voice.npz`、`tokenizer.json` という構成。
- Qwen3 は 17 層、hidden 512、vocab 17667。Tokenizer は `PreTrainedTokenizerFast`（tokenizers BPE、[START]/[STOP]/[UNK]）。
- V2 とは構成も Tokenizer も別物。V2 の README の HF リンクは V1 の repo（`HojoAI/Hojo-TTS-Light`）を指しているが、実際の V2 の重みは `-v2` の repo にある。

## 8. 再現用スクリプト

すべて scratchpad の `/private/tmp/claude-1518468357/s/561026675884/scratchpad/ckpt/scripts/` にある。scratchpad は揮発する。

- `st.py`: safetensors のヘッダを集計する
- `emb.py`: パラメータの内訳と embedding 行のノルムを出す
- `onnx_io.py`: ONNX の入出力を出す
- `tok.py`: SP モデルの仕様と語彙の文字種を出す
- `tok_ja.py`: 日本語文のトークン化
- 実行環境は uv の venv（`.../ckpt/venv`、Python 3.11、transformers 4.57.3、sentencepiece 0.2.1、onnx）

## 付録 A. safetensors 全テンソル一覧（名前 / shape / dtype / 要素数）

<details><summary><code>cuda/audio_vae/model.safetensors</code>（243 テンソル, 65.596M）</summary>

| name | shape | dtype | numel |
|---|---|---|---:|
| `decoder.model.0.bias` | [64] | F32 | 64 |
| `decoder.model.0.weight_g` | [64, 1, 1] | F32 | 64 |
| `decoder.model.0.weight_v` | [64, 1, 7] | F32 | 448 |
| `decoder.model.1.bias` | [1088] | F32 | 1,088 |
| `decoder.model.1.weight_g` | [1088, 1, 1] | F32 | 1,088 |
| `decoder.model.1.weight_v` | [1088, 64, 1] | F32 | 69,632 |
| `decoder.model.2.block.0.alpha` | [1, 1088, 1] | F32 | 1,088 |
| `decoder.model.2.block.1.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.1.weight_g` | [1088, 1, 1] | F32 | 1,088 |
| `decoder.model.2.block.1.weight_v` | [1088, 544, 32] | F32 | 18,939,904 |
| `decoder.model.2.block.2.block.0.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.2.block.2.block.1.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.2.block.1.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.2.block.2.block.1.weight_v` | [544, 1, 7] | F32 | 3,808 |
| `decoder.model.2.block.2.block.2.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.2.block.2.block.3.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.2.block.3.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.2.block.2.block.3.weight_v` | [544, 544, 1] | F32 | 295,936 |
| `decoder.model.2.block.3.block.0.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.2.block.3.block.1.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.3.block.1.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.2.block.3.block.1.weight_v` | [544, 1, 7] | F32 | 3,808 |
| `decoder.model.2.block.3.block.2.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.2.block.3.block.3.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.3.block.3.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.2.block.3.block.3.weight_v` | [544, 544, 1] | F32 | 295,936 |
| `decoder.model.2.block.4.block.0.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.2.block.4.block.1.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.4.block.1.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.2.block.4.block.1.weight_v` | [544, 1, 7] | F32 | 3,808 |
| `decoder.model.2.block.4.block.2.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.2.block.4.block.3.bias` | [544] | F32 | 544 |
| `decoder.model.2.block.4.block.3.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.2.block.4.block.3.weight_v` | [544, 544, 1] | F32 | 295,936 |
| `decoder.model.3.block.0.alpha` | [1, 544, 1] | F32 | 544 |
| `decoder.model.3.block.1.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.1.weight_g` | [544, 1, 1] | F32 | 544 |
| `decoder.model.3.block.1.weight_v` | [544, 272, 16] | F32 | 2,367,488 |
| `decoder.model.3.block.2.block.0.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.3.block.2.block.1.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.2.block.1.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.3.block.2.block.1.weight_v` | [272, 1, 7] | F32 | 1,904 |
| `decoder.model.3.block.2.block.2.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.3.block.2.block.3.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.2.block.3.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.3.block.2.block.3.weight_v` | [272, 272, 1] | F32 | 73,984 |
| `decoder.model.3.block.3.block.0.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.3.block.3.block.1.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.3.block.1.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.3.block.3.block.1.weight_v` | [272, 1, 7] | F32 | 1,904 |
| `decoder.model.3.block.3.block.2.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.3.block.3.block.3.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.3.block.3.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.3.block.3.block.3.weight_v` | [272, 272, 1] | F32 | 73,984 |
| `decoder.model.3.block.4.block.0.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.3.block.4.block.1.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.4.block.1.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.3.block.4.block.1.weight_v` | [272, 1, 7] | F32 | 1,904 |
| `decoder.model.3.block.4.block.2.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.3.block.4.block.3.bias` | [272] | F32 | 272 |
| `decoder.model.3.block.4.block.3.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.3.block.4.block.3.weight_v` | [272, 272, 1] | F32 | 73,984 |
| `decoder.model.4.block.0.alpha` | [1, 272, 1] | F32 | 272 |
| `decoder.model.4.block.1.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.1.weight_g` | [272, 1, 1] | F32 | 272 |
| `decoder.model.4.block.1.weight_v` | [272, 136, 10] | F32 | 369,920 |
| `decoder.model.4.block.2.block.0.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.4.block.2.block.1.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.2.block.1.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.4.block.2.block.1.weight_v` | [136, 1, 7] | F32 | 952 |
| `decoder.model.4.block.2.block.2.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.4.block.2.block.3.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.2.block.3.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.4.block.2.block.3.weight_v` | [136, 136, 1] | F32 | 18,496 |
| `decoder.model.4.block.3.block.0.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.4.block.3.block.1.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.3.block.1.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.4.block.3.block.1.weight_v` | [136, 1, 7] | F32 | 952 |
| `decoder.model.4.block.3.block.2.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.4.block.3.block.3.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.3.block.3.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.4.block.3.block.3.weight_v` | [136, 136, 1] | F32 | 18,496 |
| `decoder.model.4.block.4.block.0.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.4.block.4.block.1.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.4.block.1.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.4.block.4.block.1.weight_v` | [136, 1, 7] | F32 | 952 |
| `decoder.model.4.block.4.block.2.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.4.block.4.block.3.bias` | [136] | F32 | 136 |
| `decoder.model.4.block.4.block.3.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.4.block.4.block.3.weight_v` | [136, 136, 1] | F32 | 18,496 |
| `decoder.model.5.block.0.alpha` | [1, 136, 1] | F32 | 136 |
| `decoder.model.5.block.1.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.1.weight_g` | [136, 1, 1] | F32 | 136 |
| `decoder.model.5.block.1.weight_v` | [136, 68, 6] | F32 | 55,488 |
| `decoder.model.5.block.2.block.0.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.5.block.2.block.1.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.2.block.1.weight_g` | [68, 1, 1] | F32 | 68 |
| `decoder.model.5.block.2.block.1.weight_v` | [68, 1, 7] | F32 | 476 |
| `decoder.model.5.block.2.block.2.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.5.block.2.block.3.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.2.block.3.weight_g` | [68, 1, 1] | F32 | 68 |
| `decoder.model.5.block.2.block.3.weight_v` | [68, 68, 1] | F32 | 4,624 |
| `decoder.model.5.block.3.block.0.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.5.block.3.block.1.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.3.block.1.weight_g` | [68, 1, 1] | F32 | 68 |
| `decoder.model.5.block.3.block.1.weight_v` | [68, 1, 7] | F32 | 476 |
| `decoder.model.5.block.3.block.2.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.5.block.3.block.3.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.3.block.3.weight_g` | [68, 1, 1] | F32 | 68 |
| `decoder.model.5.block.3.block.3.weight_v` | [68, 68, 1] | F32 | 4,624 |
| `decoder.model.5.block.4.block.0.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.5.block.4.block.1.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.4.block.1.weight_g` | [68, 1, 1] | F32 | 68 |
| `decoder.model.5.block.4.block.1.weight_v` | [68, 1, 7] | F32 | 476 |
| `decoder.model.5.block.4.block.2.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.5.block.4.block.3.bias` | [68] | F32 | 68 |
| `decoder.model.5.block.4.block.3.weight_g` | [68, 1, 1] | F32 | 68 |
| `decoder.model.5.block.4.block.3.weight_v` | [68, 68, 1] | F32 | 4,624 |
| `decoder.model.6.alpha` | [1, 68, 1] | F32 | 68 |
| `decoder.model.7.bias` | [1] | F32 | 1 |
| `decoder.model.7.weight_g` | [1, 1, 1] | F32 | 1 |
| `decoder.model.7.weight_v` | [1, 68, 7] | F32 | 476 |
| `encoder.block.0.bias` | [92] | F32 | 92 |
| `encoder.block.0.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.0.weight_v` | [92, 1, 7] | F32 | 644 |
| `encoder.block.1.block.0.block.0.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.0.block.1.bias` | [92] | F32 | 92 |
| `encoder.block.1.block.0.block.1.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.1.block.0.block.1.weight_v` | [92, 1, 7] | F32 | 644 |
| `encoder.block.1.block.0.block.2.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.0.block.3.bias` | [92] | F32 | 92 |
| `encoder.block.1.block.0.block.3.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.1.block.0.block.3.weight_v` | [92, 92, 1] | F32 | 8,464 |
| `encoder.block.1.block.1.block.0.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.1.block.1.bias` | [92] | F32 | 92 |
| `encoder.block.1.block.1.block.1.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.1.block.1.block.1.weight_v` | [92, 1, 7] | F32 | 644 |
| `encoder.block.1.block.1.block.2.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.1.block.3.bias` | [92] | F32 | 92 |
| `encoder.block.1.block.1.block.3.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.1.block.1.block.3.weight_v` | [92, 92, 1] | F32 | 8,464 |
| `encoder.block.1.block.2.block.0.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.2.block.1.bias` | [92] | F32 | 92 |
| `encoder.block.1.block.2.block.1.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.1.block.2.block.1.weight_v` | [92, 1, 7] | F32 | 644 |
| `encoder.block.1.block.2.block.2.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.2.block.3.bias` | [92] | F32 | 92 |
| `encoder.block.1.block.2.block.3.weight_g` | [92, 1, 1] | F32 | 92 |
| `encoder.block.1.block.2.block.3.weight_v` | [92, 92, 1] | F32 | 8,464 |
| `encoder.block.1.block.3.alpha` | [1, 92, 1] | F32 | 92 |
| `encoder.block.1.block.4.bias` | [184] | F32 | 184 |
| `encoder.block.1.block.4.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.1.block.4.weight_v` | [184, 92, 6] | F32 | 101,568 |
| `encoder.block.2.block.0.block.0.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.0.block.1.bias` | [184] | F32 | 184 |
| `encoder.block.2.block.0.block.1.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.2.block.0.block.1.weight_v` | [184, 1, 7] | F32 | 1,288 |
| `encoder.block.2.block.0.block.2.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.0.block.3.bias` | [184] | F32 | 184 |
| `encoder.block.2.block.0.block.3.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.2.block.0.block.3.weight_v` | [184, 184, 1] | F32 | 33,856 |
| `encoder.block.2.block.1.block.0.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.1.block.1.bias` | [184] | F32 | 184 |
| `encoder.block.2.block.1.block.1.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.2.block.1.block.1.weight_v` | [184, 1, 7] | F32 | 1,288 |
| `encoder.block.2.block.1.block.2.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.1.block.3.bias` | [184] | F32 | 184 |
| `encoder.block.2.block.1.block.3.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.2.block.1.block.3.weight_v` | [184, 184, 1] | F32 | 33,856 |
| `encoder.block.2.block.2.block.0.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.2.block.1.bias` | [184] | F32 | 184 |
| `encoder.block.2.block.2.block.1.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.2.block.2.block.1.weight_v` | [184, 1, 7] | F32 | 1,288 |
| `encoder.block.2.block.2.block.2.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.2.block.3.bias` | [184] | F32 | 184 |
| `encoder.block.2.block.2.block.3.weight_g` | [184, 1, 1] | F32 | 184 |
| `encoder.block.2.block.2.block.3.weight_v` | [184, 184, 1] | F32 | 33,856 |
| `encoder.block.2.block.3.alpha` | [1, 184, 1] | F32 | 184 |
| `encoder.block.2.block.4.bias` | [368] | F32 | 368 |
| `encoder.block.2.block.4.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.2.block.4.weight_v` | [368, 184, 10] | F32 | 677,120 |
| `encoder.block.3.block.0.block.0.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.0.block.1.bias` | [368] | F32 | 368 |
| `encoder.block.3.block.0.block.1.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.3.block.0.block.1.weight_v` | [368, 1, 7] | F32 | 2,576 |
| `encoder.block.3.block.0.block.2.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.0.block.3.bias` | [368] | F32 | 368 |
| `encoder.block.3.block.0.block.3.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.3.block.0.block.3.weight_v` | [368, 368, 1] | F32 | 135,424 |
| `encoder.block.3.block.1.block.0.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.1.block.1.bias` | [368] | F32 | 368 |
| `encoder.block.3.block.1.block.1.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.3.block.1.block.1.weight_v` | [368, 1, 7] | F32 | 2,576 |
| `encoder.block.3.block.1.block.2.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.1.block.3.bias` | [368] | F32 | 368 |
| `encoder.block.3.block.1.block.3.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.3.block.1.block.3.weight_v` | [368, 368, 1] | F32 | 135,424 |
| `encoder.block.3.block.2.block.0.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.2.block.1.bias` | [368] | F32 | 368 |
| `encoder.block.3.block.2.block.1.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.3.block.2.block.1.weight_v` | [368, 1, 7] | F32 | 2,576 |
| `encoder.block.3.block.2.block.2.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.2.block.3.bias` | [368] | F32 | 368 |
| `encoder.block.3.block.2.block.3.weight_g` | [368, 1, 1] | F32 | 368 |
| `encoder.block.3.block.2.block.3.weight_v` | [368, 368, 1] | F32 | 135,424 |
| `encoder.block.3.block.3.alpha` | [1, 368, 1] | F32 | 368 |
| `encoder.block.3.block.4.bias` | [736] | F32 | 736 |
| `encoder.block.3.block.4.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.3.block.4.weight_v` | [736, 368, 16] | F32 | 4,333,568 |
| `encoder.block.4.block.0.block.0.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.0.block.1.bias` | [736] | F32 | 736 |
| `encoder.block.4.block.0.block.1.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.4.block.0.block.1.weight_v` | [736, 1, 7] | F32 | 5,152 |
| `encoder.block.4.block.0.block.2.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.0.block.3.bias` | [736] | F32 | 736 |
| `encoder.block.4.block.0.block.3.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.4.block.0.block.3.weight_v` | [736, 736, 1] | F32 | 541,696 |
| `encoder.block.4.block.1.block.0.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.1.block.1.bias` | [736] | F32 | 736 |
| `encoder.block.4.block.1.block.1.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.4.block.1.block.1.weight_v` | [736, 1, 7] | F32 | 5,152 |
| `encoder.block.4.block.1.block.2.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.1.block.3.bias` | [736] | F32 | 736 |
| `encoder.block.4.block.1.block.3.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.4.block.1.block.3.weight_v` | [736, 736, 1] | F32 | 541,696 |
| `encoder.block.4.block.2.block.0.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.2.block.1.bias` | [736] | F32 | 736 |
| `encoder.block.4.block.2.block.1.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.4.block.2.block.1.weight_v` | [736, 1, 7] | F32 | 5,152 |
| `encoder.block.4.block.2.block.2.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.2.block.3.bias` | [736] | F32 | 736 |
| `encoder.block.4.block.2.block.3.weight_g` | [736, 1, 1] | F32 | 736 |
| `encoder.block.4.block.2.block.3.weight_v` | [736, 736, 1] | F32 | 541,696 |
| `encoder.block.4.block.3.alpha` | [1, 736, 1] | F32 | 736 |
| `encoder.block.4.block.4.bias` | [1472] | F32 | 1,472 |
| `encoder.block.4.block.4.weight_g` | [1472, 1, 1] | F32 | 1,472 |
| `encoder.block.4.block.4.weight_v` | [1472, 736, 32] | F32 | 34,668,544 |
| `encoder.fc_logvar.bias` | [64] | F32 | 64 |
| `encoder.fc_logvar.weight_g` | [64, 1, 1] | F32 | 64 |
| `encoder.fc_logvar.weight_v` | [64, 1472, 3] | F32 | 282,624 |
| `encoder.fc_mu.bias` | [64] | F32 | 64 |
| `encoder.fc_mu.weight_g` | [64, 1, 1] | F32 | 64 |
| `encoder.fc_mu.weight_v` | [64, 1472, 3] | F32 | 282,624 |

</details>

<details><summary><code>cuda/dit/model.safetensors</code>（61 テンソル, 73.615M）</summary>

| name | shape | dtype | numel |
|---|---|---|---:|
| `head.cfg_strength_embedding.0.weight` | [1024, 1] | F32 | 1,024 |
| `head.cfg_strength_embedding.2.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.cond_proj.bias` | [1024] | F32 | 1,024 |
| `head.cond_proj.weight` | [1024, 64] | F32 | 65,536 |
| `head.decoder.layers.0.input_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.0.mlp.down_proj.weight` | [1024, 4096] | F32 | 4,194,304 |
| `head.decoder.layers.0.mlp.gate_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.0.mlp.up_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.0.post_attention_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.0.self_attn.k_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.0.self_attn.o_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.0.self_attn.q_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.0.self_attn.v_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.0.speaker_adaln.weight` | [6144, 256] | F32 | 1,572,864 |
| `head.decoder.layers.1.input_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.1.mlp.down_proj.weight` | [1024, 4096] | F32 | 4,194,304 |
| `head.decoder.layers.1.mlp.gate_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.1.mlp.up_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.1.post_attention_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.1.self_attn.k_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.1.self_attn.o_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.1.self_attn.q_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.1.self_attn.v_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.1.speaker_adaln.weight` | [6144, 256] | F32 | 1,572,864 |
| `head.decoder.layers.2.input_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.2.mlp.down_proj.weight` | [1024, 4096] | F32 | 4,194,304 |
| `head.decoder.layers.2.mlp.gate_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.2.mlp.up_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.2.post_attention_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.2.self_attn.k_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.2.self_attn.o_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.2.self_attn.q_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.2.self_attn.v_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.2.speaker_adaln.weight` | [6144, 256] | F32 | 1,572,864 |
| `head.decoder.layers.3.input_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.3.mlp.down_proj.weight` | [1024, 4096] | F32 | 4,194,304 |
| `head.decoder.layers.3.mlp.gate_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.3.mlp.up_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `head.decoder.layers.3.post_attention_layernorm.weight` | [1024] | F32 | 1,024 |
| `head.decoder.layers.3.self_attn.k_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.3.self_attn.o_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.3.self_attn.q_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.decoder.layers.3.self_attn.v_proj.weight` | [128, 1024] | F32 | 131,072 |
| `head.decoder.layers.3.speaker_adaln.weight` | [6144, 256] | F32 | 1,572,864 |
| `head.decoder.norm.weight` | [1024] | F32 | 1,024 |
| `head.delta_time_mlp.linear_1.bias` | [1024] | F32 | 1,024 |
| `head.delta_time_mlp.linear_1.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.delta_time_mlp.linear_2.bias` | [1024] | F32 | 1,024 |
| `head.delta_time_mlp.linear_2.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.in_proj.bias` | [1024] | F32 | 1,024 |
| `head.in_proj.weight` | [1024, 64] | F32 | 65,536 |
| `head.out_proj.bias` | [64] | F32 | 64 |
| `head.out_proj.weight` | [64, 1024] | F32 | 65,536 |
| `head.step_size_embedding.linear_1.bias` | [1024] | F32 | 1,024 |
| `head.step_size_embedding.linear_1.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.step_size_embedding.linear_2.bias` | [1024] | F32 | 1,024 |
| `head.step_size_embedding.linear_2.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.time_mlp.linear_1.bias` | [1024] | F32 | 1,024 |
| `head.time_mlp.linear_1.weight` | [1024, 1024] | F32 | 1,048,576 |
| `head.time_mlp.linear_2.bias` | [1024] | F32 | 1,024 |
| `head.time_mlp.linear_2.weight` | [1024, 1024] | F32 | 1,048,576 |

</details>

<details><summary><code>cuda/llm/model.safetensors</code>（84 テンソル, 86.790M）</summary>

| name | shape | dtype | numel |
|---|---|---|---:|
| `speech_bias_factor` | [] | F32 | 1 |
| `speech_scaling_factor` | [] | F32 | 1 |
| `lm_speaker_linear.weight` | [1024, 256] | BF16 | 262,144 |
| `qwen_backbone.embed_tokens.weight` | [16385, 1024] | BF16 | 16,778,240 |
| `qwen_backbone.layers.0.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.0.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.0.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.0.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.0.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.0.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.0.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.0.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.0.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.0.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.0.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.1.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.1.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.1.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.1.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.1.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.1.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.1.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.1.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.1.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.1.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.1.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.2.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.2.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.2.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.2.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.2.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.2.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.2.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.2.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.2.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.2.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.2.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.3.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.3.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.3.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.3.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.3.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.3.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.3.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.3.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.3.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.3.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.3.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.4.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.4.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.4.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.4.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.4.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.4.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.4.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.4.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.4.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.4.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.4.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.5.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.5.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.5.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.5.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.5.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.5.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.5.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.5.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.5.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.5.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.5.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.6.input_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.6.mlp.down_proj.weight` | [1024, 1536] | BF16 | 1,572,864 |
| `qwen_backbone.layers.6.mlp.gate_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.6.mlp.up_proj.weight` | [1536, 1024] | BF16 | 1,572,864 |
| `qwen_backbone.layers.6.post_attention_layernorm.weight` | [1024] | BF16 | 1,024 |
| `qwen_backbone.layers.6.self_attn.k_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.6.self_attn.k_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.layers.6.self_attn.o_proj.weight` | [1024, 2048] | BF16 | 2,097,152 |
| `qwen_backbone.layers.6.self_attn.q_norm.weight` | [128] | BF16 | 128 |
| `qwen_backbone.layers.6.self_attn.q_proj.weight` | [2048, 1024] | BF16 | 2,097,152 |
| `qwen_backbone.layers.6.self_attn.v_proj.weight` | [512, 1024] | BF16 | 524,288 |
| `qwen_backbone.norm.weight` | [1024] | BF16 | 1,024 |
| `stop_predictor.bias` | [2] | BF16 | 2 |
| `stop_predictor.weight` | [2, 1024] | BF16 | 2,048 |

</details>

<details><summary><code>cuda/llm/online_adapters.safetensors</code>（3 テンソル, 0.068M）</summary>

| name | shape | dtype | numel |
|---|---|---|---:|
| `vae_input_norm.bias` | [1024] | F32 | 1,024 |
| `vae_input_norm.weight` | [1024] | F32 | 1,024 |
| `vae_to_lm.weight` | [1024, 64] | F32 | 65,536 |

</details>

<details><summary><code>cuda/locenc/model.safetensors</code>（24 テンソル, 31.007M）</summary>

| name | shape | dtype | numel |
|---|---|---|---:|
| `locenc.encoder.layers.0.input_layernorm.weight` | [1024] | F32 | 1,024 |
| `locenc.encoder.layers.0.mlp.down_proj.weight` | [1024, 4096] | F32 | 4,194,304 |
| `locenc.encoder.layers.0.mlp.gate_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `locenc.encoder.layers.0.mlp.up_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `locenc.encoder.layers.0.post_attention_layernorm.weight` | [1024] | F32 | 1,024 |
| `locenc.encoder.layers.0.self_attn.k_proj.weight` | [128, 1024] | F32 | 131,072 |
| `locenc.encoder.layers.0.self_attn.o_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `locenc.encoder.layers.0.self_attn.q_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `locenc.encoder.layers.0.self_attn.v_proj.weight` | [128, 1024] | F32 | 131,072 |
| `locenc.encoder.layers.1.input_layernorm.weight` | [1024] | F32 | 1,024 |
| `locenc.encoder.layers.1.mlp.down_proj.weight` | [1024, 4096] | F32 | 4,194,304 |
| `locenc.encoder.layers.1.mlp.gate_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `locenc.encoder.layers.1.mlp.up_proj.weight` | [4096, 1024] | F32 | 4,194,304 |
| `locenc.encoder.layers.1.post_attention_layernorm.weight` | [1024] | F32 | 1,024 |
| `locenc.encoder.layers.1.self_attn.k_proj.weight` | [128, 1024] | F32 | 131,072 |
| `locenc.encoder.layers.1.self_attn.o_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `locenc.encoder.layers.1.self_attn.q_proj.weight` | [1024, 1024] | F32 | 1,048,576 |
| `locenc.encoder.layers.1.self_attn.v_proj.weight` | [128, 1024] | F32 | 131,072 |
| `locenc.encoder.norm.weight` | [1024] | F32 | 1,024 |
| `locenc.in_proj.bias` | [1024] | F32 | 1,024 |
| `locenc.in_proj.weight` | [1024, 64] | F32 | 65,536 |
| `locenc.special_token` | [1, 1, 1, 1024] | F32 | 1,024 |
| `locenc_to_lm_proj.bias` | [1024] | F32 | 1,024 |
| `locenc_to_lm_proj.weight` | [1024, 1024] | F32 | 1,048,576 |

</details>

<details><summary><code>cuda/speaker_encoder/model.safetensors</code>（221 テンソル, 26.192M）</summary>

| name | shape | dtype | numel |
|---|---|---|---:|
| `bn.num_batches_tracked` | [] | I64 | 1 |
| `layer1.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer2.conv1.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer2.conv2.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.0.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.1.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.2.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.3.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.4.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.5.num_batches_tracked` | [] | I64 | 1 |
| `layer2.res2.bns.6.num_batches_tracked` | [] | I64 | 1 |
| `layer3.conv1.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer3.conv2.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.0.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.1.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.2.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.3.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.4.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.5.num_batches_tracked` | [] | I64 | 1 |
| `layer3.res2.bns.6.num_batches_tracked` | [] | I64 | 1 |
| `layer4.conv1.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer4.conv2.bn.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.0.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.1.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.2.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.3.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.4.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.5.num_batches_tracked` | [] | I64 | 1 |
| `layer4.res2.bns.6.num_batches_tracked` | [] | I64 | 1 |
| `bn.bias` | [6912] | F32 | 6,912 |
| `bn.running_mean` | [6912] | F32 | 6,912 |
| `bn.running_var` | [6912] | F32 | 6,912 |
| `bn.weight` | [6912] | F32 | 6,912 |
| `conv.bias` | [3456] | F32 | 3,456 |
| `conv.weight` | [3456, 3456, 1] | F32 | 11,943,936 |
| `layer1.bn.bias` | [1152] | F32 | 1,152 |
| `layer1.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer1.bn.running_var` | [1152] | F32 | 1,152 |
| `layer1.bn.weight` | [1152] | F32 | 1,152 |
| `layer1.conv.bias` | [1152] | F32 | 1,152 |
| `layer1.conv.weight` | [1152, 80, 5] | F32 | 460,800 |
| `layer2.conv1.bn.bias` | [1152] | F32 | 1,152 |
| `layer2.conv1.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer2.conv1.bn.running_var` | [1152] | F32 | 1,152 |
| `layer2.conv1.bn.weight` | [1152] | F32 | 1,152 |
| `layer2.conv1.conv.bias` | [1152] | F32 | 1,152 |
| `layer2.conv1.conv.weight` | [1152, 1152, 1] | F32 | 1,327,104 |
| `layer2.conv2.bn.bias` | [1152] | F32 | 1,152 |
| `layer2.conv2.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer2.conv2.bn.running_var` | [1152] | F32 | 1,152 |
| `layer2.conv2.bn.weight` | [1152] | F32 | 1,152 |
| `layer2.conv2.conv.bias` | [1152] | F32 | 1,152 |
| `layer2.conv2.conv.weight` | [1152, 1152, 1] | F32 | 1,327,104 |
| `layer2.res2.bns.0.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.0.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.0.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.0.weight` | [144] | F32 | 144 |
| `layer2.res2.bns.1.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.1.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.1.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.1.weight` | [144] | F32 | 144 |
| `layer2.res2.bns.2.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.2.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.2.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.2.weight` | [144] | F32 | 144 |
| `layer2.res2.bns.3.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.3.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.3.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.3.weight` | [144] | F32 | 144 |
| `layer2.res2.bns.4.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.4.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.4.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.4.weight` | [144] | F32 | 144 |
| `layer2.res2.bns.5.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.5.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.5.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.5.weight` | [144] | F32 | 144 |
| `layer2.res2.bns.6.bias` | [144] | F32 | 144 |
| `layer2.res2.bns.6.running_mean` | [144] | F32 | 144 |
| `layer2.res2.bns.6.running_var` | [144] | F32 | 144 |
| `layer2.res2.bns.6.weight` | [144] | F32 | 144 |
| `layer2.res2.convs.0.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.0.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.res2.convs.1.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.1.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.res2.convs.2.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.2.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.res2.convs.3.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.3.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.res2.convs.4.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.4.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.res2.convs.5.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.5.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.res2.convs.6.bias` | [144] | F32 | 144 |
| `layer2.res2.convs.6.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer2.se.linear1.bias` | [128] | F32 | 128 |
| `layer2.se.linear1.weight` | [128, 1152] | F32 | 147,456 |
| `layer2.se.linear2.bias` | [1152] | F32 | 1,152 |
| `layer2.se.linear2.weight` | [1152, 128] | F32 | 147,456 |
| `layer3.conv1.bn.bias` | [1152] | F32 | 1,152 |
| `layer3.conv1.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer3.conv1.bn.running_var` | [1152] | F32 | 1,152 |
| `layer3.conv1.bn.weight` | [1152] | F32 | 1,152 |
| `layer3.conv1.conv.bias` | [1152] | F32 | 1,152 |
| `layer3.conv1.conv.weight` | [1152, 1152, 1] | F32 | 1,327,104 |
| `layer3.conv2.bn.bias` | [1152] | F32 | 1,152 |
| `layer3.conv2.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer3.conv2.bn.running_var` | [1152] | F32 | 1,152 |
| `layer3.conv2.bn.weight` | [1152] | F32 | 1,152 |
| `layer3.conv2.conv.bias` | [1152] | F32 | 1,152 |
| `layer3.conv2.conv.weight` | [1152, 1152, 1] | F32 | 1,327,104 |
| `layer3.res2.bns.0.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.0.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.0.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.0.weight` | [144] | F32 | 144 |
| `layer3.res2.bns.1.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.1.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.1.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.1.weight` | [144] | F32 | 144 |
| `layer3.res2.bns.2.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.2.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.2.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.2.weight` | [144] | F32 | 144 |
| `layer3.res2.bns.3.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.3.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.3.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.3.weight` | [144] | F32 | 144 |
| `layer3.res2.bns.4.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.4.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.4.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.4.weight` | [144] | F32 | 144 |
| `layer3.res2.bns.5.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.5.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.5.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.5.weight` | [144] | F32 | 144 |
| `layer3.res2.bns.6.bias` | [144] | F32 | 144 |
| `layer3.res2.bns.6.running_mean` | [144] | F32 | 144 |
| `layer3.res2.bns.6.running_var` | [144] | F32 | 144 |
| `layer3.res2.bns.6.weight` | [144] | F32 | 144 |
| `layer3.res2.convs.0.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.0.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.res2.convs.1.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.1.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.res2.convs.2.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.2.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.res2.convs.3.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.3.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.res2.convs.4.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.4.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.res2.convs.5.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.5.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.res2.convs.6.bias` | [144] | F32 | 144 |
| `layer3.res2.convs.6.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer3.se.linear1.bias` | [128] | F32 | 128 |
| `layer3.se.linear1.weight` | [128, 1152] | F32 | 147,456 |
| `layer3.se.linear2.bias` | [1152] | F32 | 1,152 |
| `layer3.se.linear2.weight` | [1152, 128] | F32 | 147,456 |
| `layer4.conv1.bn.bias` | [1152] | F32 | 1,152 |
| `layer4.conv1.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer4.conv1.bn.running_var` | [1152] | F32 | 1,152 |
| `layer4.conv1.bn.weight` | [1152] | F32 | 1,152 |
| `layer4.conv1.conv.bias` | [1152] | F32 | 1,152 |
| `layer4.conv1.conv.weight` | [1152, 1152, 1] | F32 | 1,327,104 |
| `layer4.conv2.bn.bias` | [1152] | F32 | 1,152 |
| `layer4.conv2.bn.running_mean` | [1152] | F32 | 1,152 |
| `layer4.conv2.bn.running_var` | [1152] | F32 | 1,152 |
| `layer4.conv2.bn.weight` | [1152] | F32 | 1,152 |
| `layer4.conv2.conv.bias` | [1152] | F32 | 1,152 |
| `layer4.conv2.conv.weight` | [1152, 1152, 1] | F32 | 1,327,104 |
| `layer4.res2.bns.0.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.0.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.0.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.0.weight` | [144] | F32 | 144 |
| `layer4.res2.bns.1.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.1.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.1.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.1.weight` | [144] | F32 | 144 |
| `layer4.res2.bns.2.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.2.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.2.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.2.weight` | [144] | F32 | 144 |
| `layer4.res2.bns.3.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.3.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.3.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.3.weight` | [144] | F32 | 144 |
| `layer4.res2.bns.4.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.4.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.4.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.4.weight` | [144] | F32 | 144 |
| `layer4.res2.bns.5.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.5.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.5.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.5.weight` | [144] | F32 | 144 |
| `layer4.res2.bns.6.bias` | [144] | F32 | 144 |
| `layer4.res2.bns.6.running_mean` | [144] | F32 | 144 |
| `layer4.res2.bns.6.running_var` | [144] | F32 | 144 |
| `layer4.res2.bns.6.weight` | [144] | F32 | 144 |
| `layer4.res2.convs.0.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.0.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.res2.convs.1.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.1.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.res2.convs.2.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.2.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.res2.convs.3.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.3.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.res2.convs.4.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.4.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.res2.convs.5.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.5.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.res2.convs.6.bias` | [144] | F32 | 144 |
| `layer4.res2.convs.6.weight` | [144, 144, 3] | F32 | 62,208 |
| `layer4.se.linear1.bias` | [128] | F32 | 128 |
| `layer4.se.linear1.weight` | [128, 1152] | F32 | 147,456 |
| `layer4.se.linear2.bias` | [1152] | F32 | 1,152 |
| `layer4.se.linear2.weight` | [1152, 128] | F32 | 147,456 |
| `linear.bias` | [256] | F32 | 256 |
| `linear.weight` | [256, 6912] | F32 | 1,769,472 |
| `pooling.linear1.bias` | [128] | F32 | 128 |
| `pooling.linear1.weight` | [128, 10368, 1] | F32 | 1,327,104 |
| `pooling.linear2.bias` | [3456] | F32 | 3,456 |
| `pooling.linear2.weight` | [3456, 128, 1] | F32 | 442,368 |

</details>
