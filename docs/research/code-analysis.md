# Hojo-TTS-Light V2 公式コード調査（日本語継続学習のための事前調査）

- 対象: `/Users/s19447/Desktop/Hojo-TTS-Light-V2`（commit `80f43bd`、読むだけ。コードは未変更）
- 調査日: 2026-12-16
- モデル重みは自分ではダウンロードしていない。別の担当がすでに取得していた HF キャッシュ（`~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb.../`）の `config.json`、`export_meta.json`、safetensors のヘッダ、`tokenizer.model` を読むだけで確認した。確認できなかった箇所は「推定」と書く。
- 行番号は調査時点のもの。`modeling.py` は `model/tts/core/modeling.py` を指す。

---

## 0. 結論の要約

1. **V2 の本番推論（`infer.py`）は `modeling.py` の `OnlineWavTtsModel` を使う。** 構成は「AudioVAE の mu（64次元、12.5 Hz）→ `vae_to_lm`（Linear + LayerNorm）→ Qwen3 型 LM（7層）→ フレーム単位の DiT（patch_size=1）→ AudioVAE decoder」。1 LM ステップで 1 フレーム（80 ms）を出す。
2. リポジトリには**推論系が2つ**ある。
   - (B) **V2 経路（実際に使う）**: `infer.py` → `model/hf_load.py` → `utils/infer_qwtts_rvq.py` → `modeling.OnlineWavTtsModel` → `model/engine.py`（CUDA Graph）。
   - (A) **旧経路（V2 パッケージでは動かない見込み）**: `model/cli.py` / `model/api.py` → `model/runtime.py` → `model/modeling/model.py: HojoModel`（LocEnc、patch_size=2、6.25 Hz）→ `model/inference/generation.py`。`weights/tts/model.safetensors` を読むので、V2 の HF パッケージ（`cuda/llm`, `cuda/dit`）とは配置が合わない。
3. **学習用の forward と loss は `modeling.py` にある**（Flow Matching の loss と Stop の loss）。ただし**学習ループ・データローダ・collate・チェックポイント保存・HF 形式への書き戻しは無い**。`build_model` / `create_optimizer` / `warm_start_model` / `keep_hojo_fp32_modules` はどこからも呼ばれていない。
4. **配布される V2 の DiT は蒸留版**（`hf_load.py:93` が `variant == "distill"` を要求し、`:117-121` で cfg_strength 埋め込みと step_size 埋め込みを必須にしている）。`modeling.py` の DiT loss（`_hojo_dit_loss`, `:2004-2041`）は `cfg_strength` と `dt` を渡さないので、**蒸留版の DiT ではそのまま実行すると `ValueError` で止まる**（`diffusion_head.py:475-476`, `:510-513`）。
5. トークナイザは **Qwen3 の BPE ではなく SentencePiece**（`tokenizer.model`、`HojoSentencePieceTokenizer`、`model/modeling/tokenizer.py`）。LM の語彙は 16385（`extended_vocab_size`）。
6. CPU で動かす経路は2つある。PyTorch 素のループ（`utils/infer_qwtts_rvq.generate_voice_clone`）と ONNX（`onnx/infer.py`）。`infer.py` と `model/engine.py` は CUDA 専用。
7. **データローダが import できない**。`model/tts/data/datasets/tts_sample.py:234-240` に `IndentationError` があり、`tts_datasets.py` も連鎖して読めない。日本語の正規化は無い。V2 の本線では正規化を一切通さないので、データ側で日本語が壊れることはない。
8. ONNX をエクスポートするコードは無い（ラッパの定義 `onnx/cpu/sessions/wrappers.py` だけがある）。
9. 実際の重みのパラメータ数（safetensors のヘッダから集計）:
   - `cuda/llm` 86.79M（`qwen_backbone` 約 86.5M + `lm_speaker_linear` + `stop_predictor` + スケール係数、bf16）
   - `cuda/dit` 73.62M（fp32。蒸留用の埋め込み約 3.1M を除くと 70.5M）
   - `online_adapters` 0.07M（`vae_to_lm`, `vae_input_norm`）
   - AudioVAE 65.6M、ECAPA 26.2M
   - `cuda/locenc` 31.0M（V2 経路では使わない）

---

## 1. 推論パイプライン（V2 経路 B）

### 1.1 呼び出しの流れ

| 段 | 場所 | 内容 |
|---|---|---|
| 入口 | `infer.py:65-72` | `load_model_from_hf(hf_dir, args, torch.device("cuda"))` の後に `prepare_model` を呼ぶ。LM は bf16、`wav_encoder` / `speaker_encoder` / `audio_diffusion_head` は fp32（`infer.py:56-62`）。 |
| HF パッケージの読み込み | `model/hf_load.py:77-134` | `cuda/llm/model.safetensors` + `cuda/dit/model.safetensors` + `cuda/llm/online_adapters.safetensors` を一時ファイルに統合し（`:43-51`）、環境変数を設定する（`:54-74`。`TTS_LM_NUM_LAYERS=7`, `TTS_LM_INTERMEDIATE_SIZE=1536`, `TTS_LM_NUM_KV_HEADS=4`, `TTS_HOJO_TOKENIZER=<hf>/tokenizer`, `TTS_HOJO_SPEAKER_DIR=<hf>/cuda/speaker_encoder` など）。その後 `utils/infer_qwtts_rvq._load_model_for_inference` を呼ぶ。sampler は `eager` にする（`:108`）。蒸留の guidance は `functools.partial(head.sample, distilled_cfg_strength=guidance)` で固定する（`:125`）。 |
| モデル構築 | `utils/infer_qwtts_rvq.py:174-243` | `modeling._construct_model` → `modeling.maybe_wrap_online_tts_model`。`max_seq_len` の既定は 2048、precision の既定は bf16。 |
| LM 構築 | `modeling.py:1000-1154` | `Qwen3Config` を `config.json["architecture"]["lm_config"]` から作り、`AutoModel.from_config` で作った後 `qwen_backbone.*` を strict にロードする。`AutoModelForCausalLM` に詰め替え、`resize_token_embeddings(len(tokenizer))` する。 |
| VAE の取り付け | `modeling.py:844-886` | `AudioVAE` の encoder / decoder を `nn.ModuleDict` に入れ、すべて `requires_grad=False` にする。 |
| ラッパ | `modeling.py:1184-1381` | `OnlineWavTtsModel.__init__`。`vae_to_lm`（Linear 64→H, bias なし）、`vae_input_norm`（LayerNorm）、`lm_speaker_linear`（256→H）、`stop_predictor`（H→2）、`audio_head`（未使用・凍結）、`audio_diffusion_head = AudioDiTHead(patch_size=1)` を作り、`head.*` などをロードする。 |
| プレフィックスの組み立て | `utils/infer_qwtts_rvq.py:297-359` | `_compile_batch` と同じ部品で組む（1.2 節）。 |
| ストリーミング生成 | `model/engine.py:167-276` | prefill → フレームのループ（1.6 節）。 |

### 1.2 テキスト・参照音声・参照テキストの処理

プレフィックスの並び（`utils/infer_qwtts_rvq.py:310-341`、学習側も同じで `modeling.py:1754-1789`）:

```
[テキスト] "Transform the text into speech output, utilizing the distinct voice of the provided speech sample.\nvoice reference:\n<|im_start|>"
[話者スロット 1トークン]  ← lm_speaker_linear(ECAPA 256次元) で埋め込みを置き換える
[テキスト] "<|im_end|>\n<|im_start|>"
[参照音声フレーム × T_ref]  ← vae_to_lm + LayerNorm(VAE mu, スケーリングなし)
[テキスト] "<|im_end|>\ntext input:\n{ターゲットテキスト}\n<|endofprompt|>"
（ここから生成。学習時はターゲット音声フレームが続く）
```

- 定数: `_VOICE_CLONE_PREFIX`（`modeling.py:60-63`）、`_VOICE_CLONE_AFTER_SPEAKER`（`:64`）、`_HOJO_TEXT_SUFFIX_TOKEN = "<|endofprompt|>"`（`:59`）。
- **参照テキスト（参照音声の書き起こし）はプロンプトに入らない。** `forward` は `ref_transcript` を受け取るが捨てている（`modeling.py:2448`）。参照音声は音として入るだけで、テキストとの対応は与えない。
- 参照音声: `data_utils.load_wav(path, target_sample_rate=24000)`（`utils/infer_qwtts_rvq.py:165-171`）→ `_encode_wav_batch`（`modeling.py:1440-1479`）で 1920 サンプル単位に右パディングし、`wav_encoder["encoder"](wav)["mu"]` を `[T, 64]` の fp32 で返す。**参照音声の長さに上限は無い**（旧経路 A の `runtime.prepare_reference_audio` は 30 秒で切るが、V2 経路にはその処理が無い）。
- 音声位置の token id は `audio_pad_token_id = 0`（`modeling.py:58`, `:1232`）。埋め込みは `speech_mask` の位置で上書きされる（`modeling.py:1881-1915`）。
- 推論ではテキスト正規化を通さない。`engine._generate` は `str(text).strip()` だけ（`model/engine.py:171`）。

### 1.3 話者埋め込みの注入位置（2か所）

1. **LM 入力**: 話者スロット1トークンの埋め込みを `lm_speaker_linear(ECAPA)` で置き換える（`modeling.py:1899-1914`）。1サンプルにちょうど1スロットであることを検査している（`:1907-1913`）。
2. **DiT**: 各 `LocalTransformerLayer` の `speaker_adaln`（AdaLN-Zero、256→6H、bias なし、0 初期化）で shift / scale / gate を作る（`diffusion_head.py:228-269`）。
- 話者エンコーダ: `FbankECAPAEncoder`（`model/audio_codec/model/speaker_encoder.py:268-`）。24 kHz から話者エンコーダのサンプルレート（既定 16 kHz）へ `torchaudio.functional.resample` で変換し、8 秒で切り、2 秒未満は繰り返して延ばす（`modeling.py:1597-1648`, `:798-805`）。重みが無ければ0ベクトルを使い、警告だけ出す（`:808-821`）。

### 1.4 Attention Mask と位置埋め込み

- **LM**: HF Qwen3 の標準の因果マスク。プレフィックスも因果で、双方向の区間は無い。
  - 学習: `attention_mask` は右パディングの 1/0（`modeling.py:1839`, `:1873-1875`）。`position_ids` は渡さないので HF が 0 から振る。
  - 推論: `_lm_forward` は mask も position も渡さない（`utils/infer_qwtts_rvq.py:362-369`）。CUDA Graph 版は `position = prefix_length + frame - 1` を明示する（`model/engine.py:275`、`model/qwen_decode.py:100-117`）。
  - 位置埋め込みは Qwen3 の RoPE（`rope_theta` は `config.json` の `lm_config` に従う。値は未確認）。`qwen_decode.py:85` で `rotary_emb` を直接呼ぶ。
- **DiT**: 1フレームごとに独立した長さ3の系列 `[mu + t_emb + dt_emb, cond_proj(前フレーム), in_proj(x_t)]` に対して、双方向の SDPA（`is_causal=False`）をかける（`diffusion_head.py:637-640`, `:198`）。位置は系列内の局所 RoPE（`_apply_local_rope`, `:110-137`）だけ。DiT はフレームをまたいだ attention を持たず、前フレーム1つだけを条件にとる。

### 1.5 KV cache

- 動的: HF の `DynamicCache`。`_lm_forward(..., past_key_values=...)`（`utils/infer_qwtts_rvq.py:362-369`, `:546-548`）。
- 静的 + CUDA Graph: `model/qwen_decode.py: StaticQwenDecode`。`PrefixViewCache(StaticCache)` で有効長だけを見せる（`:9-14`）。容量は2のべき乗に切り上げる（`model/engine.py:196-197`）。層ごとに projection / attention / FFN を別々に graph capture する（`qwen_decode.py:75-98`）。SDPA と full attention が前提（`:22-23`）。
- CPU 版: `onnx/cpu/qwen_decode.py`（graph capture なしの静的 KV）。

### 1.6 生成ループ・CFG・diffusion_steps・stop 判定・ストリーミング

`model/engine.py:_generate`（`:167-276`）と、同じ処理の素の PyTorch 版 `utils/infer_qwtts_rvq.generate_voice_clone`（`:439-569`）。

1. prefill: プレフィックス全体を LM に通し、最後の hidden を取る（`engine.py:189-192`）。
2. 各フレームで:
   - **stop**: `softmax(stop_predictor(hidden))[1]` を計算する（`engine.py:223`）。
   - **DiT**: hidden（z）、前フレームの latent（スケール済み空間、初期値は0）、話者埋め込みからスケール済み latent を1フレーム分サンプルする（`engine.py:228`）。
   - **VAE decode**: `_unscale_acoustic_latents` で戻してから、因果畳み込みの状態を持つ decoder で 1920 サンプル（80 ms）を出す（`engine.py:238-239`、`FrameDecoder` は `:90-130`）。
   - PCM を yield した**後で** `p_stop >= stop_threshold`（既定 0.3、`infer.py:32`）かつ `frame >= min_decode_length` なら止める（`engine.py:250-252`）。つまり「stop が立ったフレームまでは出力する」。
   - 打ち切り条件は他に2つ。`max_seq_len`（`:253`）と、テキスト長から見積もった上限 `budget = 2 * _estimate_max_frames(...)`（`:188`, `:256`）。見積もり（`utils/infer_qwtts_rvq.py:371-384`）は漢字（U+4E00〜U+9FFF）が30%以上なら4文字/秒、それ以外は12文字/秒で数える。**かなはこの漢字の範囲に入らない**ので、かなの多い日本語文は12文字/秒で見積もられ、上限が短くなる（2倍の余裕はある）。
   - LM への帰還: **スケールしない** latent を `embed_acoustic_latents`（`vae_to_lm` + LN）に通して次の入力にする（`engine.py:262-275`）。任意で EMA 平滑化と、複数サンプルの平均（`n_samples` と `feedback="mean"`）を使える。
3. **CFG**:
   - 蒸留版（V2 の配布物）: 外側の CFG は0に固定（`infer.py:50-52`）。guidance の強さは `config.json["inference_defaults"]["cfg_strength"]`（既定 2.0）で、DiT の `cfg_strength_embedding` に入る（`hf_load.py:95-96`, `:125`; `diffusion_head.py:495-532`）。1回の forward で済む（CFG 蒸留）。
   - 非蒸留の DiT の場合: `cfg > 0` なら z と speaker を0にした uncond ブランチを並べ、`v = v_c + cfg * (v_c - v_u)` とする（`utils/infer_qwtts_rvq.py:405-412`; `sampling.py:51-55`）。前フレームの条件は両ブランチで同じ。この uncond の作り方は学習時の condition dropout（`modeling.py:1989-2002`：z と speaker を確率 0.1 で0にし、前フレームは残す）と一致する。
   - 旧経路 A の `cfg_mode="lm"` は uncond の LM プレフィックスを `<|endofprompt|>` だけにする方式（`model/inference/conditioning.py:46-61`, `:72-73`）。V2 経路では使わない。
4. **diffusion_steps**: 蒸留版は 1、2、4 のみ（`hf_load.py:79-80`, `diffusion_head.py:790-807`, `engine.py:35-36`）。ONNX は 1 のみ（`onnx/cpu/engine.py:155`）。サンプラは一様 Euler（`_euler_sample_core`, `diffusion_head.py:642-702`）。`dt = 1/steps` を step_size 埋め込みに渡す（`:657`）。非蒸留なら Sway Sampling も使える（`:31-102`）。
5. **ストリーミングのチャンク**: 1フレーム = 1920 サンプル @ 24 kHz = 80 ms ごとに yield する（`engine.py:248`; `infer.py:179` で `frames * 0.08`）。`AudioStreamingVAEDecoder`（`model/modeling/audio_adapter.py:105-232`）が `CausalConv1d` / `CausalTransposeConv1d` の forward を差し替え、左側の文脈を状態として持つ。CUDA 版はこれを graph capture する（`engine.py:100-119`）。

### 1.7 DiT（AudioDiTHead）の構造（`model/modeling/diffusion_head.py:386-946`）

- `in_proj`（64→1024）、`cond_proj`（64→1024、前フレーム用）、`mu_proj`（cond_dim≠hidden のとき Linear、それ以外は Identity）、`out_proj`（1024→64）、`time_mlp` と `delta_time_mlp`（`TimestepEmbedding`）、任意で `step_size_embedding` と `cfg_strength_embedding`（蒸留用）。`decoder = LocalTransformer(num_layers=4, hidden=1024, ffn=4096, heads=16, kv_heads=2, RMSNorm, SwiGLU, 局所 RoPE, speaker AdaLN-Zero)`。各値は `config.json["architecture"]` の `diff_dit_*` から読む（`modeling.py:1344-1371`）。
- 出力は速度 v（`_predict`, `:549-640`）。Flow Matching の定義は `x_t = (1-t)·noise + t·x1`、`v = x1 - noise`（`modeling.py:2030-2033`）。
- `modeling.py` 先頭の `AudioDiffusionHead`（BitDance 型、SOAR loss つき、`:271-728`）は **V2 経路では使われない残骸**。`sample` が2回定義されていて、後ろの Heun 版が前の Euler 版を上書きしている（`:483`, `:621`）。SOAR の環境変数（`:88-107`）もこのクラスにしか効かない。

### 1.8 latent のスケーリング

- `speech_scaling_factor` と `speech_bias_factor`（スカラ buffer）は checkpoint から読む（`modeling.py:1276-1291`）。`cuda/audio_vae/latent_stats.json` があればそれで上書きする（`:1297-1315`, `hf_load.py:70-72`）。
- **DiT の入出力と前フレーム条件はスケール済みの空間**（`(mu + bias) * scale`、`modeling.py:1931-1935`, `:1980-1986`）。**LM の音声入力はスケールしない mu**（学習は `modeling.py:1729-1730` → `:1893`、推論は `engine.py:262-275`）。
- 旧経路 A（HojoModel）は LM 入力もスケールしてから LocEnc に通す（`model/modeling/model.py:139-145`）。ここが V2 と違う。

### 1.9 旧経路 A との違い（取り違え防止）

| 項目 | V2（経路 B、`modeling.py`） | 旧（経路 A、`model/modeling/model.py`） |
|---|---|---|
| LM の音声入力 | `vae_to_lm`（Linear）+ LN、mu はスケールなし | `AudioLocEnc`（2層 Transformer、patch=2）+ `locenc_to_lm_proj`、スケール済み |
| LM のフレームレート | 12.5 Hz（1トークン = 1フレーム） | 6.25 Hz（1トークン = 2フレーム、`configuration.py:37`, `:46` の既定） |
| DiT の patch | 1 | 2（既定） |
| 重みの配置 | `cuda/llm`, `cuda/dit`, `cuda/llm/online_adapters.safetensors` | `weights/tts/model.safetensors` |
| stop | 確率と閾値（0.3） | argmax（`generation.py:337-342`） |
| CFG | 蒸留済み（DiT 内） | LM CFG（uncond プレフィックス）または nocfg |

`modeling.py` の学習コードは経路 B と整合している。経路 A のコード（`model/inference/*`, `model/modeling/model.py`, `segments.py`, `processor.py`）は V2 の学習には使わないほうがよい。

---

## 2. 学習に使える部品と不足

### 2.1 あるもの

| 部品 | 場所 | 状態 |
|---|---|---|
| 学習用 forward | `OnlineWavTtsModel.forward`（`modeling.py:2437-2467`） | `transcript: list[str]`, `wav: [B,T] 24 kHz`, `wav_lengths`, `ref_wav`, `ref_wav_lengths` を受け取る。`ref_wav` は必須（`:1716-1719`）。 |
| バッチの組み立て | `_compile_batch`（`:1704-1879`） | VAE と ECAPA を**毎ステップその場で**エンコードする（`:1729-1731`。`torch.no_grad`、サンプルごとのループ）。前計算した latent を受け取る口は無い。 |
| LM forward | `_forward_multimodal_batch`（`:2317-2435`） | `self.lm.model(inputs_embeds=..., attention_mask=..., use_cache=False)`。 |
| Flow Matching loss | `_hojo_dit_loss`（`:2004-2041`） | `t = sigmoid(N(0,1))`（logit-normal）、速度 MSE。`TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES`（既定 10）倍に繰り返してサンプルする。cond dropout の p=0.1（`TTS_AUDIO_DIFFUSION_COND_DROP_PROB`）。**蒸留版 DiT では動かない**（次節）。 |
| DiT への入力の詰め替え | `_pack_target_audio_for_diffusion`（`:1945-1987`） | ターゲット区間の hidden と、正解 latent（スケール済み）と、1フレームずらした前フレーム（先頭は0）を作る。LM から DiT へ勾配が流れる（detach しない）。 |
| Stop loss | `:2409-2413` | 2クラスの CE を `audio_loss_mask` の位置だけで取る。ラベルは「最後のフレームを生成する hidden の位置」が1（`:1826-1829`）。推論の「stop が立ったフレームまで出力」と整合する。 |
| loss の重み | `:67-69`, `:2405-2419` | `loss = 1.0 * (0.0 * BCE + 1.0 * diffusion) + 1.0 * stop`。text の CE は計算するが加えない（`:2418-2419`）。stop の重みを変える定数は無い。 |
| 凍結 | `train()`（`:2480-2488`）、`_maybe_attach_wav_encoder`（`:873-874`）、`_load_hojo_speaker_encoder`（`:837-839`） | VAE と ECAPA は常に eval・凍結。`audio_head` も凍結（`:1337-1338`）。 |
| fp32 の維持 | `keep_hojo_fp32_modules`（`:2491-2507`） | DiT・VAE・ECAPA を fp32 に戻す（Fabric の precision 変換の後に呼ぶ想定）。 |
| モデル構築（Fabric） | `build_model`（`:2714-2742`） | `lightning.fabric` の `init_module` を使う。`gradient_checkpointing_enable()` の選択肢あり。**呼び出し元が無い。** |
| チェックポイント | `load_model_from_checkpoint`（`:2745-2766`）、`warm_start_model`（`:2535-2617`）、`load_tokenizer_config_and_model`（`:2654-2711`） | `{"model": state_dict}` の形式。`training_config.json` を同じ場所に置く前提。warm start は語彙が増えたときに `embed_tokens` と `lm_head` の行を部分的にコピーできる（`:2579-2591`）。`load_model_from_checkpoint` の `torch.load` に `map_location` が無い（`:2764`）。 |
| `state_dict` | `:1387-1392` | `wav_encoder.*` と `speaker_encoder.*` を除いて保存する。`load_state_dict` は形の合わないキーを読み飛ばす（`:1394-1438`）。 |
| 推論側の finetune ckpt 読み込み | `utils/infer_qwtts_rvq._apply_finetune_checkpoint`（`:246-294`） | `{"model": sd}` を `strict=False` でロードする。`vae_to_lm.*`, `vae_input_norm.*`, `stop_predictor.weight`, `lm_speaker_linear.weight`, `lm.model.embed_tokens.weight` が必須。**`infer.py` からは呼ばれない**（`main` だけが使う。その `main` は `:1081` で HF パッケージ以外を拒否する）。 |
| optimizer / scheduler | `model/tts/core/optimization.py` | AdamW（`requires_grad` で絞る、`fused=True`、`:55-70`）。Constant と Cosine（warmup あり、最終 lr は peak/10、`:25-52`）。 |
| LoRA | `model/tts/core/lora.py` | `peft.get_peft_model`。`target_modules` を省くと「全 Linear の末尾名」になり、VAE や DiT まで対象になり得る（`:8-19`, `:33-38`）。`apply_lora` は `OnlineWavTtsModel` で包む**前**の LM に対して呼ばれる（`utils/infer_qwtts_rvq.py:211-214`）。 |
| 学習の環境設定 | `model/tts/training/environment.py` | 3 節の別表を参照。 |
| 診断 | `utils/infer_qwtts_rvq.generate_teacher_forced_diagnostic`（`:712-`） | 正解 latent を与えた場合と自己回帰の場合で hidden と P(stop) を並べて比べる。学習後の検証に使える。 |

### 2.2 足りないもの（具体的に）

1. **学習ループのスクリプト**: `main.py` / `trainer.py` に相当するものが無い。`model/tts/training/` には `environment.py` しかない。`build_model`、`create_optimizer`、scheduler、`warm_start_model`、`keep_hojo_fp32_modules`、`maybe_wrap_online_tts_model` を正しい順で呼ぶ処理、勾配累積、クリッピング、AMP、ログ、評価、保存のどれも無い。
2. **Lightning の `LightningModule`**: 無い（Fabric 前提の部品だけある）。
3. **蒸留版 DiT 用の loss**: `_hojo_dit_loss` は `cfg_strength` と `dt` を渡さない。配布物の DiT は両方の埋め込みが有効（`hf_load.py:117-121`）なので、`_cfg_strength_condition` / `_step_size_condition` が `ValueError` を出す（`diffusion_head.py:475-476`, `:510-513`）。CFG 蒸留と step 蒸留の学習コード（教師、生徒、目的関数）も無い。**非蒸留の教師 DiT の重みは配布されていない**（HF パッケージの `cuda/dit` は蒸留版だけ。`config.json` は `variant: distill`、`export_meta.json` は `variant: guidance_step`, `guidance: 2.0`）。
4. **前計算した特徴を使う経路**: VAE の mu と ECAPA の埋め込みを事前に計算してキャッシュし、それを受け取る forward が無い（毎ステップ VAE を通すので遅い）。
5. **LM の CFG 用の uncond 学習**: 蒸留前の教師がどう uncond を学習したか（プロンプト dropout など）はコードに無い。DiT の cond dropout だけはある。
6. **参照とターゲットの組み方**: `ref_wav` を別の発話にするか同じ発話の一部にするかを決めるデータ側の処理（3.3 節）。
7. **HF 形式への書き戻し**: `merge_online_tts_weights`（`hf_load.py:43-51`）の逆（`lm.model.*` → `qwen_backbone.*`、`audio_diffusion_head.*` → `head.*`、残りは `online_adapters.safetensors` へ）が無い。学習結果を `infer.py` と ONNX で使うには必要。
8. **ONNX の再エクスポート**: 4 節。
9. **stop の重み・学習率を層ごとに変える設定、EMA、評価指標（CER、話者類似度）**: 無い（`utils/metrics.py` は遅延の統計だけ）。
10. **text loss**: 計算しているが加えていない。LM ヘッド（`lm.lm_head`）は使われないので、DDP では `find_unused_parameters` に注意が要る（`:2420-2422` のコメント）。
11. `local_code_predictor.py` は**今の `modeling.py` では import すると壊れる**（`modeling._RESIDUAL_LAYER_WEIGHTS` などを参照するが、`.bak` にしか定義が無い。`local_code_predictor.py:82-95`）。V2 では使わない。
12. `ignore_audio_prompt_tokens` を計算しているが使っていない（`modeling.py:1227-1231`）。
13. **データ側**: `tts_sample.py:234-240` の `IndentationError` で、データローダ全体を import できない。`duration` と `speaker` が無い jsonl への備えが無い。フィルタが無い。長さの見積もりが実際のプロンプト長と合わない（3.3 節）。
14. **`max_seq_len` で切り詰めたときの stop ラベルのずれ**（`modeling.py:1800-1829`。3.3 節）。
15. requirements に無い依存: `datasets`, `lingua`, `unidecode`, `nemo_text_processing`, `regex`, `torchaudio`, ffmpeg。CUDA で学習するなら flash-attn（`environment.py:151-152` は、無いと raise する）。
16. `environment.initialize_fabric`（`environment.py:202-231`）は SLURM 以外では `launch()` しない（`fabric run` での起動が前提）。また `accelerator="gpu"` に固定されている。
17. `tools/compute_latent_stats.py`（`modeling.py:1293` のコメント）は存在しない。HF の `cuda/audio_vae/latent_stats.json` で代用できる。
18. 日本語のテキスト正規化。トークナイザの日本語カバー率の補強（3.1 節）。

### 2.3 `.bak` ファイルが示す学習の痕跡

- `modeling.py.bak_dit_only`（3553行）と `modeling.py.bak_dit_loss_only`（3617行）は **CuteTTS 系の学習コードの旧版**。import が `from tts.core ...`（`model.` 接頭辞なし）で、`_CUTETTS_SRC_PATH = "/speech/users/wangfeipeng/CuteTTS/src"` のような内部パスを含む（`.bak:63`）。`from cutetts.audio_codec...`（`.bak:777`, `:928`）は同梱されていないので、そのままでは動かない。
- 学習モードが3つあった: `TTS_AUDIO_TRAIN_MODE=cutetts`（LocEnc + DiT、6.25 Hz）、`bypass_rvq` / `qwtts`（Qwen3-TTS-Tokenizer-12Hz の RVQ 16層を予測し、semantic CE + `LocalCodePredictor` による residual CE を使う）。V2 本体の `hojo`（VAE mu → `vae_to_lm`）は、これらを整理した版。
- `.bak_dit_loss_only` にだけある差分（`diff` で確認）:
  - `_TRAIN_DIFFUSION_HEAD_ONLY`（環境変数 `TTS_TRAIN_DIFFUSION_HEAD_ONLY`、既定 `1`、`.bak_dit_loss_only:43-49`）。
  - `_apply_diffusion_head_only_freeze()`（`:3281-3319`）: LM、`local_code_predictor`、`semantic_head`、`stop_predictor`、`lm_speaker_linear`、`rvq_to_lm`、`vae_to_lm` などを凍結し、DiT だけを学習する（Stage-1.6）。`train()` でも凍結したモジュールを eval に保つ（`:3327-3337`）。
  - docstring に「`create_optimizer` already filters by `requires_grad`」とあり、学習スクリプトが `optimization.create_optimizer` を使っていたことがわかる。
- `bypass_rvq` の学習（`_forward_bypass_rvq_batch`, `.bak:2193-2334`）では、DiT の loss を **`hidden_states.detach()`** で取っていた（LM は RVQ の CE だけで学習し、DiT は hidden を読み出すだけ）。V2 本体（`modeling.py:2386-2391`）は detach しない、つまり end-to-end。
- DDP の `find_unused_parameters=False` を前提に、未使用の重みに `* 0.0` を足して勾配を通す工夫がある（`.bak:2290-2300`、本体 `:2423-2428`）。
- 本体との差分で大きいのは次の点。wav encoder の既定が `Qwen/Qwen3-TTS-Tokenizer-12Hz`。residual 層ごとの重みとカリキュラム（`TTS_RESIDUAL_*`）。LocEnc の重みロード（`_load_cutetts_locenc_weights`）。

---

## 3. Tokenizer とテキスト正規化

（データ系の担当サブエージェントの調査を統合した。主要な主張は自分でも確認した。トークナイザと config は、別の担当がすでに取得していた HF キャッシュ `~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb.../` のファイルを、読むだけで調べた。）

### 3.1 Tokenizer

- **種類**: **Qwen3 の BPE ではなく、独自の SentencePiece（BPE、model_type=2）**。語彙は 16384、`byte_fallback=True`、正規化は `nmt_nfkc`、character_coverage は約 0.99995。クラスは `HojoSentencePieceTokenizer`（`model/modeling/tokenizer.py:28-117`、遅い Python 実装）。`<|endofprompt|>`=16384 を added token として足して、合計 16385 になる。これは `config.json` の `extended_vocab_size: 16385` と一致し、`qwen_backbone.embed_tokens.weight` は `[16385, 1024]`。LM の構成は Qwen3（`config.json` の `lm_config` は Qwen3-0.6B の hidden 1024、heads 16、kv 4、head_dim 128、intermediate 1536、rope_theta 1e6、tie_word_embeddings=True、元は28層）で、そのうち7層を残している。Qwen の 151936 語彙は使わない。
- **読み込み**: `model/tts/core/tokenization.py:35-76`（`build_tokenizer`。`TTS_HOJO_TOKENIZER` を優先し、`tokenizer.model` があれば `HojoSentencePieceTokenizer.from_pretrained`、無ければ `AutoTokenizer(trust_remote_code=True)`）。推論側の `processor.py:30-34` も同じ処理。ただし `load_tokenizer_config_and_model`（`modeling.py:2683`）は `AutoTokenizer.from_pretrained` を直接呼ぶので、ckpt に `tokenizer_config.json` を保存していないと失敗する。
- **特殊トークン（id）**: `<unk>`0, `<s>`1, `</s>`2, `<pad>`3, `<|im_start|>`4, `<|im_end|>`5, `<|audio_start|>`6, `<|audio_end|>`7, `<|vision_pad|>`8, `<|video_pad|>`9, `<|vision_start|>`10, `<|vision_end|>`11, `<|audio_pad|>`12, `<user_inst>`13, `</user_inst>`14, `<0x00>`〜`<0xFF>`（15〜270、byte fallback 用）, `<|endofprompt|>`16384。
  - 実際に使うのは `<pad>`（バッチのパディング）、`<|im_start|>` と `<|im_end|>`（参照音声の区切り）、`<|endofprompt|>`（テキストの終わり）、`<unk>`=0（音声位置と話者スロットのダミー id）だけ。BOS と EOS は付かない（`tokenizer.py:85-92`）。
  - `constants.py` の `[speech_start]`、`[{code}]`、`[ref_text_start]` などは**語彙に無い旧トークン**（Inworld TTS 由来の離散コーデック方式の名残）。
- **日本語のカバー率（`tokenizer.model` を直接調べた結果）**:
  - 漢字のピースは 8888 個で、簡体字が中心。
  - ひらがなとカタカナはそれぞれ 67 ピースで、**すべて1文字のピース**（複数文字のかなのピースは0）。日本語は、ほぼ1文字1トークン以上になる。
  - 語彙に無い文字は byte fallback で UTF-8 の3バイト、つまり3トークンになる。調べた範囲で次のものがそうだった。
    - かな: ぬ ゆ ぢ づ ぼ ぴ ぷ ぺ ぽ ゅ ヌ ヘ ホ ヤ ユ ヨ ヲ ザ ゼ ゾ ヂ ヅ ヴ
    - 日本の新字体: 駅 円 広 読 売 図 払 覚
    - 記号: ・
  - 「東京都」「日本語」「。」「、」「「」」「ー」「々」はある。全角の数字と！？は NFKC で ASCII になる。
  - **日本語の継続学習では、語彙の拡張（かなの複数文字ピース、日本の字体、byte fallback になる文字）を検討する価値が高い。** 埋め込みの行を増やす処理は `_construct_hojo_qwen_lm` の `resize_token_embeddings(len(tokenizer))`（`modeling.py:1139-1153`）と `warm_start_model` の行コピー（`:2579-2591`）がある。ただし `build_tokenizer` はトークンを足さない固定の実装（`tokenization.py:60-61`）で、HF の `cuda/llm` は `[16385,1024]` 固定なので、`export_hf.py` と ONNX（埋め込みはグラフの外で計算される想定だが要確認）の扱いを決める必要がある。

### 3.2 テキスト正規化（`model/tts/data/text_normalization.py`）

- 対応言語は en、zh、es、fr、de。**日本語はコメントアウトされている**（`:14`, `:61`, `:76`, `:100-101`）。実体は NeMo の `Normalizer(input_case="cased", lang=...)`（`:67-70`）。
- 繁簡変換、cn2an、zhconv、opencc、wetext、全角から半角への変換、句読点の置換を**自前で行うコードは無い**。
- `normalize_with_language(text, lang)`（`:115-127`）: lang が対応外（`"ja"`, `"unknown"`）なら**そのまま返す**。`"en"` のときは先に `unidecode`（ASCII 化）を通す。
- `normalize(text)`（自動判定、`:90-113`）: lingua の候補は KOREAN / CHINESE / ENGLISH / SPANISH / FRENCH / GERMAN（**JAPANESE は無い**）。
- **日本語への影響（コードを読んで予測したもの。実行はしていない）**:
  - `lang="ja"` または `"unknown"`: 何も変わらない。「１２３円です。」はトークナイザの NFKC で「123円です。」になり、「円」は byte fallback になる。
  - `lang="zh"` と誤ってラベル付けした場合: NeMo の zh 文法で数字が中国語読みになる見込み（「123」は「一百二十三」）。日本語の読みは失われる。
  - `lang="en"` と誤ってラベル付けした場合: `unidecode` で漢字がピンインに、かながローマ字になり、**完全に壊れる**（「東京都」は "Dong Jing Du" 相当）。
  - 自動判定 `normalize()`: かな混じりの文は判定できずに原文のまま返るか、CHINESE と判定されて zh の正規化が走る可能性がある。漢字と数字だけの文（「2024年」など）は CHINESE と判定されやすい。
- **実際に使われる場所**: 旧経路のデータセット（`finetuning.py:62`, `rlhf.py:53`, `:59`）と `quality_validation.py:210` だけ。**V2 の本線（`TtsSampleDataset` → `OnlineWavTtsModel`、および推論）では正規化を一切通さない。** 生のテキストがそのまま SentencePiece（NFKC）に入る。したがって日本語を壊す処理はデータ側には無い。逆に、数字の読み、英字、記号の読みを与える日本語の正規化も無い。日本語の正規化は新しく作る必要がある（例: 数字と単位の読み上げ化、記号の整理。漢字かな交じりのまま入れるか、かなを付けるかを決める）。
- 依存パッケージの注意: `tts_datasets.py:13` が `text_normalization` を import するので、`TtsSampleDataset` しか使わなくても `lingua`、`unidecode`、`nemo_text_processing`（pynini が必要）が要る。いずれも requirements に無い。
- `filtering.py`: 文字種（CJK、かな）で落とすフィルタは無い。`filter_non_english`（`:13-15`）は未使用の `load_samples` からしか呼ばれない。`filter_allowed_languages`（`:33-41`）は旧経路だけで使う。

### 3.3 データセットクラスと collate

| クラス | 場所 | V2 で使えるか |
|---|---|---|
| `TtsSampleDataset` | `model/tts/data/datasets/tts_sample.py` | **V2 の本線**（jsonl → wav と ref_wav → `OnlineWavTtsModel.forward`）。ただし**このファイルは `IndentationError` で import できない**（`:234-240`。`raise SystemExit(...)` の後に壊れた `print` と `exit()` が残っている。`ast.parse` で確認した）。そのため `tts_datasets.py:14` も連鎖して import できない。 |
| `TtsFineTuningDataset`, `TextFineTuningDataset` | `finetuning.py` | 旧経路（離散コード `[123]` 方式、LLaMA のチャット形式）。**V2 では使えない** |
| `TtsPretrainingDataset`, `TextPretrainingDataset` | `pretraining.py` | 旧経路（int32 の memmap）。使えない（`tokenizer.vocab` 属性が無いので失敗する見込み） |
| `TtsRLHFDataset` | `rlhf.py` | 旧経路。プロンプトの文字列を返すだけで、trainer は無い |

`TtsSampleDataset` の詳細（`tts_sample.py`）:

- 作られる場所: `tts_datasets.py:37-40`。パスが `.jsonl` のときだけ作られ、`sample_rate=24000`, `downsample_rate=1920`。
- jsonl のキー:
  - `wav_path` と `transcript` は必須。
  - `duration`（秒）も**実質必須**。無いと `:186` で TypeError、`:159` から再帰する。
  - `speaker` で話者をまとめる。
  - 任意で `ref_wav_path`, `ref_transcript`, `ref_duration` を指定すると、ペアのモードになる。ペアのモードかどうかは**先頭行だけで判定**する（`:31`）。
- データセット名はパス中の文字列（`LibriTTS_r`, `Emilia_EN`, `Emilia_ZH`, `MLS_english`, `eval_EN`）で判定し、どれにも当たらなければ `Fine_Tuning_Datasets` になる（`:50-63`）。日本語のデータはこちらになり、`speaker` キーで参照を選ぶ。**`speaker` が無いと全部が1話者扱いになり、別人の声を参照にしてしまう**（`:92`）。
- 参照は同じ話者の別の発話（3秒以上）からランダムに選ぶ。1発話しか無い話者は自分自身を参照にする（`:178-194`）。参照の読み込みに失敗した場合もターゲット自身を使う（`:212-218`）。
- 長さの制限は `code_len + ref_code_len + text_len + ref_text_len + 15 > max_seq_len` なら次へ（`:209-210`）。固定の英語プロンプト（数十トークン）は見積もりに入っていない。
- 返り値: `transcript`（生の str）、`wav [1,N]`（N は 1920 の倍数）、`duration`、`code_len`、`ref_wav [1,M]`、`ref_transcript`、`ref_duration`、`ref_code_len`、パス。
- 音声の読み込みは `data_utils.load_wav`（`data_utils.py:172-214`。torchaudio で読み、失敗したら ffmpeg と soundfile。モノラル化して 24 kHz に resample）。
- **collate**（`tts_datasets.py:177-226`, `:231-279`）: `wav` と `ref_wav` を0で右パディングし、`*_lengths` と `*_attention_mask` を付ける。テキストは list のまま渡す。**トークン化、labels、損失マスクは collate ではなくモデル側（`_compile_batch`）で作る。**
- `tts_datasets.py:337`: `pin_memory=True`。

`_compile_batch` の問題点（自分で確認した）:
- **`max_seq_len` で切り詰めたときに stop ラベルの位置がずれる**（`modeling.py:1800-1829`）。ターゲットが途中で切られても、その切れた位置に stop=1 が付く。長い発話で「早く止まる」ことを学習してしまう。`max_seq_len` を超える発話はデータ側で除外する必要がある。
- テキストの loss（`text_labels`）は常に -100。

### 3.4 推論と学習のプロンプトの一致

- プロンプトの文字列とセグメントの切り方（それぞれ別々に encode する）は、学習（`modeling.py:1754-1789`）、V2 推論（`utils/infer_qwtts_rvq.py:310-341`）、旧経路（`processor.py:88-113`）で一致する。`add_special_tokens` の違いは、このトークナイザでは結果に影響しない。
- 学習に一度も出てこない推論の条件: テキストだけのモード（`processor.py:82-86`）と、LM-CFG の uncond（`<|endofprompt|>` だけ）。どちらも旧経路 A のものなので、V2（蒸留 CFG、voice clone のみ）では問題にならない。
- 旧経路 A は `cuda/locenc/model.safetensors`（31.0M。HF パッケージに含まれているが V2 経路は読まない）を使う。V2 で学習した `vae_to_lm` と LM は、A ではそのまま使えない。

---

## 4. CUDA 依存と CPU / MPS での障害

（ONNX と CUDA 依存の担当サブエージェントの全数調査を、自分の確認と合わせて統合した。）

### 4.1 CPU で動かせる経路

| 経路 | 状態 |
|---|---|
| `infer.py` + `model/engine.py`（CUDA Graph） | **CUDA 専用**。`engine.py:140-141` で CUDA 以外を拒否する。 |
| `onnx/infer.py` + `onnx/cpu/*` | **CPU 用（既存）**。ORT のセッション4種（DiT、VAE、Qwen decode、Qwen prefill）。それぞれ環境変数 `ONNX_DIT`, `ONNX_VAE`, `ONNX_QWEN`, `ONNX_PREFILL`（既定は 1）で PyTorch 実装に戻せる（`onnx/cpu/sessions/runtime.py:12-30`）。全体を fp32 で動かす（`onnx/infer.py:135-136`）。diffusion_steps は 1 のみ。 |
| `utils/infer_qwtts_rvq.generate_voice_clone`（`:439-569`） | **素の PyTorch の AR ループ**。CUDA Graph も torch.compile も使わない（`hf_load` が sampler を `eager` にする）。デバイスをモデルに合わせれば CPU と MPS で動く見込み。学習中の評価に向く。 |
| 旧経路 A（`model/cli.py`、`Hojo` API） | CUDA、MPS、CPU を分岐済み（`runtime.py:63-75`, `:138-140`; `api.py:85-87`; `generation.py:1152` の MPS + CPU VAE パイプライン）。ただし V2 パッケージの配置（`cuda/...`）を読めない見込み。 |

### 4.2 CPU / MPS で外す、または分岐が必要な箇所（V2 経路）

| # | 場所 | 内容 | 対応 |
|---|---|---|---|
| 1 | `infer.py:57` | `model.cuda()` | `.to(device)` に変える |
| 2 | `infer.py:59` | LM を bf16 に固定 | CPU は fp32（ONNX 版と同じ）。MPS は fp16 か fp32 |
| 3 | `infer.py:71` | `torch.device("cuda")` の固定 | 引数にする |
| 4 | `infer.py:77`, `engine.py:146` | `torch.random.fork_rng(devices=[device])`（`device_type` の既定が cuda） | `device_type` を指定するか、`devices=[]` |
| 5 | `infer.py:80`, `engine.py:149`, `:208` | `torch.cuda.synchronize` | MPS は `torch.mps.synchronize`、CPU は不要 |
| 6 | `infer.py:90-92`, `:151` | cuda の RNG 状態の取得と復元（`--verify_offline_decode` を付けたときだけ） | 分岐する |
| 7 | `model/engine.py:16-25` | `_capture_stream`（`torch.cuda.Stream`） | `nullcontext` |
| 8 | `model/engine.py:72-76` | DiT サンプラの `CUDAGraph` | eager（手本は `onnx/cpu/engine.py:90-110`） |
| 9 | `model/engine.py:111-118` | ストリーミング VAE の `CUDAGraph` | eager（手本は `onnx/cpu/engine.py:113-141`） |
| 10 | `model/engine.py:140-141` | CUDA 以外の拒否 | 外す |
| 11 | `model/qwen_decode.py:77-78` | Qwen decode の層ごとの `CUDAGraph` | `qwen_decode="static"`（capture=False）か `"dynamic"` を使う。CPU 版は `onnx/cpu/qwen_decode.py` |
| 12 | `model/qwen_decode.py:22-23` | SDPA でないと raise | flash-attn を入れなければ問題ない |
| 13 | `model/chunk_timing.py:34-40` | `torch.cuda.Event`（`--perf_log` のときだけ） | `onnx/cpu/chunk_timing.py`（perf_counter）を使う |
| 14 | `model/modeling/sampling.py:19` | `_sampler_compile_mode = "full-sampler"` が既定。この場合 `AudioDiTHead.sample` が `torch.compile(fullgraph=True)` を通る（`diffusion_head.py:714-721`, `:840-884`） | `hf_load` は `eager` にする（`hf_load.py:108`）。**学習コードから `sample` を呼ぶときは `set_sampler_compile_mode("eager")` が必要** |
| 15 | `utils/dit_sampler.py:35-36` | `torch.compile(fullgraph=True)`（非蒸留モデルのときだけ） | 蒸留版では通らない |
| 16 | `model/modeling/sampling.py:59` | `torch.amp.autocast("cuda", enabled=False)` | 無害（警告だけ） |
| 17 | `utils/infer_qwtts_stream.py:38-44` | `allow_tf32` のフラグ | 無害 |
| 18 | `modeling.py:22`, `:1065-1074` | 既定は `flash_attention_2`。import に失敗すると sdpa に戻る | 実質無害（requirements に flash-attn は無い） |

学習で追加の注意が要る箇所（自分で確認した）:

- `model/tts/core/optimization.py:69`: AdamW の `fused=True`。CPU と MPS で使えるかは PyTorch のバージョンによる。`fused=False` か foreach にする。
- `modeling.py:2764`: `torch.load(checkpoint_path, weights_only=False)` に `map_location` が無い。GPU で保存した ckpt を CUDA の無い機械で読むと失敗する。
- `modeling.py:2732-2734`: `fabric.init_module()`（Lightning Fabric）。CPU と MPS の accelerator を明示する必要がある。
- `modeling.py:1618-1625`: 話者の resample を「GPU でまとめて」行う設計。CPU でも動くが重い。前計算を推奨する。
- `model/tts/training/environment.py`: `torch.cuda.empty_cache`、cudnn と tf32 の設定、`"cuda:0"`、`torch.version.cuda`、`is_flash_attn_2_available`（`:18-55`, `:76-82`, `:147-151`）。学習でこのファイルを使うなら CPU と MPS の分岐が必要。
- `model/tts/data/tts_datasets.py:337`: `pin_memory=True`（MPS では無効、または警告）。
- **推論の依存**: `modeling.py:11` が `lightning.fabric` を無条件に import するので、推論にも lightning が要る。参照音声の読み込みは torchaudio（`data_utils.py`）。torch と torchaudio は requirements に無く、手動で入れる（torch 2.7.1）。

### 4.3 ONNX が要求するファイル（すべて `$HF_MODEL/onnx/` の下）

`onnx/infer.py:133` が `HF_MODEL` を設定し、`onnx/cpu/sessions/runtime.py:33-43` が `<hf_model>/onnx` を開く。

| ファイル | 参照箇所 | 入出力（コードからの推定） |
|---|---|---|
| `hojo_dit_frame_cached_1.onnx` | `runtime.py:96-104`（`DIT_STEPS=(1,)`, `:49`） | 入力: `noise[1,64]`, `hidden[1,H]`, `previous[1,64]`, `times`, `delta`, `strength`, `step_condition`, `modulation[L,1,6Hd]`。話者に依存する条件は PyTorch で事前に計算する（`wrappers.py:83-98`）。出力: スケール済み latent `[1,64]` |
| `audio_vae_decode_chunk.onnx` と `audio_vae_decode_chunk.json`（**必須**。`num_states`, `state_shapes`） | `runtime.py:137-165` | 入力: `latent[1,1,64]`, `state_in_i`。出力: pcm と次の状態 |
| `hojo_qwen_decode_{256,512,1024}.onnx`（少なくとも1つ）と、任意で `.json` | `runtime.py:47-62`, `:168-237` | 入力: `latent[1,64]`（スケールなし）, `position`, `past_k_i`, `past_v_i`（`[1,4,cap,128]` × 7層）。出力: `hidden[1,1024]` と更新後の KV。**最大容量は 1024** なので、prefix + 予算が 1024 を超えると `ValueError`（`:65-73`） |
| `hojo_qwen_prefill.onnx` と、任意で `.json` | `runtime.py:240-259` | 入力: `inputs_embeds[1,S,1024]`。出力: 最後の hidden と KV |

- provider は `CPUExecutionProvider` に固定（`runtime.py:76-87`）。スレッド数は intra 4、inter 1 で固定。`onnx/infer.py:20-23` が設定する `ORT_*` の環境変数は読まれない。
- CPU / ONNX 版でも、参照音声の VAE、ECAPA、`_build_inputs_embeds`、stop head は PyTorch で動く。そのため `cuda/` の torch 重みも必要（名前は cuda だが中身は普通の safetensors）。
- **エクスポートのコードは無い**（`torch.onnx.export` も `dynamo_export` も grep で0件）。エクスポートの対象になるモジュール定義（`onnx/cpu/sessions/wrappers.py` の `DitFrame`, `ExplicitVAEDecodeChunk`, `QwenDecodeStep`, `QwenPrefill`）だけがある。エラーメッセージに出てくる `export_vae.py`（`runtime.py:153`）は同梱されていない。**日本語で学習した重みを ONNX で動かすには、これらのラッパを使ってエクスポートの処理を自分で書く必要がある。**
- README の注意点が2つある。HF のリンクは `HojoAI/Hojo-TTS-Light`（`README.md:7`）だが、DL スクリプトは `HojoAI/Hojo-TTS-Light-v2`（`download_model_from_hf.sh:13`）。また CPU 用の手順は `cd onnx` の後で `--hf_model ./exported` を指定するので、相対パスがずれる（`onnx/infer.py:130`）。

---

## 5. 学習可能なパラメータと凍結の候補

### 5.1 モジュール構造（V2 の `OnlineWavTtsModel`）

| モジュール | 型 / 形 | パラメータ数（推定） | dtype（推論時） | 既定の扱い |
|---|---|---|---|---|
| `lm`（`Qwen3ForCausalLM`） | 7層、hidden 1024、heads 16 × head_dim 128、kv_heads 4、intermediate 1536、語彙 16385、rope_theta 1e6（`config.json` で確認） | 約 86.5M（層ごとに約 9.96M × 7 ≒ 69.7M、埋め込み 16385 × 1024 ≒ 16.8M。lm_head は tie で0） | 配布は bf16。推論も bf16（`infer.py:59`） | 学習対象 |
| `lm.model.embed_tokens` | 16385 × H | 約 16.8M | bf16 | 学習対象（日本語で語彙を足すなら必須） |
| `lm.lm_head` | H × 16385 | tie なら 0 | bf16 | 未使用（text loss を加えないため） |
| `vae_to_lm` | Linear 64→H、bias なし | 約 65k | bf16 | 学習対象 |
| `vae_input_norm` | LayerNorm(H) | 約 2k | bf16 | 学習対象 |
| `lm_speaker_linear` | Linear 256→H、bias なし | 約 262k | bf16 | 学習対象 |
| `stop_predictor` | Linear H→2 | 約 2k | bf16 | 学習対象 |
| `audio_diffusion_head`（`AudioDiTHead`） | 4層、hidden 1024、ffn 4096、heads 16、kv 2、AdaLN | 約 70.5M（層ごとに attn 約 2.4M + SwiGLU 約 12.6M + speaker_adaln 約 1.6M。蒸留用の埋め込みで +約 3M） | fp32 | 学習対象（ただし 2.2 節の 3 の問題あり） |
| `audio_head` | Linear H→64 | 約 65k | bf16 | 未使用・凍結 |
| `wav_encoder.encoder` / `.decoder`（AudioVAE、DAC 型の因果畳み込み、Snake） | 24 kHz、hop 1920、64次元 | 未確認 | fp32 | **凍結**（常に eval） |
| `speaker_encoder`（`FbankECAPAEncoder`） | 16 kHz、80 mel → 256次元 | 未確認 | fp32 | **凍結**（常に eval） |
| buffer: `speech_scaling_factor`, `speech_bias_factor` | スカラ | - | fp32 | 固定（VAE を変えないかぎり変更しない） |

safetensors のヘッダから集計した値は次のとおり。
- `cuda/llm` は 86.79M。そのうち `qwen_backbone` が約 86.5M で、論文の LM 86.5M と一致する。
- `cuda/dit` は 73.62M。蒸留用の `cfg_strength_embedding` と `step_size_embedding`（約 3.1M）を除くと 70.5M で、論文の DiT 70.5M と一致する。
- `config.json` の `lm_config` は28層（Qwen3-0.6B）で、`lm_keep_num_hidden_layers=7` を使う。
- `config.json` の `diff_dit_patch_size` は 2 だが、`modeling.py:1352` は patch_size=1 を強制している。patch_size はパラメータの形を変えないので、strict ロードは通る。

### 5.1.1 HF パッケージのキーの配置（書き戻しで必要）

| ファイル | キーの接頭辞 | dtype |
|---|---|---|
| `cuda/llm/model.safetensors` | `qwen_backbone.*`（79）, `lm_speaker_linear.*`, `stop_predictor.*`, `speech_scaling_factor`, `speech_bias_factor` | bf16（スケール係数だけ fp32） |
| `cuda/llm/online_adapters.safetensors` | `vae_to_lm.weight`, `vae_input_norm.{weight,bias}` | fp32 |
| `cuda/dit/model.safetensors` | `head.*`（61） | fp32 |
| `cuda/locenc/model.safetensors` | `locenc.*`, `locenc_to_lm_proj.*` | fp32（V2 経路では使わない） |
| `cuda/audio_vae/`, `cuda/speaker_encoder/` | `encoder.*`/`decoder.*`、ECAPA | fp32（凍結） |

### 5.2 凍結の候補（段階案）

1. **Stage J0（最小、安全）**: VAE、ECAPA、DiT を凍結する。`lm`（全体または LoRA）、`vae_to_lm`、`vae_input_norm`、`lm_speaker_linear`、`stop_predictor` を学習する。蒸留版 DiT を凍結したまま loss を取る方法は 6 節で述べる。
2. **Stage J1**: LM を全部学習し、DiT の AdaLN（`speaker_adaln`）と `mu_proj` / `cond_proj` だけを開ける。
3. **Stage J2**: DiT 全体を開ける。ただし蒸留の性質（1〜4 ステップ、CFG 内蔵）が壊れるので、蒸留をやり直す手段が要る。
- 語彙を足す場合は `embed_tokens` の新しい行だけを高い学習率にする、などの工夫が要る。`warm_start_model` の行コピー（`modeling.py:2579-2591`）は使える。

### 5.3 dtype の扱い

- `_construct_hojo_qwen_lm` は LM 全体を `torch_dtype` に変換する（`modeling.py:1124`）。precision 文字列は `fp32` / `fp16` / `bf16` / `int8`（`:889-899`）。
- `OnlineWavTtsModel` の `vae_to_lm`、`vae_input_norm`、`lm_speaker_linear`、`stop_predictor`、`audio_head` は埋め込みの dtype で作られる（`:1255-1336`）。DiT と ECAPA は fp32（`:1331`, `:1371`）。
- DiT の loss は fp32 で計算する（`:2011-2014`, `:2041`）。stop と text の logits も `.float()` で CE を取る。
- 推論（CUDA）は LM が bf16、それ以外が fp32（`infer.py:56-62`）。CPU では bf16 の matmul が遅い環境が多いので、fp32 を勧める。

---

## 6. 公式推論を壊さずに学習機能を足す設計案

方針: **既存ファイルを1行も変えず**、新しいディレクトリに足す。V2 の推論（`infer.py` と ONNX）がそのまま読める重みを出力する。

### 6.1 配置

調査中に、別の担当がリポジトリ直下に `hojo_jp/`（`__init__.py` だけ）を作ったことを確認した。下の案の `train_ja/` は、`hojo_jp/` に置き換えてよい。

```
train_ja/                         # 新規（リポジトリ直下。model/ 配下を汚さない。既存の hojo_jp/ でもよい）
  __init__.py
  env.py                          # hf_load.configure_hf_env + merge_online_tts_weights を再利用して環境変数を設定
  model_ja.py                     # JaOnlineWavTtsModel(OnlineWavTtsModel)
  data/
    manifest.py                   # jsonl/tsv: {audio, text, speaker, ref_audio?, duration}
    precompute.py                 # VAE mu と ECAPA 埋め込みを事前計算（safetensors / npy）
    dataset.py                    # Dataset / 長さで束ねる BatchSampler
    collate.py                    # 事前計算した特徴をパディングして束ねる
    ja_text.py                    # 日本語の正規化（数字の読み、記号、全角半角。中国語用の変換は通さない）
  losses.py                       # 蒸留版 DiT 用の loss（下記）
  trainer.py                      # Lightning Fabric のループ（environment.py を再利用）
  export_hf.py                    # 学習済みの state_dict → cuda/llm, cuda/dit, online_adapters へ分割（merge の逆）
  export_onnx.py                  # （必要なら）ONNX の再エクスポート
configs/ja/*.yaml
scripts/train_ja.sh
```

### 6.2 クラスの継承とラップ

- `JaOnlineWavTtsModel(modeling.OnlineWavTtsModel)` を作る。`__init__` の引数は親と同じ（`lm, wav_encoder, tokenizer, max_seq_len`）。構築は `utils/infer_qwtts_rvq._load_model_for_inference`（`:174-243`）と同じ手順で行い、最後の `maybe_wrap_online_tts_model` の代わりに自前のクラスで包む。
  - `forward_precomputed(text_ids..., tgt_latents, ref_latents, spk_emb, lengths)` を追加する。`_compile_batch` の VAE と ECAPA の呼び出し（`modeling.py:1729-1731`）だけを、前計算した値で置き換えた版にする。プロンプトの並びは `_append_*` の部品をそのまま使い、推論と一致させる。
  - `_hojo_dit_loss` を上書きして、蒸留版のときは `cfg_strength` と `dt` を渡す。例: 凍結した蒸留 DiT を「1ステップの生成器」とみなし、`x̂ = noise + v(noise, t=0, z, prev, spk, cfg=g, dt=1)` と正解のスケール済み latent の MSE（または L1 + 多解像度 STFT を VAE decode 後に）を LM へ逆伝播する。非蒸留の教師 DiT がある場合は、通常の FM loss を使える。
  - stop loss の重み、stop の正例を前後 k フレームに広げるなどの調整を定数ではなく引数で渡せるようにする。
- 推論側は変えない。学習後に `export_hf.py` で次の3ファイルを書く（配置は 5.1.1 節の表に合わせる）。dtype も元に合わせ、llm は bf16 にする。
  - `cuda/llm/model.safetensors`: `qwen_backbone.*`（`lm.model.*` から名前を変える）、`lm_speaker_linear.*`、`stop_predictor.*`、`speech_*_factor`
  - `cuda/dit/model.safetensors`: `head.*`（`audio_diffusion_head.*` から名前を変える）
  - `cuda/llm/online_adapters.safetensors`: `vae_to_lm.*`、`vae_input_norm.*`

  そのうえで、元の `config.json`、`tokenizer/`、`cuda/audio_vae`、`cuda/speaker_encoder` は複製してパッケージにする。キー名の対応は `hf_load.merge_online_tts_weights` と `OnlineWavTtsModel.__init__` の `_load_hojo_module_prefix(..., "head.")` などから逆算する（`modeling.py:1094-1099`, `:1269-1272`, `:1323-1328`, `:1372-1374`）。
- 学習中の確認には `utils/infer_qwtts_rvq.generate_voice_clone` を使う（CUDA Graph を使わない素の PyTorch なので、CPU や MPS でも動く）。その前に `set_sampler_compile_mode("eager")` を呼ぶ。

### 6.3 注意点

- `model/__init__.py` は `model.api` → `model.runtime` → 旧経路の HojoModel を import する。`from model.tts.core import modeling` を書くだけでこの連鎖が走る（`loguru` と `sentencepiece` が必要）。
- `modeling.py` はモジュールを import した時点で環境変数を読む（`:76-107` など）。学習の設定は import より前に環境変数で決める必要がある。新しいコードでは、上書きしたメソッドの中で値を引数として受けるようにする。
- `OnlineWavTtsModel.__init__` は `TTS_HOJO_TTS_CKPT` の safetensors を丸ごと読み直す（`:1247-1252`）。`_construct_hojo_qwen_lm` でも読むので、2回読む。メモリに注意する。
- `optimization.create_optimizer` は `fused=True`。CPU と MPS で使えるかどうかは PyTorch のバージョンによる。

---

## 7. 論文の構成とコード上の対応

| 論文の要素 | コード上の場所 | 状態 |
|---|---|---|
| LM 86.5M（Qwen3 型、7層、12.5 Hz） | `modeling._construct_hojo_qwen_lm`（`:1000-1154`）、`hf_load.configure_hf_env`（`:66-68`） | あり（推論・学習 forward ともに）。パラメータ数は 5.1 節の推定と一致する。 |
| DiT 70.5M（フレーム単位、前フレーム条件、話者 AdaLN） | `model/modeling/diffusion_head.AudioDiTHead`（`:386-946`） | あり。 |
| Stop predictor（2クラス） | `OnlineWavTtsModel.stop_predictor`（`modeling.py:1320-1328`）、学習 loss（`:2409-2413`）、推論の閾値（`engine.py:223`, `:250`） | あり。 |
| Stop-Aware RL（README の名称。依頼にある GROW RL もこれに当たると推定） | 無い | **学習コードは無い。** RL 関連は `model/tts/data/datasets/rlhf.py`（データ側、3.3 節）と、`diffusion_head.py:85`, `:94` の「ReFL replay 用の `initial_x`」というコメントだけ。報酬、方策勾配、ロールアウトの保存はどれも無い。 |
| CFG 蒸留 + few-step 蒸留（Guidance-Step） | 推論側: `cfg_strength_embedding`, `step_size_embedding`（`diffusion_head.py:431-438`, `:464-532`）、`hf_load.py:117-125`、`utils/dit_sampler.CachedEuler._distill_conditions`（`:58-62`） | **推論だけ。** 蒸留の学習（教師との一致、step の自己一致など）は無い。 |
| CFG の学習（cond dropout） | `modeling.py:1989-2002`（z と speaker を p=0.1 で0にする） | あり（非蒸留の DiT を学習する場合）。 |
| AudioVAE（12.5 Hz、64次元、因果） | `model/audio_codec/model/audio_vae.py:295-` | 推論と encode はある。VAE の学習コードは無い（`model/tts/core/codec/` は X-Codec2 / Soprano / Qwen12Hz の旧コーデックで、`torchtune`、`vector_quantize_pytorch`、外部の `vq` パッケージに依存する。V2 では使わない）。 |
| 話者エンコーダ（ECAPA、256次元） | `model/audio_codec/model/speaker_encoder.py:268-` | 推論だけ。 |
| ストリーミング（初回音声 11.9 ms） | `model/engine.py`（CUDA Graph）、`model/qwen_decode.py`、`utils/dit_sampler.py`、`audio_adapter.AudioStreamingVAEDecoder` | あり（CUDA）。CPU は ONNX。 |
| 事前学習・SFT のデータ処理 | `model/tts/data/**` | 3.3 節。V2 で使えるのは `TtsSampleDataset` だけ（ただし import できない状態）。 |
