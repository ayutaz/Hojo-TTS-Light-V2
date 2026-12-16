# 学習ステップの成立性（CPU / MPS プローブ）

公開チェックポイント `HojoAI/Hojo-TTS-Light-V2`（revision `5a9774bb`）について、次の流れが手元の Mac で成立するかを確かめた。

forward → loss → backward → AdamW step → 保存 → 再ロード → 公式推論ローダで読み込み

公式コード（`model/` `utils/` `onnx/` `infer.py`）は変更していない。プローブは `scripts/train_probe/` に置いた。重み・チェックポイント・音声は scratchpad に置き、検証後に消した。

## 0. 結論

| 項目 | 結果 |
|---|---|
| 公式の学習 forward（`OnlineWavTtsModel._forward_multimodal_batch`） | **残っている**。ただし公開重みに対しては **そのままでは動かない**：`ValueError: cfg_strength is required when cfg strength embedding is enabled.` |
| 原因 | 公開されている DiT は guidance-step 蒸留後の生徒で、`cfg_strength` と step size（`dt`）の埋め込みを持つ。一方 `_hojo_dit_loss`（`modeling.py:2034`）は `head._predict` にこの2つを渡していない（例外は `diffusion_head.py:510` と `:476`） |
| 最小修正 | `head._predict` に `functools.partial(cfg_strength=0, dt=0, validate_conditions=False)` を束ねる。`hf_load.py` が `head.sample` に使っているのと同じ手口で、公式ファイルは触らない。これで forward、backward、step がすべて通る |
| NaN/Inf | どの設定・どの step でも出なかった（fp32、bf16 重み、MPS、3種の loss） |
| 保存 → 再ロード（学習の形） | `torch.save(model.state_dict())` から新しいモデルへ `load_state_dict` すると、loss は **bitwise で一致**し、パラメータ差の最大は 0.0。optimizer state も読み戻せた |
| 推論との整合 | 学習の state_dict を公開パッケージの形（`cuda/llm`、`cuda/dit`、`online_adapters`）へ書き戻した（キーの対応表は §5）。それを公式の `model/hf_load.load_model_from_hf(dir, args, cpu)` で読めた。dtype を揃えると 148/148 キーが一致し、出力の相対差は 1e-7 |
| overfit | 同じ batch で 100 step 回すと loss は 0.845→0.028。teacher-forced の 1-step 生成誤差（推論と同じ dt=1、ω=2）は 0.646→0.042、4-step は 0.729→0.004。かかった時間は MPS で 1.49 s/step、CPU（8 スレッド、他ジョブと同時）で 2.87 s/step |
| 採用候補の loss | (2) **dt=0・cfg_strength=0 の通常の FM ＋ stop CE**。3 方式の中で唯一、勾配が素直で、overfit が単調に進み、noise に対する多様性も残った。(1) J0 は出力が平均へ潰れ、(3) 自己教師の SC は序盤に崩れた（§6）。LossModule 版は `scripts/train_probe/losses.py` |
| bf16 | MPS で bf16 autocast をかけると、no_grad のとき DiT の出力が NaN になる。DiT を autocast の外（fp32）に出すと直る（`losses.py` に入れた）。CPU の bf16 autocast は backward が終わらず実用にならない。**重みを bf16 のまま AdamW で更新するのも不可**。1 step で値が変わった要素は text embedding が 0.1%、LM 層が 10%。さらに CPU では backward に 82 秒かかる。fp32 のマスター重み（または autocast）が必須。公開形式の LM（bf16）へ書き出すと、fp32 での小さな更新は 2 step 後で 69% が消える |

## 1. 実行環境とコマンド

- Mac（Apple Silicon、16 コア、64 GB）、Python 3.11、torch 2.7.1（CPU wheel、MPS 使用可）、transformers 4.57.3、peft 0.19.1、lightning 2.6.6（`requirements.txt` のとおり）
- venv: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/trainprobe/.venv`
  - `uv venv -p 3.11` のあと `uv pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu` と `uv pip install -r requirements.txt` で作った。
  - 途中でディスクの上限が下がったため、新しい venv は作らずこれを使い続けた。
- 重みは HF 既定キャッシュの `models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb…`（別担当が取得済みのもの）を使った。
- データ: macOS の `say`（Kyoko×2、Eddy、Flo）で日本語 4 発話（3.3〜4.0 秒）を作り、24 kHz mono にした。転写は既知。
  - 目標 latent と参照 latent は、公式の `_compile_batch` が Hojo AudioVAE（凍結）で encode する。
  - speaker embedding（256 次元）は公式の ECAPA（凍結）で計算する。
  - 参照音声は、同じ話者の別の発話（u1↔u2）か、なければ自分自身。
  - target frame 数は 51/49/41/48、系列長は最大 165。

```bash
cd <scratch>/trainprobe
export TRAIN_PROBE_WORK=$PWD/work TRAIN_PROBE_DATA=$PWD/data
P=/Users/s19447/Desktop/Hojo-TTS-Light-V2/scripts/train_probe/probe.py
.venv/bin/python $P official              # 公式 forward をそのまま（失敗を確認）
.venv/bin/python $P sweep                 # DiT 条件 (cfg_strength, dt) と FM loss の関係
.venv/bin/python $P step --threads 8      # 凍結設定ごとの 1 step（fp32、bf16 重み）
.venv/bin/python $P saveload --steps 2    # 保存→再ロード、HF 形式へ書き出し→load_model_from_hf
.venv/bin/python $P compare --mode fm|j0|sc --device cpu|mps --steps 100 --eval_every 20 [--holdout]
.venv/bin/python $P amp --steps 1 --threads 12   # fp32 と CPU bf16 autocast の比較
.venv/bin/python $P gs                    # 論文 Eq.16（guidance-step 蒸留）を自己教師で
.venv/bin/python scripts/train_probe/silence.py 6   # 無音の追加と stop ラベルの位置
```

結果の JSON は `$TRAIN_PROBE_WORK/results/*.json` に出る（scratchpad。数値はこの文書に転記した）。

## 2. 公式コードに残っている学習部品と、足りない部品

### 残っているもの（`model/tts/core/modeling.py`）

- `OnlineWavTtsModel`（`modeling.py:1184`）。学習の経路は次のとおり。
  - wav → AudioVAE の mu（64 次元、12.5 Hz）→ `vae_to_lm`（Linear 64→1024）と LayerNorm → Qwen3 の LM（7 層、hidden 1024）→ 各 frame の hidden → DiT（4 層、patch_size=1）と stop head（Linear 1024→2）
  - LocEnc（`cuda/locenc`）は、この経路では使われない。
  - `hf_load.merge_online_tts_weights` も locenc を読まない。
- `_compile_batch`（`:1704`）。voice-clone の prompt を組み立てる。
  - 並び: 前置き文 → speaker slot → `<|im_end|>\n<|im_start|>` → 参照 latent → `text input:\n{text}\n<|endofprompt|>` → 目標 latent
  - そのうえで、1 つずらした `audio_labels`、`audio_loss_mask`、`stop_labels` を作る。
- `_forward_multimodal_batch`（`:2317`）。loss は `loss = 1.0 * audio_diffusion_loss + stop_loss`。
  - text CE は計算されるが合計に入らない（`:2419`）。
  - BCE head の重みは 0（`_AUDIO_BCE_LOSS_WEIGHT = 0.0`）。
- `_hojo_dit_loss`（`:2004`）: t = sigmoid(u)、u ~ N(0,1)、x_t = (1−t)ξ + t·x1、v* = x1 − ξ、MSE。
  - 1 frame あたり 10 個の時刻をサンプルする（`TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES=10`）。
  - 条件ドロップ: p=0.1 で LM hidden z と speaker を 0 にし、直前 patch は残す（`:1989`）。cfg_strength と dt はドロップの対象にならない（そもそも渡されていない）。
  - 目標と直前 patch は `(x + bias) * scale` で正規化した空間で扱う（`latent_stats.json`：scale 0.3037、bias 0.0956）。系列先頭の直前 patch は 0 にする（`:1982`）。
- `forward(transcript=…, wav=…, ref_wav=…)`（`:2437`）。**`@torch.no_grad` は付いていない**（付いているのは `_encode_wav_batch` と `_encode_speaker_embeddings` だけ）。実際に勾配が流れることを確認した（loss.requires_grad=True、全グループで勾配ノルムが 0 でない）。DDP でも、生の wav の batch ならこの forward をそのまま通せる。
- `model.tts.core.optimization`（AdamW の作成、cosine の学習率）、`lora.apply_lora`（peft）、`training/environment.py`（Lightning Fabric の初期化）。

### 残っている推論側の読み込み口

- `utils/infer_qwtts_rvq._apply_finetune_checkpoint`。学習の形の state_dict（`{"model": …}`）を `strict=False` で読み、`vae_to_lm` などが揃っているかを確かめる。
- ただし公開 CLI（`infer.py`）は `load_model_from_hf` しか通らず、しかも CUDA 前提（`model.cuda()`）。

### 足りないもの

1. 学習ループ、学習の config、データローダの入口がない（`train.py` 相当）。`data/datasets/*.py` は (transcript, wav, ref_wav) を返す形だが、学習の入口から呼ばれていない。
2. 蒸留済み DiT のための条件（cfg_strength、dt）の扱い。上の ValueError の原因。
3. 教師 DiT（論文 §3.2 の NFE=10 の base）が公開されていない。そのため、論文 Eq.16 の guidance-step 蒸留を正規の手順で再現できない。
4. 学習の形から公開パッケージの形（`cuda/llm|dit|online_adapters`）への書き出しがない。今回 `probe.py: export_hf_package` を書いた。
5. ONNX 書き出しのスクリプトがない（`onnx/` は ORT で推論するだけ）。学習した重みは ONNX/CPU 経路に反映できない。
6. `load_model_from_checkpoint`（`:2745`）について。
   - `torch.load` に `map_location` がない（GPU で保存した ckpt は CPU だけの環境で読めない）。
   - ラップする前の LM に、ラップ後の state_dict（`lm.` 接頭辞付き）を `strict=True` で読ませる形になっていて、そのままでは使えない。`load_tokenizer_config_and_model` が前提とする学習 config ファイルもない。
7. `modeling.py.bak_dit_only` と `.bak_dit_loss_only` は CuteTTS 時代の LocEnc＋DiT 版（`/speech/users/...` の絶対パス、SOAR 補助 loss、RVQ CE など）。公開重みの経路（vae_to_lm、patch_size=1）とは別物で、そのままでは使えない。SOAR の定数は今の `modeling.py` にも残っているが、どこからも参照されていない（今の `_hojo_dit_loss` は SOAR を使わない）。
8. fused AdamW（`optimization.py:69` の `fused=True`）は、torch 2.7.1 の CPU では動いた（`step.json: fused_adamw_cpu = ok`）。MPS とほかの版では未確認。

## 3. loss の式と根拠

| 項 | 式 | 根拠 |
|---|---|---|
| 合計 | `L = L_FM + L_stop`（重みはどちらも 1） | 論文 Eq.2（L_total = λ_LM·L_stop + λ_FM·L_FM、λ は非公開）、`modeling.py:2419` の `_AUDIO_LOSS_WEIGHT = _AUDIO_DIFFUSION_LOSS_WEIGHT = 1` |
| FM | `E‖v_θ(x_t, t │ h_i, s, p_{i−1}) − (x1 − ξ)‖²`、x_t = (1−t)ξ + t·x1、t = sigmoid(N(0,1))、各 frame で 10 サンプル、条件ドロップ 0.1 | 論文 Eq.4（補間と t の分布は本文に明記がない）、`modeling.py:2004-2041`、CuteTTS-jp `training/objectives.py`（論文 v2 からの引用として同じ式。ただし複製数は 4） |
| stop | 2 クラスの CE。目標 frame を生成する位置で計算し、最後の frame を生成する位置だけ 1 | 論文 Eq.3（「binary stop-prediction loss」）、`modeling.py:1826-1829, 2409-2413`。推論は `softmax[...,1] ≥ 0.3` のとき、今の frame を出したあとで止まる（`engine.py:223`）ので、ラベルの位置と合っている |
| 蒸留済み DiT の条件 | FM は `cfg_strength=0, dt=0` で計算する | `diffusion_head.py:596-601`：step 埋め込みがあるとき、従来の dt 分岐は 0 に固定され、有限の幅は別の残差として足される。dt=0 は「区間幅ゼロ＝瞬間速度」、ω=0 は「ガイダンスなし＝条件付き速度」に当たり、標準の FM の目標 x1−ξ と意味が合う |
| guidance-step（参考） | `‖v_S(x_t, t, Δt │ c, ω) − (x^T_{t+Δt} − x_t)/Δt‖²`、教師の速度 v^g = v^c + ω(v^c − v^u) | 論文 Eq.15、16（教師は NFE=10、生徒は NFE 1/2/4）。ω の範囲と Δt の集合は本文に書かれていない。推論では ω=2.0（`config.json: inference_defaults.cfg_strength`）、`cfg_strength_max=5`、Δt は 1/steps（steps ∈ {1,2,4}） |
| optimizer | AdamW lr 5e-5、β=(0.9, 0.95)、weight decay 0.01、clip 1.0、warmup は全体の 1% | 論文 §3.2 |

**cfg_strength の値について（コードから確認したこと）。**

- 推論は ω=2.0 の 1 本の枝だけで回る。`hf_load` が `head.sample` に `distilled_cfg_strength=2.0` を束ね、外側の CFG は 0。
- `cfg_strength_embedding` は `ω / cfg_max` を Linear-SiLU-Linear に通し、mu に足す。最後の層は 0 で初期化される（`initialize_weights`）。
- 学習時に ω をどう引いたか、ドロップした branch で ω をどう扱ったかは、コードにも論文の本文にも書かれていない。

**sweep の結果（eval、5 シード平均）。** 条件ごとの FM loss は次のとおり。どの条件でも 0.70〜1.00 に収まり、ランダム初期化の DiT（2.26）よりはるかに低い。

| cfg \ dt | 0 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|
| 0 | 0.752 | 0.952 | 0.742 | 0.701 |
| 1 | 0.754 | 0.960 | 0.744 | 0.702 |
| 2 | 0.757 | 0.968 | 0.747 | 0.704 |
| 5 | 0.769 | 1.001 | 0.760 | 0.712 |

- ω への依存は弱く、ω=0 がわずかに最良だった。
- dt=0 は「区間幅ゼロ」の条件として素直に働いており、FM の起点に使ってよい。

## 4. 1 step の数値（fp32、lr 5e-5、warmup なし、同じ batch、seed 0）

### loss

| 項目 | 値 |
|---|---|
| step 前の loss | 0.855（FM 0.782、stop 0.0738） |
| full で更新した後（同じ乱数で再計算） | 0.879 |
| dit_only で更新した後 | 0.681 |
| lm_side_only で更新した後 | 0.913 |

warmup なしの初回 Adam 更新は、すべての要素を約 lr ずつ動かす。そのため LM 側を動かすと一時的に悪化する。compare の 1 step 目でも、eval の stop loss は 0.074 から 0.21〜0.23 に跳ねた。warmup は必須。

### モジュール別の勾配ノルム

全体の値は 6.52（clip 前）。clip 1.0 は初回から効いている。overfit 中は 0.4〜0.6 に落ち着く。

| text embedding | LM 層 | vae_to_lm+LN | speaker linear | DiT | stop head |
|---|---|---|---|---|---|
| 0.991 | 5.667 | 1.514 | 0.449 | 1.656 | 2.043 |

### 1 step 後の更新量（‖ΔW‖/‖W‖、値が変わった要素の割合）

| 設定 | text emb | LM 層 | vae_to_lm | spk lin | stop | DiT |
|---|---|---|---|---|---|---|
| fp32 の重み | 1.0e-4 / 100% | 1.06e-3 / 100% | 3.5e-4 / 100% | 1.6e-3 / 100% | 2.8e-3 / 100% | 8.1e-4 / 100% |
| bf16 の重み（`precision=bf16`。DiT は fp32） | 4.4e-5 / **0.1%** | 4.0e-4 / **10.1%** | 9.9e-5 / 5.7% | 7.0e-4 / 14.6% | 2.7e-3 / 79% | 8.1e-4 / 100% |

bf16 の重みでは更新が丸めで消える。CuteTTS-jp が R-020 で報告した現象（backbone の 91% が動かない）と同じ。

### 凍結設定ごとの学習可能パラメータ数とメモリ

| 設定 | 学習可能パラメータ | パラメータ（MB） | AdamW の state（MB） |
|---|---|---|---|
| full（text emb＋LM＋vae_to_lm＋spk＋DiT＋stop） | 160,472,898 | 612 | 1,224 |
| text embedding を凍結 | 143,694,658 | 548 | 1,096 |
| DiT だけ | 73,615,424 | 281 | 562 |
| LM 側だけ（LM 層＋vae_to_lm＋spk＋stop。J0 と同じ） | 70,079,234 | 267 | 535 |
| full、bf16 の重み | 160,472,898 | 447 | 893 |

- text embedding は 16,385×1024 で、`lm_head` と共有されている（tie）。lm_head は loss に使われない。
- DiT は 73.6M（`export_meta.json` の dit_numel 73.615M と一致）。LM 層＋norm は 69.7M。

### 時間（CPU 8 スレッド、4 発話、目標 189 frame、10 時刻サンプル）

- fp32 の full 学習で、forward 0.75 秒＋backward 1.29 秒＋AdamW 0.62 秒＝**約 2.7 s/step**（ほかの計測と同時に走っていない、単独の測定）。
- MPS は 1.2〜1.5 s/step。
- bf16 の重み（CPU）は backward が **82 秒**かかり、実用にならない。

## 5. 保存、再ロード、推論での読み込み

`saveload.json` の結果（2 step 学習してから実施）。

- **学習の形**
  - `torch.save({"model": state_dict, "optimizer": ...})` の大きさは 1.90 GB（fp32 のモデル約 0.6 GB と Adam の約 1.2 GB）。151 キー。
  - `state_dict()` からはコーデック類（`wav_encoder.`、`lm.wav_encoder.`、`speaker_encoder.`）が自動で除かれる。そのため `load_state_dict` の missing 678 件は、すべて凍結された VAE のキーで問題ない。
  - 新しく作ったモデルに読み込むと、FM と stop の loss が **bitwise で一致**し（0.60333258 / 0.06515040）、パラメータ差の最大は 0。optimizer state も読み戻せた。
- **推論の形（書き出して公式ローダで読む）**
  - キーの対応は次のとおり。dtype は公開時と同じにした（LLM は bf16、DiT と adapter は fp32）。

    | 学習の形のキー | 公開パッケージのキーと置き場所 |
    |---|---|
    | `lm.model.*` | `qwen_backbone.*`（`cuda/llm/model.safetensors`） |
    | `lm_speaker_linear.*`、`stop_predictor.*`、`speech_{scaling,bias}_factor` | 同じ名前（`cuda/llm`） |
    | `audio_diffusion_head.*` | `head.*`（`cuda/dit`） |
    | `vae_to_lm.*`、`vae_input_norm.*` | 同じ名前（`cuda/llm/online_adapters.safetensors`） |

  - 書き出されたのは 84＋61＋3 キーで、公開ファイルのキー集合と完全に一致した。書き出されなかった学習キーは `lm.lm_head`（tie）と `audio_head`（使われない）だけ。
  - `model.hf_load.load_model_from_hf(dir, args, torch.device("cpu"))` で読めた。CUDA は不要だが、`infer.py` 自体は `.cuda()` を呼ぶので CPU では使えない。
  - dtype を揃えると、比べた 151 キーのうち一致しなかったのは `audio_head.weight` と `audio_head.bias`（使われない head で、ロードのたびに乱数で初期化される）の 2 つだけ。推論に使う 148/148 キーは一致した。
  - 出力（同じ乱数で FM と stop を計算）は 0.53957558 と 0.53957552 で、相対差は 1e-7（bitwise ではない）。stop は完全に一致した。
- **注意**
  - 公開形式は LLM を bf16 で保存する。fp32 で 2 step 学習した LM の更新のうち、bf16 に丸めても残ったのは 69.7M 要素中 21.5M（31%）だった。学習中は fp32 のマスター重みを持ち、書き出しは最後に 1 回だけにする。どうしても劣化が問題になるなら、LM を fp32 のまま書き出せるかを推論側で確かめる。
  - `load_model_from_hf` は `head.sample` に ω=2.0 を束ねる。学習で DiT の ω=2 の 1-step 経路が壊れると、推論にそのまま影響する。

## 6. overfit と、3 つの学習の形の比較

すべて lr 5e-5、AdamW（0.9, 0.95）、clip 1.0、warmup なし。評価は teacher-forced（正解の直前 latent と、正解系列からの LM hidden）で、固定の noise を使う。

- `eval_fm`: dt=0、ω=0 での FM loss。
- `gen1` と `gen4`: 推論と同じ distilled Euler 生成（ω=2、dt=1/steps）で作った latent と正解との MSE（正規化した空間。正解の std は 1.11）。
- `std`: noise を 3 通りに変えたときの出力の標準偏差。小さすぎると平均に潰れている（ぼやける）。

| 方式 | 学習するもの | 1 step 目の勾配ノルム | s/step（MPS） | 100 step 後（step 0 → 100） |
|---|---|---|---|---|
| (2) **FM**（dt=0、ω=0）＋stop | 全体（160M） | LM 5.59、DiT 1.58、stop 2.04 | 1.49 | eval_fm 0.755→**0.017**、gen1 0.646→**0.042**、gen4 0.729→**0.004**、std 0.25→0.11、stop 0.074→0.000 |
| (1) **J0**（DiT 凍結、1-step 生成で回帰）＋stop | LM 側（70M） | LM 7.46（DiT を通って勾配が流れる） | 0.40 | gen1 →0.036、**gen4 →0.074**（1-step より悪い）、eval_fm →0.37、**std 0.25→0.069** |
| (3) **SC**（FM＋dt∈{¼,½,1} の自己整合、ω=2） | 全体 | DiT 2.57 | 1.16 | 20 step 目に gen1 **1.05**、gen4 **1.34** まで悪化してから回復し、100 step 目で gen1 0.35、gen4 0.39 |

CPU でも同じ FM を 100 step 回し、ほぼ同じ曲線になった（eval_fm 0.016、gen1 0.042、gen4 0.004、2.87 s/step）。

**held-out。** Kyoko の 2 発話で 60 step 学習し、ほかの話者の 2 発話で評価した（過学習させたときの壊れ方を比べるためのもの）。

| 方式 | held-out の gen1（0→60 step） | gen4 | std（gen1） |
|---|---|---|---|
| FM | 0.257→0.751 | 0.253→0.840 | 0.142→0.137（保たれる） |
| J0 | 0.257→0.763 | 0.253→0.715 | 0.142→**0.092**（潰れる） |
| SC | 0.257→**2.71**（20 step 目）→1.19 | →4.17→1.45 | 0.142→0.40 |

### 解釈

- **(2) FM が最も素直だった。**
  - dt=0 だけで学習しても、共有している重みを通じて dt=1 と dt=¼ の生成誤差も同時に下がった（overfit の範囲では few-step の経路を壊していない）。
  - ただし汎化のときに few-step の性能が保たれる保証にはならない。実際の学習では、`gen1`、`gen4` と、dt=0 の 10-step 教師との差を eval hook で見張る必要がある。
- **(1) J0 は回帰の目標のせいで平均に寄る。**
  - noise に対する多様性（std）が学習データでも held-out でも縮み、4-step が 1-step より悪くなった。これは心配されていた「ぼやけ」の兆候そのもの。
  - LM 側の 70M しか動かさないので速く（0.4 s/step）、DiT を守れる利点はある。それでも主の目的には向かない。
- **(3) 自己教師の SC は、教師の質に左右される。**
  - 生徒の dt=0・ω=0 モードに CFG をかけて積分したものを教師にした。`gs.json` を見ると、初期状態の生徒（ω=2、dt=1）と自己教師の差は 0.28 で、dt=¼ では 1.28 と大きい。つまり公開生徒の dt=0 モードは、蒸留前の教師の代わりにならない。
  - 学習の序盤で few-step の経路を壊した。
  - few-step の能力を守りたいなら、まず FM で日本語に適応させる。そのあと、日本語に適応した dt=0・ω=0 モードか、別に用意した教師（10 NFE）から、論文 Eq.16 の形で蒸留し直すのが安全。順番は CuteTTS-jp の D-012 と同じ。
- `gs` の forward と backward は通った（勾配は有限で、全グループに流れた）。1 step 16 秒（CPU、他ジョブと同時）。

## 7. FP32 と BF16

- **bf16 の重みを AdamW で直接更新する（`precision=bf16`）**：§4 のとおり更新が消え、CPU の backward も 82 秒かかる。使わない。
- **fp32 の重みと bf16 autocast**：§7.1。
- **推論の形への書き出し**：LM は bf16 になる（§5 の注意）。

### 7.1 CPU の autocast（bf16）

同じ batch、seed 0、train mode。`amp_fwd.json`、`amp_nan.log`、`amp_fix.log` の結果。

| 環境 | forward の FM / stop | forward 時間 | forward+backward |
|---|---|---|---|
| CPU fp32 | 0.78161 / 0.07383 | 0.49 s | 1.59 s（12 スレッド） |
| CPU bf16 autocast | 0.78140 / 0.07342（相対差 3e-4 / 6e-3） | 3.27 s（6.7 倍遅い） | **1 回も終わらない**（1 スレッドしか使わず、2 回試してそれぞれ 6 分超と 35 分超で打ち切った） |
| MPS fp32 | 0.7730 / 0.07383 | 0.43 s | 0.54 s、全体の loss 0.8468 |
| MPS bf16 autocast | **no_grad では FM が NaN**（4 シードすべて）/ 0.07289 | 1.65 s | 1.59 s（fp32 より遅い）、loss 0.8477、勾配ノルムの差は 1〜3% |

- **CPU の bf16 autocast は実用にならない**。CPU で検証するときは fp32 で回す。
- **MPS の NaN** は、LM hidden が有限のときでも DiT の部分で出る。no_grad（eval hook）のときだけ再現し、勾配ありでは出ない。
  - `keep_hojo_fp32_modules` は重みの dtype を fp32 にするだけで、autocast の中では DiT の行列積も bf16 になる。
  - LM だけ autocast にして DiT を autocast の外（fp32）で計算すると、FM は 0.78 で正常だった。
  - `losses.bind_dit_conditions(dit_fp32=True)`（既定）は DiT をこの形で包む。修正後は、MPS の autocast で no_grad のときも勾配ありのときも有限になった（FM 0.7747 / 0.7748。fp32 は 0.7730）。
  - CUDA の bf16 autocast は未確認（GPU がない）。それでも、公式が DiT を fp32 にしている意図に合わせて、**DiT は autocast の外で計算する設計**を推す。
- loss の値への bf16 の影響は小さい（FM の相対差 1e-3 以下、stop は 1% 以下）。GPU の LM 部分だけ bf16 にするのは問題ないと見てよい。

## 8. 無音の追加と stop ラベル（pocket-tts-ja の知見との組み合わせ）

`silence.json` の結果（6 frame＝0.48 秒）。

- **純無音の mu。** 2 秒の 0 信号を Hojo VAE で encode すると、frame 間の std は 0.12、ノルムは 32 で安定していた。発話の中ほどの frame は、この無音 mu から 37〜48 離れている。
- **wav の段階で 0 を足す。** 目標の wav の末尾に 6×1920 サンプルの 0 を足してから encode した。
  - 末尾の 6 frame は無音 mu に収束した。Kyoko の発話（もともと末尾に無音がない）では、距離が 6.6、4.0、3.4、2.8、1.4、0.65 と縮んだ。最初の 1〜2 frame は、エンコーダの受容野による遷移を含む。
  - 発話の部分の latent は変わらなかった（差の最大は 2.6e-6）。
  - したがって、**collate で wav を伸ばすだけで、公式の `_compile_batch` を変えずに無音を足せる**。latent を事前計算する場合は、伸ばした wav を encode すれば「本物の無音を VAE で encode した mu」になる。
  - Eddy と Flo の発話はもともと末尾に無音があり（距離 0.5 前後）、そこへさらに 6 frame が足される。無音の長さを揃えるには、先に末尾の無音を（VAD やエネルギーで）切ってから、決まった数の frame を足すべき。
- **stop ラベルの位置。**
  - 公式の packer は「最後の目標 frame を生成する位置」に 1 を付ける。無音を足すと、自動的に**無音の後**（最後の無音 frame）に付く。packed batch で確かめた。例えば u1 は、無音なしだと loss_mask 114〜164 で stop は 164、無音ありだと 120〜176 で stop は 176。
  - 推論は stop が立った frame を出したあとで止まる。そのため stop より後の frame は推論で一度も生成されない。「無音の前」に stop を付けると、無音の frame は推論で使われない学習目標になる。さらに、無音の frame で「続ける（0）」を教えることになり、stop の意味と矛盾する。**stop は無音の後に付けるのが整合的**。
  - 出力の末尾には約 0.48 秒の無音が残るので、必要なら後処理で削る。
  - 初期の公開モデルでは、無音を足すと stop loss が 0.074 から 0.146 に上がった。公開モデルは「無音の後で止まる」学習をしていない。ただ、この 1 step でも勾配は有限だった。
- **max_seq_len で切ったときの問題を再現した。** `max_seq_len=120` にすると、4 発話とも目標が 5、6、25、13 frame に切られた。それでも stop ラベルは切った位置（118）に付く。`modeling.py:1807-1829` は切ったあとの `target_audio_end` を使っているため。
  - 早く止まる癖を教えることになる。
  - `losses.py` の `drop_truncated_stop=True` で検出できる（期待される frame 数 ceil(len/1920) と loss_mask の数を比べる）。切られた行は stop=1 を外す。ただし、データの段階で max_seq_len を超える発話を除くのが本筋。

## 9. 学習コードの設計への示唆

1. **DiT の条件を固定する。** `cfg_strength=0, dt=0` を `head._predict` に束ねる（`losses.bind_dit_conditions`）。公式の `_forward_multimodal_batch` は、それ以外はそのまま使える。
2. **loss は (2) の FM＋stop を主にする。** 重み 1:1、時刻サンプル 10、条件ドロップ 0.1 は公式の既定のまま。LossModule の形は `scripts/train_probe/losses.py: FlowMatchingStopLoss`（返り値は `{"total", "fm", "stop", "truncated_rows"}`）。
   - 生の wav の batch なら、`model(transcript=…, wav=…, ref_wav=…)` を通せば DDP でもそのまま同期する。
   - latent を事前計算した packed batch なら、`HojoTrainForward` で包んでから DDP に渡す。state_dict のキーに `inner.` が付くので、保存は `wrapper.inner.state_dict()` から行う。
   - 3 つの経路で loss が一致することを確認した（0.85544）。
3. **dtype。** 重みは fp32 のマスターで持つ（bf16 のまま AdamW は不可）。LM は bf16 の autocast（GPU）で計算する。DiT は重みだけでなく計算も autocast の外の fp32 にする（`bind_dit_conditions(dit_fp32=True)`。MPS では、こうしないと no_grad の評価で NaN になる）。書き出しのときだけ公開と同じ dtype にする。
4. **warmup は必須。** なしだと初回の Adam 更新で stop loss が 3 倍に跳ねた。論文どおり 1% 以上。lr 5e-5 なら、overfit は 20 step 程度で進む強さがある。日本語の継続学習では、5e-5 以下で始めるのがよい。
5. **凍結。** full だと AdamW の state が 1.2 GB と小さく、GPU のメモリは問題にならない。DiT が few-step の経路を壊すのが心配なら、初期の段階で DiT の lr を下げるか、`gen1`、`gen4`（ω=2）を eval hook で見張る。text embedding（16.8M、tie）は日本語のトークンが既存の語彙に収まる限り凍結してよい（凍結しても勾配ノルムはほぼ同じ）。
6. **eval hook に入れる指標。** teacher-forced の FM（dt=0）、推論と同じ経路の `gen1`/`gen4` の MSE と、noise に対する std（潰れの検出）、stop の CE。必要なら、学習した重みを `export_hf_package` で書き出し、`load_model_from_hf` で 1 本合成する smoke test。
7. **保存。** ckpt は学習の形で `model.state_dict()`（コーデック類は自動で除かれる）。公開・推論用には `export_hf_package`（`probe.py`）で `cuda/llm|dit|online_adapters` に書き戻し、tokenizer、VAE、ECAPA、config は元のまま使う。ONNX 経路は書き出しのスクリプトがないので対象外。
8. **データ。** 末尾の無音を切ってから 6 frame の無音を足す（`pad_silence_frames=6`）。stop は無音の後。max_seq_len を超える発話はデータの段階で除くか、`drop_truncated_stop` で stop を外す。
9. **few-step の維持（後の段）。** 日本語に適応したあと、論文 Eq.16 の guidance-step 蒸留をやり直す。教師は、適応後の dt=0・ω=0 モードで NFE 10 とし、ω はランダムに選ぶ。今回の自己教師の SC は、序盤に few-step の経路を壊したので、最初から混ぜない。

## 10. ファイル

| パス | 内容 |
|---|---|
| `scripts/train_probe/common.py` | モデルの構築（推論と同じ経路）、batch の作成（公式の `_compile_batch`）、勾配・更新量の集計、DiT 条件の束ね |
| `scripts/train_probe/probe.py` | 各サブコマンド（official、sweep、step、saveload、compare、amp、gs）と `export_hf_package` |
| `scripts/train_probe/silence.py` | 無音の追加と stop ラベルの位置、切ったときの問題の再現 |
| `scripts/train_probe/losses.py` | 採用候補の LossModule（`FlowMatchingStopLoss`、`HojoTrainForward`、`bind_dit_conditions`） |

参考にしたもの：

- 論文 arXiv 2612.20795（Hojo-TTS-Light V2 Technical Report）の §2.3（Eq.2〜4）、§2.6（Eq.13〜16）、§3.2。§3.5 以降と付録は全文を確認できていない。
- CuteTTS-jp（ayutaz/CuteTTS-jp）の `src/cutetts/training/objectives.py`、`scripts/train_continual.py`（R-020、D-012）。
- CuteTTS 本家（OPPO-Mente-Lab/CuteTTS）。推論コードだけで、学習コードはない。
