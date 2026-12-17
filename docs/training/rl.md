# Stop-Aware GROW RL（Phase 5、`hojo_jp/rl`）

J1（日本語 SFT、120k step）のあとに、論文 §2.5 の Stop-Aware GROW を日本語向けにかける。狙いは、長い文や固有名詞・数字のあとで崩れて止まらない例（J1 step 80k で停止の失敗 5.8%、読み CER 5.3%）を減らすこと。

- 入口: `python -m hojo_jp.rl --config configs/rl/<name>.yaml [--override a.b=c ...] [--resume auto|none|<path>]`
- 設定: `configs/rl/j1_grow.yaml`（本番、H100 80GB 1 枚）、`configs/rl/smoke.yaml`（20 step）
- ジョブ: `scripts/vast_jobs/p5_rl_grow.sh`
- 論文の読み: [paper-hojo-tts-light-v2.md](../research/paper-hojo-tts-light-v2.md) §3、§8.3。FM の作り方: [train-step-feasibility.md](../research/train-step-feasibility.md)（ADR-007）
- 学習ループ: [trainer.md](trainer.md)。config の形・checkpoint・再開・SIGTERM・評価フックは `hojo_jp.train` と同じ。終了コードも同じ（0 完走、3 発散、4 更新停止、75 SIGTERM）。

## 1. 概要と入口

| ファイル | 役割 |
|---|---|
| `hojo_jp/rl/data.py` | プロンプト（テキストと参照）を統合データの train split から作る（`build_prompt_data`、`RlPromptDataset`） |
| `hojo_jp/rl/rollout.py` | 学習中のモデル（今の重み）で 1 プロンプトにつき G 個の候補を生成する（`generate_groups`） |
| `hojo_jp/rl/asr.py` | 報酬用の ASR（評価用とは別のモデル） |
| `hojo_jp/rl/rewards.py` | 読み CER・話者類似度・文末の報酬、グループ内の正規化、frame-level stop の目標 |
| `hojo_jp/rl/forward.py` | 候補を teacher forcing で通し、FM の速度と stop の logit を出す（方策と参照で共通） |
| `hojo_jp/rl/loss.py` | `StopAwareGrowLoss`（trainer の LossModule） |
| `hojo_jp/rl/model.py` | J1 の checkpoint から方策・参照モデルを作る（`build_policy_model`） |
| `hojo_jp/rl/cli.py` | 参照モデルを作って凍結し、loss に渡してから普通の `Trainer` を回す |

1 step（`data.batch_size` プロンプトの micro-batch）の流れ:

1. ロールアウト: `eval()`・`no_grad`・fp32 で、評価（`HojoArSynthesizer` → `generate_voice_clone`）と同じ閉ループ AR を回す。8 プロンプト × G=8 の 64 行を 1 本の AR で回す（左詰め）。各フレームの latent と P(stop)、停止理由を残す。
2. 凍結した VAE decoder で 24 kHz に復号する。
3. 報酬: 報酬 ASR の書き起こしの読み CER、モデル自身の ECAPA による話者類似度、文末の罰（挿入・欠落・過剰・停止なし）。グループ内で正規化して重み `w` を作る。
4. 損失: 候補を方策（勾配あり）と参照モデル（凍結した J1、勾配なし）に teacher forcing で通し、`w` で重み付けした FM 回帰＋参照との速度差（W2）＋frame-level stop の CE。

参照モデルは `cli.py` が `model.target` をもう一度呼んで作る（同じ `init`）。方策のコピーではないので、RL の checkpoint から再開しても参照は J1 のまま。**再開のときに INIT を変えないこと。**

### 手順

1. J1 の最終 checkpoint（`/workspace/runs/j1_prod/checkpoints/step-00120000.pt`）か、それを書き出したパッケージ（`python -m hojo_jp.export package ...`）を用意する。
2. 統合データ（`latents/ speaker/ manifest/ text/ splits/`）と評価の参照音声 `/workspace/ref_ja_tsukuyomi.wav` を確かめる。
3. smoke（15〜25 分、約 $1）で、時間・メモリ・報酬の値を確かめる。
   ```bash
   python -m tools.vast run --session rl <id> -- \
     env CONFIG=configs/rl/smoke.yaml RUN_NAME=rl_smoke DATA_DIR=/workspace/data/p2/merged \
         INIT=/workspace/runs/j1_prod/checkpoints/step-00120000.pt \
         bash scripts/vast_jobs/p5_rl_grow.sh
   ```
   - 見るもの: `loss/{rollout_s,asr_s,reward_s}` と `step_time_s`、`peak_mem_mb`、`loss/{grow,w2,stop_sup}` が有限か、`<run>/rl_rollouts.jsonl` の書き起こしと報酬が妥当か。
   - 同じコマンドをもう一度流すと、step 20 の checkpoint から再開して（何もせずに）終わることも確かめる。
4. 本番（約 3.5 時間、$8〜11。5 節）。
   ```bash
   python -m tools.vast run --session rl <id> -- \
     env RUN_NAME=rl_grow DATA_DIR=/workspace/data/p2/merged \
         INIT=/workspace/runs/j1_prod/checkpoints/step-00120000.pt \
         bash scripts/vast_jobs/p5_rl_grow.sh
   ```
5. 止まったら同じコマンドで再開する（`checkpoint.resume: auto`）。checkpoint（`trainable` のみ、約 1.7GB、最新 3 個）は HF の **private** repo に退避してから destroy する（ADR-005）。

| 環境変数 | 既定 | 意味 |
|---|---|---|
| `DATA_DIR` | （必須） | 統合データ。`text/`・`latents/`・`speaker/` が無ければ止まる |
| `INIT` | （必須） | J1 の checkpoint（`.pt`/`.safetensors`）→ `model.kwargs.init`。パッケージのディレクトリ（`config.json` あり）→ `model.kwargs.hf_dir` と `data.kwargs.hf_dir` をそこに向け、`tokenizer_extension=false`（パッケージに拡張済みの tokenizer が入っている） |
| `RUN_NAME` | `rl_grow` | 出力先 `/workspace/runs/$RUN_NAME` |
| `CONFIG` | `configs/rl/j1_grow.yaml` | smoke は `configs/rl/smoke.yaml` |
| `REF_AUDIO` | `/workspace/ref_ja_tsukuyomi.wav` | 評価フックの参照音声（RL のプロンプトには使わない） |
| `MAX_STEPS` | config の値 | `run.max_steps` |
| `BATCH` | config の値 | `data.batch_size`（1 step のプロンプト数） |
| `G` | config の値 | `loss.kwargs.rollout.group_size` |
| `ASR_BACKEND` | `auto` | `auto`: CTranslate2 が GPU を見られれば faster-whisper、だめなら hf_whisper に切り替えて警告。`faster_whisper` / `hf_whisper` で固定 |
| `EXTRA_OVERRIDES` | なし | 空白区切りの `a.b=c`（6 節のアブレーション） |
| `HOJO_TTS_HF_DIR` | `/workspace/ckpt/Hojo-TTS-Light-V2` | 公開重み |

- ジョブは pip の `nvidia/cudnn/lib`・`nvidia/cublas/lib` を `LD_LIBRARY_PATH` に足す（CTranslate2 は自分では探さない）。
- `TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES`（K）は設定しない。RL の FM は自前で `loss.kwargs.time_samples` を持つ。
- J1 と同じく、`eval.hooks` の `reference_audio` は `$OUT/job_config.yaml` に書き換えて使う。ログは `$OUT/train.log` にも残る。

## 2. 論文との対応表

記号は [paper-hojo-tts-light-v2.md](../research/paper-hojo-tts-light-v2.md) §3 に合わせる。単位は読みの文字（ひらがな、句読点と「ー」を除く。中国語の「文字」に当たる）。

| 論文 | 実装 | 既定値 |
|---|---|---|
| prompt c = (x_ref, y_ref, x) | `RlPromptDataset`。x は D 案の表記（J1 と同じ入力）、参照は同じ `voice_cluster_id` の別発話の latent と ECAPA。x_ref（参照の書き起こし）は公開コードがプロンプトに入れないので使わない | train split、2〜16 秒 |
| G 個の候補 ŷ^(k)（SFT モデルで生成） | `rollout.generate_groups`。**今の方策の重み**で生成する（on-policy）。DiT のノイズだけが候補の違い | G=8、1 step、ω=2、stop 閾値 0.3 |
| 式 5: R_wer = 1 − WER(ASR(ŷ), x) | `rewards.candidate_reward`: `r_cer = 1 − min(cer_clip, CER)`。CER は読み CER（評価と同じ `pyopenjtalk_cutetts`） | `cer_clip=1`（0〜1） |
| 式 6: R_sim = cos(SPK(ŷ), SPK(y_ref)) | `loss.score`: モデル自身の ECAPA（`_encode_speaker_embeddings`）で ŷ を埋め込み、`speaker/` の参照発話の埋め込みとの cos | `sim_reference: stored` |
| z（グループ内の正規化） | `rewards.group_zscore`: z-score、std に下限 | CER 0.02、SIM 0.01、R_end 0.02 |
| 式 7: w = λ_wer z_wer + λ_sim z_sim | `rewards.group_advantages` | λ_cer 1.0、λ_sim 0.5 |
| 式 9: p_ins = C·min(1, I_tail/N_x)、p_miss = D_tail/min(K, N_x) | `rewards.score_units`（前後の最良一致から I_tail と D_tail を数える。`hojo_jp.eval.failures` と同じ定義）、`candidate_reward` | K=`tail_window`=8 |
| C^(k)（アライメントが信頼できる） | 書き起こしの最良一致の前半と目標の読み CER ≤ `body_cer_max` | 0.1 |
| 式 11: p_over = V·min(1, [T − t_end − g]/t_end) | `candidate_reward`。T は復号した波形の長さ、t_end は 3 節、[x] = max(0, x) | g=`grace_s`=0.7 秒 |
| V^(k)（末尾挿入の無い信頼できる生成） | C = 1 かつ I_tail = 0 | — |
| R_end = −λ_ins p_ins − λ_miss p_miss − λ_over p_over | 同じ式に **p_nostop（論文外）** を足す: 予算まで stop が立たなかった候補に 1 | λ_ins 1.0、λ_miss 1.0、λ_over 0.5、λ_nostop 0.5 |
| 式 12: w_stop = w + λ_end z_end | `group_advantages`。±`adv_clip` で切る | λ_end 1.0、clip 3 |
| 式 8: E[w‖v_θ − v*‖² + β_W2‖v_θ − v_θref‖²] | `StopAwareGrowLoss.forward`: `mean_k[w_k·FM_k] + beta_w2·mean_k[W2_k]`。‖·‖²_D は 64 次元の平均 | β_W2 1.0 |
| ξ_1^(k)（目標 latent）: y_ref‖ŷ を VAE で再エンコード | **生成した latent をそのまま**使う（3 節） | — |
| t ~ U[0,1]、ξ_0 ~ N(0, I)、v* = ξ_1 − ξ_0（推測） | `forward.teacher_forced`: t = sigmoid(N(0,1))（J1 と同じ logit-normal）、x_t = (1−t)ξ_0 + tξ_1、v* = ξ_1 − ξ_0、1 フレーム K 個の t | `time_samples=4` |
| θ = (θ_a, θ_b)、φ（更新する部分） | LM 層・`vae_to_lm`/`vae_input_norm`・`lm_speaker_linear`・DiT・stop head | text embedding・VAE・ECAPA は凍結 |
| θ_ref（SFT から初期化した凍結モデル） | `cli.build_trainer` が J1 から別に作って凍結 | — |
| frame-level stop supervision（式なし） | `rewards.candidate_reward` の `stop_mode`/`stop_frame`、`rewards.stop_labels`、`loss._stop_term`（2 クラス CE、フレーム平均） | λ_stop 1.0 |

## 3. 推測で決めた点と理由

論文に書かれていない点は、論文メモの「推測」と J1 の設定を踏まえて次のように決めた。

| 項目 | 決めたこと | 理由 |
|---|---|---|
| z の正規化 | グループ（1 プロンプトの G 候補）内の z-score。std の下限は CER 0.02、SIM 0.01、R_end 0.02。全候補が同じならすべて 0 | 記号 z から z-score と読める（論文メモ §3.2）。下限が無いと、CER 0.00 と 0.01 のようなほぼ同じ候補の差が ±1 に増幅され、ASR の揺れを学ぶことになる |
| w の clip | ±3 | 外れ値の候補 1 つが勾配を支配しないように。G=8 の z-score は最大でも √7≈2.6 なので、通常は効かない |
| G と batch | G=8、1 step 8 プロンプト（64 候補） | GRPO 系で一般的な大きさ。H100 では AR の 1 フレームはカーネル起動律速で、64 行でも 1 行とほぼ同じ時間で済む |
| λ（報酬の重み） | cer 1.0、sim 0.5、end 1.0 | 読みの正しさと文末を主にする。ECAPA は復号音声で絶対値がずれ、z で正規化しても雑音が多いので SIM は半分 |
| 文末の罰の重み | ins 1.0、miss 1.0、over 0.5 | p_over は時刻推定（t_end）の誤差を含むので半分。p_miss は「早く止めて p_ins を逃れる」抜け道を塞ぐので p_ins と同じ |
| p_nostop（**論文外**） | λ_nostop 0.5。予算まで stop が立たなかった候補に 1 | 今の主な問題（停止の失敗 5.8%）を、ASR に依らない確実な信号で直接罰する。0 で論文どおり（6 節） |
| β_W2 | 1.0 | 1 グループの z-score の和は 0 なので、系統的な押しは小さい。`loss/w2` が 0.05 を超えて伸び続けるなら β を上げる |
| λ_stop | 1.0 | SFT の stop loss（`modeling.py` の重み 1）と同じ尺度 |
| 目標 latent | 生成した latent をそのまま | 閉ループで LM に戻したのがこの latent なので、teacher forcing の入力がロールアウトと完全に同じになる（on-policy。`tests/rl` で、teacher forcing の P(stop) がロールアウトの値と一致することを確かめている）。再エンコードすると VAE の往復で入力がずれる |
| FM の条件 | ADR-007 の dt=0・cfg_strength=0（DiT は fp32）。ロールアウトは評価と同じ ω=2・dt=1 の 1 step | J1 と同じ学習の形。dt=0 の学習が共有の重みを通じて few-step の経路にも効くことは ADR-007 で確かめた |
| 条件ドロップ | 使わない | 推論は無条件枝を使わない（蒸留した 1 本の枝だけ）。W2 の比較とも食い違う |
| time_samples | K=4、t = sigmoid(N(0,1)) | J1（K=4）と同じ。t と ξ_0 は方策と参照で共有し、W2 を同じ点で比べる |
| 平均の取り方 | 候補ごとにフレーム（と t）で平均してから、候補で平均 | 長く暴走した候補（多くは w が負）が batch を支配しない。論文の E は書き方からはフレーム平均とも読めるが、明記は無い |
| 更新する部分 | LM 層・`vae_to_lm`・`lm_speaker_linear`・DiT・stop head | 論文が θ=(θ_a, θ_b) と φ を定義している（全部を更新すると読める）。text embedding は凍結: RL で語彙を動かさない。LR 5e-6 では使わない行が動かず、`update_guard` が誤検知する |
| 最適化 | AdamW (0.9, 0.95)、wd 0.01、clip 1.0、LR 5e-6 constant、warmup 30 step、1,500 step | 自分の生成を目標にするので J1 の最終 LR（3e-6）と同程度に小さくする。`update_guard` は warn（LR が小さく、止めずに記録だけ） |
| ロールアウトの設定 | diffusion_steps 1、stop_threshold 0.3、fp32、評価と同じ計算（`generate_voice_clone` と同じ） | 評価で測る分布の上で直す。違いはプロンプトを事前計算の latent から組むこと、64 行をまとめること、各フレームの P(stop) を残すことだけ |
| 生成の上限 | `ceil(正解フレーム数 × 1.6) + 12` | 学習データでは正解の長さが分かるので、テキスト長の見積もり（片仮名を英語扱いする問題がある）より正確。暴走した候補の計算も抑える |
| K（tail_window） | 読み 8 文字 | 日本語の話速（7〜8 モーラ/秒）で約 1 秒。「〜ます」「〜です」の欠落を窓に入れる |
| C | 最良一致の書き起こし前半と目標の読み CER ≤ 0.1 | 論文の「ほぼ完全に一致」。ASR の揺れ（評価の読み CER は 5% 前後）を許す |
| V | C かつ I_tail = 0 | 論文の「末尾挿入の無い信頼できる生成」 |
| g | 0.7 秒 | J1 は文末に 0.48 秒の無音を出してから止まるよう学んだ（`pad_silence_frames: 6`）。それに時刻推定の誤差を足した |
| t_end | min(ASR の最後の単語の終わり, 波形の 20 ms フレームの RMS が最大の −40 dB を超える最後の位置)。ASR にタイムスタンプが無ければエネルギーだけ | Whisper の単語の終わりは無音側に伸びがち、エネルギーは書き起こされない雑音で遅れがち。min を取ると両方の誤差を抑えられる。早めに出ても、stop 教師は t_end + 0.48 秒なので内容は切れない |
| frame-level stop 教師（論文に式なし） | (1) 内容が揃い（C=1、I_tail=0、D_tail≤1）、自分で止まって p_over=0 → 自分の停止フレームを正例として強化。(2) 内容は揃ったが止まり遅れた・止まらなかった → `ceil((t_end + 0.48)×12.5)` 番目のフレームを正例、それより前を負例、それより後は教えない。(3) 読みの前半はきれい（前半の読み CER ≤ 0.1）だが早く止まった（D_tail≥2）→ 生成した全フレームを負例。CE はフレーム平均 | 論文は「組み合わせる」とだけ書き、φ と N^(k) が使われずに残っている（論文メモ §3.3）。失敗した on-policy の状態で「どこで止まるべきだったか」を直接教えるのが最も効く。正例の位置は SFT のラベル（無音の後で止まる）と同じ決まり |
| 参照音声の波形 | 使わない | プロンプトは `latents/` の参照 latent と `speaker/` の ECAPA だけで組める（`pack_example` と `_build_voice_clone_prefix` は同じ並び）。SIM の参照も `speaker/` の埋め込み。`sim_reference: decoded` にすると、参照 latent を VAE で復号して ECAPA にかけたものと比べる（生成側と同じ「復号音声」どうしになる） |
| プロンプトの選び方 | train split、2〜16 秒（`min/max_target_frames` 25〜200）、`text_raw` がある、パイプラインの `asr_text`（実音声の kotoba-whisper 書き起こし）と表記 CER 0.2 以内、5 万件をシードで抽出。参照は同じ `voice_cluster_id` の別発話を epoch ごとに引き直す（SFT と同じ） | 台本と実際の発話が食い違う行では、正しい生成でも CER の報酬が下がる。長い文の停止を学ばせたいので、上限は 16 秒と J1 の分布の上側まで残す。1,500 step × 8 = 12,000 件で足りる |

## 4. 報酬と ASR の選び方

- **報酬の ASR は faster-whisper の `large-v3-turbo`**（fp16、greedy、`language="ja"`、temperature 0、前文の条件付けなし、VAD なし、word timestamps あり）。
  - 学習中の評価フックは kotoba-whisper-v2.0、標準評価（`configs/eval/standard_vast.yaml`）は whisper-large-v3。報酬にはどちらとも違う重みを使い、評価指標への過適合（reward hacking）を避ける（論文メモ §3.4、§8.3）。
  - `hojo_jp/rl/asr.py` は、評価に使うモデル（kotoba-whisper-v2.0、large-v3 とその別名）を `allow_eval_model: true` なしでは拒む。
  - VAD を切るのは、末尾の無音や雑音を報酬に届けるため（p_over の材料）。
- **読み変換は評価と同じ `pyopenjtalk_cutetts`**（ひらがな、句読点と「ー」を除く）。学習するモデルではないので報酬ハッキングの対象になりにくく、変換の誤りは目標と書き起こしの両方に同じように入る。漢字かな・数字の表記揺れは読みにそろえて消える。
- **SIM はモデル自身の ECAPA**（プロンプトの話者埋め込みを作ったのと同じもの）。評価の SIM は WavLM-ECAPA 系で別。
- **CTranslate2 が GPU を使えないとき**は `hf_whisper`（transformers、`openai/whisper-large-v3-turbo`、バッチの greedy）。タイムスタンプが無いので t_end はエネルギーだけになる。ジョブの `ASR_BACKEND=auto` が自動で切り替える。
- **Whisper の末尾の幻覚**（無音のあとに「ご視聴ありがとうございました」など）が p_ins を誤って立てるおそれがある。
  - 緩和: p_ins は C（前半がほぼ一致）のときだけ立つ。t_end はエネルギーとの min で、幻覚の単語に引きずられにくい。そもそも長い無音のあとの幻覚は、長い無音そのものが悪い候補なので、罰しても大きくは外れない。
  - 確かめ方: `<run>/rl_rollouts.jsonl` で `hypothesis`・`i_tail`・`p_ins`・`stop_reason` を見る。幻覚が多ければ、`asr.word_timestamps` を残したまま `reward.lambda_ins` を下げるか、非自己回帰の ASR（parakeet、ReazonSpeech NeMo）を足す（未実装）。

## 5. 計算量と H100 での所要時間

**実測（2026-12-17、H100 SXM、J1 から）**

- batch 8（64 候補を 1 度に）と batch 4 × 勾配累積 2 は、学習の forward で 80GB を超えた。teacher-forced の DiT の fp32 の forward（`hojo_jp/rl/forward.py` → `losses._predict_fp32`）が大きい。
- **batch 2 × 勾配累積 4**（1 更新 64 候補のまま）で、1 step 約 11 秒（8〜15 秒）。1,500 step で約 4.6 時間。

以下は着手前の見積もり（参考）。


smoke の `loss/rollout_s`・`loss/asr_s`・`loss/reward_s`・`step_time_s` で測って、この節を直すこと。

| 段 | 1 step（64 候補）の見積もり | 根拠 |
|---|---|---|
| ロールアウト | 0.5〜1.5 s | 64 行 × 約 100 フレーム、1 フレーム 5〜10 ms（LM 7 層の 1 トークン＋DiT 1 step、起動律速） |
| VAE 復号 | 0.5〜1 s | 64 本を 1 本ずつ |
| ASR | 3〜5 s | faster-whisper を 64 本逐次、1 本 50〜80 ms（タイムスタンプ込み）。hf_whisper なら 1〜2 s |
| ECAPA・読み・報酬 | 0.3〜0.5 s | |
| 学習の forward/backward | 0.5〜1 s | 64 行 × 約 350 トークン（プロンプト約 200 ＋生成）、DiT は 64×100×4 行 |
| 参照モデルの forward | 0.2 s | 勾配なし |
| 合計 | **6〜9 s/step** | |

- 本番（1,500 step）: 学習 2.5〜3.8 時間。評価は 250 step ごとに quick（30 文 × 2 条件、約 1.5 分）、500 step ごとと最後に full（120 文 × 2 条件、約 4 分）で計約 25 分。起動（データの構築、モデル 2 本、ASR の取得）10〜15 分。**合計 3.2〜4.5 時間、H100 $2.48/h で $8〜11。**
- smoke（20 step、2 プロンプト × G=4）: 起動が大半で 15〜25 分、約 $1。
- メモリ: 方策・参照・AdamW の状態で約 4 GB、学習の活性化で 10〜20 GB、ASR 1.6 GB、評価の kotoba-whisper は評価の間だけ 1.5 GB。80 GB に十分収まる。足りなければ `BATCH=4` にして `optim.grad_accum_steps=2`（グループはプロンプト単位なので、分けても advantage は変わらない）。
- ASR が最も重い。`ASR_BACKEND=hf_whisper` にすると 1 step 4〜5 s（合計 2.5 時間前後）になるが、タイムスタンプが無くなる。

## 6. EXP-030 / EXP-031 のアブレーション

[plan.md](../roadmap/plan.md) の EXP-030（SFT / 通常 RL / Stop-Aware RL）と EXP-031（報酬のアブレーション）。どれも同じ `DATA_DIR`・`INIT`・seed で、`RUN_NAME` と `EXTRA_OVERRIDES` だけを変える。1 本 約 3.5 時間・約 $9。

| 実験 | `EXTRA_OVERRIDES` |
|---|---|
| SFT（基準） | RL は回さない。J1 最終 checkpoint の評価（J1 の最後の full 評価）をそのまま使う |
| 通常 RL（GROW のみ） | `loss.kwargs.reward.lambda_end=0 loss.kwargs.lambda_stop=0` |
| Stop-Aware RL（既定） | なし |
| Stop-Aware（論文の報酬だけ） | `loss.kwargs.reward.lambda_nostop=0` |
| SIM なし | `loss.kwargs.reward.lambda_sim=0` |
| p_miss なし | `loss.kwargs.reward.lambda_miss=0` |
| p_over なし | `loss.kwargs.reward.lambda_over=0` |
| stop 教師なし | `loss.kwargs.lambda_stop=0` |
| β の感度 | `loss.kwargs.beta_w2=0.3`、`loss.kwargs.beta_w2=3.0` |

例:

```bash
env RUN_NAME=rl_grow_only DATA_DIR=/workspace/data/p2/merged INIT=... \
    EXTRA_OVERRIDES="loss.kwargs.reward.lambda_end=0 loss.kwargs.lambda_stop=0" \
    bash scripts/vast_jobs/p5_rl_grow.sh
```

- 比べ方: 同じ評価フックの full（120 文、D と raw）の `cer_reading` と `stop_fail_rate`、カテゴリ別の `cer_reading/<category>`（long、数字、固有名詞）、`duration_s_mean`。SIM は評価一式（別担当の `hojo_jp.eval`）で測る。
- 順位や成功の判断は、600 文以上の評価と信頼区間で行う（AGENTS.md）。120 文の差は傾向として見る。
- plan にある Kana-CER とアクセントの報酬は未実装（次の手）。

## 7. ログの見方

`<run>/metrics.jsonl` の `kind: train` 行（trainer が `loss/<key>` として記録する）:

| キー | 意味 |
|---|---|
| `loss/total` | 逆伝播した値（`lambda_grow·grow + beta_w2·w2 + lambda_stop·stop_sup`） |
| `loss/grow` | `mean_k[w_k·FM_k]`。w の和がほぼ 0 なので 0 の前後で揺れる（負になってよい） |
| `loss/fm` | 重みなしの FM の平均（候補への当てはまり） |
| `loss/w2` | 参照モデルとの速度の二乗差。0 から始まり、方策が離れるほど伸びる |
| `loss/stop_sup` | frame-level stop の CE |
| `loss/cer`・`loss/sim`・`loss/r_end` | 候補の読み CER・類似度・文末報酬の平均 |
| `loss/p_ins`・`loss/p_miss`・`loss/p_over`・`loss/nostop` | 文末の罰の平均（`nostop` は予算まで止まらなかった割合） |
| `loss/c_rate` | C=1（前半がほぼ一致）の割合 |
| `loss/adv_abs` | \|w\| の平均 |
| `loss/zero_var_groups` | w がすべて 0 のグループ数（報酬に差が無い） |
| `loss/stop_frames`・`loss/stop_pos` | stop 教師をかけたフレーム数と、そのうちの正例の数 |
| `loss/stop_end`・`loss/stop_early` | stop 教師が「end」「early」になった候補の数 |
| `loss/candidates` | 候補の数 |
| `loss/rollout_s`・`loss/frames_mean`・`loss/frames_max`・`loss/stop_fail_rate` | ロールアウトの時間、生成フレーム数、stop が立たなかった割合 |
| `loss/decode_s`・`loss/asr_s`・`loss/speaker_s`・`loss/reward_s` | 復号・ASR・ECAPA・報酬全体の時間 |

- `<run>/rl_rollouts.jsonl`: `log_rollouts_every`（本番 20）回に 1 回、最初の 2 プロンプトの候補を 1 行ずつ（`reward_text`、`hypothesis`、`frames`、`gt_frames`、`max_frames`、`stop_reason`、`w`、報酬の各項、`stop_mode`、`stop_frame`）。音声とテキストは外部に公開しない。
- `<run>/eval_reading.jsonl` と `kind: eval` 行: J1 と同じ評価フック（`eval/D/cer_reading`、`eval/D/stop_fail_rate` など）。
- 異常の兆候と止めどき:
  - `loss/w2` が 0.05 を超えて伸び続ける → 方策が J1 から離れすぎ。β を上げるか LR を下げる。
  - `loss/cer` や `eval/*/cer_reading` が J1 より悪化し続ける → 止めて、直前の checkpoint を使う。
  - `loss/zero_var_groups` が多い → 候補に差が無く学習信号が無い（プロンプトが易しすぎるか G が小さい）。
  - `loss/c_rate` が低い → ASR が合っていない（報酬 ASR の誤り、プロンプトの台本の食い違い）。`rl_rollouts.jsonl` を見る。
  - `loss/stop_fail_rate` が下がらない → stop 教師（`stop_pos`）が付いているか、`lambda_nostop` を確かめる。

## 8. テスト

```bash
.venv/bin/python -m pytest -q tests/rl tests/train
.venv/bin/ruff check .
```

- 報酬・advantage・損失・ロールアウトの形と、小さなダミーモデル（Qwen3 の小さなブロックを使った偽の Hojo）で数 step 回る end-to-end を確かめる。
  - `test_rollout.py`: 左詰めでまとめた AR が 1 プロンプトずつの AR と一致する。候補を詰め直した teacher forcing の P(stop) がロールアウトの値と一致する（目標の並びがずれていない）。
  - `test_e2e.py`: 本物の `Trainer` で 4 step。2 step で止めて再開しても loss の列が一致する。参照モデルは動かず、checkpoint にも入らない。
- `test_real.py`（`slow`。公開重みが HF キャッシュにあるときだけ。Mac の CPU で約 15 秒）:
  - プロンプトの並びが上流の `_build_voice_clone_prefix` と一致する。
  - DiT のノイズを固定すると、ロールアウトが上流の `generate_voice_clone`（評価の経路）と 80 フレームまで一致する（差の最大 3e-4。まとめて計算する分の丸め）。
  - 実モデルで損失が有限で、LM・DiT・stop head・`vae_to_lm` に勾配が届く。
- Mac には GPU が無いので、faster-whisper の GPU 動作、bf16 autocast、H100 での速度とメモリは未確認。H100 の smoke で確かめる。

## 9. 既知の制約

### 9.1 負の重みの発散（2026-12-17、run `rl_grow`）

- 最初の本番（`adv_clip` 3、`beta_w2` 1）は、step 440 前後から崩れた。
  - `loss/grow` -2 → -7、`loss/fm` 0.6〜1.2 → 7、勾配ノルム 11。
  - 崩れる前の step 250 の quick 評価は D 案の読み CER 10.6% だった。
- 原因: 負の重みの候補は、FM の誤差を**増やす**向きに押される。`-λ|w| ||v-u||² + β ||v-v_ref||²` は、`λ|w| < β` のときしか下に有界でない。`adv_clip` 3 では、重みが β=1 を超えられる。
- 対処: `neg_weight_cap: 0.5` を足した（`hojo_jp/rl/loss.py`）。負の重みを -0.5 で止める。`λ_grow × cap ≥ β_W2` の設定は、読み込みのときに拒む。正の重みは `adv_clip` のまま。
- run `rl_grow2` で J1 からやり直した。
- 見張り: `loss/fm` が 2 を超え続ける、または `loss/grow` が大きく負に振れたら、止める。


- 参照音声の波形は使わない（latent と ECAPA から組む）。SIM の参照は事前計算の ECAPA で、生成側は VAE 復号音声なので絶対値に差がある（グループ内の z では打ち消される）。
- DDP は `enable_rl_forward` で勾配が同期する経路を用意したが、未検証。1 GPU で回す。
- 論文の目標 latent（y_ref‖ŷ の再エンコード）は未実装。
- 教師（NFE 10）が公開されていないので、蒸留後の生徒（1 step）に直接 RL をかけている（plan のリスク）。dt=0 の FM が few-step の経路を壊さないかは、評価フック（1 step 合成）で見張る。RL のあとの再蒸留は Phase 6。
