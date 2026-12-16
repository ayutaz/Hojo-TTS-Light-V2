# EXP-000: 公式モデルの Mac 推論スモークテスト（学習前の日本語挙動）

- 日付: 2026-12-16
- 目的: 公式の Hojo-TTS-Light V2（蒸留版）を CUDA なしの Mac で動かし、速度と、日本語入力に対する学習前の挙動を記録する。
- Git Commit Hash: `80f43bdbff93ee6af336a03cbc8832d2b770b10e`（公式コードは未変更。ラッパーは `scripts/smoke/` に追加）
- GPU / 費用: なし（ローカル Mac のみ、0 円）

## 結論（先に要点）

1. **公式 CPU 経路（`onnx/infer.py`）は Mac でそのまま動いた。** 必要な ONNX は HF に全部ある（エクスポートコード不要）。RTF 約 0.18、初回音声 約 66 ms（P50）、ピーク RSS 3.9〜4.4 GB。
2. **英語・中国語は 1 step で正常**（ASR の誤差は数字表記の違いだけ）。
3. **日本語は読めない。** 無音・崩壊・止まらない、は起きない。普通の長さの「日本語らしい音」は出るが、内容が崩れる。読み（カナ）CER の目安は日本語参照で 0.46〜0.66、英語参照で 0.60〜0.83。漢字混じり文は ASR が中国語と判定することが多い（漢字の中国語読み）。
4. **diffusion_steps の既定は 1。** 1 step 用に蒸留済み（guidance 2.0 を埋め込み済み）。2 / 4 step にしても英中は改善せず、日本語も改善しない。4 step では停止ヘッドが発火しない例が増えた。
5. **トークナイザは日本語を十分に覆っていない。** 語彙 16,384、日本語の多文字かなピースは 0。ゆ・ぬ・ぼ・ゅ、ヨ・ユ・ヤ・ホ・ヘ・ヲ などと、駅・乗・幹・県・円・読・売・働 などの日本の字形は byte fallback になる。

## 環境

| 項目 | 値 |
|---|---|
| 機械 | Apple M4 Max、64 GB、macOS 26.2、CUDA なし |
| Python | 3.11（uv venv、scratchpad 内の独立環境 `.../scratchpad/smoke/.venv`） |
| 主要パッケージ | torch 2.7.1（PyPI の macOS arm64 wheel = CPU/MPS 版）、torchaudio 2.7.1、onnxruntime 1.23.2、transformers 4.57.3、そのほか `requirements.txt` のとおり。追加: mlx-whisper、jiwer、pykakasi、psutil、setuptools |
| 重み | `hf download HojoAI/Hojo-TTS-Light-v2`（HF 既定キャッシュ、snapshot `5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3`、計 2.4 GB）。`config.json` は `variant: distill`、`inference_defaults.diffusion_steps: 1`、`cfg_strength: 2.0` |
| ASR | `mlx-community/whisper-large-v3-turbo`（既存キャッシュ、約 1.5 GB、追加ダウンロードなし） |
| 参照音声 | `ja`: つくよみちゃんコーパス VOICEACTRESS100_001（既存キャッシュ、6.9 s、24 kHz mono に変換）。`en`: `assets/demo.mp4` の 0〜4 s（英語 "The Inca tern feeds primarily on small fish, such as anchovies."） |

**注意（計時の信頼性）:** 計測中、Mac 全体のスワップ使用が約 25 GB あり、メモリ圧迫が強かった（同じ Mac 上の別の作業の影響とみられる）。ONNX の計時は 2 回測ってほぼ同じ値だった。offline 経路と MPS の計時は ASR と同時に走った区間があり、`offline_cpu_s4` は実時間 346 s に対し CPU 時間 128 s で、待ちが長い。**ONNX 以外の RTF は目安にとどめる。**

## 実行したこと

### 1. 公式 CPU 経路（README の手順そのまま）

```bash
cd onnx
python infer.py --hf_model $HF_SNAPSHOT --diffusion_steps 1 \
  --text "Lions hunt their prey with sprints, whereas wolves take advantage of their stamina." \
  --reference_audio ref_en_demo.wav --output_path official_onnx_en.wav --perf_log
```

- 成功。5.04 s の音声、RTF 0.174、初回 PCM 52.6 ms、登録（参照 VAE + ECAPA）255 ms、ピーク RSS 3.87 GB、プロセス全体の実時間 22 s（読み込み、同文での warm-up、本番を含む）。
- 段ごとの時間（ms/frame）: Qwen decode 3.8、DiT 2.6、VAE decode 6.8、stop head 0.05。Qwen prefill 42 ms、参照 VAE 234 ms。
- ONNX: `audio_vae_decode_chunk`、`hojo_dit_frame_cached_1`（1 step のみ）、`hojo_qwen_prefill`、`hojo_qwen_decode_{256,512,1024}` が HF に入っている。**足りないファイルはなく、エクスポートも不要だった。** ただし CPU 経路は `--diffusion_steps` に 1 しか受け付けない（2/4 step の ONNX はない）。
- `infer.py`（CUDA 版）は `.cuda()`、`torch.cuda.synchronize`、CUDA Graph（`qwen_decode="graph"`）が前提で、Mac では動かない。モンキーパッチは使わず、下のラッパーで公式の CPU エンジンと offline 経路を呼び分けた。

### 2. ラッパー（`scripts/smoke/`）

- `run_smoke.py`: モデルを 1 回だけ読み込み、文 × 参照音声を合成し、wav と `metrics.jsonl` を書く。
  - `--backend onnx`: `onnx/cpu/engine.py` の StreamingEngine（ORT で DiT/VAE/Qwen を実行）。公式 CPU 経路と同じ。
  - `--backend torchcpu`: 同じ CPU エンジンで `ONNX_DIT/VAE/QWEN/PREFILL=0`（純 torch）。`CPU_COMPILE_DIT` の既定 1 では DiT を `torch.compile` する。
  - `--backend offline --device cpu|mps --diffusion_steps 1|2|4`: `utils/infer_qwtts_rvq.generate_voice_clone`（非ストリーミング）。steps と MPS を試すため。
  - 各発話の seed は 42。どの backend も、最初の文で 1 回 warm-up してから計測する。
- `sentences.json`: 英 3、中 3、日本語 3 文 × 3 表記（漢字かな混じり / ひらがなのみ / カタカナのみ。3 表記は同じ内容）。
- `asr_cer.py`: mlx-whisper で、言語の自動判定ありと、期待言語の指定ありの 2 回書き起こす。CER（表記）は句読点と空白を除いて計算し、日本語は常に漢字かな混じり文を参照にする。CER（読み）は参照と ASR 出力の両方を pykakasi でカタカナ読みにしてから比較する。英語は WER。
- `summarize.py`: 表に集計する。

```bash
SP=/private/tmp/claude-1518468357/s/561026675884/scratchpad/smoke
bash $SP/run_all.sh          # onnx(ja,en) → torchcpu → offline cpu s1/s2/s4 → offline mps s1
python scripts/smoke/asr_cer.py $SP/out/<run>/metrics.jsonl --sentences scripts/smoke/sentences.json
python scripts/smoke/summarize.py $SP/out/<run> ...
```

## 結果

### 速度とメモリ（CPU = ORT intra-op 4 スレッド、公式既定）

| 経路 | RTF 平均 | 初回 PCM | 登録（参照の符号化） | ピーク RSS | 備考 |
|---|---|---|---|---|---|
| 公式 `onnx/infer.py`（英 1 文） | 0.174 | 52.6 ms | 255 ms | 3.87 GB | README の手順そのまま |
| onnx（ラッパー、30 文） | 0.176（P95 0.191） | P50 66.0 ms / P95 73.5 ms | 平均 336 ms | 4.39 GB | 参照 2 種で Qwen decode の 3 容量を読み込む |
| onnx 再計測（15 文） | 0.183（P95 0.208） | P50 68.2 ms / P95 73.9 ms | 平均 405 ms | 3.94 GB | 再現した |
| torchcpu（compile あり） | 0.85〜1.50 | 86〜204 ms | – | 3.09 GB | setuptools を入れるまで失敗（下記）。warm-up 17 s |
| torchcpu（`CPU_COMPILE_DIT=0`） | 0.85〜0.93 | 88〜108 ms | – | 3.04 GB | |
| offline cpu 1 step | 0.36〜0.78 | – | – | 4.10 GB | 非ストリーミング。ASR と並走した区間あり |
| offline mps 1 step | 0.91〜1.03 | – | – | 1.72 GB | 動く。ただし CPU+ORT より遅い。読み込み 78 s |

- 参考: 論文の Intel Xeon（ORT）は初回 105.1 ms、RTF 0.71。M4 Max の ORT 経路のほうが速い。
- 初回 PCM には参照の登録（約 0.3〜0.4 s）が入っていない（公式の定義どおり）。同じ話者を使い回さない場合、体感の初回音声は約 0.4〜0.5 s。
- Mac の実用経路は ONNX。MPS は 1 フレームずつ小さなカーネルを呼ぶため遅く、利点がない。

### 品質（ASR による目安。onnx、1 step）

| 参照 | 群 | 停止ヘッドで停止 | ASR の言語判定 ja/zh/en | CER 表記 | CER 読み |
|---|---|---|---|---|---|
| ja | 英語 | 3/3 | 0/0/3 | 0.026 | –（WER 0.11、数字表記の違いのみ） |
| ja | 中国語 | 3/3 | 0/3/0 | 0.083（数字表記の違いのみ） | – |
| ja | 日本語 漢字かな混じり | 3/3 | 1/2/0 | 0.724 | 0.661 |
| ja | 日本語 ひらがな | 3/3 | 3/0/0 | 0.560 | 0.482 |
| ja | 日本語 カタカナ | 3/3 | 3/0/0 | 0.937 | 0.658 |
| en | 英語 | 3/3 | 0/0/3 | 0.061 | –（WER 0.15、"two"→"2" と重複 1 語） |
| en | 中国語 | 3/3 | 0/3/0 | 0.168 | – |
| en | 日本語 漢字かな混じり | 3/3 | 1/1/1 | 1.130 | 0.827 |
| en | 日本語 ひらがな | 3/3 | 0/0/3 | 0.938 | 0.596 |
| en | 日本語 カタカナ | 3/3 | 1/0/2 | 1.255 | 0.722 |

ASR の出力例（onnx、ja 参照）:

- 「次の電車は七時四十五分に二番線から発車します。」→「次の電源は7G45分に2番線があってきます。」（言語判定 zh）
- 「とうきょうえきでしんかんせんにのりかえて、おおさかへむかいます。」→「当社は自打診、幹線にのり乾いて、大阪へも買います。」（読み CER 0.30、この中では最良）
- 「キョウハトテモヨイテンキナノデ、…」→「ちゃおはとてもおい。てなんてあんりゃ。ほうやんほんさんぽちましょー。」

### diffusion_steps（offline 経路、ja 参照、日本語 9 文の平均）

| steps | 停止ヘッドで停止（日本語 9 文） | CER 読み 漢字混じり / ひらがな / カタカナ | 英中 |
|---|---|---|---|
| 1 | 9/9 | 0.622 / 0.487 / 0.598 | 正常（CER 0.04 / 0.08） |
| 2 | 8/9 | 0.535 / 0.591 / 0.555 | 正常（変化なし） |
| 4 | 4/9（ひらがな 0/3） | 0.565 / 0.711 / 0.621 | 正常（変化なし） |
| 1（MPS） | 9/9 | 0.676 / 0.460 / 0.616 | 正常 |

## 観察

- **無音・崩壊は起きない。** 全出力で RMS は −16〜−22 dBFS、無音（−45 dB 未満）の割合は 2〜32 %。
- **止まらない、は onnx / 1 step では起きない。** 30 文すべてが停止ヘッドで止まった。日本語の長さはおおむね妥当で、話速は 3.8〜6.3 モーラ/秒（日本語参照のほうが速い）。ただし 2 / 4 step では、ひらがな文で停止ヘッドの最大確率が 0.003〜0.012 にとどまり、テキスト予算で打ち切られた。
- **途中停止:** stop の確率が閾値ぎりぎり（0.35〜0.47）で止まった例がある（`en__ja_mix2`、`ja__en2`）。ASR が「ぜひご覧いただきありがとうございます」と、内容と関係ない文を返した例もある（Whisper のハルシネーション。音声が意味を成していない兆候）。
- **中国語読み:** 漢字かな混じり文は、日本語参照でも 3 文中 2 文で ASR が zh と判定した（MPS では ja 判定 3/3。seed 依存の揺れ）。かなだけの文は日本語参照なら ja 判定 3/3。かなの部分はおおむね日本語の音になり、漢字は中国語読みに引かれる。
- **参照音声の影響が大きい。** 英語話者の参照では日本語がさらに崩れ、英語と判定されることが多い。日本語話者の参照では、かなの発音がいくらか日本語らしくなる。
- **ステップ数:** 1 step 用に蒸留済みとみてよい。手がかりは、`config.variant=distill`、`inference_defaults.diffusion_steps=1`、DiT の step-size 埋め込みと cfg-strength 埋め込みが有効、guidance 2.0 が埋め込み済み（外側の CFG は 0）、ONNX は 1 step 版だけ、の 5 点。加えて 1 step で英中の品質が出ている。2 / 4 step は `load_model_from_hf` が受け付けるが、改善しない。

## 失敗と原因

| 事象 | 原因 | 対応 |
|---|---|---|
| 1 回目の一括実行がすべて引数エラー | zsh は `$COMMON` を単語分割しない | bash スクリプト（配列）に書き換えた |
| torchcpu（`CPU_COMPILE_DIT` 既定 1）が `InductorError: No module named 'setuptools'` | `torch.compile`（inductor）が setuptools を要る。`requirements.txt` に入っていない | setuptools を追加すると動いた（Xcode の clang++ を使用）。`CPU_COMPILE_DIT=0` でも動く |
| CUDA 版 `infer.py` は Mac で動かない | `.cuda()`、`torch.cuda.*`、CUDA Graph が前提 | 公式の CPU エンジンと offline 経路をラッパーから呼んだ（公式ファイルは未変更） |

## 日本語化に効く所見（次の手への入力）

1. **トークナイザ:** 語彙 16,384（中英向け）。かなは 1 字 1 トークンで、多文字かなピースは 0。かなの欠け: ひらがな「ぃぅぉぢづぬぴぷぺぼぽゅゆゎゐゑゔ」、カタカナ「ゥォザゼゾヂヅヌヘホヤユヨヮヰヱヲヴヵヶ」ほか。日本の字形の漢字（駅・乗・幹・県・円・読・売・広・歩・単・転・労・働・済・図）が byte fallback になり、試した 38 字のうち 15 字が該当した。日本語の文字かトークンを足すか、読み（カナ・音素）を入力にするかを決める必要がある。
2. **フレーム予算:** `utils/infer_qwtts_rvq._estimate_max_frames` は漢字（U+4E00〜9FFF）しか CJK と数えない。かなだけの文は英語扱い（12 字/秒）で予算が決まる。今回は予算の 2 倍の上限に収まったが、日本語化では見直す。
3. **参照音声の書き起こし:** モデルカードは「参照の書き起こし」を条件に挙げるが、公式の推論コードのプロンプトは参照音声だけで、書き起こしは入れない。
4. **Mac での開発ループ:** ONNX 経路なら 1 文を約 1 秒で合成できる。学習後の簡易確認は Mac の ONNX で回せる（ただし ONNX の再エクスポート手順は公開されていない。torch CPU の compile なしでも RTF 約 0.9 で回る）。

## 生成物（リポジトリ外、scratchpad）

- 音声: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/smoke/out/<run>/<ref>__<id>.wav`（run = `onnx_s1`、`onnx_s1_rerun`、`torchcpu_s1`、`torchcpu_nocompile_s1`、`offline_cpu_s1`、`offline_cpu_s2`、`offline_cpu_s4`、`offline_mps_s1`）と `/private/tmp/claude-1518468357/s/561026675884/scratchpad/smoke/out/official_onnx_en.wav`
- 数値: 各 run の `metrics.jsonl`、`asr.jsonl`（onnx_s1、offline_cpu_s1/s2/s4、offline_mps_s1）
- ログ: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/smoke/log_*.txt`

## 次の手

- 日本語のテキスト表現（トークナイザ拡張か、カナ・音素入力か）を ADR で決める。
- 評価セットを固め、ASR を日本語向け（kotoba-whisper など）に揃えたうえで、この値を学習前のベースラインとして正式に測り直す。
