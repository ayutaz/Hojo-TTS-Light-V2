# CuteTTS-jp の振り返り（Hojo-TTS-Light V2 の日本語化に向けて）

調査日: 2026-12-16。読むだけの調査です。CuteTTS-jp への push や Issue 作成、重みやデータのダウンロードはしていません。

## 0. 出典と略記

- 対象リポジトリ: https://github.com/ayutaz/CuteTTS-jp（`main` のみ、HEAD `a8576d8`、全 220 コミット、2026-08-24〜2026-09-26）
  - 作業用の clone: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/cutetts-jp`（scratchpad なので消えることがあります）
  - **PR と Issue は 0 件**です（`gh pr list` / `gh issue list --state all` の結果）。記録はすべてリポジトリ内の文書にあります。
  - upstream は `OPPO-Mente-Lab/CuteTTS` の fork です。
- HF モデル `ayousanz/CuteTTS-jp` の model card（123 行）。取得は scratchpad の `hfcards/model_card.md`。
- HF データセット `tts-dataset/cutetts-ja-latents`: **gated（manual）のため、未認証では card を読めませんでした**。認証付きで取りに行く操作は auto mode が止めたので、実行していません。中身の一覧（API の siblings）と、リポジトリ側の記述から再構成しています（第 7 節）。
- 比較対象: `/Users/s19447/Desktop/Hojo-TTS-Light-V2`（読むだけ）

行番号の略記（いずれも clone のルートからの相対パス）:

| 略記 | ファイル |
|---|---|
| `RM` | `README.md` |
| `CL` | `CLAUDE.md` |
| `SK` | `.claude/skills/cutetts-ja-pipeline/SKILL.md` |
| `RES` | `docs/japanese-training/RESULTS.md` |
| `LOG` | `docs/japanese-training/execution-log.md` |
| `RD` | `docs/japanese-training/risks-and-decisions.md` |
| `TI` | `docs/japanese-training/training-implementation.md` |
| `DI` | `docs/japanese-training/data-inventory.md` |
| `DF` | `docs/japanese-training/data-and-frontend.md` |
| `MC` | HF model card（`ayousanz/CuteTTS-jp` の README.md） |

「記録」は文書やコードに書いてあることです。【推測】と付けたものは調査者の解釈です。

### 文書のずれ（読むときの注意）

- `RD:3` の「最終更新: 2026-09-13」は古い表記です。本文は 2026-09-26 の R-063 / D-058 まで進んでいます。
- `RM:324` と `docs/README.md` は「R-001〜R-061 / D-001〜D-055」と書いていますが、実際は **R-063 / D-058** まであります。
- `RD` の R 番号は新しいものが前に足されていて、番号順ではありません（R-020 は `RD:2773`、R-061 は `RD:817`）。
- D-030 と D-031 は決定表（`RD:7-64`）に載っておらず、本文中（`RD:2823`, `RD:2862`）にだけあります。
- CLAUDE.md と SKILL.md には Windows 前提の記述が多く残っています（`.venv/Scripts/python.exe`、cp932 など）。学習はすべて vast.ai の Linux で回っています。

---

## 1. 全体像

- **目的**: 公開 checkpoint `OPPOer/CuteTTS`（約 2.3 億パラメータ、24 kHz、逐次生成）を日本語へ継続学習する（`RM:12-20`）。
- **upstream には学習コードがありません**（`RM:18-20`, `CL:8`）。CuteTTS-jp が足したのは `src/cutetts/training/`、`scripts/`、`tests/` で、推論側は F0 条件の受け口を 1 つ足しただけです（`RM:19-20`）。
  - 論文第一著者が upstream issue #1 で「学習コードは当面公開しない」と回答しています（`TI:348-351`）。
- **到達点**（`RM:46-54`, `MC:71-91`）:
  - 読み CER: 学習前 30.94% → 公開モデル 7.12%（人間の録音を同じ手順で測った床は 5.59%）
  - 英語は保たれた（WER 1.7%）。**中国語は壊れた**（CER 11.5% → 77.2%）
  - 抑揚とアクセントは人間に届いていない（輪郭の相関 +0.091、上限 +0.367）
- **公開モデル**は `m4h-prosody`（325.9h / 30,000 step / batch 4 / lr 2e-5 / `accent` frontend / F0 条件づけつき、`MC:93-102`）。

### 1.1 実験の時系列（各 1 行）

出典は `RES` と `LOG` です（担当の報告をもとに、主要な行は抜き取りで確認済み）。

| 日付 | ID | 目的 | 結論 | 出典 |
|---|---|---|---|---|
| 08-30 | P0 | 公開 checkpoint の推論を再現 | gate 通過。distill は triton 導入後に通過 | RES:77-99 |
| 08-30 | P1a | 使えるデータ量 | accepted 10,466.4h / 18,279 話者 ID（実効 2,000〜3,500） | RES:101-121 |
| 08-30 | P1b | tokenizer の日本語被覆 | `<unk>` 0%、byte-fallback は token の 9.66%・文の 45.6%。既存のまま開始（D-018） | RES:124-145 |
| 08-30 | P1c | VAE を凍結してよいか | 素 CER の差 +0.58pt。凍結を確定（D-003） | RES:147-171 |
| 08-30 | P1d | split と声のクラスタ | 閾値 0.92、漏れ 0 | RES:173-205 |
| 08-30 | P1e | latent と話者埋め込みの前処理 | 44.5 倍速。gol 全体なら 239 GPU 時間と外挿 | RES:207-225 |
| 08-30 | P2 | 学習 forward の復元 | 7 ゴールすべて達成、変異テスト 9/9 検出 | RES:227-272 |
| 08-31 | S0 | 日本語を学習できるか | 7.15h・3k step で素 CER 35.8 → 28.4%（1 回目は丸暗記で無効、R-012） | RES:342-388 |
| 09-01 | S1 | 100〜500h の PoC | 19 回とも S0 に届かず。後に R-020（bf16 凍結）の産物と判明 | RES:1529-1702 |
| 09-02 | S1v2 / R-020 | dtype の修正 | fp32 にすると同条件で -8.07pt | RES:1704-1739 |
| 09-02 | v3 | 600 文の評価セット | 以後の比較はすべてこれ | RES:1782-1827 |
| 09-02 | 忘却 | 英語・中国語 | 英語は無傷、中国語は壊滅 → 中国語を諦める（D-032） | RES:1829-1855 |
| 09-03 | 30k step | step 数を延ばす | 素 CER 20.10%（base 比 -15.77pt） | RES:1857-1889 |
| 09-03 | J2 | 漢数字の読み展開 | 数詞 -11.80pt、再学習不要 | RES:2126-2170 |
| 09-13 | J3 / R-029 | 語の読み付与 / 読み CER の導入 | 専用セット -4.23pt、会話文 -1.26pt | RES:2081-2124 |
| 09-15 | M1 | 抑揚とアクセントを測る | 学習で輪郭 +0.024 → +0.122、核 35.2 → 43.6% | RES:390-451 |
| 09-15 | T1 | 学習率 | 2e-5 がほぼ最適（R-035） | RES:453-527 |
| 09-16 | T2 | batch と学習対象 | 効いているのは計算量。head 凍結は悪化（R-036） | RES:529-587 |
| 09-17 | M2 | 抑揚の天井 | 輪郭 +0.38 / 核 64.5% | RES:1260-1317 |
| 09-17 | D1 | データ量を 30k step で | 読み CER -3.82pt（有意） | RES:1190-1258 |
| 09-18 | D2 / C1 / T3 / F2 / M3b / G1 | 規模・設定・frontend・停止 | データ量は対数直線、計算量 4 倍で -1.40pt、既定値が最良 ほか | RES:983-1147 |
| 09-18 | M4a | アクセント核を明示 | 読み CER 7.58%（-5.80pt） | RES:915-981 |
| 09-18〜19 | M4a-split / A1 | 要因分解 | 効いたのは全文片仮名化（-4.40）と学習・推論の表記の一致（-1.74）。記号は同音異義の区別だけに効く | RES:823-913 |
| 09-19 | M4c / M4b / C2 | F0 条件づけ / テキスト→韻律 / 計算量 | 先読み 4 patch を DiT head へ渡すと輪郭が動く。C2 は頭打ち | RES:722-821 |
| 09-20 | M4d〜M4h | 条件づけの詰め、本番データ | M4h で韻律転写が成立、読み CER 7.12% | RES:621-720 |
| 09-21 | D3 | 7% の水準でデータ量 | 18 倍で -0.59pt（有意差なし）→ 読みを閉じ、S2 を取り下げ | RES:589-619 |
| 09-22 | D-056 | モデル公開 | CC BY-SA 4.0 | RD:41 |
| 09-26 | R-062 / R-063 | 公開後の不具合 | 合成スクリプトが学習時の表記を渡していなかった / linux で import 失敗 | RD:740-813 |
| 未測定 | J5 | frontend 自身の読み誤り | 手がかり 2 例のみ | LOG:2309-2357 |

---

## 2. 学習実装

### 2.1 構成

- `scripts/train_continual.py`（612 行）が薄い driver で、学習の意味は `src/cutetts/training/` 側にあります（`TI:293-294`）。
- 部品（`CL:335-351`）:
  - P1: `artifacts`, `manifest`, `text_rules`, `pairing`, `latents`, `speaker_cache`, `voice_clusters`
  - P2: `objectives`, `collator`, `dataset`, `forward`, `packing`, `checkpointing`, `prompt`
  - 評価: `evalstats`, `reading`(J2), `yomi`(J3 と読み CER), `prosody`, `alignment`, `stopping`
  - frontend: `accent`。抑揚: `f0`, `f0_predictor`
- テストは `tests/training/` に 40 本（CPU で 600 件余り、22 秒。`RM:117-119`）。実 checkpoint を要するものは `slow`、GPU を要するものは `gpu` マーカーで除外します。

### 2.2 学習の式（論文から復元、`TI:45-84`）

- **flow matching**: `x_t = (1 - t) * xi + t * P`、目標速度 `P - xi`、`t = sigmoid(u), u ~ N(0,1)`。DiT head の予測速度との MSE（`TI:61-72`）。
- 各 target patch を独立な noise / time で **4 つ複製**（flow_copies=4、論文どおり）。
- **stop loss**: 2 クラスの Stop Predictor。CuteTTS-jp で決めた細部（`CL:399-407`）:
  - padding patch は loss の分子からも分母からも除く
  - 位置 i の hidden が「patch i が最終 patch か」を予測する（`STOP_STOP=1` 固定）
  - クラス不均衡は `positive_weight`（重み付き平均）
  - `stop_weight=1.0`
- **condition dropout**: speaker と reference を同時に（joint）落とす。既定 0.1。
- 学習 sequence: instruction text + speaker slot + reference latent patches + target text + teacher forcing の target patch 履歴（`TI:222-230`）。prompt の英語 instruction 文と特殊 token は推論側と一致させる必要があります（`CL:132-135`）。
- latent の正規化（`speech_scaling_factor` / `speech_bias_factor`）を学習側でも再現します（`CL:127-128`）。

### 2.3 ハイパーパラメータ（実際に使った値）

`scripts/train_continual.py` の既定と、実験で使った値です（`TI:153-169`、train_continual.py の行は担当の報告による）。

| 項目 | 値 | 出典 |
|---|---|---|
| optimizer | AdamW、betas (0.9, 0.95)、weight decay 0.01 | train_continual.py:274, 429-432 |
| 学習率 | **2e-5**（論文 pretrain の 5e-4 の 1/25。スクリプトの既定は 1e-5 なので明示が要る） | TI:157, train_continual.py:271 |
| warmup / schedule | 100 step → cosine（下限は peak の 10%） | TI:158-159 |
| batch | 4（gradient accumulation なし） | TI:160-161 |
| steps | 30,000（3k → 30k で -4.20pt。10k→20k は -1.88pt、20k→30k は -0.96pt と逓減） | CL:284-286 |
| target 長の上限 | 188 patch（約 30 秒） | TI:162 |
| reference 長 | 約 10 秒（同じ声のクラスタから複数発話を連結） | TI:163 |
| gradient clipping | 1.0 | TI:167 |
| flow_copies / condition dropout | 4 / 0.1 | TI:166, 168 |
| seed | 42 | — |
| データ | 100% 日本語、replay なし（英語は replay なしで保たれた） | TI:169 |
| 1 run の時間 | RTX 3090 で約 1.4 時間 / 30k step（178 ms/step 前後） | RM:226, MC:102 |

T1 / T2 / T3 で、学習率（1e-5 / 2e-5 / 5e-5 / 1e-4）、batch 16、head 凍結、flow_copies 2 / 8、condition dropout 0 / 0.3 を試し、**すべて既定値が最良か、区別できない**という結果でした（`CL:440-476`）。

### 2.4 凍結設定（`docs/japanese-training/README.md:92-104`）

| 部分 | 扱い | 根拠 |
|---|---|---|
| Audio VAE | 学習しない | P1c で再構成の CER 差 +0.58pt（D-003） |
| Speaker Encoder | 学習しない | D-004（未確定のまま） |
| テキスト埋め込み / Patch Encoder（locenc）/ LM 本体 | 学習する | D-005, D-006 |
| DiT head | 学習する | 凍結すると +0.78pt 悪化（T2） |
| Stop Predictor | 学習する | — |

- 凍結部分（VAE と Speaker Encoder）は学習中のモデルに載せず、**前処理で作ったキャッシュを読むだけ**です。latent は fp16、話者埋め込みは fp32 で保存します（`src/cutetts/training/latents.py:18-30`、`DI:383`）。

### 2.5 精度設定（FP32 / BF16 / FP16）と失敗事例 R-020

**これが CuteTTS-jp 最大の教訓です。** 19 回の学習がすべてこれで無効になりました（`RM:258-275`, `RD:2773-2836`, `TI:171-218`）。

- **症状**: loss は普通に下がる（step 1250 の flow loss は bf16 0.6989 / fp32 0.7089 でほぼ同じ、`RD:2817`）のに、データを増やしても step を増やしても CER が良くならない。
- **原因**: 公開 checkpoint は `qwen_backbone`（126.9M）と `locenc`（31.0M）が **bf16**、DiT head（70.5M）だけが fp32。AdamW が bf16 の重みを直接更新すると、lr 2e-5 の更新量が bf16 の丸め幅（相対 2^-8 ≈ 0.0039）を下回り、`|w| > 0.0103` の重みでは最近接偶数への丸めで毎 step 捨てられる。

| module | params | dtype | 更新が消える割合（静的見積もり） |
|---|---:|---|---:|
| `qwen_backbone` | 126.9M | bf16 | **91.37%** |
| `locenc` | 31.0M | bf16 | **84.15%** |
| `head`（DiT） | 70.5M | fp32 | 0.00% |

- **実測**: 3,000 step 後に値が変わった重みの割合は、bf16 で backbone **3.68%**、fp32 で 100%（`RD:2801-2804`）。
- **dtype は `--dtype` では変わらない**: `config.json` の `architecture.lm_config.torch_dtype` が `AutoModel.from_config` を通じて決まり、`model.py:91-96` が locenc と stop_predictor に伝える（`TI:194-197`）。
- **兆候は S0 の時点で書かれていたが、追われなかった**（`TI:173-180`「LayerNorm weight が 3000 step 動かない。fp32 master weight の導入を検討」）。
- **対策（D-030）**:
  - 学習前に `promote_to_float32(model)`（中身は `model.float()`。`src/cutetts/training/checkpointing.py:131-147`）
  - 保存時に `export_for_inference(dtypes=...)` で元の bf16 に戻す。累積移動量（約 6e-2）が丸め幅（約 8e-5）より十分大きいので成果は失われない（`TI:208-211`）
  - `--param-dtype float32` が既定。`--param-dtype checkpoint` は A/B 再現用
  - **`ParameterDrift`（`parameter_moved_ratio`）を毎 run の metrics に残し、100% 付近でなければその run の比較は無意味**（`RM:233-235`）
  - ランナーが毎回表示し、0.99 未満なら「凍結している。比較に使えない」と出す（`scripts/m4a_one_condition.sh:126-143`）
  - `tests/training/test_bf16_freeze.py` で現象・修正・export を固定
- **代償**: VRAM 4.15 GB → 10.7 GB、139 → 180 ms/step（+29%）（`TI:164`）。
- **効果**: 同じデータ・step・seed で -8.07pt（95%CI [-13.22, -3.02]）。base 比 -15.77pt（`CL:284`, `CL:293`）。
- **autocast と GradScaler は学習側に無い**（grep で見つかるのは推論側の `api.py:190`、`sampling.py:59`、`generation.py:620-629` だけ）。つまり `model.float()` の後は**全部 fp32 で計算**しています。optimizer の m / v も fp32 です（`promote_to_float32` の後に AdamW を作るため。コードからの推論）。
- **FP16 で学習した記録はありません。** fp16 は latent の保存形式と ASR（kotoba-whisper を CUDA で fp16）にだけ使っています。OOM や NaN の事故の記録もありません。

**Hojo への含意**: Hojo の `infer.py:58-61` は「Qwen の経路は bf16、音響モジュールは fp32」で、CuteTTS と同じ形です。**R-020 が再発する条件がそろっています。** 移植するときは fp32 master weights、export で元の dtype に戻す処理、ParameterDrift、bf16 凍結のテストの 4 点を最初から入れるべきです。Hojo の safetensors に保存されている dtype は未確認です。

### 2.6 データ前処理パイプライン

依存順序は `prepare_japanese_manifest` → `cache_audio_latents` → `build_voice_clusters` → `train_continual` です（`SK:262-265`）。vast.ai 上で一括で回す版は `scripts/s1_preprocess.sh` / `scripts/s1v2_preprocess.sh` です。

1. **manifest**（`scripts/prepare_japanese_manifest.py`、スキーマは `src/cutetts/training/manifest.py`）
   - gol の tar は `<game>_partN.tar` に分割されている。ファイル名をそのまま game_id にすると、**エラーも出さずに 5 game 中 2 game（170h・52%）が消えた**（`CL:545-547`）。`test_gol_split_tars.py`
   - sample rate は実ファイルから読む（gol は 44.1k と 48k が混在、`SK:480`）
   - moe の `.bak.json` を除外しないと件数が倍になる（`SK:467`）
2. **除外**（`text_rules.py`）: 空・記号だけ・markup・`%bd`（主人公名の変数）・総称ラベル話者（`？？？` など 91 件）・1 秒未満・30 秒超・テキストと音声の長さの不一致（0.40 秒/字）
3. **latent と話者埋め込みのキャッシュ**（`scripts/cache_audio_latents.py`）: VAE で 24 kHz → [T,64]・12.5 Hz・fp16、Speaker Encoder で 16 kHz → 256 次元。1 回の読み込みで両方作り、途中から再開できる。44.5 倍速（`SK:344`）
4. **声のクラスタ**（`scripts/build_voice_clusters.py --threshold 0.92`）
   - 既定の 0.70 では 77 話者中 62 が 1 クラスタに潰れた（`SK:485-487`）
   - **粒度は用途で逆の要求になる**（R-014 / D-027）。`voice_cluster_id`（完全連結・細かい）はペアを作る単位。粗いと別の声を reference にして学習する（実測 26.9%）。`split_group_id`（単連結・粗い）は split の単位。細かいと同じ声が train と zero-shot に出る（`CL:548-552`）
   - gol と moe をまたいだ同じ声（cos 0.93）を検出している（`SK:482`）
5. **split**: `split_group_id` 単位で train / dev-seen / dev-zero-shot / test-zero-shot。zero-shot に 20 クラスタ以上
6. **reference と target の組**（`pairing.py` の `PairSampler`）: **`sample()` を step ごとに呼ぶと毎回 RNG を作り直して同じペアが返る**（R-012）。`iter_pairs()` の stream から引く
7. **frontend**（`yomi.py` / `reading.py` / `accent.py`）: 第 3.4 節
8. **部分集合**（`scripts/build_data_subset.py`）: train だけをクラスタ単位で無作為に絞る。dev と test は触らない

---

## 3. 評価

### 3.1 使用 ASR と CER の定義（`scripts/evaluate_japanese_cer.py`）

- **ASR**: `kotoba-tech/kotoba-whisper-v2.0` に固定（D-019、`evaluate_japanese_cer.py:20, 47`）。CUDA では fp16。16 kHz へ resample し、`language="ja", task="transcribe", max_new_tokens=128`（同 87-106）。beam 数などはモデル既定。
- **CER は常に元の漢字かな混じりテキストに対して測る**。frontend（片仮名化など）は生成への入力にだけかける（同 222-232）。
- **素 CER**: 両辺を NFKC にし、`[\s、。「」『』・…‥！？!?,.\-―ー~〜"'()（）]` を除いてから、文字単位の Levenshtein 距離 ÷ 参照の長さ（同 48-52, 72-84）。長音符 `ー` もここで消えます。
- **読み CER（`cer_reading`、R-029 / D-038）**: 両辺を `yomi.reading_form()` で平仮名の読みにしてから同じ CER をとる（同 55-69、`src/cutetts/training/yomi.py:98-126`）。`reading_form` は pyopenjtalk の `run_frontend` の `read`（記号の品詞は除く）を平仮名にし、句読点を除く。長音は `read` のまま（`pron` は漢字入力と仮名入力で長音化が食い違うため）。
  - **同音異義（`箸` と `橋`）の誤りは原理的に見えない**ので、素 CER と併記する決まり。
  - 読み CER は数字の表記揺れも吸収するので `cer_numeric` を包含する（`SK:28-29`）。
- **数字正規化 CER（`cer_numeric`）**: 両辺に `to_arabic_numerals`（同 250）。
- **集計**: 文ごとの CER の平均と中央値。差の 95%CI は**文単位の対応ありブートストラップ**（10,000 回、seed 42、パーセンタイル法、`src/cutetts/training/evalstats.py:166-188`）。MDE = 2.802 × sd / √n（同 44）。`scripts/summarize_eval_runs.py --metric cer_reading --compare A B`。
- **打ち切り**（`max_decode_length` 400 patch = 64 秒に張り付いた生成）は停止の失敗として別勘定（`mean_excluding_truncated`、R-021）。

### 3.2 生成条件

| 項目 | 値 | 出典 |
|---|---|---|
| mode | `voice_clone` | evaluate_japanese_cer.py:115 |
| 参照音声 | **全文で同じ `assets/default_reference.wav`**（upstream のデモ音声、3.68 秒、日本語話者ではない） | 同:113、RES:1141-1142 |
| seed | 42（文ごとに設定） | 同:116 |
| max_decode_length | 400 patch | 同:117 |
| cfg / steps | API 既定（`cfg_strength=2.0`、base は 10 step、sway -0.8） | src/cutetts/api.py:122, 151-155 |
| 捨て生成 | プロセス内の最初の 1 回だけ結果が違うので 1 回捨てる。**`--no-warmup` を付けない** | 同:201-211、SK:49-51 |
| 回数 | **1 文 1 回**。seed を変えた平均は取らない | 同:213-265 |
| 並列 | `--shard K/N` と `--merge`。CER は 3 並列、抑揚は 2 並列（3 では OOM） | SK:34-47、m4a_one_condition.sh:21-22 |

- 参照音声を日本語話者に替えても 13.38% → 13.21%（-0.17pt、有意差なし。F2、`RES:1063-1064`）。

### 3.3 600 文の評価セット（v3）の所在と構成

- **パス**: `data/eval/eval_set_v3.json`。**git にも HF データセットにも入っていません。** `data/` は gitignore（`.gitignore:6`）、HF の siblings は latents / speaker / manifests だけです。ランナーはローカルから転送済みである前提です（`SK:386-389`, `scripts/t1_lr_sweep.sh:93-97`）。
  - 元の作業マシンは Windows です（`CL:70-71`）。**この Mac には `eval_set_v3.json` がありません**（`find ~ -maxdepth 6` で 0 件）。利用者の Windows 機か vast.ai から回収した artifact の中にある可能性があります。
- **作り直し方**（決定的）: `scripts/build_eval_set.py --train-manifest data/manifests/all_clustered.jsonl --in-domain-count 600 --scan-limit 4000000 --out data/eval/eval_set_v3.json --seed 20260903`（`SK:298`）。要るのは gol の `metadata.tsv`（1.68 GB、gated）と学習 manifest です。
  - 【未確認】除外に使った manifest が S0 時代のローカル版か、S1v2 の `data/s1v2/manifests-v2/all_clustered.jsonl` かは記録から断定できません。**同じ 600 文を再現できるとは限らない**ので、元の JSON を回収するのが確実です。
- **構成**:

| 項目 | 内容 | 出典 |
|---|---|---|
| subset | `in_domain` 600、`out_of_domain` 12（数字・日付・単位の手書き文）、`phonetic` 10（促音・撥音・長音・無声化の手書き文） | build_eval_set.py:47-79 |
| 主指標 | `in_domain` だけ。他の 2 つは同列に平均しない | evaluate_japanese_cer.py:21-23 |
| 文の出典 | gol-dataset の `metadata.tsv`（ゲームスクリプト＝正解テキスト、ビジュアルノベルの会話文） | build_eval_set.py:117-133 |
| 話者 | **1 話者 1 文**、600 話者・258 game | build_eval_set.py:171-180、RES:1785-1786 |
| 選び方 | seed と utterance_id の sha256 順。決定的 | build_eval_set.py:167-170 |
| 長さ | 16〜40 字 | build_eval_set.py:145 |
| 除外 | 総称話者、記号だけ、markup、名前変数、`has_lexical_content()` が偽（同じ字の 4 連続・異なり比 0.45 未満・漢字も片仮名も無い） | build_eval_set.py:81-104 |
| 漏れ | 学習 manifest と utterance_id **および正規化テキスト**の両方で照合し 0 件（gol は同じ台詞が別 game に出る） | build_eval_set.py:106-114、RES:1786 |
| 検出限界 | 約 1.0〜1.5pt（README は 1.2pt） | RM:248-250 |

- 旧 v2（30 文）は検出限界 6.9pt で、**step 数の順位を逆に読み違えました**（`RM:248-250`, `CL:529-534`）。
- 他の評価セット（すべて `data/eval/`、同じく未公開）:
  - `numeral_eval_set.json`: 200 文（20 テンプレート × 1〜7 桁）、`build_numeral_eval_set.py`
  - `yomi_eval_set.json`: 300 文。J3 が置き換える語を含む文だけ、`build_yomi_eval_set.py`
  - `prosody_eval_set_v2.json`: 240 文 / 53 話者 + 音声、`build_prosody_set.py`
  - `accent_pair_set_v1.json`: 片仮名が同じで核だけ違う 60 組、`build_accent_pair_set.py`
  - `prosody_ceiling_set_v1.json`: 別テイク 200 組 / 70 話者、`build_retake_set.py`

### 3.4 片仮名入力（frontend）

- モードは `yomi.FRONTEND_MODES = ("none", "yomi", "kana_full", "kana_full_clean", "accent", "accent_shuffled", "accent_clean")`（`yomi.py:144-145`）。
- **`accent`**: 全文を片仮名にし、アクセント核に `'` を置く（例: `価格は千二百八十円` → `カカクワセ'ンニヒャクハチジュ'ーエン`、`RM:154-158`）。pyopenjtalk-plus の full-context label から作る（D-035, D-042）。
- **学習と推論で同じ frontend を通すこと**。M4a までは学習側が `text_raw` のまま学習していて、推論と 29.9% の文で表記が食い違っていた。揃えるだけで -1.74pt（R-045）。
- 公開後、合成スクリプトが frontend を渡しておらず、公開値 7.12% が手順どおりでは出なかった（R-062）。対策として checkpoint の `config.json` に `japanese_frontend` を記録し、スクリプトがそれに従う（D-057、`test_synthesize_frontend.py`）。
- J3 → J2 の順序を逆にすると漢数字が復活する（`せんにひゃく八ジュウエン`、R-039）。`yomi.apply_frontend` が順序を固定し、`test_frontend_order.py` が検知する。
- `kana_full`（記号なし）でも読み CER は 7.24% と区別できない。それでも `accent` を既定にしたのは、記号が無いと同音異義のアクセントの区別が 0% になるから（A1: 0.0% → 75.0%、`SK:64-68`）。

---

## 4. 結果数値の評価条件

すべて **v3 の in_domain 600 文の平均、1 文 1 回の生成、seed 42、voice_clone、参照は `assets/default_reference.wav`、ASR は kotoba-whisper-v2.0** です。

| 値 | 中身 | 入力 | 出典 |
|---|---|---|---|
| **30.94%** | base（未学習の `OPPOer/CuteTTS`）の**読み CER** | frontend なし（漢字かな混じりのまま） | RES:1385、CL:248 |
| 35.86% | base の素 CER | 同上 | CL:277 |
| 13.38%（素 20.10%） | `s1v2-fp32-30000`（325.9h・30k step・batch 4） | frontend なし | RES:1389 |
| 7.58%（素 16.39%） | `m4a-accent`（比較の基準にしたモデル） | `accent` で学習・推論 | RES:832, 902 |
| **7.12%** | `m4h-prosody`（**公開モデル**） | `accent`。【推測】F0 条件は渡していない（`evaluate_japanese_cer.py` に F0 の引数が無く、`m4c_full.sh:146-149` も「読みCER（条件なし）」と書く） | RES:43, 632、MC:78 |
| **5.59%**（素 10.42%） | **人間の実音声**を同じ ASR・正規化に通した床 | — | RES:1374-1377 |

注意点:

- **「床 5.59%」は v3 の 600 文で測った値ではありません。** gol の人間音声から別に選んだ**通常文 40 件**の値です（数字入り 40 件は 8.84%）。`scripts/measure_asr_floor.py`、seed 20260831、手元の tar にある game から語彙的内容のある文を選んだもの（`RES:1340-1377`）。「床まで約 2pt」は別々の標本どうしの差で、床自体に誤差があります。
- **30.94%（frontend なし）と 7.12%（`accent`）は入力条件が違います。** model card の表（`MC:75-80`）は同じ行に並べていますが、「学習で 30.94 → 7.12」のうち一部は frontend の効果です。frontend なしで揃えた比較は 30.94% → 13.38% です（`CL:248-249`）。
- 7.12% と 7.58% の差は -0.46pt、95%CI [-1.24, +0.25] で有意差なし（`RD:886`）。7.25%（C2）、7.24%（`kana_full`）とも区別できません。
- 信頼区間は文のばらつきだけで、seed のばらつきは含みません。
- 「モデル自身の誤りは 25.4 → 2.0pt まで 92% 減った」（`RM:89-91`）は、床 5.59% を両側から引いた値です。

---

## 5. 失敗事例の一覧

### 5.1 学習の正しさに関わるもの（影響が大きい順）

| ID | 症状 | 原因 | 対策 | 再発防止 | Hojo への関係 |
|---|---|---|---|---|---|
| **R-020** | 19 回の学習がすべて無効。loss は下がるのにデータも step も効かない | bf16 の重みを AdamW が直接更新し、更新が丸めで消える（第 2.5 節） | fp32 master weights、export で bf16 に戻す（D-030） | `parameter_moved_ratio` を毎 run 確認、`test_bf16_freeze.py` | **最高**。Hojo も Qwen 経路が bf16 |
| **R-012** | S0 の 1 回目で flow loss 0.003 の「大成功」だが base より悪化 | `PairSampler.sample()` を毎 step 呼び、同じ 4 発話を 3,000 step 学習 | `iter_pairs()` の stream から引く。loss の絶対値を「常に 0 を出す予測器」の約 2.0 と比べる（D-025） | `test_pair_stream.py`、`test_leakage.py`、`scripts/diagnose_flow_loss.py` | 高 |
| **R-045** | 「記号の効果 -5.80pt」と誤って帰属 | 学習が frontend を通さず `text_raw` のまま。推論と 29.9% の文で食い違い | `train_continual.py --frontend` を追加 | 学習と推論で同じ `frontend_text()` を使う | 高 |
| **R-015** | dev の flow loss が最良の点で CER が最悪（54.2%） | flow loss は teacher forcing の 1 step の指標で、生成の崩壊が見えない | CER を定期的に測る | 「loss で成否を判断しない」を規約に | 高 |
| R-014 | 学習ペアの 26.9% が別の声を reference に / 15 話者が split をまたいで漏れ | クラスタの粒度の要求が用途で逆 | 2 種類のクラスタ ID（D-027） | `test_linkage_and_split_groups.py`、`test_cluster_splits.py` | 高（同じデータを使うなら） |
| packing | speaker と target の対応が壊れる | 行 index（`target_batch_index`）と sample index（`target_sample_index`）の混同。unpacked では一致するので露見しない | 分離 | `test_packing.py` | 高 |
| CPU generator | `torch.randn(generator=cpu, device=cuda)` が例外 | CPU だけのテストでは出ない | `objectives._randn` が吸収 | 新しい乱数経路も同じ扱いに | 中 |
| cosine | 30k step を resume すると schedule が合わない | cosine が総 step 数にかかる | 新規に学習 | — | 中 |
| speaker_adaln | tiny model のテストで speaker へ勾配が流れない | zero-init のままだと gate が 0 | テストで学習済みに見立てる | — | 中 |

### 5.2 測り方の失敗（誤った結論を出したもの）

| ID | 症状 | 原因 | 対策 |
|---|---|---|---|
| n=30 | step 数の順位を逆に読んだ。「棄却した仮説」も判定不能だった | 検出限界 6.9pt の下で 2〜3pt を比べた | v3（600 文）、信頼区間で判断（`CL:529-534`） |
| R-021 | S1 が S0 に届かない差の大半が停止の失敗 | 64 秒に張り付いた生成を発音誤りとして数えた | 打ち切り率を別勘定（D-031） |
| R-023 | 数字を正しく読むほど素 CER が悪化 | ASR は `1280円` と書く | `cer_numeric`（D-033） |
| R-029 | J3 で「悪化」とした 80 文のうち 24 文は表記の差。人間の床 10.42% の半分近くも表記 | ASR が表記を選ぶ | 読み CER を主指標に（D-038） |
| 評価セット差し替え | v1 → v2 で基準線が 5.2pt 動いた / index で対応付けて別の文を比べた | 結果を見てからセットを変えた | 「評価セットは結果を見てから変えない」「対応付けはテキストで」（`CL:538-541`） |
| R-050 | 抑揚の「天井 +0.38」が実は codec の上限（VAE 往復だけで +0.367） | 上限を測っていなかった | 上限を先に測る（`calibrate_contour_metric.py`） |
| R-031 / R-033 / R-034 | 抑揚の測定器を 3 回直した（n=67 では力不足、F0 が倍音に乗る、核の規則の誤り） | — | n=240、探索範囲を絞る、峰の規則 |
| M4g / R-060 | 事前基準（mismatch 比）は mismatch が壊れるだけで通る | 対照の選び方 | oracle 対 none で見る |
| R-026 | reference の長さを原因と考えた | 対象文の長さと r=0.947 で交絡 | 棄却。「完全分離は交絡を確かめるまで証拠にならない」 |
| 試聴 9 文 | 喋り続け 44% を一般化しかけた。評価セットでは 1.2% | 標本が少ない | 指標化（R-040） |
| 捨て生成 | shard の結合が一括と一致しない | プロセス内の最初の生成だけ乱数列がずれる | 捨て生成を 1 回入れる |
| J5 | `reading_form` に片仮名を入れると壊れる（CER 132%） | 長音とラテン文字の正規化が無い | 未着手（`LOG:2331-2357`） |

### 5.3 データ前処理の失敗

| 症状 | 原因と対策 | 出典 |
|---|---|---|
| 2 game・170h（52%）がエラーも出さずに消えた | 分割 tar の `_partN` をそのまま game_id にした | CL:545-547、`test_gol_split_tars.py` |
| 閾値 0.70 で 77 話者中 62 が 1 クラスタ | 0.92 に較正 | SK:485-487 |
| manifest の件数が倍 | moe の `.bak.json` を除外していない | SK:467 |
| HF のデータ版の取り違え（旧 232,941 行と v2 286,864 行） | `find | head -1` で旧版を拾った。行数で検証する | SK:454、m4a_one_condition.sh:73-76 |
| Windows で書いた JSON のパス区切りが Linux で 1 つのファイル名になる | 読み側と書き側が同じ間違いをするので動いてしまう。`artifacts.as_local_path` で正規化 | SK:455 |

### 5.4 環境と vast.ai の運用事故（`SK:417-476`）

| 症状 | 原因と対策 |
|---|---|
| vast.ai で評価が即死（`NameError: init_empty_weights`） | `accelerate` が無い。ローカルには偶然入っていた。`[eval]` extra に入れて `uv sync --all-extras` |
| 監視の `pgrep -f` / `pkill -f` が自分自身に一致 | ssh のコマンド全文に同じ文字列が入る。**3.9 時間 GPU を遊ばせた（約 $0.9 の無駄）**、自分を殺したのが 2 回（RES:1257） |
| 転送した shell スクリプトが `set: pipefail: invalid option name` | `git archive` が `core.autocrlf=true` で CRLF にした。`git -c core.autocrlf=false archive`（2 回踏んだ） |
| 実行中のスクリプトを上書きして `line 79: y: command not found`、評価だけ落ちた | bash はバイト位置で逐次読む。別名にコピーしてから実行 |
| 同じ checkpoint を 2 プロセスで学習した | 待機中の駆動スクリプトは GPU を使わないので、`nvidia-smi` では生存を判定できない。ロックファイルで直列化（`m4a_one_condition.sh:45-71`） |
| ssh の `timeout` 後に再起動してジョブが二重起動 | リモートは生きている。再起動前に `ps -eo pid,args | grep <script>` |
| 進捗が 1 行も出ない | リモート側で `| tail` / `| grep` に通すとバッファされる。`python -u`、ファイルに落としてから読む |
| 評価セットが無くて `FileNotFoundError` | `data/` は gitignore。bootstrap では入らない。`tar czf - data/eval/*.json | ssh ...` で送る |
| 学習後の評価で `LibsndfileError` | D1 のスクリプトに抑揚セットの音声取得が無かった |
| 再開時に HF から ASR を取れない | `HF_HUB_OFFLINE=1` |
| 同じ秒に起動した shard が `FileExistsError` | `new_run_dir` の競合 |
| 転送が 39 KB/s まで落ちた | 大きい checkpoint の回収を当てにしない、早めに落とす |
| bash heredoc 経由の Python でバックスラッシュが落ちる | 生成コードはファイルに書いてから実行（2 回踏んだ） |
| linux で抑揚の測定が import できない（R-063） | pyworld の sdist と setuptools 82 以降。`setuptools<82`。`importorskip` は依存の破損を緑のまま通すので skip 数を見る |

### 5.5 方法論の教訓

- **ゴールと判定基準を結果より先に書く**（D3 は「有意なら S2、有意差なしなら閉じる」を事前に書いてから回した、`LOG:2281-2286`）。
- 文書は「確認済み / 決定済み / 提案 / 未確定」の 4 状態で書き、「作った」と「良くなった」を混同しない（`RM:332-333`）。
- 決定表は削除せず、状態と理由を追記する（`CL:152`）。
- 「データは効かない」（S1）は凍結の産物、「データは弱い」（3k step）は計算量不足の産物だった。**前提が崩れたら過去の結論を再検証の対象に戻す**。

---

## 6. 「データ 18 倍で 0.59pt」の実験（D3）の詳細

### 6.1 条件

- `--frontend accent`、30,000 step、batch 4、lr 2e-5、seed 42、fp32 master weights、ParameterDrift 1.0（`RD:817-873`）。
- 部分集合は `build_data_subset.py`（seed 20260916）で **train だけをクラスタ単位で無作為に**絞る。dev / test は全件。D1 / D2 と同じ部分集合（`scripts/d3_scale_accent.sh:71-73`）。
- 325.9h の点は既存の `m4a-accent`（7.58%）を再利用。
- 判定基準は事前に固定: 有意なら S2（1,000h）へ、有意差なしなら読みを閉じて S2 を取り下げる。
- 費用: 学習 1.39h と 1.42h、約 $0.8（$0.1543/h）（`LOG:2290-2291`）。

### 6.2 結果（読み CER、v3 600 文）

| データ量 | frontend なし（D1/D2） | `accent`（D3） |
|---|---:|---:|
| 17.9h | 17.20% | **8.17%** |
| 80.1h | 15.22% | **7.75%** |
| 325.9h | 13.38% | **7.58%** |

| 区間 | frontend なし | `accent` |
|---|---:|---:|
| 17.9h → 80.1h | -1.98pt（有意） | -0.42pt [-1.27, +0.53] |
| 80.1h → 325.9h | -1.84pt（有意） | -0.17pt [-1.00, +0.68] |
| **17.9h → 325.9h（18 倍）** | -3.82pt [-4.64, -2.98]（有意） | **-0.59pt [-1.41, +0.27]（有意差なし）** |

- 傾きは -3.0 → **-0.47pt/10 倍**（約 1/6）。CI の最も都合のよい端でも 1,000h で -0.55pt（7.03%）。床 5.59% には約 19,300h が要り、gol 全体（10,466h）でも足りない（`CL:179-183`）。
- 同じ形が計算量でも出ている: 13.38% の水準では 4 倍で -1.40pt（有意、C1）、7.58% の水準では -0.33pt（有意差なし、C2）。
- 結論: 読みを閉じ、S2 / S3 を取り下げ（D-055）。

### 6.3 原因の考察

**記録にある説明**

1. **frontend が先に同じ誤りを消していた**（`RD:861-866`, `RM:300-302`）。データ量が直していたのは「漢字の読みの引き当て」の誤りで、これは全文片仮名化（-4.40pt）が消す誤りと同じ。CuteTTS の tokenizer では `華` のような字が単独の piece を持たず 3 つのバイト断片になり（R-027）、モデルは漢字を文字として見ていない。全文を片仮名にすると入力の漢字は 0% になり、データを増やしても直すものが残らない。
2. **床に近づくと規模の軸はどれも効かない**（R-055）。7.58% の時点で TTS 由来の誤りは約 2pt しか残っていない。
3. **残り約 2.0pt の正体は未解明**と明記（`RD:872-873`）。仮説 J5「frontend（pyopenjtalk）自身の読み誤り」は目視で 2 例（`誤作動` → `アヤマサドー`、`作動を確認` → `サドーーカクニン`）だけで、頻度は未測定（`LOG:2309-2357`）。

**調査者の考察【推測】**

- **検出力の問題**: 600 文の検出限界は約 1.0〜1.5pt。残りが 2pt しかないところで 0.5pt 程度の効果があっても見えない構造。「効かない」と「見えない」は区別できていない。
- **床の測り方**: 床は別の 40 文で測っており、残り 2pt の大きさ自体に誤差がある。v3 の 600 文に対応する人間音声で床を測り直せば、残りは変わりうる。
- **残り 2pt の候補**: 停止の失敗（自己反復 1.0%、喋り続け 0.5〜0.8%）、VAE 往復の劣化（P1c で素 CER +0.58pt）、pyopenjtalk の読み誤り（J5）、作品固有名と同形異音語（`一日`）、評価セットに 17.8% 含まれる非言語的な文。どれも量では直らない種類。
- **Hojo への含意**:
  - 最初から `accent` か `kana_full` で学習するなら、**読みのためにデータを大量に足す投資は割に合わない見込み**。
  - 一方、データ量は抑揚の追随度を上げる梃子だった（M4h: 17.9h → 325.9h で +0.126 → +0.168、有意）。データを増やすなら抑揚と話者の多様さを目的にするほうがよい。
  - Hojo の tokenizer の byte-fallback 率が CuteTTS と違えば、frontend の効き方も変わる。**最初に測るべき項目**。

---

## 7. データセットの利用条件の判断

### 7.1 使ったコーパス

| データ | 規模 | テキスト | 利用条件 | 出典 |
|---|---|---|---|---|
| `midralab/gol-dataset` | 10,654h、7.4M 発話、7 TB（tar 602 本） | ゲームスクリプト（正解テキスト） | **ライセンス表記なし**。「利用条件は解決済みとして進める」とユーザーが確認（D-014, 2026-08-30）。gated: manual。「MoeSpeech より緩い扱いはしない」 | DI:13-25、RD:22、DI:456-457 |
| `ayousanz/moe-speech-plus` | 621.4h、473 話者、152 GB | ASR（anime-whisper と parakeet） | MoeSpeech LICENSE（日本語版優先）。gated: manual | DI:313-326 |

実際に学習に使ったのは gol 5 game の 325.9h（286,864 発話の manifest v2）です。

**MoeSpeech LICENSE の要点**（`DI:317-326`）:

- 許諾範囲は**著作権法 第三十条の四（情報解析）による利用のみ**
- **モデルを公開することは再配布とみなさない**
- 再配布は改変の有無にかかわらず禁止
- **音声ファイルを 1 つでも公開すれば再配布とみなす**
- 実在のキャラクター名・声優名・出典を明かすことは禁止、享受目的の利用やシナリオ順に並べる試みも禁止

### 7.2 著作権法 30 条の 4

- moe の許諾範囲そのものが 30 条の 4（`DI:319`）。
- 重みの公開（D-056）の根拠は「ユーザー判断。情報解析（著作権法 第三十条の四）としての学習にあたるため」（`RD:41`）。
- 享受目的の有無などの法的検討の詳細は、リポジトリには記録がありません。

### 7.3 公開してよいもの / いけないもの

| 物 | 判断 | 出典 |
|---|---|---|
| 学習音声、`artifacts/` の音声 | **公開・コミットしない**（gitignore） | RM:341-343、CL:395-396 |
| **モデルが生成した音声** | **学習音声と同じ扱い**（出自を問わず、P0 のサンプルも例外にしない） | RM:342-343、SK:498-501 |
| 話者 ID | **匿名化とみなさない**。gol の ID は `SHA-256(表示名)[:32]` で辞書攻撃できる（総称ラベル 91 件を実際に復元） | RM:344-346、CL:397 |
| 重み | 公開（CC BY-SA 4.0）。話者 ID も作品名も含めない | RM:351-352、RD:41 |
| **latent / speaker 埋め込み / manifest** | `tts-dataset/cutetts-ja-latents` に **public・gated: manual**（約 2 GB）。「latent は公開 VAE で復元できる（往復 CER 中央値 0.00%）ので音声と同じ扱い」「上げてよいのは latent / speaker embedding / manifest だけ」 | RM:206-213、RM:350、SK:377-378、CL:382-384 |

- **手動承認にした理由そのものは記録にありません。** 記録されているのは「音声をそのまま配るわけにいかないので中間表現だけを置く」（`RM:208`）と「復元できるので音声と同じ扱い」（`RM:350`）だけです。
- 【推測・要注意】latent は decode すれば音声に戻るので、MoeSpeech の「音声を 1 つでも公開すれば再配布」に近い性質を持ちます。gate を付けても再配布にあたると解釈される余地は残ります。gol 由来の latent だけなら MoeSpeech の条項は直接はかかりませんが、gol 自体にライセンス表記がありません。
- 【推測・要確認】`manifests-v2/all_clustered.jsonl` にハッシュの話者 ID・game ID・テキストが入っていれば、「ID を匿名化とみなさない」方針と衝突する可能性があります（中身の検証は別担当）。
- 重みに **CC BY-SA（継承条項つき）を選んだ理由は記録にありません**（「ユーザー判断」のみ）。コードの Apache 2.0 は upstream の継承で、追加部分は Copyright ayutaz、第三者コードとして DAC（MIT）と F5-TTS（MIT）を同梱（`NOTICE`、`RM:372-381`）。
- 公開モデルの注意書き: 本人の同意なく実在の人の声をまねない、なりすましや誤情報に使わない、合成音声であることを明示する（`RM:347-349`）。

### 7.4 Hojo への含意

- Hojo のコードは Apache 2.0 ですが、**Hojo の重みのライセンスは Hojo README:103 で未確定**です。派生させる重みのライセンスはこれに縛られるので、確認が先です。
- 同じデータを使うなら、latent データセットに moe 由来のものを入れない、manifest から ID を除くか振り直す、の 2 点を最初から設計するのが安全です【推測】。

---

## 8. GPU 環境構築（vast.ai）

### 8.1 規約（`CL:390-397`, `SK:165-171`）

- **GPU はすべて vast.ai。ローカル GPU は使わない**（D-023 / D-024）。
- **起動前に費用見積もりを提示する**。終わったらインスタンスを破棄する。**自分が作っていないインスタンスには触らない**。
- API キーは `~/.config/vastai/vast_api_key`、当時は残高 0 で入金は利用者。
- 事前確認の PreToolUse フックは削除した（毎回の承認が作業を止めるため）。フックが `ask` を返しても権限モードによっては確認が出ない、という検証記録あり（`RD:2866-2907`）。
- 同じインスタンス上で評価を分割並列するのは可（生成は batch=1 の自己回帰で GPU が 2〜3 割しか埋まらない。3 並列で 98%）。
- `.claude/settings.json` で `ssh` / `scp` / `vastai` / `tar` / `git` などを許可している。

### 8.2 自動化スクリプト

| スクリプト | 役割 |
|---|---|
| `scripts/vastai_bootstrap.sh`（73 行） | **インスタンスの作成はしない**。ssh で流し込んで、apt（git, libsndfile1）→ clone / pull → uv を入れて `uv sync --all-extras` → `OPPOer/CuteTTS` の取得 → `pytest -m "not slow"` で健全性確認。`--bench` で VRAM ベンチマーク |
| `scripts/s1_preprocess.sh` / `s1v2_preprocess.sh` | インスタンス上で gol を直接取得 → manifest → latent cache → クラスタ → HF へ upload。**215 GB をローカルに落とさない**。約 9 時間・$2.8（`SK:352-371`） |
| `scripts/m4a_one_condition.sh`（155 行） | **汎用ランナーの完成形**。`NAME` / `FRONTEND` / `STEPS` / `BATCH` / `LR` / `SEED` を環境変数で受け、ロックで直列化 → manifest 行数を検証（286,864）→ 学習（済みなら飛ばす）→ CER を 3 shard、抑揚を 2 shard で評価して merge → ParameterDrift の表示 → 基準との比較 |
| `t1_lr_sweep.sh` / `t2_capacity_sweep.sh` / `d1_data_scale.sh` / `d3_scale_accent.sh` / `m4c_*.sh` | 各実験のランナー（同じ型）。`SKIP_TRAIN=1` で評価だけ再開 |

インスタンスの立て方は手作業です（`SK:357-359`）:

```bash
vastai create instance <offer_id> --image pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel \
  --disk 320 --ssh --direct --label cutetts-s1-preprocess
ssh -p <port> root@<host> 'bash -s' < scripts/vastai_bootstrap.sh
tar czf - data/eval/*.json | ssh -p <port> root@<host> 'cd /workspace/CuteTTS && tar xzf -'
git -c core.autocrlf=false archive --format=tar HEAD | gzip | ssh ... 'cd /workspace/CuteTTS && tar xzf -'
ssh ... "cd /workspace/CuteTTS && setsid nohup bash job.sh > job.log 2>&1 < /dev/null &"
yes | vastai destroy instance <id>
```

offer の検索（`vastai search offers`）を自動化したスクリプトはありません。

### 8.3 費用と時間の実績（RTX 3090、単価 $0.12〜0.23/h）

| 実験 | 時間 | 費用 |
|---|---|---|
| 30k step の学習 1 本 | 約 1.4h | 約 $0.3 |
| T1（10k step × 4 水準 + 評価） | 6.5h | 約 $0.80 |
| C1（batch 16 × 30k + 評価） | 5.9h | 約 $1.3 |
| M4h（F0 cache 7.5h + 学習 2h + 評価 3h） | 12.5h | 約 $2.2 |
| D3（30k × 2） | 約 2.8h | 約 $0.8 |
| S1 前処理（215 GB） | 約 9h | $2.8 |

1 実験あたり $1〜2 程度で、プロジェクト全体の GPU 費用は記録の合計で概ね $20 前後です【推測：各実験の記録を足した概算】。

### 8.4 環境

- Python 3.12 固定（torch 2.5.1 は 3.9〜3.12 のみ）、cu121 版 torch を `pyproject.toml` の `[[tool.uv.index]]` で宣言、`uv sync --all-extras` だけで揃う。`pip` / `uv pip` は使わない（`CL:20-32`）。
- CI（`.github/workflows/tests.yml`）: ubuntu で `uv lock --check` → `uv sync --all-extras --frozen` → import 確認 → `pytest -m "not gpu and not slow"`。torch を CPU 版に差し替えない理由（`explicit` が失われ、他の依存まで pytorch のミラーから引かれる）も記録（D-058）。

---

## 9. Hojo と CuteTTS-jp のコード差分

ファイル単位の diff は `/private/tmp/claude-1518468357/s/561026675884/scratchpad/diff/` にあります（scratchpad なので消えることがあります）。

- `hojo_vs_jp__*.diff`: Hojo と CuteTTS-jp の同名ファイル
- `hojo_vs_upstream__*.diff` / `norm__*.diff`: Hojo と upstream（名前の置き換えを戻してから比較したもの）
- `jp_vs_upstream.diff`: CuteTTS-jp が upstream から変えた箇所
- `bak_*.diff`: `model/tts/core/modeling.py` と `.bak_*` の比較

重みの構成は、既にある HF キャッシュ（`~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2` ほか）の config と safetensors のヘッダだけを読んで確認しています。

### 9.1 結論

1. **Hojo の `model/modeling`・`model/inference`・`model/audio_codec`・`model/api.py`・`model/runtime.py`・`model/cli.py` は upstream CuteTTS の名前を置き換えたコピーです**（`cutetts→model`、`CuteTTS→Hojo`、`FbankECAPAStudent→FbankECAPAEncoder`）。違いは DiT の初期ノイズを外から渡す `initial_x` の追加だけです（`model/modeling/diffusion_head.py:66, 786, 816-824, 865-868, 931, 942`、`model/modeling/sampling.py:82, 91-95`）。
2. **しかし V2 が実際に推論で使うモデルはこの `HojoModel` ではなく、`OnlineWavTtsModel`（`model/tts/core/modeling.py:1184`）です。** 構造が CuteTTS と違います。
   - LM の入力は **12.5 Hz（1 VAE frame = 1 token）**。CuteTTS は 2 frame を 1 patch にした 6.25 Hz。
   - 音声を LM に入れる部分は LocEnc（31.0M）ではなく `vae_to_lm`（Linear 64→1024）+ `vae_input_norm`（LayerNorm）。
   - DiT は **patch_size=1**（config の値を無視して 1 で構築、`modeling.py:1352`）。
   - Qwen3 は剪定済み（FFN 3072→1536、KV head 8→4）。
   - `model/api.py` / `runtime.py` は `weights/tts/model.safetensors` 前提で、V2 の HF パッケージ（`cuda/llm`・`cuda/dit`・`online_adapters` に分割）をそのままでは読めない。
3. **CuteTTS-jp は modeling と audio_codec を一切変えていません。** upstream からの差分は `api.py`（+11）と `inference/generation.py`（+67/−2）だけで、中身は patch ごとの追加条件を渡すフック（`extra_step_embedding` / `extra_step_speaker`）です。F0 条件、condition dropout、凍結はすべて `src/cutetts/training/` の中にあります。日本語化は tokenizer ではなくテキストの frontend で行い、公開 config の違いは `"japanese_frontend": "accent"` の 1 キーだけです。
4. **V2 は蒸留済み（Guidance-Step）で、ここが移植の最大の壁です。** V2 の DiT head は `cfg_strength_embedding` と `step_size_embedding` が有効で、`head._predict` を `cfg_strength`・`dt` なしで呼ぶと ValueError になります（`model/modeling/diffusion_head.py:476` 付近の `dt is required when step-size embedding is enabled.`）。CuteTTS-jp の `training/forward.py:240` も、Hojo 自身の学習 forward も、そのままでは V2 の重みに通りません。蒸留の学習コードは Hojo に無く、蒸留前の base checkpoint も公開されていません。推論は `infer.py:50-52` で外側の CFG と sway を 0 に固定しています。
5. **Audio VAE も別物です。** 64 次元・24 kHz・12.5 Hz は同じですが、チャネル幅が違い（encoder_dim 92 / decoder_dim 1088 に対して CuteTTS は 128 / 1536）、正規化の定数も Hojo 独自（`latent_stats.json`: bias 0.09558、scale 0.30366）です。**CuteTTS-jp の latent キャッシュ（HF の `cutetts-ja-latents` を含む）は使い回せません**。meta に VAE の sha が入っているので `CacheMetaMismatch` で弾かれます。
6. **精度**: Hojo の配布物も LLM は bf16、DiT・online_adapters は fp32（`export.dtypes`）。推論の `infer.py:56-61` も「Qwen path bf16; acoustic modules fp32」。**R-020 と同じ条件です。**

### 9.2 アーキテクチャの比較

| 項目 | Hojo-TTS-Light V2 | CuteTTS / CuteTTS-jp |
|---|---|---|
| variant | `distill`（Guidance-Step） | jp は `base` から学習 |
| LLM | Qwen3、hidden 1024、Q 16 / **KV 4**、**FFN 1536**、7 層、vocab 16385、86.8M | Qwen3、1024、16 / **KV 8**、**FFN 3072**、7 層、16385、126.9M |
| 音声→LM | `vae_to_lm` + LayerNorm（0.068M、fp32）。`cuda/locenc` も同梱されるが推論経路から読まれない | LocEnc 2 層 + `locenc_to_lm_proj`（31.0M、bf16） |
| LM の token rate | **12.5 Hz** | **6.25 Hz** |
| DiT | 4 層 / 1024 / patch **1** / cfg と step の embedding あり / fp32 / 73.6M | 同寸法で patch 2、蒸留用 embedding なし、70.5M |
| 推論の既定 | 1 step、guidance 2.0 を head に固定、外側の CFG 0 | 10 step、sway、CFG 2.0 |
| Audio VAE | 92 / 1088、約 65.6M | 128 / 1536、127.9M |
| speaker encoder | ECAPA 型 256 次元、config は CuteTTS と md5 一致（重みは未確認） | 同じ |
| tokenizer | SentencePiece 16384 + 1（同じ可能性が高いが未確認） | 同じ |
| segment max_length | 8192 | 10240 |
| 日本語 | 手当てなし（`model/tts/data/text_normalization.py` で日本語はコメントアウト） | frontend で対応 |
| 重みのライセンス | **未確定**（README:103） | jp は CC BY-SA 4.0 |

### 9.3 Hojo 固有部分（`model/tts/**` ほか）

| 区分 | 中身 |
|---|---|
| 推論で使用中 | `model/hf_load.py`（分割配置を合体、env で剪定寸法を指定 `:54-74`、guidance を固定 `:116-125`）→ `utils/infer_qwtts_rvq.py` → `OnlineWavTtsModel`。実行は `model/engine.py`（CUDA Graph、1 frame = 80 ms）と `model/qwen_decode.py`、CPU は `onnx/cpu/**`。ファイル名の「rvq」は名残で、RVQ は使っていない |
| **学習 forward と loss はある** | `model/tts/core/modeling.py:1704-2467`（`_compile_batch`、`_build_inputs_embeds` `:1881`、`_forward_multimodal_batch` `:2317-2435`）。生 wav を毎 step VAE と speaker encoder に通す。flow loss（logit-normal t、velocity MSE、t のサンプル 10、条件 dropout 0.1）と 2 クラス stop CE。prompt の文字列は CuteTTS-jp の `prompt.py` と同じ |
| 部品だけある | `core/optimization.py`（fused AdamW、warmup → cosine）、`training/environment.py`（Lightning Fabric、DDP/FSDP/DeepSpeed）、`core/lora.py`（peft）、`data/*` |
| **無いもの** | 学習ループ（train.py）、checkpoint 保存、評価ループ、蒸留と Stop-Aware RL の学習コード、ONNX の export スクリプト |
| 壊れているもの | `data/datasets/tts_sample.py:239` が IndentationError。`core/codec/*`、`local_code_predictor.py`、`inference/*`（旧系統、離散 token）は参照先が無い |
| `.bak` | `modeling.py.bak_dit_only` / `.bak_dit_loss_only`。RVQ の CE → DiT head だけの学習 → 現行の end-to-end という経過が読める |

### 9.4 移植時のモジュール別の判定

| CuteTTS-jp のモジュール | 判定 | 合わせる箇所 |
|---|---|---|
| `training/manifest.py`, `pairing.py`, `voice_clusters.py`, `text_rules.py`, `reading.py`, `evalstats.py`, `artifacts.py` | **そのまま** | modeling に依存しない |
| `training/yomi.py`, `accent.py`, `alignment.py` | **そのまま**（パス確認） | `model_dir/tokenizer/tokenizer.model` の配置は V2 も同じ。byte-fallback 判定は tokenizer が同じなら流用可 |
| `training/objectives.py` | **ほぼそのまま** | flow と stop の式は Hojo と同じ。`[N,P,D]` を P=1 で扱う。蒸留を採るなら書き足し |
| `training/latents.py`, `scripts/cache_audio_latents.py`, `training/speaker_cache.py` | **import 直し** | `FbankECAPAStudent→FbankECAPAEncoder`、VAE のパスを `cuda/audio_vae` に。**latent キャッシュは作り直し必須** |
| `training/prompt.py` | **import 直し** | 指示文は同じ（`modeling.py:60-63`） |
| `training/checkpointing.py`（`promote_to_float32`、resume） | **import 直し** | 汎用 |
| `training/dataset.py`（LatentSource） | 小さな書き直し | `patch_size=1`、scale/bias は Hojo の値 |
| `training/collator.py`, `packing.py` | 書き直し（中） | patch → frame。target 最大 375 frame、`max_length` 8192。`_build_inputs_embeds` の入力形に合わせる |
| `training/f0.py`, `cache_f0_targets.py` | 書き直し（中） | 特徴量を frame 単位に、先読みの単位も変わる |
| `training/checkpointing.py`（`export_for_inference`） | 書き直し（中） | V2 の分割配置で書き出す（`cuda/llm` は bf16、`cuda/dit` と `online_adapters` は fp32、`lm.model.*` → `qwen_backbone.*` の名前戻し `modeling.py:1096-1117`）。ONNX は再 export が要る |
| `scripts/train_continual.py` | 書き直し（中） | ループ・optimizer・LR・eval・save の骨格は使える。`load_model` を `hf_load` 相当に |
| `training/forward.py` | **書き直し（大）** | `prepare_input_embeds`→`_build_inputs_embeds`、`forward_lm`→`self.lm.model`、`head`→`audio_diffusion_head`、学習対象を `(lm, vae_to_lm, vae_input_norm, lm_speaker_linear, audio_diffusion_head, stop_predictor)` に。**`_predict` に `cfg_strength`・`dt` を渡す方針が必要**。Hojo の `_forward_multimodal_batch` をキャッシュ済み latent を受ける形に直して使う手もある |
| 推論フック（F0 条件）、`synthesize_japanese.py`、評価スクリプトの生成部分 | **書き直し（大）** | V2 の推論は `model/inference/generation.py` を使わない。`infer_qwtts_rvq.py`、`engine.py`（CUDA Graph）、`onnx/cpu/**` に入れ直す |
| `tests/training/*` | 書き直し（中） | tiny モデルの作り方を `OnlineWavTtsModel` 向けに。`OnlineWavTtsModel` は env と `TTS_HOJO_TTS_CKPT` に依存して作られる（`modeling.py:1240-1250`）ので差し替え口が要る |

CuteTTS-jp 側の既知の不具合（移植時に直すか決める。担当の報告による）:

- F0 conditioner が resume 用の状態に保存されない（`checkpointing.py:88-94`）
- `--f0-lr` 指定時に `eligible_groups` の記録がずれる（`train_continual.py:409, 423, 600`）
- reference の condition dropout は実装されていない（`apply_condition_dropout` がどこからも呼ばれない）。文書の「speaker + reference、joint」（`CL:407`）と食い違う
- F0 の dropout は特徴量を 0 にするだけで bias 分が残り、推論の「条件なし」と状態が一致しない
- speaker キャッシュは 8 秒で切るだけで、推論のように 2 秒未満を繰り返して伸ばさない

Hojo 側で気をつける点:

- 日本語テキストの長さ見積もりが仮名を CJK として数えない（`utils/infer_qwtts_rvq.py:376`）。
- `requirements.txt` に pyopenjtalk-plus と pyworld が無い。

### 9.5 移植の難易度

| 層 | 難易度 |
|---|---|
| データ（manifest、ペア選択、frontend） | 低（そのまま） |
| キャッシュ（latent、speaker、F0） | 低〜中（import 直し + Hojo の VAE で作り直し） |
| 学習の forward・collator | 中〜高（patch → frame、`OnlineWavTtsModel` の API へ） |
| **目的関数（蒸留済みモデルの扱い）** | **高・不確実**。選択肢は (i) 蒸留前の base 重みを入手する（非公開）、(ii) `cfg_strength`・`dt` を条件に含む shortcut / 蒸留型の目的関数を新しく書く、(iii) cfg=0・小さな dt のまま通常の flow matching で学習する（1 step 推論の品質が崩れるおそれ）。**最初に小さな実験で決めるべき点** |
| load・export（分割配置、dtype、名前の対応） | 中 |
| 推論側のフック（F0 条件） | 高（CUDA Graph と ONNX） |

**総合: 高。** 「CuteTTS-jp の学習を import を直すだけで動かす」ことはできません。CuteTTS-jp のデータ・frontend・ループの骨格・評価と、Hojo の既存の学習 forward（`_forward_multimodal_batch`）を組み合わせ、frame 単位で作り直すのが現実的です。

---

## 10. 再利用できるもの（優先度つき）

### 優先度 A（すぐ使える、効果が大きい）

| 物 | 場所 | 理由 |
|---|---|---|
| **fp32 master weights + export で dtype を戻す + ParameterDrift + bf16 凍結テスト** | `src/cutetts/training/checkpointing.py:131-147`、`tests/training/test_bf16_freeze.py`、`m4a_one_condition.sh:126-143` | R-020 が Hojo でも再発する条件がそろっている。最初から入れる |
| **日本語 frontend**（`accent` / `kana_full`、J2、J3、`apply_frontend` の順序固定） | `src/cutetts/training/yomi.py`, `accent.py`, `reading.py`、`tests/training/test_frontend_order.py` | modeling 非依存でそのまま使える。読み CER への効果は全文片仮名化 -4.40pt、漢数字展開 -11.80pt（数詞セット）。**学習と推論で同じ frontend を通し、checkpoint の config に記録する**（R-045 / R-062 / D-057） |
| **評価一式**（読み CER、kotoba-whisper-v2.0、対応ありブートストラップ、打ち切りの別勘定、shard と merge） | `scripts/evaluate_japanese_cer.py`（生成部分は Hojo 向けに差し替え）、`src/cutetts/training/evalstats.py`、`scripts/summarize_eval_runs.py`、`scripts/summarize_stop_health.py`、`scripts/measure_asr_floor.py` | ASR 部分と統計は modeling 非依存。CuteTTS-jp の数値と直接比べられる |
| **600 文の評価セット v3** | `data/eval/eval_set_v3.json`（**git にも HF にも無い**。元の Windows 機か回収した artifact を探す）。無ければ `scripts/build_eval_set.py --seed 20260903` で作り直す | 比較の基準をそろえるため。同じ JSON を使うのが確実 |
| **学習・評価の規約**（ゴールを先に書く、信頼区間で判断、loss で成否を判断しない、評価セットを後から変えない、テキストで対応付け） | `CL:522-541`、`SK:12-32`、`SK:426-457` | 方法論の失敗は Hojo でもそのまま起きうる |

### 優先度 B（import を直せば使える）

| 物 | 場所 | 備考 |
|---|---|---|
| データ前処理（manifest、除外、分割 tar、クラスタ 2 種、split、ペア選択） | `scripts/prepare_japanese_manifest.py`、`src/cutetts/training/{manifest,text_rules,voice_clusters,pairing}.py`、`scripts/build_voice_clusters.py`、`scripts/build_data_subset.py` | そのまま使える。閾値 0.92 は speaker encoder が同じなら流用可（要確認） |
| latent / speaker キャッシュの作成 | `scripts/cache_audio_latents.py`、`src/cutetts/training/{latents,speaker_cache}.py` | **Hojo の VAE で作り直す**。HF の `cutetts-ja-latents` は流用できない。manifest は流用できる可能性あり（別担当が検証中） |
| 学習ループの骨格（AdamW 0.9/0.95、wd 0.01、warmup 100 → cosine 下限 10%、clip 1.0、resume） | `scripts/train_continual.py` | lr は 2e-5 から。Hojo は LM が小さく構造も違うので T1 相当の短い探索はやり直す価値がある【推測】 |
| 漏れ・因果性・stop・dropout のテスト群 | `tests/training/test_leakage.py`, `test_pair_stream.py`, `test_stop_targets.py`, `test_flow_objective.py`, `test_condition_dropout.py`, `test_cluster_splits.py`, `test_gol_split_tars.py` など | tiny モデルの作り方だけ書き直す |
| `diagnose_flow_loss.py`（train / dev / 未学習 base を同じ経路で、常に 0 の予測器と比べる） | `scripts/diagnose_flow_loss.py` | 丸暗記の検出（R-012） |
| 変異テスト | `tools/mutation_check.py` | テストが本当に効くかの確認 |

### 優先度 C（考え方を流用、コードは書き直し）

| 物 | 場所 | 備考 |
|---|---|---|
| vast.ai の運用（bootstrap、汎用ランナー、ロックによる直列化、manifest 行数の検証、shard 評価、CRLF 対策、`setsid nohup`） | `scripts/vastai_bootstrap.sh`、`scripts/m4a_one_condition.sh`、`SK:380-476` | インスタンス作成と offer 検索は自動化されていない。事故の一覧（第 5.4 節）がそのままチェックリストになる |
| F0 条件づけ（先読み 4 patch、DiT head の adaLN に差し込む、dropout 0.1） | `src/cutetts/training/f0.py`、jp の `inference/generation.py` のフック | 単位が frame になる。推論側は CUDA Graph と ONNX に入れ直し |
| 抑揚とアクセントの測定（輪郭の相関、核の一致、上限の較正） | `scripts/evaluate_prosody.py`、`calibrate_contour_metric.py`、`calibrate_accent_metric.py`、`build_accent_pair_set.py` | **codec が違うので上限（VAE 往復）を測り直す**（R-050） |
| 忘却の評価（英語 WER / 中国語 CER） | `scripts/evaluate_forgetting.py` | 中国語は同じ仕組みで壊れると予想されるので、最初から監視指標に【推測】 |

### 優先度 D（文書の構成と開発環境）

| 物 | 場所 | 備考 |
|---|---|---|
| 文書の構成（RESULTS / risks-and-decisions / execution-log / architecture / training-implementation / data-and-frontend / data-inventory / references、用語集、4 状態の書き分け） | `docs/README.md`、`docs/japanese-training/` | R/D 番号の付け方と「削除せず追記」の規約 |
| CLAUDE.md の「絶対に守ること」「二度と繰り返さないこと」と、SKILL.md の「静かに壊れる罠」「環境の罠」の表 | `CL:388-565`、`SK:426-476` | そのまま移植してよい。Windows 前提の記述は除く |
| uv の構成（Python 3.12、cu121 index の明示、`explicit = true`）と CI | `pyproject.toml`、`.github/workflows/tests.yml` | Hojo は requirements.txt。torch の版は Hojo に合わせる |
| model card の書き方（測った値、苦手なこと、学習条件、精度の注意） | HF `ayousanz/CuteTTS-jp` の README | 公開時の雛形 |

---

## 11. 未確認事項

- HF データセット `tts-dataset/cutetts-ja-latents` の card（gated のため未取得）。手動承認にした理由と、manifest に話者 ID などが含まれるかは別担当の検証待ち。
- `data/eval/eval_set_v3.json` の現物の所在（この Mac には無い）。`build_eval_set.py` で作り直したときに同じ 600 文になるか（除外に使った manifest の版が記録から断定できない）。
- Hojo の tokenizer と speaker encoder の重みが CuteTTS と同一か（config は一致、重みは未比較）。
- 蒸留前の Hojo base 重みが存在・入手できるか。
- Hojo の重みのライセンス（README:103 で未確定）。
- 「床まで 2pt」の床（40 文）を v3 と同じ文で測り直したときの値。
- 補足: 調査中に、Hojo の作業ツリーに追跡されていないファイル（`hojo_jp/`、`scripts/`、`tests/`、`tools/`、`pyproject.toml`、`uv.lock`、`.github/` など）が現れていました。本調査が作ったものではありません（本調査が書いたのは `docs/research/cutetts-jp-review.md` だけです）。
