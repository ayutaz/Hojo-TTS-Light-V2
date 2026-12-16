# Hojo-TTS-Light V2 Technical Report 精読メモ

- 論文: *Hojo-TTS-Light V2 Technical Report*, HojoAI Team（著者: Feipeng Wang, Wanli Sun, Mingjie Jin, Haihai Ren, Guohui Cui, Dan Su）
- arXiv: 2612.20795v1 [eess.AS]、2026-12-13 公開。全 14 ページ（本文 10 ページと参考文献）。**付録 (Appendix) はない**。
- 読んだ範囲: 本文全節、図 1、表 1〜5、式 (1)〜(16)、参考文献。式は PDF の画像でも照合した。
- 表記の決まり:
  - 「**記載なし**」= 論文に書かれていない。
  - 「**推測**」= 本メモの推論（論文の主張ではない）。
  - 「**論文外の知識**」= 論文以外から持ち込んだ情報。
  - 節・表・式の番号は論文のものを使う。

---

## 0. 要点（先に読む用）

| 項目 | 論文の記述 |
|---|---|
| 方式 | ARDM（autoregressive diffusion model）。連続 VAE latent を AR の LM で扱い、各フレームを flow-matching の DiT ヘッドで生成する |
| LM | 剪定した Qwen3-0.6B。7 層、hidden 1024、Q 16 / KV 4 heads、FFN 1536、86.5M（表 1） |
| DiT | 4 層、hidden 1024、Q 16 / KV 2 heads、FFN 4096、70.5M（表 1） |
| Codec | DAC 系の畳み込み VAE。24 kHz → 64 次元、12.5 Hz。ダウンサンプル比 3, 5, 8, 16（§3.2） |
| 話者エンコーダ | ECAPA 系（CuteTTS のもの）。256 次元、凍結（§3.2） |
| Stop head | 1024 次元の線形層。LM の hidden から停止確率を出す（§3.2） |
| 学習段階 | Codec 事前学習 → TTS 事前学習（131K h）→ SFT（約 25,000 h）→ Stop-Aware GROW RL → CFG-guided 蒸留 |
| 最適化 | AdamW、lr 5e-5、β=(0.9, 0.95)、wd 0.01、grad clip 1.0、最初の 1% で warmup（§3.2）。**batch・steps・GPU・精度は記載なし** |
| 精度（教師 NFE 10） | Seed-EN WER 1.85 / SIM 0.711、Seed-ZH CER 1.19 / SIM 0.754、Seed-Hard CER 14.67 / SIM 0.722、LS-PC WER 1.96（表 3）または 1.99（表 2） |
| 蒸留（NFE 1） | Seed-EN 1.86 / 0.688、Seed-ZH 1.13 / 0.725（表 4） |
| 速度（蒸留版、NFE 1） | RTX 4090: 初音遅延の平均 11.9 ms、RTF 0.032。Xeon CPU（ONNX Runtime）: 105.1 ms、RTF 0.71 |
| 言語 | 中国語と英語のみ。**日本語への言及なし** |
| 公開 | Code: https://github.com/HojoAI/Hojo-TTS-Light-V2 、Model: https://huggingface.co/HojoAI/Hojo-TTS-Light-V2 。**ライセンスは記載なし** |

---

## 1. アーキテクチャ（§2.1, §2.2, §3.2, 表 1, 図 1）

### 1.1 全体構成（§2.1）
- 3 つの機能モジュールからなる:
  1. 凍結した acoustic codec
  2. AR の LLM バックボーン
  3. flow-matching の diffusion head
- 入力は 3 系統で並行して符号化する。
  - 参照音声 → 凍結 codec encoder → 連続 latent
  - 参照音声 → 凍結 speaker encoder → 話者埋め込み
  - 入力テキスト → text tokenizer → 離散トークン
- これらに **"system instructions"** を加えて 1 本の prompt に並べ、LLM に入れる。
  - system instructions の中身は**記載なし**。
- cross-modal projection 層で各モダリティを LLM の埋め込み空間へ写す。
  - 層の構成（線形か MLP か）は**記載なし**。
- LLM はフレームごとの条件 hidden state を出す。その上に軽い stop predictor を置き、生成の終了を決める。
- DiT ヘッドは 4 つの条件で velocity を予測する（§2.2.4）。
  - LLM の hidden state
  - 直前に生成した latent フレーム
  - timestep
  - 話者埋め込み
- 生成した latent は凍結 codec の decoder で波形に戻す。
- 全体は flow-matching の回帰損失と、stop 予測の cross-entropy 損失で同時に最適化する。

### 1.2 Acoustic Codec / VAE（§2.2.1, §2.3, §3.2）
- 畳み込み VAE（"Audio-VAE"）。DAC 系の構成で、CuteTTS の acoustic tokenizer に倣う。
- 入力は 24 kHz 波形、出力は **64 次元の連続 latent、12.5 Hz**。
  - ダウンサンプル比は 3, 5, 8, 16 で、積は 1920。24000 / 1920 = 12.5 Hz となり整合する（検算）。
- エンコード時は**事後分布の平均 $\mu$ をそのまま特徴として使う**。再パラメータ化によるサンプリングはしない（乱数を入れないため）。
- encoder と decoder は TTS 学習中ずっと凍結し、勾配を受けない。
- Codec の事前学習損失（式 1）:
  $$\mathcal{L}_{\text{codec}}=\lambda_{\text{mel}}\mathcal{L}_{\text{mel}}(x,\hat{x})+\lambda_{\text{adv}}\mathcal{L}_{\text{adv}}(\hat{x})+\lambda_{\text{feat}}\mathcal{L}_{\text{feat}}(x,\hat{x})+\lambda_{\text{sim}}\mathcal{L}_{\text{sim}}+\lambda_{\text{sem}}\mathcal{L}_{\text{sem}}$$
  - mel 再構成損失。
  - HiFi-GAN 系の adversarial 損失と feature matching 損失。
  - similarity 損失: 再構成音と原音の話者性を保つ。使う話者モデルは**記載なし**。
  - semantic 損失: X-Codec に倣い、事前学習済み Whisper の中間特徴で encoder 出力を教師する。使う Whisper の規模と層は**記載なし**。
  - 各 $\lambda$ の値は**記載なし**。
  - KL 項は式 1 に**含まれていない**。VAE なのに KL を書いていないのは論文の書き漏れの可能性がある（**推測**）。

### 1.3 Speaker Encoder（§2.2.2, §3.2）
- 事前学習済みの **ECAPA 系**エンコーダ（CuteTTS の引用）。**256 次元**で、凍結している。
- 話者埋め込みは 2 か所に注入する:
  1. LLM の埋め込み空間へ射影し、**専用の speaker token** として系列に入れる。
  2. DiT の各 Transformer 層に **AdaLN-Zero** で注入する。
     - 引用は Perez et al., 2018（FiLM）。
- 評価用の話者類似度は **WavLM ベースの ECAPA-TDNN** を使う（§3.3）。これはモデル内部の ECAPA とは別物と読める。

### 1.4 Language Model（§2.2.3, §3.2, 表 1）
- 「pruned Qwen3-0.6B」の LLM 構成（§3.2）。
- **初期化**: "The LM is initialized from pruning initialization on CuteTTS pre-trained weights, rather than random initialization."
  - CuteTTS の事前学習済み重みを剪定して初期化する、と読める。
- **剪定の方法（どの層を残すか、どの KV head・FFN チャネルを選ぶか、重要度の基準）は記載なし。**

表 1（Model architecture configurations）:

| | LM | DiT |
|---|---|---|
| Number of layers | 7 | 4 |
| Hidden dim | 1024 | 1024 |
| Query heads | 16 | 16 |
| Key/Value heads | 4 | 2 |
| FFN dim | 1536 | 4096 |
| Parameters (M) | 86.5 | 70.5 |

- 参考（**論文外の知識**）: Qwen3-0.6B 本体の構成。
  - 28 層、hidden 1024、Q 16 / KV 8 heads、head_dim 128、FFN 3072、語彙 151,936、tied embedding。
  - 表 1 と比べると、層 28→7、KV 8→4、FFN 3072→1536 に縮めた形になる（**推測**）。
- **語彙サイズは記載なし。** text tokenizer の種類も**記載なし**。
- **推測（要確認）**: 語彙を縮めた可能性がある。
  - Qwen3 の語彙 151,936 × 1024 だけで約 155.6M あり、表 1 の LM 86.5M を超える。
  - したがって「語彙を大幅に縮めた」か「埋め込みをパラメータ数に数えていない」かのどちらか。
  - head_dim 128 で 7 層の本体は約 69.7M（SwiGLU 前提）。残り約 16.8M を埋め込みとすると、語彙は約 16k 語相当になる。
  - **語彙を中英向けに剪定していれば、日本語の文字やトークンが落ちている恐れがある。コードと config で必ず確かめる。**
- パラメータ数の表記が揃っていない。
  - 本文と表 3: バックボーン「80M」。
  - 表 1: LM 86.5M。
  - §3.5.2: 「157M versus 200M」（86.5 + 70.5 = 157）。
- **Attention mask**: "causal self-attention over the composite sequence" とだけ書かれている。prefix（参照・テキスト部）を双方向にするか、テキストと音声のブロックをどう扱うかは**記載なし**。
- **位置埋め込み**: **記載なし**。Qwen3 を引き継ぐなら RoPE（**推測**）。
- **入力系列の並び**: 図 1 の LM ブロックでは、左から次の順に並ぶ。
  - `[Ref Latents] … [Speaker Embedding] … [Text Tokens] … [Pre Latents]`
  - "…" は図中の省略記号。区切りや特殊トークンがあるかどうかは**記載なし**。
  - **参照テキスト（reference transcript）の位置は図にも本文にも明示がない。**
    - §2.5 では prompt を $c=(x_{\text{ref}}, y_{\text{ref}}, x)$ と定義している。参照テキストを入力に使うことは確実。
    - 図 1 の "Text Tokens" に参照テキストと対象テキストをつないで入れている可能性がある（**推測**）。
  - 式 (13) は $h_i=\mathrm{LM}(y, e^{\text{ref}}, s, e_{<i})$ と書いている。テキスト $y$、参照音響 $e^{\text{ref}}$、話者 $s$、既生成 $e_{<i}$ の順だが、これが実際の系列順かは不明。
    - §2.5 では $y$ を波形の記号に使っており、記号が一貫していない。
- 「explicit speaker conditioning」は CuteTTS の設計に倣う（§2.2.3）。

### 1.5 Diffusion Head / DiT（§2.2.4, 表 1）
- DiT（Peebles & Xie, 2023）で flow-matching ODE の velocity を予測する。ノイズ → 目標 latent へ運ぶ。
- 条件は 4 つ: LLM hidden $h_i$、直前の latent $p_{i-1}$、timestep $t$、話者埋め込み $s$。
  - 話者埋め込みは各層の AdaLN-Zero に入る。
  - $h_i$ と $p_{i-1}$ をどう入れるか（連結、加算、トークン化など）は**記載なし**。
- 学習の目標は、ノイズと GT latent を**線形補間する経路**の velocity。
- 推論は学習した velocity 場を数値積分する。**ソルバ（Euler か否か）と時間刻みのスケジュールは記載なし。**
- 推論は NFE 10（§3.2 "HojoTTS use an NFE ... of 10"）。
- 1 回の DiT 呼び出しで生成するフレーム数（1 フレームかパッチか）は**記載なし**。§2.2.4 の書き方からはフレーム単位と読める。

### 1.6 Stop Predictor（§2.2.3, §3.2）
- LLM 出力の hidden に付けた二値分類器。"A 1024-dimensional linear stop head" とある。
- 推論時の閾値やサンプリング（確率 > 0.5 か、など）は**記載なし**。

---

## 2. 学習（§2.3, §2.4, §3.1, §3.2）

### 2.1 データ（§3.1, §2.4）

| 段階 | 規模 | 構成 |
|---|---|---|
| Codec 学習 | 約 47k 時間、多言語 | LEMAS, HiFiTTS-2, LibriTTS-R, FLEURS-R |
| TTS 事前学習 | 約 131K 時間、**bilingual**（中英） | Emilia, MLS, LibriTTS-R |
| SFT | 約 25,000 時間 | 公開データのみ。WER と話者類似度でふるい分け。言語・年齢層・性別・発話状況の釣り合いを取った |

- すべて公開データのみを使う（§3.1）。
- 言語ごとの時間数の内訳、SFT のデータセット名、ふるい分けの閾値はいずれも**記載なし**。
- **論文外の知識**: FLEURS-R は日本語を含む多言語コーパス。Emilia にも日本語の部分集合がある。
  - ただし TTS 学習は「bilingual」と明記しているので、Emilia は中英だけを使ったと読める（**推測**）。
  - Codec は日本語を含むデータで学習された可能性がある（**推測**）。

### 2.2 事前学習の損失（§2.3, 式 2〜4）
- 式 (2):
  $$\mathcal{L}_{\text{total}}=\lambda_{\text{LM}}\mathcal{L}_{\text{stop}}+\lambda_{\text{FM}}\mathcal{L}_{\text{FM}}$$
- 式 (3):
  $$\mathcal{L}_{\text{stop}}=\mathbb{E}\big[\mathcal{B}\big(\pi_{\theta_{\text{LM}}}(b\mid \boldsymbol{s},\boldsymbol{t},\boldsymbol{p}_{<i}),\, b^{*}\big)\big]$$
  - $\mathcal{B}$ は二値の stop 予測損失。§2.1 には "cross-entropy loss for stop prediction" とある。
  - 条件は話者埋め込み $\boldsymbol{s}$、テキストトークン $\boldsymbol{t}$、それまでの latent $\boldsymbol{p}_{<i}$。
- 式 (4):
  $$\mathcal{L}_{\text{FM}}=\mathbb{E}\Big[\big\|v_{\theta_{\text{DiT}},\theta_{\text{LM}}}(x_t,t\mid h_i,\boldsymbol{s},\boldsymbol{p}_{i-1})-v^{*}\big\|_2^2\Big]$$
- 勾配の流れ:
  - $\theta_{\text{LM}}$ は両方の損失から更新される。
  - DiT は $\mathcal{L}_{\text{FM}}$ からだけ勾配を受ける。
  - stop head 自体のパラメータの扱いは明記がない。$\mathcal{L}_{\text{stop}}$ から更新されると読むのが自然（**推測**）。
- **記載なしの項目**:
  - $\lambda_{\text{LM}}$ と $\lambda_{\text{FM}}$ の値。
  - $v^*$ の明示式。線形補間なら $v^*=x_1-x_0$ と考えられる（**推測**）。
  - $t$ のサンプリング分布（一様か logit-normal か）。
  - stop ラベル $b^*$ の付け方（最終フレームだけ 1 か、以降すべて 1 か）。
  - stop の正例と負例の重み付け。
  - **CFG 用の条件ドロップ率**: 蒸留で $h_i$ と $s$ を落とした unconditional velocity を使うので、学習時に条件ドロップがあるはず（**推測**）。
  - 参照部分の latent に損失をかけるかどうか。
- 凍結するもの: codec（encoder と decoder）と speaker encoder（§2.1, §2.4）。
- 更新するもの: LLM、DiT、cross-modal projection、stop head。

### 2.3 SFT（§2.4）
- 約 25,000 時間の高品質な公開データで、事前学習と**同じ損失**を使い LM と DiT を同時に最適化する。codec と speaker encoder は凍結のまま。

### 2.4 ハイパーパラメータ（§3.2 "Configuration"）
- AdamW、learning rate $5\times10^{-5}$、$\beta_1=0.9$、$\beta_2=0.95$、weight decay 0.01。
- gradient clipping 1.0、最初の 1% のステップで warmup。
- **これがどの段階（事前学習、SFT、RL、蒸留）の設定かは明記がない。** 全段階で共通とも読める。
- **記載なし**: LR scheduler の減衰形、batch size、総 steps と epoch、GPU の種類と台数、学習時間、数値精度（bf16 など）、最大系列長、参照音声の長さ。

---

## 3. Stop-Aware GROW RL（§2.5）

### 3.1 記号の定義（§2.5 冒頭）
- $x$: 目標テキスト。$x_{\text{ref}}$: 参照テキスト。$y_{\text{ref}}$: 参照波形。
- prompt の組 $\boldsymbol{c}=(x_{\text{ref}}, y_{\text{ref}}, x)$ ごとに、SFT 済みモデルが $G$ 個の候補 $\{\hat{y}^{(k)}\}_{k=1}^{G}$ を生成する。
- 候補の ASR 書き起こしは $\hat{x}^{(k)}=\mathrm{ASR}(\hat{y}^{(k)})$。
- $N_x$: 目標テキストの単位数。単位は**英語は単語、中国語は文字**。
- $N^{(k)}$: 候補 $k$ を再エンコードしたあとの有効な目標 latent フレーム数。
  - 以降の式には出てこない（どこで使うかは**記載なし**）。
- $\theta=(\theta_a,\theta_b)$: それぞれ LM 側と DiT のパラメータ。$\phi$: Stop head のパラメータ。
- **参照モデル $\theta_{\text{ref}}$** は凍結し、方策と同じ SFT チェックポイントから初期化する。

### 3.2 GROW（§2.5.1, 式 5〜8）
- 報酬は 2 つ。ASR と話者エンコーダ SPK で評価する。
  $$R^{(k)}_{\text{wer}}=1-\mathrm{WER}\big(\mathrm{ASR}(\hat{y}^{(k)}),x\big)\qquad(5)$$
  $$R^{(k)}_{\text{sim}}=\cos\big(\mathrm{SPK}(\hat{y}^{(k)}),\mathrm{SPK}(y_{\text{ref}})\big)\qquad(6)$$
  - WER は英語なら WER、中国語なら CER。
- **group-relative の線形重み**（式 7）:
  $$w^{(k)}=\lambda_{\text{wer}}z^{(k)}_{\text{wer}}+\lambda_{\text{sim}}z^{(k)}_{\text{sim}}$$
  - $z$ は「グループ内候補での報酬の正規化」とだけ書かれている。**平均と標準偏差による z-score かどうか、$\epsilon$ をどうするかは記載なし**。記号 $z$ からは z-score と考えられる（**推測**）。
- **目標 latent の作り方**: 参照波形とロールアウト波形をつないだ $y_{\text{ref}}\Vert\hat{y}^{(k)}$ を VAE encoder に通し、ロールアウト部分の目標 latent $\xi_1^{(k)}$ を取り出す。
  - $t^{(k)}\sim\mathcal{U}[0,1]$、$\xi_0^{(k)}\sim\mathcal{N}(0,I)$。
  - つまり、生成した波形を**教師データとして再エンコードし、flow-matching の目標にする**方式である。
- 損失（式 8）:
  $$\mathcal{L}_{\text{GROW}}(w)=\mathbb{E}\Big[w^{(k)}\big\|\boldsymbol{v}^{(k)}_{\boldsymbol{\theta},j}-\boldsymbol{v}^{\star(k)}_{j}\big\|^2+\beta_{\text{W2}}\big\|\boldsymbol{v}^{(k)}_{\boldsymbol{\theta},j}-\boldsymbol{v}^{(k)}_{\boldsymbol{\theta}_{\text{ref}},j}\big\|^2\Big]$$
  $$\text{where }\ \|u\|_D^2=\tfrac{1}{D}\textstyle\sum_{d=1}^{D}u_d^2$$
  - 解釈（**推測**）: 尤度比を使う PPO や GRPO ではない。**advantage で重み付けした flow-matching 回帰**（reward-weighted regression に近い）である。
    - $w$ が負なら、その候補から離れる方向に押す。
    - KL の代わりに、参照モデルとの velocity の二乗差（W2 の名を冠した正則化 $\beta_{\text{W2}}$）を置く。
    - clipping や importance ratio は**記載なし**（式にも出てこない）。
  - 添字 $j$ の定義は**記載なし**。フレームの添字と考えられる（**推測**）。
  - $\boldsymbol{v}^{\star(k)}_j$ の明示式は**記載なし**。$\xi_1^{(k)}-\xi_0^{(k)}$ と考えられる（**推測**）。
  - 式 (8) に $\phi$（stop head）は出てこない。
  - "GROW" という略語の展開は**記載なし**。

### 3.3 Stop-Aware RL（§2.5.2, 式 9〜12）
- **動機**: ASR の書き起こしから、発話末尾の insertion（目標テキストを言い終えたあとに余計な語や文字を出す）と、終了の遅れが見つかった。
  - 小さいモデルでは、LM の hidden を条件にした stop head の当てはめが不十分なことが原因になりうる、と論文は書いている。
  - 対策として、次の 3 つを組み合わせる。
    1. 書き起こしの長さに関する報酬
    2. 波形の長さに関する報酬
    3. **stop head へのフレーム単位の教師（frame-level supervision）**
- **末尾 insertion と欠落の罰**（式 9）:
  $$p^{(k)}_{\text{ins}}=C^{(k)}\min\Big(1,\frac{I^{(k)}_{\text{tail}}}{N_x}\Big),\qquad p^{(k)}_{\text{miss}}=\frac{D^{(k)}_{\text{tail}}}{\min(K,N_x)}$$
  - 式 (10) の番号は付いているが中身は空（組版の崩れ）。
  - $I^{(k)}_{\text{tail}}$: 発話末尾の insertion の数。$D^{(k)}_{\text{tail}}$: 末尾の目標単位のうち欠落した数。$K$: 確かめる窓の長さ。
  - $p_{\text{miss}}$ は「早く止めれば insertion 罰を逃れられる」抜け道を塞ぐために入れた。
  - $C^{(k)}$ は二値ラベル。アライメント上の終点が信頼できる末尾 insertion かどうかを示す。例として「ASR 書き起こしと目標テキストがほぼ完全に一致するとき 1、それ以外は 0」とある。
    - 「ほぼ完全に一致」の閾値は**記載なし**。
    - アライメントのアルゴリズムは**記載なし**。
- **長さ超過の罰**（式 11）:
  $$p^{(k)}_{\text{over}}=V^{(k)}\min\Big(1,\frac{[T^{(k)}-t^{(k)}_{\text{end}}-g]}{t^{(k)}_{\text{end}}}\Big)$$
  - $T^{(k)}$: 候補の波形長。$t^{(k)}_{\text{end}}$: 推定した終了時刻。$g$: 許容する猶予。
  - $V^{(k)}$: 末尾 insertion のない信頼できる生成かどうかの指示子。
  - $[\cdot]$ は正の部分 $\max(0,\cdot)$ と考えられる（**推測**）。
  - **$t_{\text{end}}$ の推定方法（ASR のタイムスタンプ、強制アライメント、話速からの推定など）は記載なし。**
- **報酬と重み**:
  - 報酬: $R^{(k)}_{\text{end}}=-\lambda_{\text{ins}}p^{(k)}_{\text{ins}}-\lambda_{\text{miss}}p^{(k)}_{\text{miss}}-\lambda_{\text{over}}p^{(k)}_{\text{over}}$
  - 重み（式 12）: $w^{(k)}_{\text{stop}}=w^{(k)}+\lambda_{\text{end}}z^{(k)}_{\text{end}}$。$z_{\text{end}}$ は $R_{\text{end}}$ をグループ内で正規化したもの。
  - これを式 (8) の $w$ に代入して使う、と読める（**推測**）。
- **frame-level stop supervision**: 本文で「組み合わせる」と書いているのに、**式・ラベルの作り方・損失の重みはすべて記載なし**。
  - 例えば、良い候補の $N^{(k)}$ フレーム目を停止の正例として BCE をかける形が考えられる（**推測**）。
  - $\phi$ と $N^{(k)}$ が定義だけされて使われていないのは、この部分の式が抜けているためと思われる。

### 3.4 RL のハイパーパラメータ
- **すべて記載なし**: $G$、$\lambda_{\text{wer}}$、$\lambda_{\text{sim}}$、$\beta_{\text{W2}}$、$\lambda_{\text{ins}}$、$\lambda_{\text{miss}}$、$\lambda_{\text{over}}$、$\lambda_{\text{end}}$、$K$、$g$、ロールアウト時の NFE・CFG・温度、RL の steps と LR、RL に使ったデータとプロンプト数。
- **RL の報酬に使った ASR と SPK のモデルも記載なし。**
  - 評価用の ASR（Paraformer-zh と Whisper-large-v3）や評価用の SIM モデル（WavLM-ECAPA）と同じなら、評価指標へ過適合（reward hacking）した恐れがある。確認が必要。
- RL で更新する部分（LM、DiT、stop head のどれか）は明記がない。$\theta=(\theta_a,\theta_b)$ と $\phi$ を定義しているので、全部を更新すると読める（**推測**）。

### 3.5 結果とアブレーション（§3.5.1, 表 2）
- 段階ごとの比較だけがある。**GROW 単独と Stop-aware 成分を切り分けたアブレーション、各罰項のアブレーション、$\beta_{\text{W2}}$ の感度はない。**

表 2（A = 平均、W = 加重平均の WER/CER）:

| Model | LS-PC A-WER | W-WER | SIM | Seed-EN A-WER | W-WER | SIM | Seed-ZH A-CER | W-CER | SIM |
|---|---|---|---|---|---|---|---|---|---|
| Pre-training | 2.31 | 2.18 | 0.684 | 4.52 | 3.62 | 0.677 | 1.94 | 1.97 | 0.716 |
| SFT | 2.32 | 2.22 | 0.689 | 2.25 | 2.24 | 0.684 | 1.65 | 1.68 | 0.736 |
| Stop-aware RL | 1.99 | 1.91 | 0.724 | 1.85 | 1.86 | 0.711 | 1.19 | 1.23 | 0.754 |

- RL で WER と CER は全セットで下がり、SIM は全セットで上がった。
- 特に Seed-ZH は CER が 1.65 → 1.19 と大きく改善した。

---

## 4. CFG-Guided Distillation（§2.6, §3.2, 表 4）
- CuteTTS の guidance-step distillation の定式化に従う。
- LM の hidden（式 13）: $\boldsymbol{h}_i=\mathrm{LM}(\boldsymbol{y},\boldsymbol{e}^{\text{ref}},\boldsymbol{s},\boldsymbol{e}_{<i})$
- 教師 DiT $D_T$ の条件なし・条件ありの velocity（式 14）:
  $$\boldsymbol{v}^{u}_{T,i}(t)=D_T(\boldsymbol{x}_{i,t},t\mid \boldsymbol{p}_{i-1}),\qquad \boldsymbol{v}^{c}_{T,i}(t)=D_T(\boldsymbol{x}_{i,t},t\mid \boldsymbol{h}_i,\boldsymbol{s},\boldsymbol{p}_{i-1})$$
  - **条件なしでも直前フレーム $p_{i-1}$ は残す**。$h_i$ と $s$ だけを落とす。
- 誘導した velocity（式 15）:
  $$\boldsymbol{v}^{g}_{T,i}(t)=\boldsymbol{v}^{c}_{T,i}(t)+\omega\big(\boldsymbol{v}^{c}_{T,i}(t)-\boldsymbol{v}^{u}_{T,i}(t)\big)$$
- 生徒の損失（式 16）: $\boldsymbol{x}^T_{i,t+\Delta t}$ は、誘導 velocity を $[t,t+\Delta t]$ で積分した終点。生徒は $c_i=(\boldsymbol{h}^c_i,\boldsymbol{s},\boldsymbol{p}_{i-1})$ と $\omega$ を条件に、その区間の**平均 velocity** を予測する。
  $$\mathcal{L}_{\text{GS}}=\mathbb{E}\Big[\Big\|\boldsymbol{v}_{S,i}(\boldsymbol{x}_{i,t},t,\Delta t\mid c_i,\omega)-\frac{\boldsymbol{x}^T_{i,t+\Delta t}-\boldsymbol{x}_{i,t}}{\Delta t}\Big\|_2^2\Big]$$
  - 生徒は $\Delta t$ と $\omega$ を入力に取る（MeanFlow や shortcut に近い形）。
- **ステップ数と CFG**:
  - 教師は NFE 10。
  - 生徒は NFE 4, 2, 1（§3.2）。
  - 表 4 の注記: "The teacher uses CFG 1.0, and the student models use CFG guidance 2.0."
  - 式 (15) の書き方では $\omega=1.0$ のとき $2v^c-v^u$ になり、ガイダンスなしにはならない。この「CFG 1.0」が式 (15) の $\omega$ なのか、別の流儀（1.0 = ガイダンスなし）なのかは**曖昧**。コードで確かめる。
- **記載なし**:
  - 教師の区間積分に使うソルバとサブステップ数。
  - $t$ と $\Delta t$ のサンプリング。
  - 学習時の $\omega$ の分布。
  - 生徒の初期化（教師の DiT からか）。
  - 蒸留中に LM を凍結するか。
  - 蒸留のデータ、steps、LR。
  - 生徒が $\Delta t$ と $\omega$ を埋め込む方法。

表 4（Seed-TTS、教師と生徒の比較）:

| Model | Seed-EN A-WER | SIM | Seed-ZH A-CER | SIM |
|---|---|---|---|---|
| Teacher (10 steps) | 1.85 | 0.711 | 1.19 | 0.754 |
| Student (4 steps) | 2.07 | 0.701 | 1.23 | 0.738 |
| Student (2 steps) | 2.03 | 0.700 | 1.18 | 0.739 |
| Student (1 step) | 1.86 | 0.688 | 1.13 | 0.725 |

- 1 step が WER/CER では最良で、4 step より良い。一方、SIM はステップを減らすほど下がる（EN 0.711 → 0.688、ZH 0.754 → 0.725）。

---

## 5. ストリーミング推論・速度（§3.5.4, 表 5）
- **速度評価に使ったのは蒸留モデルで、NFE は 1 に固定**。
  - 表 2 と表 3 の精度は教師（NFE 10、RL 後）の値。
  - つまり見出しの「1.85 / 1.19」と「11.9 ms」は**別のチェックポイント、別のステップ数**の数値である。
  - 速度と同じ条件（NFE 1）の精度は、表 4 の 1 step 行（1.86 / 1.13、SIM 0.688 / 0.725）。
- 測定に使ったデータ: Seed-TTS eval のテストセット。
- GPU:
  - PyTorch、単体の **NVIDIA RTX 4090**。
- CPU:
  - **Intel Xeon Platinum 8352V @ 2.10 GHz**。
  - 同じストリーミングの流れを **ONNX Runtime（CPU Execution Provider）** で動かす。
  - スレッド設定: intra-op 4、inter-op 1、OpenMP 最大 4、OpenBLAS 1。
- 指標:
  - first-audio latency: 生成開始から最初の音声フレームが出るまで。
  - RTF: 合成時間の総計 ÷ 生成音声長。
  - モデル読み込みと warm-up は除く。
- **CUDA Graph は本文に記載なし**（コード側に実装があるかは要確認）。
- **記載なし**: ストリーミングのチャンク長、codec decoder をストリーミングで動かす方法（因果畳み込みか、オーバーラップか）、バッチサイズ、精度（fp16/fp32）、比較モデルを同じ条件で測ったか。

表 5:

| Model | Params (M) | Latency Mean (ms) | P50 | P95 | RTF |
|---|---|---|---|---|---|
| F5-TTS | 300 | 628.2 | 622.2 | 667.5 | 0.122 |
| CuteTTS | 200 | 49.0 | 48.7 | 52.3 | 0.184 |
| CuteTTS-distill | 200 | 37.6 | 37.1 | 40.8 | 0.109 |
| MOSS-TTS-Nano | 100 | 123.8 | 122.7 | 142.8 | 0.778 |
| ZipVoice | 100 | 200.5 | 191.3 | 250.0 | 0.030 |
| Pocket TTS | 100 | 51.0 | 50.7 | 52.9 | 0.125 |
| Hojo-TTS-Light V2-distill | 80 | 11.9 | 11.8 | 12.3 | 0.032 |

- 表 5 は GPU の値（**推測**: 本文の流れから）。
- CPU は本文中の平均だけ（105.1 ms、RTF 0.71）。P50 と P95 はない。
- RTF は ZipVoice（0.030）の方がわずかに良い。それでも本文は "outperforming the competing baselines on both metrics" と書いており、表と食い違う。

---

## 6. 評価（§3.3, §3.4, §3.5.2, 表 3）
- **ASR**:
  - Seed-ZH: Paraformer-zh
  - Seed-EN: Whisper-large-v3
  - LibriSpeech-PC: Faster-Whisper-large-v3
  - Seed-Hard の ASR は明記がない。中国語なので Paraformer-zh と考えられる（**推測**）。
- **SIM**: WavLM ベースの ECAPA-TDNN 埋め込みのコサイン類似度。GT 音声と合成音声を比べる。
- **比較対象**: M5-TTS, PocketTTS, MOSS-TTS-Nano, Audio8-TTS-0.1B, CuteTTS, Kokoro-TTS。
  - ♢ は M5-TTS 論文から転記した値、♠ は公開モデルを著者が評価した値。

表 3:

| Model | Params (M) | Setting | LS-PC WER | SIM | Seed-EN WER | SIM | Seed-ZH CER | SIM | Seed-Hard CER | SIM |
|---|---|---|---|---|---|---|---|---|---|---|
| Ground truth | — | — | 2.46 | 0.695 | 2.07 | 0.734 | 1.25 | 0.755 | — | — |
| M5-TTS (CPT)♢ | 50 | Clone | — | — | 3.60 | 0.53 | 1.70 | 0.64 | 20.92 | 0.57 |
| M5-TTS (GRPO)♠ | 50 | Clone | 3.32 | 0.501 | 2.85 | 0.532 | 1.39 | 0.647 | 18.34 | 0.586 |
| Audio8-TTS Preview♠ | 170 | Clone | 2.02 | 0.538 | 1.89 | 0.567 | 1.21 | 0.68 | 15.27 | 0.631 |
| MOSS-TTS-Nano♠ | 100 | Clone | 5.04 | 0.480 | 8.25 | 0.501 | 2.97 | 0.642 | 15.58 | 0.623 |
| Pocket TTS♢ | 100 | Clone | — | — | 1.86 | 0.47 | — | — | — | — |
| CuteTTS♠ | 200 | Clone | 2.34 | 0.787 | 2.36 | 0.767 | 1.49 | 0.781 | 17.00 | 0.741 |
| **Hojo-TTS-Light V2** | 80 | Clone | **1.96** | 0.724 | **1.85** | 0.711 | **1.19** | 0.754 | **14.67** | 0.722 |
| M5-TTS♠ | 50 | Custom | 2.59 | — | 1.80 | — | 1.24 | — | 14.80 | — |
| Pocket TTS♢ | 100 | Custom | — | — | 1.90 | — | — | — | — | — |
| Kokoro-TTS♢ | 82 | Custom | — | — | 2.04 | — | 1.40 | — | 6.33 | — |

- Clone 設定の中では WER/CER が全 4 セットで最良。SIM は CuteTTS に次ぐ 2 位。
- **数値の食い違い**: LS-PC の WER は表 3 で 1.96、表 2 で A-WER 1.99 / W-WER 1.91。表 3 がどの集計（平均か加重か）かは**記載なし**。

---

## 7. 限界・日本語・ライセンス（§5 ほか）
- **限界（§5）**:
  - 生成品質は事前学習済み codec の表現力が上限になる。
  - 極端に長い文や、韻律が大きく変わる発話は苦手な場合がある。
  - 現状は**中国語と英語**の voice cloning と合成に特化している。
  - 今後の課題として挙げているもの: codec の改良、表現豊かな韻律、**他言語への拡張**、voice design 制御、エッジ向けのストリーミング最適化。
- **日本語への言及**: **なし**。CJK のうち扱うのは中国語だけ。テキスト単位は「中国語は文字」と定めている。
- **ライセンス**: **記載なし**。重みとコードの公開先（GitHub と Hugging Face）のリンクだけがある。
  - リポジトリの LICENSE とモデルカードで確かめる必要がある。
  - CuteTTS と Qwen3 由来の重みを含むので、上流のライセンスも確かめる。

---

## 8. 日本語化に直接効く示唆（ほとんどが推測。論文外の知識を含む）

### 8.1 Tokenizer と語彙
1. **語彙の剪定**が最大のリスク（§1.4 の計算を参照）。
   - LM 86.5M に Qwen3 の語彙をそのまま入れると収まらない。
   - 次をコードで確かめる: tokenizer ファイル、`vocab_size`、embedding の形、日本語の文字（かな、常用漢字）がトークン化されるか、未知語や byte fallback になるか。
   - 語彙を縮めていたら、日本語のトークンを足して embedding を拡張し、新しい行を初期化する方針（平均で初期化する、Qwen3 本体の行を写す、など）が要る。
2. 入力の表現は、漢字かな交じりのまま入れるか、かなや音素（pyopenjtalk など）へ正規化するかの設計判断になる。
   - 論文は中国語を文字単位で扱っており、G2P は**記載なし**。
   - 日本語は読みの曖昧さ（多音字、数字、英字）とピッチアクセントがあるので、文字入力だけでは誤読しやすい。
   - CER ではアクセントの誤りを測れない。

### 8.2 データ量
- 原論文は事前学習 131K h、SFT 25k h、codec 47k h。
- 日本語の公開データでこの規模をそろえるのは難しい（**論文外の知識**）。
  - Emilia-JA は千時間台。ReazonSpeech は数万時間規模だが、テレビ音声で品質にばらつきがある。JVS と JSUT は小規模で高品質。
- 現実的な方針: 中英で学習済みの公開重みから**継続学習（CPT）と SFT** をする。
  - 中英データを混ぜて忘却を防ぐことも考える。
  - 論文の SFT と同じく、WER/CER と SIM で品質をふるい分ける。
- Codec の学習データには日本語を含む多言語（FLEURS-R、LEMAS）が入っている可能性がある。まず**日本語音声で codec の再構成品質（再構成音の CER と SIM、mel 距離）を確かめる**。足りなければ codec の微調整も視野に入れる。
  - ただし latent 空間が変わると LM と DiT の学習をやり直すことになる。

### 8.3 RL を日本語に当てるときの注意
- テキスト単位は、中国語に倣って**文字単位（CER）**にする。
  - ただし漢字表記とかな表記の揺れ、数字表記、句読点で CER が大きくぶれる。
  - ASR の出力と目標テキストを、同じ正規化（NFKC、かなへの変換や読みへの変換など）にかけてから比べる。
- **ASR の選び方**: Whisper 系は末尾に幻覚（hallucination）を出しやすい。末尾 insertion を検出する $p_{\text{ins}}$ が ASR 側の誤りを罰してしまう恐れがある。
  - 日本語に強い ASR（kotoba-whisper、ReazonSpeech 系など）を報酬に使う。
  - 評価用の ASR とは別のモデルにして、報酬の過適合を避ける。
- 文字単位では、$K$（確かめる窓）、$g$（猶予）、$t_{\text{end}}$ の推定を日本語の話速（モーラ/秒）に合わせて決め直す。
  - $C^{(k)}$ の「ほぼ一致」の閾値も文字単位で決め直す。
- $p_{\text{miss}}$ がないと、早く止めて罰を逃れる抜け道ができる（論文の動機）。日本語の文末（「〜ます」「〜です」）の欠落は CER では小さく見えるので、末尾窓の罰は重要。
- RL の前に SFT 段階で stop の精度（末尾の無音や息継ぎの扱い、文末の無音を切るか）を整える方が効く可能性がある。
- 参照モデル $\theta_{\text{ref}}$ は**日本語 SFT 後のチェックポイント**から作る。
- 蒸留は、日本語の RL が終わったモデルを教師にしてやり直す。CFG の $\omega$ を日本語で選び直すことも要る。

---

## 9. コードとの差分を確かめるべき点（チェックリスト）
1. tokenizer の種類、`vocab_size`、embedding の形。日本語文字がトークン化されるか（§1.4）。
2. 入力系列の順序（図 1: Ref Latents → Speaker → Text → Pre Latents）。参照テキストの位置。特殊トークン。system instruction の中身。
3. attention mask（全体が causal か、prefix を双方向にするか）と位置埋め込み（RoPE の設定）。
4. 剪定の実装（Qwen3 / CuteTTS のどの層・head・FFN チャネルを残すか）と、初期化に使う重み。
5. $\lambda_{\text{LM}}$ と $\lambda_{\text{FM}}$。stop の損失（BCE か 2 クラス CE か、正例の重み、ラベルの付け方）。$t$ のサンプリング。$v^*$ の定義。
6. **CFG 用の条件ドロップ率**（論文に記載なし。蒸留式 14 の前提）。
7. RL について:
   - $G$、正規化の方法、各 $\lambda$、$\beta_{\text{W2}}$、$K$、$g$、$t_{\text{end}}$ の推定、$C^{(k)}$ と $V^{(k)}$ の判定。
   - **frame-level stop supervision の実装**。
   - 報酬に使う ASR と SPK のモデル。
   - 更新するパラメータ。
8. 蒸留について:
   - 教師の CFG「1.0」の意味（式 15 の $\omega$ か、別の流儀か）。
   - 教師の積分ソルバ。$\Delta t$ と $\omega$ のサンプリング。
   - 生徒の初期化。LM を凍結するか。
9. 推論について:
   - ODE ソルバと時間刻みのスケジュール。stop の閾値。ストリーミングのチャンク長。
   - codec decoder をストリーミングで動かす方法。ONNX 書き出しの範囲。**CUDA Graph の有無**。
10. Hugging Face で公開されている重みがどれか（教師の NFE 10 か、蒸留版の NFE 1 か、RL 後か）。精度と速度で別のチェックポイントを使っている点（§5）。
11. LICENSE（本体、CuteTTS 由来の重み、Qwen3）。
12. 論文内の不整合: パラメータ数（80M / 86.5M / 157M）、LS-PC の WER（1.96 / 1.99 / 1.91）、表 5 の RTF の主張、式 (10) が空。
