# CuteTTS / CuteTTS-jp と Hojo-TTS-Light-V2 の VAE・Speaker Encoder 互換性検証、および tts-dataset/cutetts-ja-latents の構造調査

調査日: 2026-12-16（CPU、Mac）

## 結論

| 部品 | 判定 | 根拠（要点） |
|---|---|---|
| Speaker Encoder | **完全互換（同一）** | ファイル SHA256 が 3 者で一致（`d6e10801…51a7`）。221 テンソルすべてが完全一致。config も同一。実音声 5 本で cos 類似度 1.0000。参照音声の前処理（先頭 8 秒・16 kHz・2 秒未満は繰り返し・L2 正規化済み `embedding` を使用）もコード上同一 |
| Audio VAE encoder | **非互換** | 構造の幅が違う（`encoder_dim` 128 → 92、82.1M → 42.6M パラメータ）。同一テンソル 0 件。同じ音声の latent の cos は 0.74〜0.79、相対 L2 誤差は 0.88〜1.06 |
| Audio VAE decoder | **非互換** | 構造の幅が違う（`decoder_dim` 1536 → 1088、45.8M → 23.0M）。CuteTTS の latent を Hojo の decoder に入れると、mel L1 0.77〜1.50（正しい組み合わせでは 0.28〜0.47）、音量は約 −7 dB、speaker cos 0.53〜0.75（正しい組み合わせでは 0.84〜0.98） |
| latent 正規化 | **非互換** | `speech_bias_factor / speech_scaling_factor` は CuteTTS が −0.00215 / 0.41272、Hojo が 0.09558 / 0.30366。latent の std は CuteTTS 約 2.2〜2.4、Hojo 約 3.27〜3.29 |
| CuteTTS-jp の VAE / Speaker Encoder | 原本 CuteTTS と**ファイル単位で同一** | `weights/audio_vae/model.safetensors` の LFS SHA256 が `687ea1bf…cab7e` で一致。CuteTTS-jp は VAE を凍結したまま（D-003）で、再学習していない |

**総合判定: Speaker Encoder は完全互換、Audio VAE は非互換（encoder・decoder とも別物。同じ系統の構造を小さくして別に学習したもの）。**
形状（64 次元・12.5 Hz・24 kHz）は同じだが、latent 空間は別物である。

### cutetts-ja-latents の再利用可否

| 中身 | Hojo でそのまま使えるか |
|---|---|
| `speaker-v2/`（256 次元の埋め込み、float16） | **使える**。作成に使った Speaker Encoder と前処理が Hojo と同一 |
| `manifests-v2/`（text・split・voice cluster） | **使える**。VAE に依存しない |
| `latents-v2/`（CuteTTS VAE の posterior mean） | **そのままでは使えない**。Hojo の VAE で作り直す必要がある |

latent の作り直しには 2 つの方法がある（詳細は「再利用の方法」の節）。

1. 元音声（gol、tar 形式）を取得し直して Hojo の encoder で encode する（前処理を一からやり直す）。
2. **トランスコード**: 保存済みの CuteTTS latent を CuteTTS の decoder で波形へ戻し、Hojo の encoder で encode する。元音声は要らない。品質は下記の実測を参照。

## 調査対象と取得したファイル

| 対象 | ID / 版 | 取得したもの |
|---|---|---|
| Hojo | HF `HojoAI/Hojo-TTS-Light-V2`（大文字 V。`-v2` でも解決される）rev `5a9774bb…` | `cuda/audio_vae/*`、`cuda/speaker_encoder/*`、`config.json` など（別担当がリポジトリ全体 2.4 GB を同じキャッシュに取得済み） |
| CuteTTS 原本 | GitHub `OPPO-Mente-Lab/CuteTTS`、HF `OPPOer/CuteTTS` rev `1527d167…`（Apache-2.0） | `weights/audio_vae/*`（512 MB）、`weights/speaker_encoder/*`（105 MB）、config、README |
| CuteTTS-jp | GitHub `ayutaz/CuteTTS-jp`、HF `ayousanz/CuteTTS-jp` rev `a78b8713…`（CC-BY-SA-4.0） | config 類のみ（重みは LFS ハッシュで原本と同一と確認したため取得していない） |
| データ | HF datasets `tts-dataset/cutetts-ja-latents` rev `17c4f551…`（gated: manual） | README、各 `meta.json`、`latents-v2/shard-00002.{bin,idx}`（133 MB）、`latents-v2/*.idx`、`latents/*.idx`、`speaker-v2/shard-00000.{bin,idx}`（167 MB）、`speaker/shard-00000.idx`、`manifests-v2/all.jsonl`、`manifests-v2/all_clustered.jsonl` |

保存先はすべて HF 既定キャッシュ `~/.cache/huggingface/hub/`。この調査で新たに取得した量は約 1.33 GB（`models--OPPOer--CuteTTS` 616 MB、`datasets--tts-dataset--cutetts-ja-latents` 717 MB）。
GitHub の clone、復号した音声、一時ファイルは scratchpad（`/private/tmp/claude-1518468357/s/561026675884/scratchpad/vae/`）に置き、リポジトリには置いていない。

```bash
hf download OPPOer/CuteTTS README.md config.json weights/audio_vae/config.json \
  weights/audio_vae/model.safetensors weights/speaker_encoder/config.json weights/speaker_encoder/model.safetensors
hf download ayousanz/CuteTTS-jp README.md config.json weights/audio_vae/config.json weights/speaker_encoder/config.json
hf download tts-dataset/cutetts-ja-latents --repo-type dataset README.md latents-v2/meta.json latents/meta.json \
  speaker-v2/meta.json speaker/meta.json latents-v2/shard-00002.bin latents-v2/shard-00002.idx \
  speaker-v2/shard-00000.idx speaker-v2/shard-00000.bin manifests-v2/all.jsonl
hf download tts-dataset/cutetts-ja-latents --repo-type dataset latents-v2/shard-00000.idx latents-v2/shard-00001.idx \
  latents/shard-0000{0,1,2}.idx speaker/shard-00000.idx manifests-v2/all_clustered.jsonl
```

## 1. ファイル単位の比較（HF の LFS SHA256）

`curl https://huggingface.co/api/models/<repo>/tree/main?recursive=true` で得た LFS oid（ファイル内容の SHA256）を比較し、ローカルでも `shasum -a 256` で確認した。

| ファイル | CuteTTS 原本 | CuteTTS-jp | Hojo |
|---|---|---|---|
| audio_vae/model.safetensors | `687ea1bf…cab7e`（511.6 MB） | `687ea1bf…cab7e`（同一） | `8bccc2c2…cfe9`（262.4 MB、別物） |
| speaker_encoder/model.safetensors | `d6e10801…51a7`（104.8 MB） | 同一 | 同一 |
| tokenizer/tokenizer.model | `d1c3e51b…a644` | 同一 | 同一 |

## 2. 設定とコードの比較

### Audio VAE の config（`audio_vae/config.json`）

CuteTTS と Hojo で違うのは 2 項目だけで、ほかは同一（`sample_rate` 24000、`frame_rate` 12.5、`vae_dim` 64、`encoder_rates` [3,5,8,16]、`decoder_rates` [16,8,5,3]、`depthwise` true、`posterior_type` "sigma"、`fix_std` 0.15、`std_dist_type` "gaussian"）。

| 項目 | CuteTTS / CuteTTS-jp | Hojo |
|---|---|---|
| `encoder_dim` | 128 | **92** |
| `decoder_dim` | 1536 | **1088** |

Speaker Encoder の config は完全に同一（`channels` 1152、`emb_dim` 256、`sample_rate` 16000、`n_mels` 80 など）。

### コード

`model/audio_codec/model/{audio_vae.py, speaker_encoder.py, vae.py}` を CuteTTS 原本・CuteTTS-jp と `diff` した。

- `audio_vae.py`: コメント 1 行（"integration with CuteTTS" → "Hojo"）以外は同一。
- `speaker_encoder.py`: クラス名だけが違う（`FbankECAPAStudent` → `FbankECAPAEncoder`）。
- `vae.py`: 同一。
- CuteTTS 原本と CuteTTS-jp の codec コードは完全に同一。

つまり、**同じクラスを幅だけ変えて別に学習したもの**が Hojo の VAE である。Hojo の README も「codec は X-Codec-2.0 ベース」「codec を LEMAS、HiFiTTS-2、LibriTTS-R、FLEURS-R で学習」と書いており、別途学習したことと整合する。

### latent の正規化

Hojo（`model/modeling/model.py:139-144`）も CuteTTS も、forward の中で `(latent + speech_bias_factor) * speech_scaling_factor` を掛ける（`config.json` の `scale_acoustic_latent: true`）。VAE の出力（posterior mean）は正規化していない生の値で、cache にも生の値を入れる設計（CuteTTS-jp `src/cutetts/training/latents.py` の `encode_waveform` の docstring に明記）。

係数は TTS 重みに入っている。safetensors のヘッダを HTTP Range で読んで取り出した（`st_header.py`、重み本体は取得していない）。

| 出どころ | `speech_bias_factor` | `speech_scaling_factor` | 対応する latent の std（= 1/scale） |
|---|---|---|---|
| `OPPOer/CuteTTS` `weights/tts/model.safetensors` | −0.0021515 | 0.4127216 | 2.423 |
| `ayousanz/CuteTTS-jp` `weights/tts/model.safetensors` | −0.0021515 | 0.4127216 | 2.423（原本と同じ） |
| Hojo `cuda/llm/model.safetensors` と `cuda/audio_vae/latent_stats.json` | 0.0955761 | 0.3036611 | 3.293（`latent_stats.json` の `std` 3.2931、`mean` −0.0956） |

## 3. state_dict の比較

`scripts/research/` には置かず scratchpad の `sd_compare.py` で、キー集合・shape・dtype・テンソルごとの SHA256 を比べた。

```
# Audio VAE: CuteTTS vs Hojo
n_keys 243 243 common 243 only_a 0 only_b 0
[decoder] keys 122/122 same_shape=5 identical=0 params a=45.83M b=23.03M dtypes=float32  max|diff|(same-shape)=2.981 max rel L2=4.362
[encoder] keys 121/121 same_shape=4 identical=0 params a=82.06M b=42.57M dtypes=float32  max|diff|(same-shape)=1.903 max rel L2=1.934

# Speaker Encoder: CuteTTS vs Hojo
n_keys 221 221 common 221
bn/conv/layer1..4/linear/pooling: すべて identical（221/221）、max|diff| = 0
```

- VAE のキー名は 243 個すべて一致する（weight norm の `weight_g / weight_v` 形式、float32）。ただし shape が一致するのは encoder 4 個・decoder 5 個だけ（入出力の端の層）で、それらも値は一致しない（相対 L2 誤差 1.9〜4.4）。
- キー名が同じなので「同じモデル」に見えやすいが、中身は別物である。

## 4. 振る舞いの比較

スクリプト: `scripts/research/vae_compat_check.py`、`vae_latent_map.py`、`vae_transcode_check.py`（リポジトリの codec コードを import するだけで、変更はしない）。
実行環境: リポジトリの `.venv`（Python 3.11、torch 2.7.1 CPU）。最初の実行だけ scratchpad の一時 venv（torch 2.15.0 CPU）で行い、その後削除した。

```bash
C=~/.cache/huggingface/hub/models--OPPOer--CuteTTS/snapshots/1527d1674a8903d43cd92bb8fed7cc11f773f4d5
H=~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3
D=~/.cache/huggingface/hub/datasets--tts-dataset--cutetts-ja-latents/snapshots/17c4f55125c16f7e1111d2354e70eb6dea213d29
T=~/.cache/huggingface/hub/datasets--ayousanz--tsukuyomi-chan-ljspeech/snapshots/b90c1e125903863739970d36d35836683278e7a9/wavs
python -I scripts/research/vae_compat_check.py --cute $C --hojo $H --ds $D \
  --wav $T/VOICEACTRESS100_00{4,5}.wav $T/VOICEACTRESS100_010.wav fleurs_m0.wav fleurs_m1.wav --out <scratchpad>/out
python -I scripts/research/vae_latent_map.py --cute $C --hojo $H --wav $T/*.wav fleurs_m0.wav fleurs_m1.wav
python -I scripts/research/vae_transcode_check.py --cute $C --hojo $H --ds $D --n_ds 12 --wav ...
```

音声には、手元キャッシュにある実音声を使った。

- つくよみちゃんコーパス（`ayousanz/tsukuyomi-chan-ljspeech`、女性、22.05 kHz）を 24 本。
- FLEURS ja_jp test の男性話者 2 本（16 kHz、9〜10 秒）。

いずれも 24 kHz へリサンプルし、ピークを 0.9 に揃えた。

指標は次のとおり。

- mel L1: 24 kHz・n_fft 1024・hop 256・80 mel の log10 mel の平均絶対差。小さいほど良い。
- speaker cos: 共通の Speaker Encoder で、原音声と復号音声の埋め込みの cos。
- RMS: dB。

### 4.1 同じ音声を両方の VAE で encode（latent の比較）

| 音声 | T | 相対 L2 ‖h−c‖/‖c‖ | cos | 次元ごとの相関（平均） |
|---|---:|---:|---:|---:|
| VOICEACTRESS100_004 | 69 | 0.984 | 0.789 | 0.751 |
| VOICEACTRESS100_005 | 132 | 1.061 | 0.768 | 0.744 |
| VOICEACTRESS100_010 | 54 | 1.014 | 0.755 | 0.705 |
| fleurs_m0（男性） | 131 | 0.909 | 0.740 | 0.662 |
| fleurs_m1（男性） | 111 | 0.882 | 0.748 | 0.645 |

- latent の統計（実音声 5 本）: CuteTTS は mean −0.037・std 2.20、Hojo は mean −0.103・std 3.27。Hojo の値は `latent_stats.json`（−0.0956 / 3.293）と合う。
- 同じ番号の次元どうしの相関は平均 0.73 で、無関係ではない。Hojo の VAE は CuteTTS の VAE を初期値や教師にして作られた可能性がある（推測）。ただし、同一の空間とは言えない。

### 4.2 復号の比較（同じ latent を両方の decoder へ）

最初の 5 本の結果。cc = CuteTTS で encode し CuteTTS で decode、hh = Hojo で encode し Hojo で decode、c→H = CuteTTS で encode し Hojo で decode、h→C = その逆。値は「mel L1 / speaker cos / RMS dB」。原音声の RMS は −17.5、−19.8、−16.7、−19.7、−21.6 dB。

| 音声 | cc | hh | **c→H（データセット流用に相当）** | h→C |
|---|---|---|---|---|
| _004 | 0.325 / 0.971 / −17.3 | 0.384 / 0.971 / −17.9 | **1.250 / 0.748 / −25.0** | 0.811 / 0.797 / −13.7 |
| _005 | 0.289 / 0.966 / −19.6 | 0.311 / 0.977 / −20.1 | **1.342 / 0.646 / −27.1** | 0.785 / 0.839 / −15.2 |
| _010 | 0.328 / 0.948 / −16.4 | 0.362 / 0.966 / −17.2 | **1.310 / 0.753 / −24.4** | 0.749 / 0.816 / −13.9 |
| fleurs_m0 | 0.475 / 0.911 / −20.4 | 0.346 / 0.858 / −19.6 | **0.928 / 0.650 / −26.3** | 0.710 / 0.619 / −13.1 |
| fleurs_m1 | 0.456 / 0.838 / −22.2 | 0.331 / 0.873 / −21.4 | **0.766 / 0.531 / −27.2** | 0.681 / 0.632 / −15.5 |

- 正しい組み合わせ（cc、hh）は、どちらも原音声に近い（mel L1 0.28〜0.48、speaker cos 0.84〜0.98、RMS 差 1 dB 以内）。
- 組み合わせを入れ替えると、mel L1 が 2〜4 倍になり、speaker cos も大きく落ちる。音量は、c→H では一貫して約 −7 dB、h→C では約 +4〜6 dB ずれる。latent のスケールの違い（std 2.2 対 3.3）と整合する。
- 2 つの正しい復号どうしの差 mel L1(cc, hh) は 0.25〜0.53。これに対し、c→H と cc の差は 0.86〜1.31 だった。

### 4.3 線形（アフィン）写像で救えるか

`vae_latent_map.py`: つくよみちゃん 24 本と FLEURS 男性 2 本で、CuteTTS latent を Hojo latent へ移すアフィン写像（65×64、ridge 1e-2）を、クリップ単位で学習用 19 本・評価用 7 本に分けて推定した。

```
train clips=19 frames=1550, test clips=7
affine R2 train=0.880 test=0.854
identity (no map) R2 test=0.518
```

| 評価用の音声 | cc | hh | c→H（写像なし） | 写像(c)→H |
|---|---|---|---|---|
| _002 | 0.325 / 0.972 | 0.354 / 0.970 | 1.337 / 0.684 | 0.537 / 0.924 |
| _006 | 0.326 / 0.955 | 0.352 / 0.968 | 1.233 / 0.665 | 0.571 / 0.898 |
| _010 | 0.328 / 0.948 | 0.362 / 0.966 | 1.310 / 0.753 | 0.566 / 0.906 |
| _014 | 0.344 / 0.929 | 0.414 / 0.903 | 1.138 / 0.654 | 0.571 / 0.880 |
| _018 | 0.334 / 0.960 | 0.356 / 0.961 | 1.287 / 0.710 | 0.600 / 0.898 |
| _022 | 0.278 / 0.975 | 0.280 / 0.976 | 1.499 / 0.690 | 0.451 / 0.938 |
| fleurs_m1（学習にない男性） | 0.456 / 0.838 | 0.331 / 0.873 | 0.766 / 0.531 | 0.490 / **0.389** |

（値は mel L1 / speaker cos）

- 線形写像で、mel L1 は 1.2〜1.5 から 0.45〜0.60 まで縮む。ただし、直接 encode した hh（0.28〜0.41）には届かない。
- 学習に含まれない話者では、speaker cos が 0.39 まで崩れた。
- このため、線形写像による流用は勧めない（このデータは 1 話者に偏っており、多話者で学習すれば改善する余地はあるが、検証していない）。

### 4.4 データセットの latent を Hojo の decoder で復号

`latents-v2/shard-00002` のうち、40〜150 フレームで speaker 埋め込みがある 8 発話を復号した（同じゲームの 1 話者に偏っている）。「保存済み埋め込み」とは、`speaker-v2` に入っている元音声由来の埋め込みのこと。

| 発話（末尾） | T | RMS dB（CuteTTS dec / Hojo dec） | spectral flatness（同） | mel L1(CuteTTS dec, Hojo dec) | spk cos（保存済み埋め込みと CuteTTS dec） | spk cos（保存済み埋め込みと Hojo dec） | 再 encode 相対 L2（Hojo enc / CuteTTS enc） |
|---|---:|---|---|---:|---:|---:|---|
| x12-0030 | 56 | −20.4 / −26.3 | 0.0125 / 0.0028 | 1.033 | 0.952 | 0.724 | 0.843 / 0.159 |
| x12-0050 | 87 | −21.0 / −27.1 | 0.0318 / 0.0065 | 0.986 | 0.955 | 0.797 | 0.795 / 0.159 |
| x12-0090 | 51 | −20.9 / −28.1 | 0.0141 / 0.0040 | 1.199 | 0.933 | 0.755 | 0.914 / 0.146 |
| x17-0150 | 81 | −20.2 / −27.7 | 0.0367 / 0.0084 | 1.070 | 0.946 | 0.688 | 0.936 / 0.181 |
| x17-0170 | 41 | −22.2 / −29.7 | 0.0232 / 0.0061 | 1.163 | 0.925 | 0.597 | 0.945 / 0.160 |
| x17-0210 | 100 | −22.9 / −29.6 | 0.0350 / 0.0096 | 1.106 | 0.968 | 0.626 | 0.874 / 0.154 |
| x18-0250 | 57 | −22.9 / −30.0 | 0.0198 / 0.0026 | 1.125 | 0.933 | 0.636 | 0.917 / 0.168 |
| x19-0040 | 61 | −21.9 / −28.7 | 0.0281 / 0.0076 | 1.102 | 0.964 | 0.736 | 0.830 / 0.153 |

- CuteTTS の decoder で復号すると、保存済みの埋め込みと cos 0.93〜0.97 になる。CuteTTS-jp の P1c 実測（平均 0.939）と合う。データセットが CuteTTS の VAE で作られたことの、振る舞い上の裏付けになる。
- Hojo の decoder で復号すると、波形は出る（無音や発散ではない）が、音量が約 7 dB 小さく、spectral flatness が 1/4〜1/5 になる（倍音構造が崩れ、こもった音）。speaker cos も 0.60〜0.80 に落ちる。「音として成立はするが、別の音になる」という状態である。
- 再 encode の自己整合性（CuteTTS で復号した波形を encode し直し、元の latent と比べる）は、CuteTTS の encoder で相対 L2 0.15〜0.18、Hojo の encoder で 0.80〜0.95 だった。
- データセットの latent の統計（shard-00002、24,612 発話・1,042,048 フレーム）は mean −0.076・std 2.314・min −20.5・max 17.3、NaN は 0 件。CuteTTS の分布（std 2.2〜2.4）と一致し、Hojo の分布（std 3.29）とは一致しない。

### 4.5 トランスコード（データセット latent → CuteTTS decoder → Hojo encoder）

`vae_transcode_check.py` で 2 つを測った。

- 実音声 10 本（つくよみちゃん 8 本、FLEURS 男性 2 本）: 原音声を Hojo で直接 encode した latent（hh）と、CuteTTS で encode→decode してから Hojo で encode した latent（tc）を比べた。
- データセットの latent 12 発話: トランスコードしてから Hojo の decoder で復号した。shard-00002 は 1 ゲーム分しか入っていないので、話者の幅は狭い。

| 実音声 n=10（平均 / 最小 / 最大） | 値 |
|---|---|
| mel L1（原音声と hh を Hojo で復号） | 0.346 / 0.311 / 0.400 |
| mel L1（原音声と tc を Hojo で復号） | 0.398 / 0.340 / 0.481 |
| mel L1（原音声と cc を CuteTTS で復号、参考） | 0.345 / 0.289 / 0.475 |
| speaker cos（hh） | 0.950 / 0.858 / 0.980 |
| speaker cos（tc） | 0.911 / 0.744 / 0.968 |
| speaker cos（cc、参考） | 0.941 / 0.838 / 0.980 |
| latent の相対 L2 ‖tc − hh‖/‖hh‖ | 0.247 / 0.176 / 0.499 |
| latent の cos(tc, hh) | 0.961 / 0.869 / 0.985 |

| データセット latent n=12（平均 / 最小） | 値 |
|---|---|
| speaker cos（保存済み埋め込みと CuteTTS dec） | 0.935 / 0.869 |
| **speaker cos（保存済み埋め込みと、トランスコード後に Hojo dec）** | **0.892 / 0.818** |
| speaker cos（保存済み埋め込みと、そのまま Hojo dec、参考） | 0.685 / 0.528 |
| RMS dB（CuteTTS dec / トランスコード後） | −21.8 / −21.9（音量のずれは解消） |
| mel L1（CuteTTS dec とトランスコード後） | 0.259 / 0.200 |

- トランスコードした latent は、直接 encode した latent と cos 0.96（相対 L2 0.25）まで近づく。
- 復号品質は直接 encode より少し落ちる（mel L1 は +0.05、speaker cos は −0.04）。最悪のケース（男性話者）では speaker cos 0.744 まで落ちる。
- そのまま流用した場合（speaker cos 0.685、音量 −7 dB）と比べると大幅に良く、**初期の実験用、または元音声を取り直すまでのつなぎとしては実用的な水準**である。
- 一方で、CuteTTS の VAE の往復劣化と Hojo の VAE の劣化が重なる。最終学習用としては、(a) 元音声から encode し直す方が望ましい。
- ASR による CER は今回測っていない。採用する前に、kotoba-whisper などで CER を確かめるとよい。

## 5. cutetts-ja-latents の構造

### 全体（dataset card と tree）

- 公開状態は public で、**gated: manual**（申請して承認される必要がある）。`license: other`（moespeech-license、`ayousanz/moe-speech-plus/LICENSE.md` へのリンク）。
- 申請フォームの項目: 利用目的（自由記述）、「元データセットのライセンスに同意する」、「復元音声を公開しないことに同意する」。
- 今回は、tts-dataset org のメンバーとして `hf auth` 済みのアカウントで取得できた。未認証だと 401 相当のメッセージ（"Access ... is restricted"）が返る。
- 版は v1（`latents/`、`speaker/`、`manifests/`）と v2（`latents-v2/`、`speaker-v2/`、`manifests-v2/`）の 2 つがある。dataset card の本文は v1 の説明のまま。
- v2 は CuteTTS-jp の「S1 v2」（話者あたり発話数の密度で 8 ゲームを選び直したもの、2026-09-02）に当たる。

| ディレクトリ | ファイル | サイズ |
|---|---|---|
| `latents-v2/` | shard-00000〜00002 の `.bin` と `.idx`、`meta.json` | 1.07 + 1.07 + 0.13 GB |
| `speaker-v2/` | shard-00000 の `.bin` と `.idx` | 147 MB + 20 MB |
| `manifests-v2/` | `all.jsonl`（166 MB）、`all_clustered.jsonl`（199 MB）、`gol.jsonl`（= all）、`moe.jsonl`（0 バイト） | |
| `latents/`（v1） | shard-00000〜00002 | 1.07 + 1.07 + 0.28 GB |
| `speaker/`（v1） | shard-00000 | 131 MB |
| `manifests/`（v1） | `all`、`all_clean`、`all_clustered`、`gol`、`moe`（0 バイト） | 115〜158 MB |

### 保存形式（CuteTTS-jp `src/cutetts/training/latents.py`、`cache_format: shard-v1`）

- `.bin`: ヘッダの無い float16 の生バイト列を連結したもの。発話 1 件は `[frames, row_dim]` の行優先。
- `.idx`: 1 行 1 件の TSV `"<utterance_id>\t<byteオフセット>\t<frames>\n"`。改行で終わらない末尾行は書きかけなので捨てる。同じ ID が複数あれば最後の行が有効。
- 実際に検証した: `latents-v2/shard-00002.idx` の先頭は `gol:F57F…DA6E:02-00-x12-0030.wav 0 56`、次の行のオフセットは 7168（= 56×64×2）。`speaker-v2` は 1 件 512 バイト（256×2）で、frames 列は常に 1。

`meta.json`（latents-v2）:

```json
{"vae_checkpoint_sha256": "687ea1bf0f056cae594853dab2207fb113c3b34ba4120a715a941b365b0cab7e",
 "preprocessing_version": "p1e-v1", "sample_rate": 24000, "latent_dim": 64, "dtype": "float16",
 "cache_format": "shard-v1", "record_kind": "acoustic_latent", "row_dim": 64, "frame_rate": 12.5}
```

`meta.json`（speaker-v2）: `speaker_encoder_sha256` = `d6e108014acef5063f47ad572395bac4d9b90c9c0fffc4a5b871d8b4b6ce51a7`（= Hojo の speaker encoder）、`sample_rate` 16000、`embedding_dim` 256、`dtype` float16。

- `vae_checkpoint_sha256` は CuteTTS 原本の VAE ファイルの SHA256 と一致し、Hojo の VAE（`8bccc2c2…`）とは一致しない。作成に使った VAE の版がメタデータで確定する。
- CuteTTS-jp の reader は、この SHA256 が実際の VAE と食い違うと `CacheMetaMismatch` を投げる設計である。Hojo の VAE を指定すると、意図どおりに拒否される。

### 中身（実測）

- **latent**: posterior mean（`AudioVAE.encode(...).mode()`。`posterior_type="sigma"` なので決定的）を正規化せずに float16 で保存している。形状は `[T, 64]`、T = ceil(24 kHz のサンプル数 / 1920)。
  - shard-00002 の 1 発話あたりのフレーム数: 中央値 37、最小 13、最大 204（1.0〜16.3 秒）。
- **件数**:
  - latents-v2: 3 シャードで 286,864 発話（138,442 + 123,810 + 24,612）、ID の重複なし、合計 395.98 時間。
  - speaker-v2: 286,864 件、L2 ノルムは 0.9999〜1.0001（正規化済みの `embedding`）。
  - v1: latents・speaker とも 255,598 件、latent は 18,944,726 フレーム（421 時間）。
- **manifest**（`manifests-v2/all_clustered.jsonl`、286,864 行。latents-v2 と ID が 1 対 1 で対応）:
  - キー: `utterance_id`、`dataset_id`（全件 `gol`）、`audio_ref`（`data/raw/gol/tars/<game>[_partN].tar::<speaker>/<file>.wav`）、`text_raw`、`text_normalized`（raw と違うのは 15 件だけ）、`speaker_id`（表示名のハッシュで、声の識別子ではない）、`duration`、`sample_rate`（元音声は 44.1k や 48k）、`language`、`voice_cluster_id`、`split_group_id`、`split`、`game_id`。
  - **読み（カナや音素）の列は無い**。読みが要るなら、別途 G2P で付ける必要がある。
  - 8 ゲーム、`speaker_id` 632 個、`voice_cluster_id` 548 個。
  - split（clustered 版）: train 235,016 発話・325.9 時間 / dev-seen 6,132・8.5 時間 / test-seen 6,224・8.6 時間 / dev-zero-shot 11,267・16.3 時間 / test-zero-shot 28,225・33.5 時間。
  - `all.jsonl` は `voice_cluster_id` が無い暫定の split（speaker_id 単位、train 343.4 時間）。**学習には `all_clustered.jsonl` の split を使う**（CuteTTS-jp D-015）。
  - `moe.jsonl` は 0 バイトで、moe-speech は入っていない（gol だけ）。

### 利用条件・アクセス条件

- HF で申請し、手動で承認される必要がある（gated: manual）。
- 元データ（`midralab/gol-dataset`。これ自体も gated: manual）と MoeSpeech LICENSE がそのまま適用される。
  - 利用は日本の著作権法第 30 条の 4 の範囲に限られる。
  - 「公開」には Discord や X の非公開アカウントへの投稿も含まれる。
  - データの一部でも公開すれば、改変していても再配布とみなされる。
  - **学習したモデルの公開は、再配布とみなされない**。
- dataset card が明記している禁止事項:
  - 潜在表現から復元した音声を公開・再配布すること（往復 CER の中央値は 0.00%、speaker cos 0.939 で、知覚上ほぼ元の音声になるため）。
  - 話者識別子と、その声を再現した音声を対応づけて公開すること。
  - 実在のキャラクター名・声優名・出典元を明らかにして公開すること。
- 今回の検証で復号した音声は scratchpad にだけ置いており、公開していない。Hojo 向けにトランスコードした latent も、同じ条件が引き継がれると考えるべきである（派生物）。

## 6. 再利用の方法（推奨）

1. **`speaker-v2/` と `manifests-v2/all_clustered.jsonl` は、そのまま使う。**
   - 埋め込みは Hojo の `FbankECAPAEncoder` の出力（`embedding`、L2 正規化済み）と同一で、前処理も同一である。
   - 読み込むときは float16 から float32 に変換するだけでよい。
2. **latent は Hojo の VAE で作り直す。** 方法は 2 つ。
   - (a) **元音声から encode する（最良の品質）。**
     - gol の該当 8 ゲームの tar（`audio_ref` に tar 名とメンバーのパスが入っている）を取り直し、24 kHz に変換して Hojo の encoder の posterior mean を保存する。
     - CuteTTS-jp の S1 前処理（v1・5 ゲーム）は、vast.ai の RTX 3090 で約 9 時間・$2.8、元音声は 215 GB だった。Hojo の encoder は約半分の大きさ（42.6M 対 82.1M）なので、計算量は同じか少ない。費用の大半は tar の転送と音声のデコードである。
     - speaker 埋め込みはすでにあるので、計算しなくてよい。
   - (b) **トランスコードする（元音声が要らない）。**
     - `latents-v2` の 2.3 GB を取得し、CuteTTS の decoder で復号してから Hojo の encoder で encode する。
     - 品質は 4.5 節を参照。CuteTTS の VAE の往復劣化（P1c 実測で speaker cos 0.939、CER +0.58 ポイント）が、学習の目標に焼き込まれる。
3. 書き出し形式は、CuteTTS-jp の shard-v1 をそのまま使える。`meta.json` の `vae_checkpoint_sha256` に Hojo の VAE の SHA256（`8bccc2c2cdcae3797686fff154e3fbacc6e47ad2186da8b15880da17b981cfe9`）を入れ、CuteTTS の VAE で作った cache と混ざらないようにする。
4. 正規化は cache に入れない。Hojo の `speech_bias_factor` 0.09558 と `speech_scaling_factor` 0.30366 が forward で掛かる。日本語データで統計を取り直す場合も、cache は生の値のまま保つ。
5. 採らない案
   - CuteTTS の latent をそのまま Hojo の DiT に学習させ、推論で CuteTTS の decoder を使う案: Hojo の事前学習済み LM / DiT / locenc は Hojo の latent 空間で学習されている。latent 空間ごと差し替えることになるので事前学習の利点が減り、さらに ONNX ストリーミング decoder（`onnx/audio_vae_decode_chunk.onnx`、Hojo の幅 1088 で書き出し済み）の作り直しも要る。
   - 線形写像で流用する案: 4.3 節のとおり、品質と汎化が足りない。

## 再現用ファイル

- `scripts/research/vae_compat_check.py`: 構造（config の差、パラメータ数）、実音声での encode / decode の交差比較、データセット latent の統計と復号、speaker 埋め込みの照合。
- `scripts/research/vae_latent_map.py`: アフィン写像の R² と、写像後の復号品質。
- `scripts/research/vae_transcode_check.py`: トランスコードの品質。
- scratchpad の補助スクリプト（リポジトリ外）:
  - `sd_compare.py`: state_dict のキー・shape・dtype・テンソルごとの SHA256・最大絶対差・相対 L2。
  - `st_header.py`: HTTP Range で safetensors のヘッダとスカラー値だけを読む。
