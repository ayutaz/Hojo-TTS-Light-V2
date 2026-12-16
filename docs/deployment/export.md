# 学習後の重みを公式形式（HF パッケージと ONNX）に書き戻す

対象コード: `hojo_jp/export/`（テストは `tests/export/`）
確認日: 2026-12-16（torch 2.7.1、transformers 4.57.3、onnx 1.23.2、onnxruntime 1.23.2）

## 0. 要点

- `export_hf_package(state_dict_or_model, tokenizer, out_dir, base_snapshot)` は、学習後の重みを公開パッケージと同じ構成・キー名・dtype で書き出す。出力は公式の `infer.py`（CUDA）と `onnx/infer.py`（CPU）がそのまま読める。公式ファイルは変更しない。
- 往復テスト: 公開重みを読み込んでそのまま書き出すと、全 636 テンソル（llm 84、adapters 3、dit 61、locenc 24、VAE 243、ECAPA 221）が dtype・shape・値まで完全に一致した。`config.json` と tokenizer などの小さなファイルはバイト単位で一致した。`OnlineWavTtsModel.state_dict()` から書き出した場合も一致した。
- ONNX: prefill、decode（KV 容量 256/512/1024）、DiT 1-step を torch から作り直せる。torch 2.7.1 では、作り直したグラフは公開 ONNX と **入出力・opset 17・ノード・初期化子名まで同一** になる。
  - DiT は値も含めて同一（出力誤差 0）。
  - Qwen の prefill / decode は、公開 ONNX が **fp32 のマスター重み** から作られている。一方、公開の torch 重み（`cuda/llm`）は bf16 である。そのため、torch 重みから作り直すと LM の初期化子の値だけが bf16 の丸め分ずれる（下の表）。公開 ONNX の重みを作り直したグラフに移植すると、出力は公開 ONNX と完全に一致する（誤差 0）。
- 書き出したパッケージ（ONNX を作り直したもの）で、`onnx/infer.py` の CPU 合成が 1 文通った。

## 1. 使い方

```python
from hojo_jp.export import export_hf_package

export_hf_package(
    model,  # OnlineWavTtsModel、またはその state_dict
    None,  # None なら base の tokenizer をそのまま使う
    "exported_ja",  # 空のディレクトリ
    "<base パッケージ>",  # 公開スナップショット、または hojo_jp.tokenizer の拡張パッケージ
    onnx_mode="export",  # "export"（作り直す）/ "copy" / "none"
    extra_meta={"checkpoint": "step_20000.pt", "step": 20000},
)
# python infer.py --hf_model exported_ja ...
# python onnx/infer.py --hf_model exported_ja ...
```

CLI もある。

```bash
python -m hojo_jp.export package --state ckpt.pt --base <snapshot> --out exported_ja
python -m hojo_jp.export onnx --hf-model exported_ja --vae-source <snapshot>/onnx   # ONNX だけ作り直す
python -m hojo_jp.export verify-onnx --hf-model exported_ja --ref <snapshot>/onnx   # 公開 ONNX と比べる
```

`--state` には `.safetensors`、または `{"model": state_dict}` 形式の torch チェックポイントを渡す（`weights_only=True` で読む）。

学習の checkpoint（`hojo_jp.train` が書く `step-XXXXXXXX.pt`）は numpy の乱数状態も持つので、`weights_only=True` では読めない。自分たちの学習が書いたファイルに限り `--trusted-checkpoint` を付ける。J1 の checkpoint は学習した重みだけを持つ（`checkpoint.model_state: trainable`）ので、凍結した VAE・ECAPA などを base から補う `--allow-missing` も要る。補ったキーは `hojo_jp_export.json` に残る。

```bash
python -m hojo_jp.export package --trusted-checkpoint --allow-missing \
  --state /workspace/runs/j1_prod/checkpoints/step-00120000.pt \
  --base /root/.cache/hojo_jp/packages/hojo-v2-92d903c8-kana-related-s0 \
  --out /workspace/export/j1_prod_step120000 --onnx export
```

## 2. `export_hf_package` の仕様

### 2.1 受け付ける state dict

- `OnlineWavTtsModel` のキー（`lm.model.*`、`audio_diffusion_head.*` など）と、パッケージのキー（`qwen_backbone.*`、`head.*`）のどちらでもよい。対応は `hojo_jp/export/layout.py` にあり、`model/hf_load.py::merge_online_tts_weights` の逆になっている。
  - `lm.model.*` は `qwen_backbone.*` に、`audio_diffusion_head.*` は `head.*` になる。`vae_to_lm.*`、`vae_input_norm.*`、`lm_speaker_linear.*`、`stop_predictor.*`、`speech_*_factor` は名前を変えない。
- `module.`、`_forward_module.`（DDP / Fabric）、`_orig_mod.`（torch.compile）の接頭辞は外す。
- 書き出さないキー: `lm.lm_head.weight`（embedding と tie されている）、`audio_head.*`（未使用）、`wav_encoder.*` と `speaker_encoder.*`（凍結。base からコピーする）。
- LoRA のキー（`lora_` など）はエラーにする。先に `merge_and_unload` すること。知らないキーもエラーにする。
- base にあるテンソルが state dict に無い場合はエラーにする。`allow_missing=True` を指定すると base から補い、補ったキーをメタ情報に記録する。

### 2.2 書き出すファイル

| ファイル | 扱い |
|---|---|
| `cuda/llm/model.safetensors` | state dict から作り直す。dtype は base の各テンソルに合わせる（LM は bf16、`speech_*_factor` は fp32）。fp32 のマスター重みを渡しても bf16 にして保存する |
| `cuda/llm/online_adapters.safetensors`、`cuda/dit/model.safetensors` | state dict から作り直す（fp32） |
| `cuda/locenc/model.safetensors` | state dict に `locenc.*` があれば作り直す。無ければ base からコピーする（V2 の推論経路では使わない） |
| `config.json` | バイト単位でコピーする。embedding の行数が base の `extended_vocab_size` と違うときだけ、その値を書き換える |
| `export_meta.json` | バイト単位でコピーする。テンソルの数や要素数が変わったときだけ、該当する `*_tensors` と `*_numel_m` を更新する |
| `tokenizer/` | `tokenizer=None` なら base のものを、ディレクトリを渡せばその中身をコピーする。tokenizer オブジェクトを渡した場合は `save_pretrained` で書き出す |
| `cuda/audio_vae/`、`cuda/speaker_encoder/`、`README.md`、`.gitattributes` | base から実体をコピーする（シンボリックリンクはたどって中身をコピーし、リンクは作らない）。safetensors のメタデータ（ECAPA の `{"format": "pt"}`）もそのまま残る |
| `onnx/` | `onnx_mode` で決める（3 節） |
| `hojo_jp_export.json` | 新規。由来の記録（2.4 節）。公式コードは読まない |

- `out_dir` が空でなければ `FileExistsError` にする（上書きしない）。
- テンソルの shape は base と一致しなければならない。例外は `qwen_backbone.embed_tokens.weight` の行数で、増やすことだけを許す。

### 2.3 語彙を拡張した場合（`hojo_jp.tokenizer` との分担）

語彙拡張そのもの（SentencePiece モデルへのピースの追記、新しい行の初期化、`config.json` の `hojo_jp` キーへの記録）は `hojo_jp.tokenizer` が担当する（`docs/architecture/tokenizer.md`）。この exporter は同じ処理を持たない。

- **推奨する流れ**: `export_extended_hf_package` で作った拡張パッケージ（`extended_vocab_size` = 16428、embedding 16428 行）から学習する。書き戻すときは、その拡張パッケージを `base_snapshot` に渡し、`tokenizer=None` にする。tokenizer と `config.json`（`extended_vocab_size` と `hojo_jp` の記録）はそのまま引き継がれる。拡張パッケージは変わらないファイルをシンボリックリンクで持つが、出力にはすべて実体がコピーされる。配布物として安全に動かせる。
- 元の公開パッケージを base にして、`extend_tokenizer_dir` で作った tokenizer ディレクトリを渡す場合: `config.json` の `architecture.extended_vocab_size` だけを embedding の行数に書き換える。公式のローダは、この値の行数で backbone を作り、`qwen_backbone.*` を strict にロードする。そのため、この値は embedding の行数と一致している必要がある。
- tokenizer の長さが embedding の行数と違う場合はエラーにする。公式ローダは `len(tokenizer)` に合わせて resize するので、黙って行が平均値で増えたり、ロードに失敗したりするのを防ぐ。
- embedding は ONNX に含まれない（prefill の入力は `inputs_embeds`）。したがって、語彙の拡張だけなら ONNX は作り直さなくてよい（`onnx_mode="copy"` が通る）。

### 2.4 メタ情報（`hojo_jp_export.json`）

- `created_at`（UTC）
- `base`: パス、`repo_id`、`revision`（HF キャッシュのスナップショットなら自動で取る）、base の `export_meta.json` の中身
- `training`: `git_commit`（既定は `git rev-parse HEAD`。`training_commit=` で上書きできる）、`git_dirty`
- `vocab`: base と出力の語彙数
- `filled_from_base`: base から補ったテンソル
- `onnx`: モードと書き出したファイル
- `extra`: 呼び出し側が渡した任意の情報（チェックポイントのパス、ステップ数など）
- `files`: 全ファイルの sha256 とサイズ

## 3. ONNX

### 3.1 モード

| `onnx_mode` | 動作 |
|---|---|
| `"export"`（既定） | パッケージを書いた後、公式ローダでそれを CPU / fp32 で読み込む。そこに渡された state dict の値（fp32 のマスター重みならその精度のまま）を上書きして、prefill、decode ×3、DiT を作り直す。VAE のグラフ（`audio_vae_decode_chunk.onnx` と `.json`）は VAE が凍結されているので base からコピーする |
| `"copy"` | base の `onnx/` をコピーする。ONNX に焼き込まれるテンソル（Qwen の層、`vae_to_lm`、`vae_input_norm`、DiT）が base と違えばエラーにする。embedding、`lm_speaker_linear`、`stop_predictor`、`speech_*_factor` は torch 側で計算するので、変わっていてもよい |
| `"none"` | `onnx/` を書かない（CUDA の `infer.py` だけで使う場合） |

### 3.2 作り方

- 公式のラッパ（`onnx/cpu/sessions/wrappers.py` の `QwenPrefill`、`QwenDecodeStep`、`DitFrame`）をそのまま使う。ファイルのパスから読み込むので、`onnx/` を `sys.path` に入れない。
- `replace_rms_norm_for_onnx` で RMSNorm を置き換えた deep copy を、`torch.onnx.export(..., dynamo=False, opset_version=17, do_constant_folding=True)` で書き出す。
- 入出力名は公開 ONNX と同じにする。
  - prefill: `inputs_embeds` → `hidden`, `present_{k,v}_{0..6}`。`seq` 軸は動的。トレース時の系列長は 96（公開の json の `example_seq`）。
  - decode: `latent`, `position`, `past_{k,v}_{0..6}` → `hidden`, `present_{k,v}_{0..6}`。
  - DiT: `noise`, `hidden`, `previous`, `times`, `delta`, `strength`, `step_condition`, `modulation` → `scaled_latent`。
- `hojo_qwen_prefill.json` と `hojo_qwen_decode_{256,512,1024}.json` は、モデルの設定から作る。公開のものと JSON として一致する。
- `vae_to_lm` と `vae_input_norm` は、パッケージでは fp32 で保存されている。しかし `OnlineWavTtsModel` は、これらを LM の dtype（bf16）で作る。そこで `load_cpu_model` では、ロードした後に fp32 の値で読み直す。公開の decode ONNX の値（fp32）と一致させるためである。

### 3.3 公開 ONNX との一致（公開の torch 重みから作り直した結果）

入力: 実際の embedding 行で作った長さ 57 の prefix、それに続く decode（position 57）、DiT は prefill の hidden と、話者条件つきの modulation。誤差は全出力（hidden と KV）の最悪値。`hojo_jp/export/verify.py::compare_onnx_dirs` で出した。

| グラフ | I/O・opset | ノード・初期化子名 | 値が違う初期化子 | 公開 ONNX との差（最大絶対誤差 / 最大値比 / 最小コサイン） | 同じ重みの torch ラッパとの差（最大値比） | 公開の重みを移植したときの差 |
|---|---|---|---|---|---|---|
| prefill | 一致 | 一致 | 78 / 78 | 2.53 / 3.3% / 0.99957（hidden だけなら 0.28 / 1.6%） | 8.1e-6 | 0 |
| decode 256 / 512 / 1024 | 一致 | 一致 | 78 / 81 | 0.295 / 1.0% / 0.99997 | 1.5e-6 | 0 |
| DiT 1-step | 一致 | 一致 | 0 | 0（ファイルもバイト単位で同一） | 3.7e-6 | 0 |

- 公開 ONNX との差は、すべて LM の重みが bf16 か fp32 かの違いによる。公開 ONNX の LM の初期化子は bf16 で表せない値で、bf16 に丸めると `cuda/llm` の値と一致する。decode で値が一致する 3 個は `vae_to_lm` と `vae_input_norm`（fp32 で保存されている）である。
- 公開の CPU 経路でも、torch 側（`model.lm`）は bf16 の値、ONNX 側は fp32 の値を使っている。つまり公開物の中にも同じ程度の差がある。
- fine-tune 後は、学習コードが持つ fp32 のマスター重みを `export_hf_package` に渡すとよい。`cuda/llm` は bf16 で保存され、ONNX は fp32 の値で作られる。公開物と同じ作り方になる。

### 3.4 CPU 合成（`onnx/infer.py`）

公開重みから書き出したパッケージ（ONNX を作り直したもの、2.2 GB）を `--hf_model` に渡して実行した。参照音声は `assets/demo.mp4` の 3〜9 秒を ffmpeg で 24 kHz モノラルにしたもの。

| パッケージ | 文 | 結果 |
|---|---|---|
| 書き出したもの | "The quick brown fox jumps over the lazy dog near the river bank." | 成功。49 フレーム（3.92 秒）、約 15 秒 |
| 公開スナップショット（比較） | 同上（seed 42） | 50 フレーム（4.00 秒）。上との log-mel 相関は 0.92 |
| 書き出したもの | 「コンニチワ、キョーワ イイ テンキデスネ。」 | 成功（4.08 秒）。日本語の品質は未学習なので評価していない |

## 4. テスト

`uv run pytest tests/export`（64 件。slow を含めて約 35 秒。ONNX の書き出しを含む）。重みが無い環境では、実重みを使うテストは skip される（`HOJO_TTS_SNAPSHOT` で場所を指定できる）。

- 小さな合成パッケージ（キー名と dtype は本物と同じ。ファイルは HF キャッシュと同じくシンボリックリンクにしてある）を使うテスト: キーの対応、dtype の変換、欠けたキーと余分なキーの扱い、shape の検査、語彙拡張と tokenizer 長の検査、メタ情報、出力がリンクでないこと、`onnx_mode="copy"` の可否。
- 実重みを使うテスト: 往復の完全一致（state dict から、およびロードしたモデルから）。`hojo_jp.tokenizer` の拡張パッケージ（16428 行）を base にした書き戻しと、`extend_tokenizer_dir` の tokenizer を渡した書き戻し。公式ローダ（`load_model_from_hf`）で拡張パッケージを読み、行が暗黙に resize されないこと。
- ONNX のテスト（slow）: 5 グラフについて、I/O と opset、構造、json、torch ラッパとの一致、公開の重みを移植したときの一致、公開 ONNX との許容誤差（DiT は 0、Qwen はコサイン 0.999 以上かつ最大値比 10% 以内）。

## 5. 注意点

- **PyPI の `onnx` パッケージが必要**（`uv pip install --python .venv/bin/python onnx` で入れた。`pyproject.toml` にはまだ入っていない）。リポジトリ直下の `onnx/` は `__init__.py` の無い名前空間ディレクトリなので、PyPI の `onnx` が入っていないと `import onnx` が黙ってこのディレクトリになる。`hojo_jp.export._upstream.import_onnx` はこれを検出してエラーにする。PyPI の `onnx` が入っていれば、`sys.path` の順序によらず通常のパッケージが優先される。
- グラフが公開 ONNX とノード単位で同一になることは、torch 2.7.1（公開 ONNX の producer と同じ版）で確かめた。torch の版が変わると、ノード名などが変わることはありうる。その場合でも、I/O の一致と出力の一致で確かめられる（`verify-onnx`）。
- DiT の ONNX は 1-step 版だけを作る（公開物と同じ。`onnx/infer.py` も 1 step しか受け付けない）。
- 書き出しには、パッケージ 1 つあたり約 2.2 GB（ONNX を含む）、ONNX なしなら約 1 GB が要る。
