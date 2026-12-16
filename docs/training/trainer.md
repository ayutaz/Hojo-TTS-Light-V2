# 学習ループの土台（`hojo_jp/train`）

Hojo-TTS-Light V2 の日本語継続学習で使う、loss の中身に依存しない学習ループ。
公式コードには学習ループ・optimizer の step・ckpt の保存と再開が無い（`docs/research/code-analysis.md` 2.2 節）ので、ここで用意する。

- 入口: `python -m hojo_jp.train --config configs/train/<name>.yaml [--override a.b=c ...] [--resume auto|none|<path>]`
- 動く例: `configs/train/dummy.yaml`（小さなダミーモデル。CPU で数秒、重みのダウンロード不要）
- J1 本番の手順: [j1_prod.md](j1_prod.md)
- Hojo 用のひな形: `configs/train/hojo_j0.template.yaml`（model / loss / data の target は未実装の仮の名前。各担当の実装がそろったら差し替える）
- テスト: `uv run --no-sync pytest tests/train -q`（CPU のみ、約 5 秒）

## 1. 構成

| ファイル | 役割 |
|---|---|
| `config.py` | YAML → dataclass。未知のキーはエラー。`--override` は YAML として解釈する（`optim.lr=1e-4`、`optim.betas=[0.9,0.95]`） |
| `platform.py` | デバイスの選択（cuda > mps > cpu）と、CUDA / MPS 専用の処理（tf32、synchronize、ピークメモリ、RNG 状態、fused AdamW の可否、DDP の backend）をすべてここに隔離 |
| `distributed.py` | torchrun の環境変数から `torch.distributed` を初期化。既定は単一プロセス |
| `params.py` | パラメータ名のパターンによる凍結・学習、LR 倍率、weight decay、行単位の LR 倍率 |
| `precision.py` | autocast / GradScaler の方針、fp32 master weights |
| `optim.py` | AdamW（CUDA のときだけ fused）、warmup + cosine |
| `loss.py` | `LossModule` プロトコル |
| `data.py` | 再開できるデータ位置（epoch と epoch 内の batch 番号）、rank ごとの分割 |
| `checkpoint.py` | 原子的な保存、最新 N 個の保持、学習対象のみ / 全体の切り替え、git commit |
| `metrics.py` | モジュール別の grad norm、更新量 \|Δθ\|/\|θ\|、parameter_moved_ratio、停止判定 |
| `loggers.py` | JSONL（常に）、TensorBoard（入っていれば）、wandb（任意） |
| `hooks.py` | 評価フックの口（後で音声生成と CER を差し込む） |
| `trainer.py` | 学習ループ本体 |
| `dummy.py` | テストと例 config 用のダミーモデル・データ・loss・評価フック |

Lightning Fabric は使っていない。理由は2つ。
- Fabric の precision プラグインはモジュール全体の dtype を変える。LM だけ fp32 master にする、凍結部分は元の dtype のまま、という細かい制御と相性が悪い（R-020 の再発防止を優先した）。
- NaN のスキップ、行単位の LR、更新量の計測、厳密な再開には、optimizer の step の前後に手を入れる必要がある。素の PyTorch のほうが短く書ける。

DDP は `torch.nn.parallel.DistributedDataParallel` で包むだけなので、後から有効にできる。

## 2. loss プラグイン

```python
class LossModule(Protocol):
    def __call__(self, model: nn.Module, batch: Any) -> Mapping[str, torch.Tensor]: ...
```

- 戻り値には `"total"`（スカラー）が必須。`total` だけを逆伝播し、ほかのキーは `loss/<key>` として記録する。
- trainer の autocast の中で呼ばれる。loss そのものは fp32 で計算すること。
- 乱数は torch のグローバル RNG から取る（RNG 状態は ckpt に入るので、再開しても同じ乱数列になる）。
- DDP のときの `model` は DDP のラッパ。勾配を同期させるため、ラッパの `forward` を通すこと。`OnlineWavTtsModel.forward` は `@torch.no_grad()` が付いており、学習 forward は `_forward_multimodal_batch` を直接呼ぶことになる。その場合、DDP では薄いラッパモジュールが必要になる（loss 担当と調整する）。
- 任意で `batch_size(batch) -> int` を持たせると、samples/s の計算に使う（無ければ batch 内の最初の tensor の dim 0 を使う）。
- config では `loss: {target: "pkg.mod:Class", kwargs: {...}}` と書く。`target(**kwargs)` が LossModule を返せばよい。

model は `model.target(**kwargs)` が `nn.Module` を返す関数、data は `data.target(**kwargs)` が `Dataset` か `TrainData(dataset, collate_fn, batch_sampler_factory)` を返す関数にする。長さで束ねる batch sampler は `batch_sampler_factory` に渡す。`set_epoch(epoch)` を持ち、並びが epoch だけで決まる（`ResumableBatchSampler`）こと。

## 3. 凍結・param group（`params`）

```yaml
params:
  default_trainable: false
  rules:                       # 上から順に適用。後のルールが前のルールを上書きする
    - match: ["lm.model.*", "vae_to_lm.*", "vae_input_norm.*", "lm_speaker_linear.*", "stop_predictor.*"]
      trainable: true
    - match: ["re:.*norm.*", "re:.*\\.bias"]   # re: で始めると正規表現（完全一致）
      weight_decay: 0.0
    - match: ["stop_predictor.*"]
      lr_scale: 2.0
    - match: ["lm.model.embed_tokens.weight"]  # 新規の語彙の行だけ高い LR
      rows: [16385, null]
      lr_scale: 10.0
  eval_modules: ["audio_diffusion_head", "wav_encoder", "speaker_encoder"]  # train() の後も eval() に保つ
```

- `match` はパラメータ名に対する glob（`fnmatch`）。どのパラメータにも当たらないルールはエラーにする（名前の打ち間違いで凍結漏れが起きるのを防ぐ）。
- optimizer の group は `(lr_scale, weight_decay)` ごとに作る。scheduler は各 group のピーク LR に同じ係数を掛ける。
- **行単位の LR**（`rows`）: optimizer の step の前に値を控え、step の後に行ごとの更新量を `row_scale / group_scale` 倍する。AdamW の更新量（Adam の項と decoupled weight decay）は optimizer の状態が同じなら lr に比例するので、その行の lr を変えた AdamW と厳密に一致する（`test_row_lr_scale_matches_adamw_with_scaled_lr`）。`lr_scale: 0` の行は動かない（既存の語彙を固定して新しい行だけ学習する、などに使う）。
- **LoRA**: `transforms: [{target: "pkg.mod:apply_lora", kwargs: {...}}]` で、凍結ルールの前にモデルを変換できる（`fn(model, **kwargs) -> model`）。LoRA の層を足した後は、`params.rules` で `*lora_*` を学習対象にする。LoRA の実装そのものは後回し。

## 4. 精度（`precision`）

| 項目 | 既定 | 意味 |
|---|---|---|
| `mode` | `bf16` | `fp32` / `bf16`（autocast）/ `fp16`（autocast + GradScaler） |
| `master_dtype` | `fp32` | 学習対象の重みを optimizer を作る前に fp32 に上げる。`keep` は A/B の再現用 |
| `model_dtype` | `keep` | 最初にモデル全体を `fp32` / `bf16` に変換する |

- CuteTTS-jp の R-020（`docs/research/cutetts-jp-review.md` 2.5 節）: bf16 の重みを AdamW が直接更新すると、更新が丸めで消え、loss は下がるのに学習が効かない。Hojo の HF パッケージも LM が bf16 なので、既定で学習対象を fp32 に上げる。凍結した重みは元の dtype のまま（メモリ節約。更新しないので問題ない）。
- `keep` で bf16 / fp16 の学習対象が残ると、開始時に警告を出す。
- 学習結果を推論パッケージに書き戻すときは、元の dtype（LM は bf16）に戻す。これは export の担当で行う。
- CPU でも bf16 / fp16 の autocast と GradScaler は動く（テストで確認）。ただし CPU の bf16 は遅いことが多い。

## 5. 学習ループの挙動

1 step = `optim.grad_accum_steps` 個の micro-batch。順番は次のとおり。
1. 各 micro-batch で `loss_fn` を呼び、`total / accum` を逆伝播する（DDP では最後以外を `no_sync`）。
2. `scaler.unscale_` → モジュール別の grad norm → `clip_grad_norm_(grad_clip)`。`grad_clip <= 0` なら clip しないが、norm は記録する。
3. loss と grad norm が有限か調べる（DDP では全 rank の OR を取る）。
   - 有限なら optimizer の step（行単位の LR の補正と更新量の計測を前後に挟む）。
   - 非有限なら更新をスキップし、`nonfinite_total` と `nonfinite_consecutive` を増やす。その step は `skipped: 1` として必ずログに出す。`nonfinite.max_consecutive`（既定 10）回続いたら `diverged` で停止する。
   - step 番号と scheduler はスキップした step でも進む（データ位置と LR の対応を崩さないため）。fp16 では GradScaler が scale を下げる。
4. `scheduler.step()`、`step += 1`。

### parameter_moved_ratio と停止判定（`update_guard`）

モジュールの統計を取る step（既定はログを出す step ごと。`log.module_stats_every` で変更可）で、optimizer の step の前後を比べ、次の値を出す。
- `moved_ratio/<group>`: 学習対象の要素のうち `|Δθ| > update_guard.atol` だった割合（parameter_moved_ratio）。fp32 master ではほぼ 1.0。bf16 の重みを直接更新すると 0.1 前後まで落ちる。
- `update_ratio/<group>`: `‖Δθ‖ / ‖θ‖`。
- `grad_norm/<group>`: clip 前の勾配のノルム。

どれかの学習対象 group の `moved_ratio` が `min_moved_ratio`（既定 0.5）を `patience`（既定 3）回続けて下回ると、`action: stop` なら `stalled` で停止し、`warn` なら警告だけを出す。どちらの場合も JSONL に `event: update_guard` を残す。テスト `test_moved_ratio_guard_detects_bf16_freeze` で、bf16 の重みのまま更新すると止まることを確かめている。
- group は `log.module_groups`（名前 → glob のリスト。最初に当たった group に入る）で決める。指定が無ければ先頭のモジュール名（`lm`, `vae_to_lm` …）を使う。
- `lr_scale: 0` の行は分母から除く。勾配が来ない行が多い group（weight decay 0 の巨大な埋め込みなど）は、`update_guard.per_group_min` で閾値を下げる。
- 統計を取る step では、学習対象の重みを 1 回複製する（LM 86.5M の fp32 で約 350 MB）。メモリが厳しいときは `module_stats_every` を大きくする。

### ログ（`metrics.jsonl`、1行1 JSON）

- `kind: train`: `loss/<key>`、`lr`（ベース LR）、`lr/<group>`（group が複数のとき）、`grad_norm`、`grad_norm/<g>`、`update_ratio/<g>`、`moved_ratio/<g>`、`skipped`、`nonfinite_total`、`nonfinite_consecutive`、`step_time_s`、`samples_per_s`、`samples_seen`、`epoch`、`peak_mem_mb`（CUDA は max allocated、MPS は driver allocated、CPU はプロセスの最大 RSS）、`loss_scale`（fp16 のとき）
- `kind: eval`: `eval/<metric>`
- `kind: event`: `start`（デバイス、精度、パラメータ数、再開元、git commit）、`checkpoint`、`update_guard`、`diverged`、`preempted`、`end`
- TensorBoard は `tensorboard` パッケージが入っていれば `<output_dir>/tensorboard/` に書く（今の .venv には入っていないので自動で無効になる）。wandb は `log.wandb: true` のときだけ使う。
- 再開しても同じ `metrics.jsonl` に追記する。

## 6. チェックポイントと再開

- 保存先: `<output_dir>/checkpoints/step-00000100.pt`（`checkpoint.dir` で変更可）。最新は step 番号が最大のファイル。`keep_last` 個だけ残す。
- 書き方: 同じディレクトリの一時ファイルに書き、fsync してから `os.replace` で置き換える。途中で落ちても、前の ckpt は壊れない（`test_failed_save_keeps_previous`）。
- 中身: `model`（`model_state: trainable` なら requires_grad のパラメータだけ、`full` なら `state_dict()` 全体）、`optimizer`、`scheduler`、`scaler`、`rng`（python / numpy / torch / cuda / mps）、`step`、`data`（epoch と epoch 内の batch 番号）、`counters`（NaN の回数、サンプル数、update_guard の状態）、`config`、`git`（commit と dirty）、`torch_version`。
- `checkpoint.resume`: `auto`（ckpt があれば最新から再開）、`none`、ckpt のパス。CLI では `--resume` で上書きできる。
- 再開すると、中断しなかった場合と同じ loss の列になる。fp32 / bf16 / fp16、勾配蓄積、epoch の境界、trainable / full の組み合わせでテストしている（`test_resume_reproduces_losses`）。注意点が3つある。
  - `run.max_steps` を変えて再開すると cosine の長さが変わる。長さを固定したいときは `scheduler.total_steps` を書く。
  - DDP では rank 0 の RNG だけを保存する。ほかの rank は `seed + rank` と step から決まる種で再初期化する。
  - `num_workers > 0` で dataset 内で乱数を使う場合、どの worker がどの batch を作るかが再開時に変わる。乱数は (seed, epoch, index) から作ること。
- **SIGTERM**（Vast.ai の停止）: 受け取ったら、その step を終えてから ckpt を保存し、`preempted` で終了する（終了コード 75）。ハンドラは `fit()` の間だけ差し替え、終わったら元に戻す。
- 終了コード: completed 0、diverged 3、stalled 4、preempted 75。

## 7. 評価フック

```python
def hook(ctx: EvalContext) -> Mapping[str, float] | None: ...
```

- `eval.every` step ごとと学習の最後（`eval.at_end`）に呼ぶ。config では `eval.hooks: [{target, kwargs}]` と書く（`target(**kwargs)` がフックを返す）。
- `ctx.model` は DDP で包む前のモデルで、`eval()` と `torch.no_grad()` の中で呼ばれる。`ctx.precision.autocast()`、`ctx.device`、`ctx.output_dir`（`<run>/eval/step-XXXXXXXX`。音声を書き出す場所）を使える。
- フックの後に RNG 状態を元に戻す。評価で乱数を使っても学習の軌跡は変わらない（`test_eval_hook_runs_and_does_not_perturb_training`）。
- 既定では rank 0 だけが評価し、ほかの rank は barrier で待つ。

## 8. デバイスと DDP

- `device: auto` は cuda（`cuda:LOCAL_RANK`）> mps > cpu の順に選ぶ。
- CUDA のときだけ、tf32 を有効にし、AdamW を fused にし、pin_memory を使う。CPU / MPS で `optim.fused: true` を指定するとエラーにする。
- 分散: `torchrun --nproc_per_node=N -m hojo_jp.train --config ...` で `WORLD_SIZE > 1` なら自動で有効になる（`distributed.enabled: true / false` で強制もできる）。CUDA では nccl、それ以外では gloo を使う。データは rank ごとに分ける。ログと ckpt は rank 0 だけが書く。単一プロセスの gloo でテストしている。
- `lm.lm_head` は使われない（text loss を足さない）ので、DDP では凍結するか `distributed.find_unused_parameters: true` にする。

## 9. 依存

新しい依存は追加していない。`cattrs` は core の依存、`PyYAML` は transformers / lightning の推移的な依存として入っている。TensorBoard を使うなら `tensorboard` を足す（今はディスクの空きが少ないので入れていない）。

## 10. Hojo の J1 学習（loss・モデル・事前計算データの統合）

- 設定: `configs/train/j1_smoke.yaml`（1,000 step、4090 想定）、`configs/train/j1_base.yaml`（30k step の雛形）
- 実行: `python -m hojo_jp.train --config configs/train/j1_smoke.yaml --override data.kwargs.data_dir=<pipeline の出力> run.output_dir=<出力先>`

| ファイル | 役割 |
|---|---|
| `losses.py` | `FlowMatchingStopLoss`（probe の移植。`total, fm, stop, truncated_rows`）。DiT の条件を `cfg_strength=0, dt=0` に固定し、DiT は autocast の外の fp32 で計算する。packed batch に `target_frames` があれば、切れた行の stop を外す |
| `model_builder.py` | `build_online_tts_model`。推論と同じ経路（`configure_hf_env` → `_construct_model` → `maybe_wrap_online_tts_model`）で CPU に作る。`tokenizer_extension: true` で 43 字を足したパッケージ（`export_extended_hf_package`、`related` 初期化）を作ってキャッシュし、そこから作る。`vae_to_lm`・`vae_input_norm`・`lm_speaker_linear`・`stop_predictor` は fp32 に固定する |
| `packing.py` | 事前計算 latent から公式 `_compile_batch` と同じ prompt を組む（`test_packing_matches_official_compile_batch` で一致を確認。max_seq_len で切れる場合も含む） |
| `datasets.py` | `build_train_data`。shard-v1（latents・speaker）＋ manifest。下の決まりで batch を作る |

**モデルの forward。** `enable_packed_forward(model)` は、インスタンスの `forward` を「packed batch なら `_forward_multimodal_batch`」に差し替える。パラメータ名は変わらない（`HojoTrainForward` のような `inner.` が付かない）ので、凍結ルールと ckpt のキーは公式のまま。`hojo_jp.export` でそのまま書き出せる。DDP でもこの forward を通るので、勾配は同期する。

**データの決まり。**

- 入力は前処理パイプラインの出力（`latents/ speaker/ manifest/ text/ splits/`）。完了マーカーがある shard だけを読み、`text/` の `analysis` と `splits/assignments.jsonl` の `split`・`voice_cluster_id` を `utterance_id` で結ぶ。まとめた 1 本の JSONL（`manifest` ＋ `latents_dir` ＋ `speaker_dir`）も読める。
- `latents/meta.json` の `vae_checkpoint_sha256` が Hojo の VAE（パッケージの `cuda/audio_vae/model.safetensors` の sha256）と違えば、`VaeMismatchError` で止める。
- テキストは `render_tagged(Analysis.from_dict(analysis), style)`。解析を表記にするだけなので、Mecari は要らない。解析が無く、`text_rendered` と `frontend_id` を持つ行はそれを使う。frontend 識別子は `batch["meta"]["frontend_id"]` に入る。
- 参照は、同じ `voice_cluster_id` の別の発話。`(seed, epoch, index)` で毎 epoch 引き直すので、再開しても同じになる（R-012）。相手がいない発話は既定で除く（`ref_fallback: drop`）。話者埋め込みは参照発話のもの（公式と同じ）。
- 末尾に、VAE の無音 mu を `pad_silence_frames` 個足す（`silence_latent: auto` は、2 秒の 0 信号を VAE で encode した定常部の平均。一度計算して `~/.cache/hojo_jp` に保存する）。stop は無音の後に付く。
- `max_target_frames` を超える発話は除く（切らない）。参照は `max_ref_frames` まで切り、さらに `max_seq_len` に収まるように短くする。
- batch は長さでまとめる（`LengthBucketBatchSampler`）。並びは (seed, epoch) だけで決まる。

**ログ。** `steps_per_s`（追加）、`peak_mem_mb`（VRAM）、`moved_ratio/<group>`、`loss/{fm,stop,truncated_rows}`。

**テスト。** `pytest tests/train -m "not slow"` は CPU だけで、実重みは使わない。小さな shard-v1 を作り、datasets → collate → loss → 2 step → 保存 → 再開（中断しなかった場合と loss の列が一致）まで確かめる。`-m slow` は実重みを使う。CPU で作ったモデルで、probe の loss と bitwise で一致すること、1 step の勾配が有限であること、`$HOJO_TINY_SHARD`（`scripts/train_probe/make_tiny_shard.py` の出力）が読めることを確かめる。
