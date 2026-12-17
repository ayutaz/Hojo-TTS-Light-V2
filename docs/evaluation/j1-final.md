# J1 最終評価の手順

- 作成: 2026-12-17
- 対象: J1（K=4、120k step、708h）の最終 checkpoint を公開形式に書き出したパッケージ（`p2_j1_finish.sh` の出力 `/workspace/export/j1_prod_step120000`）
- コード: `hojo_jp/eval/final.py`（まとめ役）、`hojo_jp/eval/sets/zeroshot.py`、`hojo_jp/eval/multilingual.py`・`hojo_jp/eval/sets/en_zh.py`、`hojo_jp/eval/official_bench.py`
- 設定: `configs/eval/suites/j1_final.yaml`
- ジョブ: `scripts/vast_jobs/p4_j1_final_eval.sh`（H100）、`scripts/j1_final_eval_mac.sh`（Mac）
- 結果の記録先: [EXP-006](../experiments/EXP-006-j1-final.md)

## 1. 何を測るか

| 項目 | 内容 | system | 件数 | 指標 |
|---|---|---|---:|---|
| `speed_cuda` | 公式 `infer.py --perf_log` を 1 文 1 プロセス（EXP-001 と同じ） | j1・base_ext・public | D 案 12 文 + 英 3 文 | RTF・初回音声（中央値と p95）、登録時間 |
| `reading` | hojo_ja_cat_v1（D 案入力）。主は 40 字分割、j1 は分割なしも | j1・base_ext | 120 | 読み CER（95% CI）、カテゴリ別、停止の失敗 |
| `zeroshot_fleurs` | FLEURS ja の test（実文・未学習話者） | gt・j1・base_ext・j1_dn | 最大 300 | 読み CER・表記 CER・SIM・停止の失敗 |
| `zeroshot_gol` | gol の held-out ゲーム（merge の split test。演技音声の未学習話者） | gt・j1・base_ext | 最大 300 | 同上 |
| `en_zh` | 英語・中国語の維持（EXP-022） | public・j1 | 英 41・中 35 | 英 WER・中 CER |
| Mac `speed_onnx` | 公式 `onnx/infer.py --perf_log`（EXP-000 と同じ） | j1・public（・base_ext） | D 案 12 文 + 英 1 文 | RTF・初回音声 |

system:

- `j1`: J1 の書き出しパッケージ（`$PKG`）。
- `j1_dn`: J1 と同じパッケージ（`$PKG`）で、参照音声に雑音除去をかけて合成する（9 節）。`zeroshot_fleurs` だけで回す。
- `base_ext`: 学習前（公開重み + 拡張 tokenizer。新しい仮名の行は related 初期化。`$BASE_PKG`）。日本語の項目の比較相手。
- `public`: 学習前の公開重みそのもの（`$PUB_PKG`）。英中と速さの比較相手。
- `gt`: zero-shot の目的発話そのもの（VAE 再構成）。CER は ASR の床、SIM は「同じ話者の別発話どうし」の上限の目安。

共通の条件:

- 合成は公式の CUDA 経路（`hojo_torch` の `engine` = `infer.py` と同じ StreamingEngine、bf16 LM、1 step、seed 42）。`max_audio_seconds` 20 は学習中の評価と同じ。`p2_j1_finish.sh` の値は fp32 の offline 経路なので、両者の差は経路（bf16・CUDA Graph）の差を含む。
- 日本語の ASR は kotoba-whisper-v2.0（CuteTTS-jp 互換）。読み CER は `pyopenjtalk_cutetts`。
- 停止の失敗は、学習中の評価と同じく `stop_reason` が `stop_at_*` でない文の割合（分割合成では、止まらなかった塊が 1 つでもある文）。塊単位の割合も出す。
- 比較は文の id で対応づけた差（対応ありのブートストラップ、95% CI、MDE）。`comparisons.jsonl` と summary.md の最後の表。

## 2. 未学習話者 zero-shot の評価セット

学習データ（`/workspace/data/p2/merged`）には音声が無く、VAE の latent（mu）と ECAPA の埋め込みだけがある。そこで `hojo_jp.eval.sets.zeroshot.build` が次のように作る。

1. `load_pipeline_rows` で manifest・text・splits を結び、source と split（test）で絞る。Mecari の解析がある行だけ（入力は D 案、採点は解析した原文）。
2. 話者ごとに参照を 1 本（2〜10 秒前後）決め、同じ話者の別の発話を目的にする（参照と同じ文、セット内で重複する文は除く）。話者ごとの上限と全体の上限を、話者を広く取る順で埋める。選び方は seed つきのハッシュで決定的。
   - gol: 話者 = `gol/<game_id>/<話者hash>`。
   - FLEURS: **話者 ID が無い**（`fleurs_ja/<文ID>` は文ごと）。発話ごとの ECAPA 埋め込みを cos 類似度で完全連結にまとめた疑似話者を使う（閾値 0.75、仮の値）。**本番の前に `zeroshot_fleurs/set/build_info.json` の `clusters`（大きさの分布、2 件以上のクラスタ数）を見て、閾値が妥当か確かめる。**
3. 目的・参照とも latent を VAE で戻して `set/audio/{target,ref}/<id>.wav` に置く。生成音声も同じ VAE を通るので、SIM は「元の録音」ではなく「VAE で表せる音」に対する値になる（`gt` の行が上限の目安）。

`eval_set.json`・`pairs.jsonl`・`build_info.json`（件数、話者数、ゲーム別件数、frontend_id）が残る。中身は非公開データ（gol・FLEURS の文と声）なので、結果ディレクトリは 700 にし、外部に出さない。

## 3. SIM の話者モデル

**主: `microsoft/wavlm-base-plus-sv`（`wavlm_xvector`、列名 `sim_wavlm_sv`）。**

- モデル自身が条件に使う ECAPA（凍結、256 次元）とは別の系統（WavLM + x-vector、VoxCeleb で話者照合用に微調整）。自分の条件付けに使った埋め込みで自分を採点する偏りを避けられる。
- HF から transformers だけで読める（新しい依存が無い。約 380MB）。Mac でも動作を確かめ済み（docs/evaluation/README.md 6 節）。
- 値は Seed-TTS-eval の SIM（WavLM-large + ECAPA）と直接は比べられない。比べるのは j1・base_ext・gt の間の差。

**副（任意）: `wavlm_ecapa`（Seed-TTS-eval と同じ WavLM-large + ECAPA-TDNN）。** 公開の論文値と比べられる標準だが、重み `wavlm_large_finetune.pth` は Google Drive 配布で HF の写しが見つからず（2026-12-17 に HF の検索で確認）、UniSpeech の checkout と s3prl（新しい依存）も要る。`SIM_UNISPEECH_DIR` と `SIM_WAVLM_ECAPA_CKPT` を渡したときだけ測り、無ければ飛ばす。CAM++ は modelscope が要るので入れていない。

## 4. 英語・中国語の維持（EXP-022）

- 文: `hojo_jp/eval/sets/en_zh.py`（`hojo_en_zh_v1`、英 41・中 35、自作）。算用数字・略語・記号・数を表す語を入れていない（ASR の表記ゆれで値が動かないように）。EXP-001 の数字の無い英 2・中 2 を含む。
- 参照音声は日本語と同じつくよみちゃん（両 system で同じ。言語をまたぐ声の複製）。
- ASR: 英語は whisper-large-v3（Seed-TTS-eval と同じ）、中国語も whisper-large-v3（`language=zh`）。Seed-TTS-eval の中国語は Paraformer-zh だが、FunASR の依存を避けた。絶対値は公開の Seed-ZH の値と比べず、public と j1 の差だけを読む。
- 中国語は `zhconv` があれば簡体字に揃えて採点する（無ければ揃えない。行の `t2s` に残る）。`zhconv` は pyproject に無いので、使うならジョブで `INSTALL_ZHCONV=1`。
- 英語の正規化は Seed-TTS-eval と同じ（句読点を消して小文字）。違いは、語の中のアポストロフィだけ残すこと。

## 5. H100 で回す

前提: `p2_j1_finish.sh` が終わり、`/workspace/export/j1_prod_step120000` がある。学習は終わっている（GPU を占有しない）。

```bash
# 動作確認（各項目 3 件、結果は別の場所に）
python -m tools.vast run --session j1final <id> -- \
  env LIMIT=3 OUT=/workspace/eval/j1_final_smoke bash scripts/vast_jobs/p4_j1_final_eval.sh
# 本番
python -m tools.vast run --session j1final <id> -- bash scripts/vast_jobs/p4_j1_final_eval.sh
# 一部だけ（例: zero-shot だけ回し直す）
python -m tools.vast run --session j1final <id> -- \
  env ONLY="zeroshot_fleurs zeroshot_gol" FORCE=1 bash scripts/vast_jobs/p4_j1_final_eval.sh
# 参照の雑音除去あり（9 節）だけを足す。終わった j1・base_ext・gt は done.json で飛ばされる
python -m tools.vast run --session j1final <id> -- \
  env ONLY=zeroshot_fleurs SYSTEMS=j1_dn bash scripts/vast_jobs/p4_j1_final_eval.sh
```

| 環境変数 | 既定 |
|---|---|
| `PKG` | `/workspace/export/j1_prod_step120000` |
| `BASE_PKG` | `/root/.cache/hojo_jp/packages/hojo-v2-92d903c8-kana-related-s0` |
| `PUB_PKG` | `/workspace/ckpt/Hojo-TTS-Light-V2` |
| `DATA_DIR` | `/workspace/data/p2/merged` |
| `REF` | `/workspace/ref_ja_tsukuyomi.wav` |
| `OUT` | `/workspace/eval/j1_final_<PKG の名前>` |
| `ONLY` / `SYSTEMS` / `LIMIT` / `FORCE` | 項目・system の絞り込み、件数の上限、回し直し |
| `SIM_UNISPEECH_DIR` / `SIM_WAVLM_ECAPA_CKPT` | 副の SIM（任意） |
| `INSTALL_ZHCONV` | 1 で zhconv を入れる |

- 項目ごとに `done.json` を置くので、止まっても同じコマンドで続きから回る。zero-shot の評価セットは、同じ条件なら作り直さず、足りない音声だけを作る（条件を変えたら `FORCE=1` か別の `OUT`）。
- 1 つの項目が失敗しても残りは回し、`errors.jsonl` と summary.md の最後に残す（終了コード 1）。
- 所要時間の目安（未計測）: 速さ 15〜20 分（1 文 1 プロセスで約 20 秒 × 45 回）、読み CER 5 分、zero-shot のセット作成 3〜5 分、zero-shot 15〜25 分、英中 5 分、初回の重みの取得（whisper-large-v3 約 3GB、wavlm-base-plus-sv 約 0.4GB）。合計 約 45〜60 分。H100 の時間単価で $2〜3。
- 終わったら結果ディレクトリを Mac に取る（音声を含む。`~/hojo-vast-runs/` の下へ。git の管理外）。

## 6. Mac で回す（ONNX の CPU）

```bash
RESULTS=~/hojo-vast-runs/j1_final/j1_final_j1_prod_step120000 \
J1_PKG=<Mac に置いた J1 のパッケージ（onnx/ を含む）> \
REF=<つくよみちゃん VOICEACTRESS100_001 の 24kHz mono> \
  bash scripts/j1_final_eval_mac.sh
```

- `onnx/infer.py --perf_log` を 1 文 1 プロセスで回す（EXP-000 と同じ。ORT は intra-op 4 スレッド）。j1 と public（`BASE_PKG` があれば base_ext も）× D 案 12 文と英語 1 文。出力は `$RESULTS/mac/speed_onnx/<system>/{ja_D,en}/`。
- 最後に `python -m hojo_jp.eval.final summarize "$RESULTS"` で summary.md を作り直す（H100 と Mac の結果が 1 つの表に入る）。
- 他の重い処理（学習の監視以外の推論、ASR など）を止めてから回す。EXP-000 ではメモリ圧迫で計時が揺れた。
- 所要時間: 1 文 10〜25 秒。j1 + public で 5〜11 分、base_ext を入れて 7〜16 分。J1 のパッケージは約 2.2GB（Mac の空きに注意）。

## 7. 出力

```
<OUT>/
  meta.json            設定（環境変数を展開した後）、git、ホスト
  run.log              ジョブのログ
  results.jsonl        (task, system, variant) ごとの集計 1 行
  comparisons.jsonl    対応ありの比較（j1 - base_ext、英中は j1 - public）
  summary.md           表（EXP-006 に写す）
  errors.jsonl         失敗した項目（あれば）
  speed_cuda/<system>/{ja_D,en}/          rows.jsonl, summary.json, logs/, audio/
  reading/<system>/{chunk40,nochunk}/     report.json, report.md, audio/
  zeroshot_{fleurs,gol}/set/              eval_set.json, pairs.jsonl, build_info.json, audio/
  zeroshot_{fleurs,gol}/<gt|system>/      report.json, sim.jsonl, sim_summary.json, audio/
  en_zh/<system>/                         rows.jsonl, summary.json, audio/
  mac/speed_onnx/<system>/{ja_D,en}/      Mac 側
```

`summarize` は何度でも回せる（結果ファイルだけから作る）。

## 8. 読むときの注意

- 120 文の読み CER の 95% CI は数 pt の幅がある。j1 と base_ext の差は対応ありの比較で読む。600 文評価（CuteTTS-jp 互換）は別に行う。
- zero-shot の参照・目的は VAE 再構成の音声。`gt` の CER（ASR の床）と SIM（上限の目安）を並べて読む。
- FLEURS の疑似話者は ECAPA のクラスタ（閾値は仮）。疑似話者が別人を含むと、SIM が下がる・参照が別人になる。`build_info.json` で確かめる。
- gol の test にはゲーム単位の held-out が入る（docs/datasets/merge.md 3.2 節）が、声優が学習側の別ゲームに出ている可能性は残る（声クラスタで束ねているので、近い声は同じ split に寄せてある）。
- 英中の値は whisper-large-v3 によるもので、公開の Seed-TTS-eval の値と直接は比べない。
- 速さは文の長さ（停止の失敗で音声が延びるとき）に影響される。RTF は音声長で割った値なので比べられるが、上限で止まった文の数（`n_hit_max`）も見る。

## 9. 参照音声の雑音除去（`ref_denoise`）

J1 は、背景雑音のある参照音声を与えると止まらなくなる。原因は参照の背景雑音で、帯域の狭さではない。合成の前に参照へ雑音除去をかけると、次のように直る（FLEURS の未学習話者 158 文。出典は [EXP-009](../experiments/EXP-009-ref-noise.md)）。

| 参照 | 停止の失敗 | 読み CER | SIM（wavlm_sv、元の参照と） |
|---|---:|---:|---:|
| そのまま | 76% | 29.7% | 0.878 |
| 雑音除去あり | 12% | 8.3% | 0.887 |

- 参照の前に無音を足しても、上乗せの効果は無かった（EXP-009）。
- **推奨: 未知の録音（スタジオ録音でないもの）を参照にするときは `ref_denoise: true` にする。** スタジオ録音のつくよみちゃんでも、白色雑音を足すと停止の失敗が 13% から 41% に上がった。

### 9.1 使い方

`hojo_torch`・`hojo_onnx` のファクトリの引数 `ref_denoise`（既定 `false`）。

```yaml
# 評価 CLI（python -m hojo_jp.eval）
synth:
  spec: hojo_torch
  options: {reference_audio: data/ref/xxx.wav, ref_denoise: true}

# 最終評価一式（j1_final.yaml）: system の options は synth.options に重ねてファクトリに渡る
systems:
  j1_dn:
    package: $PKG
    options: {ref_denoise: true}
```

- 処理: `hojo_jp.eval.adapters._common.prepare_reference`。wav を読み（多 ch は平均）、`noisereduce.reduce_noise(y, sr, stationary=True, prop_decrease=1.0)`（noisereduce 3.0.3、MIT）をかける。元のサンプルレートのまま float32 で書く。
- 分割合成でも、全部の塊が同じ（雑音を除いた）参照を使う。
- キャッシュ: `~/.cache/hojo_jp/ref_denoise/<元の wav の sha256>_nr303-stationary-p1.0.wav`。`$HOJO_JP_REF_DENOISE_CACHE` で場所を変えられる。同じ内容の参照は 2 回目からキャッシュを使う。
- 依存: `noisereduce` は `eval` の extra にある。`ref_denoise: true` のときだけ import し、無ければモデルを読む前に止まる。`p4_j1_final_eval.sh` は既存の `.venv` を使うので、入っていなければ先に `uv pip install --python .venv/bin/python noisereduce==3.0.3` で入れる。
- 記録: 合成器の `info` に `ref_denoise` が入る。最終評価一式では、system の `options` が `report.json` の `meta.system.options` に残る。
- SIM は、雑音を除いた参照ではなく、元の参照（`set/audio/ref`）と比べる。
- 定常雑音のモードなので、一定の音（ハム、空調）はよく消えるが、話し声・音楽のような変わる雑音は残る。また mask を周波数方向に 500Hz の幅でならすので、純音のような細い成分は弱まる（音声の SIM が下がらないことは EXP-009 で確かめた）。
