# 分割合成（長い入力を文と句で分けて合成する）

- コード: `hojo_jp/eval/chunking.py`（分割と結合）、`hojo_jp/train/tts_eval.py`（学習中の評価）、`hojo_jp/eval/adapters/hojo_torch.py`・`hojo_onnx.py`（評価の adapter）
- checkpoint の評価: `scripts/eval_checkpoint_chunking.py`
- テスト: `tests/eval/test_chunking.py`、`tests/train/test_tts_eval.py`、`tests/train/test_eval_checkpoint_script.py`

## 1. なぜ要るか

J1 の step 20,000 の 120 文評価で、読み CER は 13.2%（normal 2.6%、long 30.9%）だった。long の文（70〜89 字、D 案で 80〜114 カナ）は停止ヘッドが働かず、生成長の上限（`stop_reason` が `text_budget_..._max_stop_p0.000`）まで生成し、ASR は最初の句しか書き起こさない（「雪の降る夜に、暖炉の前で…」→「雪の降る夜に」）。学習データは 99.9% が 20 秒未満で、15 秒を超えるのは 2% しかない。長い発話を学んでいないことが原因と見ている。

分割合成は、入力を学習で見た長さの塊に分けて 1 つずつ合成し、無音を挟んでつなぐ。**既定では無効**で、`chunk_max_chars` を指定したときだけ動く。`None`（既定）のときは、合成の呼び出し・入力・seed・ログが今までと同じになる（テストで確かめている）。

## 2. 分け方

1. 全体の文字数が `chunk_max_chars` 以下なら分けない（入力も seed もそのまま）。
2. 文末（`。．.｡？?！!`。`hojo_jp.text.symbols.SENTENCE_MARKS`）で文に分ける。上限に収まる文は、隣の文と上限まで詰めて 1 つの塊にする。
   - `3.14` の小数点、閉じ括弧の直前の文末記号（「行く。」と言った）では切らない。
3. 上限を超える文は、句の切れ目（D 案は `|`、生テキストは `、，,；;`）で分け、上限を超えないように前から貪欲に詰める。句 1 つで上限を超えるときは、それ以上は分けない（アクセント句の途中で切ると読みと抑揚が崩れる）。

- 文字数は「文字（Unicode の L\*）と数字（N\*）」だけを数える。D 案の記号 `' / | #`、句読点、括弧、空白は数えない。D 案ではカナの文字数になる。生テキストでは漢字も 1 字なので、同じ上限でも生テキストの塊の方が音声は長い。
- 入力の形式は、D 案の記号（`' / | #`）を含むかで自動で判定する（`chunk_text_format: auto`）。`D` / `raw` を指定してもよい。

評価セット `hojo_ja_cat_v1_D` での分かれ方（`long` の 20 文）:

| `chunk_max_chars` | D 案の塊の数（平均・範囲） | 生テキストの塊の数 | long 以外で分かれる文 |
|---|---|---|---|
| 30 | 3.9（3〜5） | 3.75（3〜4） | D 案で 13 文（number・proper_noun など） |
| **40（推奨）** | 3.65（3〜4） | 2.9（2〜4） | なし（D 案・生テキストとも） |
| 50 | 2.9（2〜3） | 2.15（2〜3） | なし |

40 なら long 以外の 100 文は 1 つの塊のままなので、分割なしと同じ結果になり、long だけの効果を比べられる。D 案で句 1 つが 40 カナを超える塊が 20 文中 3 つある（最大 44 カナ）。

## 3. 句の切れ目で切った塊の末尾（`chunk_clause_end`）

選択肢は `none`（既定。何も付けない）、`period`（`。` を補う）、`keep`（`|` や `、` を残す）。既定を `none` にした理由:

- **frontend が出す形と揃う。** D 案の描画（`hojo_jp/text/render.py` の `_layout` と `_marks`）は、文の最後に残った読点を文末記号にせず消す（`_marks(["、"]) == ""`。`final_mark: keep` のとき）。「雪の降る夜に、」だけを D 案にすると `ユキノ/フ'ル/ヨ'ルニ` で、末尾に `|` も `。` も付かない。分けた塊を「その部分だけを frontend に通した入力」と同じ形にしておくと、学習と推論の表記が食い違わない（AGENTS.md の R-045/R-062 の罠）。
- **末尾の `|` は学習データに無い。** 描画は末尾に `|` を出さないので、`keep` の D 案は分布の外になる。
- **`。` は文末の抑揚を指示してしまう。** 上流の推論（`utils/infer_qwtts_rvq.py` の `_build_voice_clone_prefix`）は、入力をそのまま `text input:\n<text>\n` として tokenizer に渡すだけで、記号を補ったり消したりしない。`。` を補えば、文の途中の句に文末の下降調と引き延ばしを付けよとモデルに伝えることになる。「〜ので」「〜が」「〜て」のような続く句は語そのものが続きを示すので、記号なしの方が句末らしい抑揚になると見込む。
- **生テキストも同じ規則にする。** 末尾の `、` を消し、D と raw の条件で塊の形を揃える。

一方で、停止のしやすさでは `period` が有利な可能性がある。ローカルにある学習テキスト（JSUT basic5000 の D 案、6,907 文）は 99.6%（6,878 文）が `。` で終わり、記号なしで終わるのは 26 文だけだった。停止ヘッドは `。` の後で止まる例を多く見ている。Reazon・moe など他の source の末尾の分布は Mac では確かめていない。`none` で塊の停止の失敗（`chunk_stop_fail_rate`）が多いときは、`period` と比べる（4 節の `--chunk-clause-end period`）。抑揚の自然さは CER では測れないので、保存した音声を聞いて決める。

## 4. 無音と seed

- 塊の間に無音を挟む。文の切れ目は `chunk_sentence_gap_s`（既定 0.2 秒）、句の切れ目は `chunk_clause_gap_s`（既定 0 秒）。J1 は発話の後に 0.48 秒の無音（`pad_silence_frames: 6`）を置いてから止まるよう学習しているので、塊の末尾にはもともと無音が付くことが多い。既定はそれを見込んで短くしてある。
- 塊はどれも同じ参照音声で合成する。seed は `hojo_jp.eval.chunking.chunk_seed`: 最初の塊は文の seed のまま、2 つ目以降は `seed + 1000003 × k` から決まる値（隣の文の seed `seed+1` とは重ならない）。

## 5. 結果の記録

分割合成を有効にすると、文ごとの行（`rows_<条件>.jsonl`）に次が加わる。

| キー | 意味 |
|---|---|
| `n_chunks` | 塊の数 |
| `chunk_stop_fail` | 停止しなかった塊の数 |
| `chunks` | 塊ごとの `text`・`boundary`（`sentence` / `clause` / `end`）・`n_chars`・`seed`・`duration_s`・`frames`・`stop_reason` |
| `stop_reason` | すべての塊が止まれば最後の塊のもの（`stop_at_*`）、止まらない塊があればその最初のもの |
| `frames` | 塊の合計 |

集計（`eval_reading.jsonl` と `metrics.jsonl` の `eval/<条件>/...`）には `n_chunks_mean` と `chunk_stop_fail_rate`（止まらなかった塊 ÷ 塊の総数）が加わり、`eval_reading.jsonl` の各行に `chunking`（設定）が付く。`stop_fail_rate` は今までどおり文単位（1 つでも止まらない塊があれば失敗）。無効のときは、これらのキーは出ない。

## 6. 使い方

### 6.1 学習中の評価（YAML の `eval.hooks`）

既存の `configs/train/*.yaml` は変えていない。使うときは、新しい config か `job_config.yaml` のフックの kwargs に足す。

```yaml
eval:
  hooks:
    - target: hojo_jp.train.tts_eval:ReadingCerEvalHook
      kwargs:
        eval_set: data/eval/hojo_ja_cat_v1_D.json
        # ...（今までの設定）
        chunk_max_chars: 40          # null（既定）なら分割しない
        chunk_clause_end: none       # none / period / keep
        chunk_sentence_gap_s: 0.2
        chunk_clause_gap_s: 0.0
        chunk_text_format: auto      # auto / D / raw
```

フックは `synthesizer` に何を渡しても（既定の `HojoArSynthesizer` でも、テスト用の偽物でも）同じように分割する。`HojoArSynthesizer` 自体も同じ名前の引数を持つ。条件（D・raw）ごとに上限を変える仕組みは無い。

### 6.2 評価 CLI の adapter（`python -m hojo_jp.eval`）

`synth.options` に同じ名前の引数を書く。

```yaml
synth:
  spec: hojo_torch
  options: {backend: offline, reference_audio: data/ref/xxx.wav, chunk_max_chars: 40}
```

有効なときは、`stream` / `engine` の backend でも 1 つの配列を返す（ストリームにしない）ので、First Audio Latency の計測には使わない。参照の雑音除去（`ref_denoise: true`、[j1-final.md 9 節](j1-final.md#9-参照音声の雑音除去ref_denoise)）と一緒に使うと、全部の塊が雑音を除いた同じ参照を使う。`last_metrics` には 5 節の形でまとめた値が入る。

### 6.3 学習中の checkpoint を、分割あり・なしで 120 文評価する

`scripts/eval_checkpoint_chunking.py` は、checkpoint に保存された学習の config（`state["config"]`。ジョブが参照音声を書き換えた後のもの）から、学習と同じ builder・tokenizer 拡張でモデルを作って重みを載せ、学習中と同じ `ReadingCerEvalHook` を全 120 文で呼ぶ。モデルと ASR は 1 回だけ読み、`--chunk-max-chars` の値ごとに評価する（0 は分割なし）。

```bash
# H100 の上で（学習を止めずに、別のプロセスとして）
cd /workspace/Hojo-TTS-Light-V2
# checkpoint は 1,000 step ごとに保存され、最新の 3 個しか残らない。評価中に消えないよう先に複製する
mkdir -p /workspace/runs/j1_prod/eval_ckpt
cp /workspace/runs/j1_prod/checkpoints/step-00020000.pt /workspace/runs/j1_prod/eval_ckpt/
HOJO_TTS_HF_DIR=/workspace/ckpt/Hojo-TTS-Light-V2 nohup .venv/bin/python \
  scripts/eval_checkpoint_chunking.py \
  --checkpoint /workspace/runs/j1_prod/eval_ckpt/step-00020000.pt \
  --chunk-max-chars 0 40 \
  --out /workspace/runs/j1_prod/offline_eval/step-00020000 \
  > /workspace/runs/j1_prod/offline_eval_20000.log 2>&1 &
```

Mac から動かすときは、コードを同期してから tmux のセッションで動かす（ログは `logs/vast/j1eval.log`）。動いている学習は起動時に読んだコードと config で進むので、同期しても影響しない。学習を再開（resume）したときは新しいコードを使うが、`chunk_max_chars` を指定しない限り評価の動きは変わらない。

```bash
python -m tools.vast sync <id>
python -m tools.vast exec <id> -- bash -c "mkdir -p /workspace/runs/j1_prod/eval_ckpt && cp /workspace/runs/j1_prod/checkpoints/step-00020000.pt /workspace/runs/j1_prod/eval_ckpt/"
python -m tools.vast run --session j1eval <id> -- \
  env HOJO_TTS_HF_DIR=/workspace/ckpt/Hojo-TTS-Light-V2 .venv/bin/python scripts/eval_checkpoint_chunking.py \
  --checkpoint /workspace/runs/j1_prod/eval_ckpt/step-00020000.pt --chunk-max-chars 0 40
```

- `--checkpoint` にディレクトリ（`/workspace/runs/j1_prod/checkpoints`）を渡すと最新のものを使う。
- 末尾の扱いを比べる: `--chunk-max-chars 40 --chunk-clause-end period --out .../step-00020000_period`（ラベルは `chunk40_period`）。
- 急ぐとき: `--categories long`（long の 20 文だけ。seed は文の位置で決まるので、120 文の評価とは同じ文でも seed が変わる）、`--conditions D`、`--limit N`。
- そのほか: `--save-audio N`（条件ごとに保存する音声の数。既定は config の 4）、`--reference-audio`、`--device cuda:0`、`--asr-device`、`--chunk-sentence-gap-s`、`--chunk-clause-gap-s`。
- `HOJO_TTS_HF_DIR` を省くと、`/workspace/ckpt/Hojo-TTS-Light-V2` があればそれを使う。tokenizer 拡張のキャッシュ（`$HOJO_JP_CACHE`、既定 `~/.cache/hojo_jp`）は学習と共有する。

出力（`--out` を省くと `<run>/offline_eval/step-XXXXXXXX/`。学習の `<run>/eval/` と `<run>/eval_reading.jsonl` には書かない）:

| パス | 中身 |
|---|---|
| `summary.md` | variant × 条件の表（読み CER と 95% CI、カテゴリ別、停止の失敗率、塊の停止の失敗率、塊の数の平均） |
| `summary.jsonl` | variant ごとの集計（追記） |
| `<variant>/eval_reading.jsonl` | 学習中の評価と同じ形式の集計 |
| `<variant>/eval/step-XXXXXXXX/rows_<条件>.jsonl` | 文ごとの結果（分割したときは `chunks` も） |
| `<variant>/eval/step-XXXXXXXX/audio/<条件>/` | 音声（git に入れない。外部に公開しない） |

注意:

- **GPU のメモリ。** モデル（fp32）と、評価中だけ GPU に載る ASR（kotoba-whisper v2.0、fp16 で約 1.5GB）が学習とは別に載る。CUDA context も別に要る。H100 80GB なら学習（〜20GB）と並べて動く見込み。GPU の計算を分け合うので、評価の間は学習が少し遅くなる。
- **分割なしの結果は、学習中の同じ step の full 評価とほぼ同じになるはず**（同じ config・seed・コード）。GPU の非決定性で完全には一致しない。大きく違うときは、モデルの作り方（config・tokenizer 拡張・`HOJO_TTS_HF_DIR`）を疑う。
- 評価 CLI の `hojo_torch` adapter の `checkpoint=` は J1 の checkpoint には使えない。J1 は tokenizer に 43 字のカナを足している（語彙 16,428）ので、公開パッケージの tokenizer と埋め込みの大きさが合わない。checkpoint の評価はこのスクリプトで行う。
- 判断: 120 文でも long は 20 文しかない。long の差は信頼区間と、保存した音声を聞いて確かめる（AGENTS.md「小さな評価セットで順位を読み違える」）。

## 7. 未確認のこと

- 実機（GPU）での効果と時間は未計測（Mac には GPU が無いので、テストは偽の合成器で行った）。
- `none` と `period` のどちらが停止しやすく、自然に聞こえるか。
- 塊の末尾の学習済みの無音（約 0.48 秒）の実際の長さと、`chunk_sentence_gap_s` / `chunk_clause_gap_s` の適切な値。
