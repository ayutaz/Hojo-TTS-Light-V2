# Tokenizer の日本語拡張と text embedding の新しい行

実装: `hojo_jp/tokenizer/`　テスト: `tests/tokenizer/`
前提の調査: `docs/research/checkpoint-and-tokenizer.md`（§5）、`docs/research/mecari-frontend.md`（D 案表記）

## 1. 結論

- 公開 tokenizer（SentencePiece BPE、16384 + `<|endofprompt|>` = 16385）に無い仮名 **43 字**（片仮名 24、平仮名 19）を、既存の ID を変えずに **16385〜16427** に追加する。語彙は 16428 になる。
- 追加は **SentencePiece の ModelProto に USER_DEFINED ピースとして追記する** 方式にした。HF の `add_tokens` は使わない（理由は §3）。
- 追加後、D 案表記（例 `キョ'ーワ/イ'ー/テ'ンキデスネ`）は先頭の `▁` を除いて **1 字 1 トークン** になり、byte fallback は出ない。欠けていた字を含まない文のトークン列は、元の tokenizer と完全に一致する。
- 公式の推論（`infer.py` / `onnx/infer.py` → `model/hf_load.py::load_model_from_hf`）には、**`config.json` の `architecture.extended_vocab_size` を 16428 に書き換え、16428 行の embedding を入れた HF パッケージ** を渡す。`model/` は変更しない。実重みで、拡張 → 保存 → 再ロード → 1 文の LM forward（CPU）まで通ることをテストで確かめた。
- `lm_head` は `embed_tokens` と tie されている（`tie_word_embeddings: true`、safetensors に `lm_head` は無い）。推論でテキストの logits は使わないので、新しい行は入力 embedding だけ用意すればよい。

## 2. 洗い出し（公開 tokenizer、スナップショット 5a9774b）

`kana.audit_chars(sp, kana.ALL_KANA)` で全片仮名（ァ〜ヺ＋ー、91 字）と全平仮名（ぁ〜ゖ、86 字）を 1 字ずつトークン化した。語彙にある字は全部 1 トークン、無い字は全部 UTF-8 の 3 バイト（byte fallback）になる。

| 種類 | 語彙に無い字 | 数 |
|---|---|---:|
| 片仮名 | ゥ ォ ザ ゼ ゾ ヂ ヅ ヌ ヘ ホ ヤ ユ ヨ ヮ ヰ ヱ ヲ ヴ ヵ ヶ ヷ ヸ ヹ ヺ | 24 |
| 平仮名 | ぃ ぅ ぉ ぢ づ ぬ ぴ ぷ ぺ ぼ ぽ ゅ ゆ ゎ ゐ ゑ ゔ ゕ ゖ | 19 |

既定では、この 43 字をすべて追加する（`extend_tokenizer_dir(..., pieces=None)`）。古い字（ヷ〜ヺ、ゐ、ゑ、ゕ、ゖ など）も含めたのは、行が 43 本増えるだけ（約 4.4 万パラメータ）で、入力に紛れ込んだときに byte fallback にならないからである。`pieces=[...]` で絞ることもできる。

D 案・D' 案で使う記号 `' / | ^ ] # ?` は、どれも元から 1 ピースとして語彙にある。

## 3. 方式の選択: SentencePiece を直接拡張する

公式の tokenizer は `model/modeling/tokenizer.py::HojoSentencePieceTokenizer`（HF の slow tokenizer）である。推論では `model/tts/core/tokenization.py::build_tokenizer` がこれを `from_pretrained` で読み、`OnlineWavTtsModel._tokenize_text` が `tokenizer.encode(text, add_special_tokens=False)` を呼ぶ。

| 方式 | 結果 |
|---|---|
| HF `tokenizer.add_tokens(["ホ", ...])` | HF は added token の位置で文を切り、残りの断片ごとに SentencePiece を呼ぶ。断片ごとに dummy prefix の `▁` が付くので、`ヨ'ー` の `'` が `▁'`（別の ID）になり、`ホンキ` は `ホ` `▁` `ン` … と余分な `▁` が入る。**元の分割と変わってしまう。** |
| **SentencePiece の ModelProto に USER_DEFINED を追記（採用）** | SentencePiece 1 回の処理の中で一致を取るので、周りの分割は変わらない。半角カナ（`ﾖﾎｻﾞ`）は SentencePiece の NFKC で全角になってから一致する。HF 側の読み込み処理はそのまま使える。 |

ID の配置:

- 0〜16383: 元の SentencePiece ピース（変更なし）
- 16384: `<|endofprompt|>`。元は HF の added token だけにあった。SentencePiece 側にも同じ文字列の USER_DEFINED ピースとして入れ、HF の ID と SentencePiece の ID を一致させる（入れないと、新しいピースが 16384 を取ってしまう）。
- 16385〜16427: 追加した 43 字（片仮名、平仮名の順。それぞれ符号位置の順）

HF 側のファイル（`tokenizer_config.json`、`special_tokens_map.json`、`added_tokens.json`）は、内容を変えずにコピーする。`tokenizer.model` だけを差し替え、追加内容を `hojo_jp_tokenizer_extension.json` に記録する。

## 4. 保存形式と公式推論との互換性

### 4.1 推論用パッケージ（`export_extended_hf_package`）

`load_model_from_hf` → `modeling._construct_hojo_qwen_lm` の処理は次のとおり。

1. backbone を `config.json` の `architecture.extended_vocab_size` 行に resize する。
2. `cuda/llm/model.safetensors` の `qwen_backbone.*` を **strict** にロードする。
3. `len(tokenizer)` と行数が違えば、もう一度 resize する（新しい行は transformers の平均値で初期化される）。

そこで、書き出すパッケージは次のようにする。

| パス | 内容 |
|---|---|
| `config.json` | `architecture.extended_vocab_size` = 16428。`hojo_jp` キーに、追加した字と初期化の方式を記録する（公式コードは読まない） |
| `tokenizer/` | 拡張した `tokenizer.model`、HF 側ファイル、`hojo_jp_tokenizer_extension.json` |
| `cuda/llm/model.safetensors` | `qwen_backbone.embed_tokens.weight` を [16428, 1024]（BF16）にした LLM の重み。ほかのテンソルとメタデータは元のまま。約 174 MB |
| それ以外（`cuda/dit`、`cuda/llm/online_adapters.safetensors`、`cuda/audio_vae`、`cuda/speaker_encoder`、`cuda/locenc`、`onnx/`、`export_meta.json`、`README.md`） | 元のスナップショットへのシンボリックリンク。`link_unchanged=False` にするとコピーする |

こうすると、手順 2 で私たちの行がそのまま読まれ、手順 3 は何もしない。`infer.py --hf_model <書き出し先>` がそのまま使える。ONNX の prefill は `inputs_embeds` を受け取るので、embedding を増やしても ONNX の作り直しは要らない（LM 本体を fine-tune したら、prefill / decode の ONNX は作り直しが必要）。

`config.json` の `extended_vocab_size` は書き換えが **必須** である。元の 16385 のままでは手順 2 の strict ロードが shape の不一致で失敗する。`lm_config.vocab_size`（151936）は使われていないので触らない。

### 4.2 学習の経路

- 学習コードが `build_tokenizer(<拡張 tokenizer>)` → `_construct_model(vocab_size=len(tokenizer))` の順に呼ぶ場合、元のパッケージのままでも手順 3 で 16428 行になる。ただし新しい行は transformers の平均値になる。その直後に `initialize_new_rows(lm.get_input_embeddings().weight, sp, info.added, strategy, base_vocab_size=16385)` を呼んで上書きする。重みは tie されているので、`lm_head` も同じ行になる。
- 最初から 4.1 のパッケージを使えば、この上書きは要らない。
- 学習済みのチェックポイント（`{"model": state_dict}`）は、`lm.model.embed_tokens.weight` が 16428 行になる。`_apply_finetune_checkpoint` も `load_model_from_checkpoint` も、`len(tokenizer)` で resize した後にロードするので、そのまま読める。`warm_start_model` は、元の 16385 行のチェックポイントから先頭の行だけを部分コピーできる。

## 5. 新しい行の初期化（`initialize_new_rows`）

| 方式 | 内容 | 新しい行のノルム（平均 / 最小〜最大） |
|---|---|---|
| `related`（既定） | 最も近い、語彙にある仮名の行をコピーする。候補の優先順位は、①もう一方の文字種の同じ字（ホ←ほ）、②同じ発音（ヲ→オ、ヂ→ジ）、③大小（ョ↔ヨ）、④清音（ザ→サ）、⑤濁音・半濁音の兄弟（ホ→ボ、ポ）。この関係を 2 段までたどる。候補が無ければ `kana_mean` にする | 1.147 / 0.835〜1.450 |
| `byte_mean` | その字の UTF-8 3 バイトの行（ホなら `<0xE3><0x83><0x9B>`）の平均。今までの byte fallback で見えていたものに近い | 0.937 / 0.899〜0.968 |
| `kana_mean` | 語彙にある仮名 1 字ピース全部の行の平均に、N(0, `noise_std`) のノイズを足す（既定 0.01、`seed` で再現できる） | 0.840 / 0.821〜0.858 |

参考: 既存の仮名の行のノルムは平均 1.18（0.96〜1.45）。`related` は既存の仮名と同じ大きさになる。

`related` で実際に選ばれた元の行（公開 tokenizer）:

```
ゥ←ウ ォ←オ ザ←ざ ゼ←ぜ ゾ←ぞ ヂ←ジ ヅ←ズ ヌ←(kana_mean) ヘ←へ ホ←ほ ヤ←や ユ←ュ ヨ←よ
ヮ←ワ ヰ←イ ヱ←エ ヲ←を ヴ←ウ ヵ←カ ヶ←ケ ヷ←ワ ヸ←イ ヹ←エ ヺ←を
ぃ←ィ ぅ←う ぉ←お ぢ←じ づ←ず ぬ←(kana_mean) ぴ←ピ ぷ←プ ぺ←ペ ぼ←ボ ぽ←ポ
ゅ←ュ ゆ←ュ ゎ←わ ゐ←い ゑ←え ゔ←う ゕ←か ゖ←け
```

`related` では、ホとほのように同じ行が 2 つできる。同じ音なので出発点としては問題なく、fine-tune で分かれていく。清音からコピーした行（ザ←サ のような場合）は、濁音の区別を学習で獲得する必要がある。どの方式がよいかは、fine-tune の実験で比べる（未決）。

## 6. 予約トークン id 6〜14（既定では使わない）

id 6〜14（`<|audio_start|>`〜`</user_inst>`）は USER_DEFINED で、学習されていない（ノルム 0.62〜0.66）。`ReservedTokenConfig(assignments={6: "↑", 7: "↓"})` を `extend_tokenizer_dir` / `export_extended_hf_package` に渡すと、そのピースの文字列を書き換え、`↑` が id 6 になる。行は増えない。

- 既定は空（使わない）。D 案に必要な記号は語彙に揃っているためである。
- 検査: id が 6〜14 であること、USER_DEFINED であること、記号が空でなく NFKC で変わらないこと、語彙に無いこと、重複が無いこと、HF の `added_tokens_decoder` に無いこと。
- 予約枠の行は未学習のままにしてある。使う場合は fine-tune で学習させる前提である。

## 7. 使い方

```python
from hojo_jp.tokenizer.hf_package import export_extended_hf_package

export = export_extended_hf_package(
    "~/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/<rev>",
    "exported_ja",              # 空のディレクトリ
    strategy="related",         # "byte_mean" / "kana_mean"
)
print(export.tokenizer.vocab_size)   # 16428
# python infer.py --hf_model exported_ja ...
```

tokenizer だけを作る場合は `extend_tokenizer_dir(src_tokenizer_dir, dst_dir)` を使う。読み込みは公式の `build_tokenizer(dst_dir, max_seq_len)` か、`load_hf_tokenizer(dst_dir)` で行う。

## 8. テスト

`uv run pytest tests/tokenizer -q`（35 件、slow を含めて約 11 秒）

- 小さな BPE モデル（テスト中に 0.03 秒で学習する。byte fallback と NFKC あり、ヨ ホ ザ などを欠く）で、追加・ID の保存・HF での読み込み・`save_pretrained` 後の再ロード・予約枠・3 つの初期化方式を検査する。重みが無い CI でも動く。
- 公開 tokenizer があれば、43 字の洗い出し、D 案・D' 案の 9 文が 1 字 1 トークンで byte が出ないこと、元の 16384 ピースの ID が変わらないこと、欠けた字を含まない文の ID 列が一致すること、`build_tokenizer` で読めることを検査する。
- `slow`（`test_hf_package_slow.py`）: 実重みでパッケージを一時ディレクトリに書き出し、`load_model_from_hf` で読み込む。embedding の行が書き出したものと一致すること（暗黙の resize が起きていないこと）、`lm_head` が tie されていること、新しい字（ザ ヨ ホ ヲ）を含む 1 文で、参照音声つきのプロンプトの LM forward と stop head が有限の値を返すことを確かめる。一時ディレクトリは最後に消える。重みが無ければ skip する（`HOJO_TTS_HF_DIR` で場所を指定できる）。

## 9. 未解決点・注意

- ヌ・ぬ には関連する字が語彙に無く、`related` でも `kana_mean` になる。
- 3 つの初期化方式の優劣は、学習してみないと分からない。
- `sentencepiece_model_pb2` は protobuf を使う。protobuf は今は他のパッケージ（wandb など）経由で入っているだけで、`pyproject.toml` には明記していない（このタスクでは書き換えの対象外）。
- SentencePiece の `nmt_nfkc` は改行を空白にする（元からの挙動）。added token と違い、追加したピースも NFKC の後に一致を取るので、正規化の前処理を別に用意する必要はない。
- 生成した音声の品質は確かめていない。確かめたのは、ロードと LM の forward が通り、値が有限であることだけである。
