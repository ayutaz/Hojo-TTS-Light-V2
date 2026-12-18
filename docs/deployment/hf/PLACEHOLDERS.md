# モデルカードの埋め忘れの印（`{{...}}`）の一覧

- 作成: 2026-12-18
- 対象: [README.md](README.md)（HF のモデルカード）。LICENSE.md・NOTICE.md・LICENSE-APACHE-2.0.txt には印は無い。
- **このファイルは HF に上げない**（`make_hf_upload.py` に `--extra` で渡さない）。

NJ4（`nj4_stop_step15000`）の評価がまだ無いので、カードの数値の置き場所に `{{NJ4_...}}` の印を置いた。NJ4 の評価が出たら、すべて埋める。`scripts/deploy/make_hf_upload.py` は、カードに `{{` が 1 つでも残っていると失敗する（`card_placeholders`、終了コード 1）。

「J4 の参考値」は、比べるための記録である（JSUT を含む J4 の値。EXP-011・EXP-013）。**NJ4 の値として書かないこと。**

## 1. 書き方

- 割合は小数 1 桁と `%`（例 `5.1%`）。SIM は小数 3 桁（例 `0.882`）。
- 信頼区間（`_CI`）は「下限〜上限」で `%` を付ける（例 `2.3〜8.4%`）。カードの側に括弧がある。
- 埋めるときは、カードの写しではなく `docs/deployment/hf/README.md` を直接書き換えて commit する。全部埋めたら、`grep -n '{{' docs/deployment/hf/README.md` が何も出さないことを確かめる。

## 2. 評価の数値

条件は、カードの 3.1 節のとおり（上流の CUDA 経路、seed 42、`max_audio_seconds` 20、`stop_threshold` 0.3）。

### 2.1 日本語の読み（カード 3.2 節の表、英語の要約、4 節の 5）

評価セット `hojo_ja_cat_v1`（120 文、D 案）、参照はつくよみちゃんコーパスの 1 発話。

| 印 | 表の位置 | 中身 | J4 の参考値 |
|---|---|---|---|
| `{{NJ4_JA_CER_CHUNK40}}` | 3.2 節「NJ4・40 字（`auto`）」の読み CER。英語の要約にもある | 40 字分割（`chunk_max_chars: auto` と同じ）の読み CER | 5.1% |
| `{{NJ4_JA_CER_CHUNK40_CI}}` | 同じ行の括弧 | その 95% 信頼区間 | 2.3〜8.4% |
| `{{NJ4_JA_SHORT_CHUNK40}}` | 同じ行の short。4 節の 5 にもある | short カテゴリの読み CER | 15.8% |
| `{{NJ4_JA_STOPFAIL_CHUNK40}}` | 同じ行の停止の失敗 | 止まらなかった文の割合 | 1.7% |
| `{{NJ4_JA_CER_NOCHUNK}}` | 3.2 節「NJ4・なし」の読み CER | 分割なしの読み CER | 5.9% |
| `{{NJ4_JA_CER_NOCHUNK_CI}}` | 同じ行の括弧 | その 95% 信頼区間 | 2.9〜9.3% |
| `{{NJ4_JA_SHORT_NOCHUNK}}` | 同じ行の short | short カテゴリの読み CER | 15.8% |
| `{{NJ4_JA_STOPFAIL_NOCHUNK}}` | 同じ行の停止の失敗 | 止まらなかった文の割合 | 3.3% |

### 2.2 未学習の話者（カード 3.3 節の表、4 節の 3）

FLEURS ja test 158 文、40 字分割、同じ疑似話者の別の発話を参照。

| 印 | 表の位置 | 中身 | J4 の参考値 |
|---|---|---|---|
| `{{NJ4_FLEURS_CER_RAW}}` | 3.3 節「NJ4・そのまま」の読み CER | 参照の雑音除去なし | 32.4% |
| `{{NJ4_FLEURS_SIM_RAW}}` | 同じ行の SIM | wavlm-base-plus-sv の cos | 0.871 |
| `{{NJ4_FLEURS_STOPFAIL_RAW}}` | 同じ行の停止の失敗。4 節の 3 にもある | 止まらなかった文の割合 | 81.0% |
| `{{NJ4_FLEURS_CER_DENOISE}}` | 3.3 節「NJ4・雑音除去」の読み CER | `ref_denoise: true` | 9.1% |
| `{{NJ4_FLEURS_CER_DENOISE_CI}}` | 同じ行の括弧 | その 95% 信頼区間 | 6.9〜11.5% |
| `{{NJ4_FLEURS_SIM_DENOISE}}` | 同じ行の SIM | | 0.882 |
| `{{NJ4_FLEURS_STOPFAIL_DENOISE}}` | 同じ行の停止の失敗。4 節の 3 にもある | | 7.0% |

### 2.3 英語・中国語（カード 3.4 節の表、英語の要約、4 節の 1・2）

英 41 文・中 35 文。参照は同じ言語の話者の 1 発話（EXP-013 と同じ、LibriTTS-R・AISHELL-3 を VAE から戻したもの）。中国語は ASR の出力を `zhconv` で簡体字にそろえて採点する（EXP-013 の 5 節と同じ）。

| 印 | 表の位置 | 中身 | J4 の参考値 |
|---|---|---|---|
| `{{NJ4_EN_WER_AUTO_S42}}` | 3.4 節「NJ4 `auto`」の英 WER の左。英語の要約にもある | `chunk_max_chars: auto`、seed 42 | 0.9% |
| `{{NJ4_EN_WER_AUTO_S43}}` | 同じ欄の右。英語の要約にもある | 同、seed 43 | 2.4% |
| `{{NJ4_ZH_CER_AUTO_S42}}` | 3.4 節「NJ4 `auto`」の中 CER の左。英語の要約にもある | `auto`、seed 42 | 1.7% |
| `{{NJ4_ZH_CER_AUTO_S43}}` | 同じ欄の右。英語の要約にもある | 同、seed 43 | 0.9% |
| `{{NJ4_EN_WER_NOCHUNK_S42}}` | 3.4 節「NJ4 分割なし」の英 WER。4 節の 1 にもある | 分割なし、seed 42 | 13.3%（EXP-013。EXP-011 の参照では 20.8%） |
| `{{NJ4_ZH_CER_NOCHUNK_S42}}` | 3.4 節「NJ4 分割なし」の中 CER。4 節の 1 にもある | 分割なし、seed 42（簡体字にそろえる） | 23.6%（EXP-013。簡体字にそろえる前の採点とみられる。EXP-011 の参照では 17.0%） |
| `{{NJ4_EN_WER_JAREF}}` | 4 節の 2 | 日本語話者（つくよみちゃん）の参照で英文、`auto` | 分割なしで 55.3%（EXP-011）。`auto` では測っていない |
| `{{NJ4_ZH_CER_JAREF}}` | 4 節の 2 | 日本語話者の参照で中文、`auto` | 分割なしで 28.6%（EXP-011）。`auto` では測っていない |

- 4 節の 2 は「公開重みは分割なしで 0.2%・0.9%」と書いている（EXP-011 の値）。NJ4 を分割なしで測るなら、カードの「`auto` の分割。」を消す。

## 3. 学習の記録

| 印 | 位置 | 中身 | J 系の参考 |
|---|---|---|---|
| `{{NJ4_TRAIN_GIT_COMMIT}}` | 1.1 節の末尾 | NJ1〜NJ4 の学習に使った commit の sha（`make_hf_upload.py --git-commit` に渡すものと同じ） | — |
| `{{NJ_TRAIN_COMPUTE}}` | 7 節 | GPU の種類・台数・時間（例「NJ1: H100 SXM 1 台・約 N 時間、NJ2〜NJ4: …」）と、データの前処理（J 系と共用なら「RTX 4090 を最大 9 台、約 2.5 時間（J 系と共用）」） | J1 は H100 1 台で約 7 時間、J2〜J4 は RTX 4090 1 台で計約 6 時間 |
| `{{NJ_TRAIN_COST}}` | 7 節 | Vast.ai の費用（`python -m tools.vast ledger show` の NJ 系の合計。前処理を含めるかを書き添える） | — |

## 4. 印ではないが、公開の前に確かめること

- **gate は、HF のモデルの設定画面で有効にする**（Settings → Enable Access request → automatic approval）。front matter の `extra_gated_*` は同意の画面の文言と入力欄を決めるだけで、gate そのものを有効にしない。`huggingface_hub` なら `HfApi().update_repo_settings(repo_id, gated="auto")`。
- 3.5 節（速さ）は公開重みの値だけを載せた。NJ4 で測ったら、NJ4 の行を足してよい。
- 3.2 節・3.3 節の「学習前」と「VAE で再構成」の行は、JSUT と無関係な値（EXP-006）なので、そのまま使う。
- 2.1 節の「同じ手順の前の版で確認」は J4 での確認（EXP-012）のこと。NJ4 で `stop_threshold` 0.8 を測ったら、値を足してよい。
