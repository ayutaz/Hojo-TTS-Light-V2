# Vast.ai 管理ツール (`python -m tools.vast`)

Mac から Vast.ai の GPU インスタンスを安全に借りて、学習を回し、片付けるための CLI。
料金の調査結果は [vastai-survey.md](vastai-survey.md) を参照。

- 置き場所: `tools/vast/`（標準ライブラリのみ。`vastai` CLI・`ssh`・`tar`・`rsync`・`git` は `tools/vast/runner.py` の一か所から呼ぶ）
- テスト: `uv run --no-sync --with pytest pytest tests/vast -q`（外部呼び出しはすべてモック。tar の往復だけ手元で実際に動かす。課金は発生しない）

## 1. 安全のための決まり

| 決まり | 中身 |
|---|---|
| **`hojo-v2-` のラベル** | Vast アカウントは他プロジェクト（cadex など）と共用の可能性がある。`create` は必ず `hojo-v2-<exp_id>-max<h>h` のラベルを付ける。`setup / sync / run / logs / status / pull / stop / destroy / extend` は、label が `hojo-v2-` で始まらない ID を渡されると **拒否（終了コード 4）**。`watch` と `ledger sync` はそれ以外の台を数えるだけで中身に触らない |
| **課金操作は既定で dry-run** | `create` と `extend` は見積もりと予算判定を表示するだけ。実行は `--yes` を付けたときだけ |
| **予算ガード** | `--yes` でも、台帳の「発生済み + 稼働中の台が上限時間まで動いた場合の残り見込み + 今回の上限見込み（安全係数 1.15）」が総予算 $500 − 余裕 $10 を超えるなら拒否（終了コード 3）。`--max-cost` で 1 実験の上限も掛けられる |
| **ウォッチドッグ** | `create` は onstart に自滅タイマーを必ず入れる。上限時間を過ぎると、最後のチェックポイント退避（最大 15 分）を試してから、インスタンス自身を **destroy**（`--on-timeout stop` で stop）。stop はディスク課金が続くので既定は destroy |
| **Mac 側の見張り** | `watch` が上限超過・予算超過・GPU 遊休・停止中のディスク課金を警告。`--enforce-stop` で、台帳にある自分の台だけを猶予後に stop（ウォッチドッグ不発の保険） |
| **destroy の前に回収** | `destroy` は台帳に `pull` の記録が無いと拒否する（HF に退避済みなら `--force`）。確認として `destroy <ID>` の入力を求める |
| **秘密情報** | Vast の API キーは `vastai` CLI 自身が `~/.config/vastai/vast_api_key`（または環境変数 `VAST_API_KEY`）から読む。このツールは `--api-key` を引数に載せない（載せようとすると実行前に止まる）。出力は `hf_...`・64 桁 hex・`Bearer ...` を伏せ字にする。台帳は `token`・`api_key` などのキーを拒否する |

## 2. 利用者が行う準備

1. **Vast の API キーを更新する**（現在のキーは 401）。
   ```sh
   vastai set api-key   # 対話で貼り付ける。シェル履歴に残さないこと
   vastai show user >/dev/null && echo OK
   ```
   `search` と `estimate` は認証不要の公開 API（`/api/v0/bundles/`）を使うので、キーが無くても動く。
2. **SSH 公開鍵を Vast に登録する**（コンソール → Account → SSH Keys、または `vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"`）。
   鍵を指定するなら `export HOJO_VAST_SSH_KEY=~/.ssh/id_ed25519`。known_hosts は `~/.cache/hojo-vast/known_hosts` に分けて保存する。
3. **HF トークンを Vast 側の環境変数にする**（チェックポイント退避用）。
   - 推奨: Vast コンソール → Account → Environment Variables に `HF_TOKEN`（write 権限）と `HF_CKPT_REPO=<user>/hojo-v2-ckpt` を登録する。全インスタンスに注入され、onstart が `/root/.hojo/env`（600）に書き出して SSH セッションから使えるようにする。
   - 代わりに: 手元の環境変数 `HF_TOKEN` を `setup <ID> --push-hf-token` で送る（ssh の標準入力経由で `/root/.hojo/secrets.env`（600）に置く。引数・ログ・台帳には出ない）。
4. **HF Hub に private の repo を作る**（または `ckpt_sync.sh --create` で private として作らせる）。
5. 同期するコードは手元で commit・push しておく（`setup` は既定で手元の HEAD を clone して checkout する）。

## 3. 使い方

```sh
# 検索（認証不要）。GPU 種別ごとに安い順 64 件を取り、手元で並べ替える
# 回線は既定で下り 1000Mbps 以上（--min-down、0 で無効）。上りは --min-up（既定 0 = 条件なし）
python -m tools.vast search --gpu 4090 --gpu 5090 --min-vram 24 --disk 80 \
    --hours 3 --download-gb 10 --sort total          # 並び: price / dlperf_usd / dlperf / storage / transfer / reliability / down / total
python -m tools.vast search --gpu 4090 --min-down 2000 --min-up 500 --sort down   # 末尾の列 down/up は Mbps、dn$/TB は下りの転送単価
# 見積もり（offer 指定、または単価の手入力）
python -m tools.vast estimate --offer 61536397 --hours 3 --disk 80 --download-gb 10
python -m tools.vast estimate --dph 0.45 --storage-cost 0.3 --hours 10 --disk 100
# 作成: まず dry-run で中身と予算判定を確かめ、良ければ --yes
python -m tools.vast create --offer 61536397 --exp-id exp012_fm --max-hours 4 --disk 80 [--show-onstart]
python -m tools.vast create --offer 61536397 --exp-id exp012_fm --max-hours 4 --disk 80 --yes
# 環境構築（apt で tmux/rsync/git、uv を 0.9.5 に固定、git clone+checkout、uv sync か requirements、nvidia-smi と torch.cuda の確認）
python -m tools.vast setup 7778888 --commit $(git rev-parse HEAD)
python -m tools.vast sync 7778888 --dry-run          # 送るファイルの一覧と合計サイズ
python -m tools.vast sync 7778888                    # 未 push の変更を送る（git ls-files で .gitignore を尊重。tar を ssh に流す）
# 実行（tmux。SSH が切れても続く。ログは <remote>/logs/vast/<session>.log、終了コードは .exit）
python -m tools.vast run 7778888 --session exp012 -- python -u train.py --config cfg/exp012.yaml
python -m tools.vast run 7778888 --session ckpt -- bash tools/vast/remote/ckpt_sync.sh --revision exp012
python -m tools.vast logs 7778888 --session exp012 -n 100 -f
python -m tools.vast status 7778888                  # GPU 使用率・VRAM・経過時間・費用・ウォッチドッグ残り時間
python -m tools.vast extend 7778888 --hours 2 --yes  # 上限の延長（予算判定つき）
# 回収と片付け
python -m tools.vast pull 7778888 --path checkpoints --path logs/vast   # 既定の保存先 ~/hojo-vast-runs/<exp_id>/（--dry-run は大きさとファイル数だけ）
python -m tools.vast destroy 7778888                 # 確認で "destroy 7778888" と入力
# 台帳
python -m tools.vast ledger                          # 実験別・累計・残予算
python -m tools.vast ledger sync                     # 稼働中の台の概算（$/h × 経過時間）を記録
python -m tools.vast ledger invoices --since 2026-12-01   # 実課金（show invoices-v1 --charges）で更新
python -m tools.vast ledger add --exp-id misc --usd 1.2 --note "volume"
```

`-v` を付けると実行する外部コマンドを（伏せ字にして）表示する。リモートの作業ディレクトリは `--remote-dir`（既定 `/workspace/Hojo-TTS-Light-V2`）。

### 転送（sync / pull）が tar を使う理由

Vast の SSH は接続のたびに `Welcome to vast.ai. If authentication fails...` と `Have fun!` を標準出力に出す。rsync はこれで通信が壊れ、`client_loop: send disconnect: Broken pipe` / `rsync error: unexpected end of file`（exit 255）で失敗する（2026-12-16 実機で再現）。そこで既定は tar にした。

- `sync`: `git ls-files -z --cached --others --exclude-standard` のうち作業ツリーにあるファイル（消したもの・ディレクトリは除く）を、手元で `COPYFILE_DISABLE=1 tar -czf - --no-xattrs --null -T <一覧>` にして ssh の標準入力に流し、リモートで `mkdir -p <dir> && tar -xzf - --no-same-owner -C <dir>`。macOS の拡張属性や `._*` は入らない。リモートで消えたファイルは消さない（上書きと追加だけ）。
- `pull`: リモートで目印の行（`HOJO_TAR_<乱数>`）を出してから `tar -czf - [--exclude=...] <path>` を出す。手元は目印より前（案内文）を捨てて `tar -xzf -` で展開する（`tools/vast/runner.py` の `stream` / `copy_stream`）。リモートにパスが無いときは何も送らず失敗として表示する。
- `--method rsync` で rsync も使える（試験用）。その場合はリモートに `~/.hushlogin` を作り、ssh に `-o LogLevel=ERROR` を付ける。案内文がこれで消えるかは未確認。

### uv の版

pyproject の `build-system.requires = ["uv_build>=0.9.5,<0.10"]` に対し、イメージや最新の uv（0.13.16 など）だと版が合わない警告が出る。`setup` は手元と同じ uv 0.9.5 を `~/.local/bin` に入れて（`https://astral.sh/uv/0.9.5/install.sh`、版が違うときだけ）、PATH の先頭に置く。`run` の tmux セッションも `~/.local/bin` を PATH の先頭にする。版は `HOJO_VAST_UV_VERSION` で変えられる（`tools/vast/config.py` の `UV_VERSION`）。

## 4. 費用台帳 `docs/costs/ledger.jsonl`

- 追記のみの JSONL。リポジトリに commit してよい形（秘密情報は入れない。書く前に検査する）。場所は `--ledger` か `HOJO_VAST_LEDGER` で変えられる。
- イベント: `create`（exp_id, instance_id, offer_id, gpu, dph_total, disk_gb, max_hours, estimate_usd, label …）、`cost`（source=`snapshot` 概算 / `invoice` 実課金。インスタンス単位の累計）、`manual`、`extend`、`pull`、`stop`、`destroy`。
- インスタンスの費用 = max(最新の実課金, 最大の概算)。請求の遅れや取りこぼしで少なく見積もらないため。
- 残予算 = 総予算 − 発生済み − 未破棄の台が上限時間まで動いた場合の残り見込み。
- 総予算は `--budget` か `HOJO_VAST_BUDGET`、余裕は `HOJO_VAST_RESERVE`。

## 5. ウォッチドッグ（インスタンス側）

`create` が `--onstart-cmd` で入れるスクリプト（`tools/vast/onstart.py`）:

- 初回起動時に締め切り（epoch 秒）を `/root/.hojo/deadline` に書く。`extend` はこのファイルを書き換える。
- 60 秒ごとに確認し、残り 10 分で `/root/.hojo/WARN_SOON` を作る。締め切りで `/root/.hojo/on_timeout.sh`（既定は `ckpt_sync.sh --once`）を最大 15 分走らせ、Vast REST API で自分を destroy する（5 回失敗したら stop に切り替えて最大 20 回まで再試行）。
- 認証は Vast がコンテナに入れる `CONTAINER_API_KEY`。キーは `curl -K -` の標準入力で渡すので ps やログに出ない。
- stop 後に再起動して締め切りを過ぎていた場合は、30 分の猶予を与える。
- ログ: `/root/.hojo/watchdog.log`。`status` で残り時間とプロセスの生存を表示する。

## 6. 見張り（Mac 側, `watch`）

```sh
python -m tools.vast watch                       # 一覧と警告。終了コード 0=正常, 1=WARN, 2=CRIT
python -m tools.vast watch --quiet --notify      # 警告があるときだけ出力し、通知センターに出す
python -m tools.vast watch --quiet --notify --enforce-stop --grace-minutes 20
```

警告: `OVER_TIME`（上限超過）、`NEAR_TIME`（残り 15 分）、`IDLE`（GPU 使用率 1% 未満が 30 分。状態は `~/.cache/hojo-vast/watch_state.json`）、`BUDGET`、`STOPPED_STORAGE`（停止中のディスク課金）、`UNLEDGERED`（台帳に無い hojo-v2 の台。自動停止はしない）。

**launchd の例**（登録はしていない。使うときに `~/Library/LaunchAgents/dev.hojo.vast-watch.plist` として保存し、`launchctl load` する）:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>dev.hojo.vast-watch</string>
  <key>ProgramArguments</key><array>
    <string>/bin/zsh</string><string>-lc</string>
    <string>cd ~/Desktop/Hojo-TTS-Light-V2 &amp;&amp; python3 -m tools.vast watch --quiet --notify --enforce-stop</string>
  </array>
  <key>StartInterval</key><integer>900</integer>
  <key>StandardOutPath</key><string>/tmp/hojo-vast-watch.log</string>
  <key>StandardErrorPath</key><string>/tmp/hojo-vast-watch.log</string>
</dict></plist>
```

**cron の例**（`crontab -e`）:

```cron
*/15 * * * * cd $HOME/Desktop/Hojo-TTS-Light-V2 && /opt/homebrew/bin/python3 -m tools.vast watch --quiet --notify >> /tmp/hojo-vast-watch.log 2>&1
```

1 日 1 回 `ledger invoices` を回すと、台帳を実課金に合わせられる。

## 7. チェックポイント退避（HF Hub private）

- `tools/vast/remote/ckpt_sync.sh`: `checkpoints/` を N 分ごと（`--interval-min`、既定 30）に `hf_private_upload.py` で上げる。`--once` で 1 回だけ。`--revision <exp>` で実験ごとのブランチに分ける。
- `tools/vast/remote/hf_private_upload.py`: 上げる直前に `repo_info().private is True` を 2 回確かめ、public なら何も上げずに終了コード 3（ループも止まる）。repo が無いときは `--create` 指定時だけ `private=True` で作る。

## 8. 未確認・注意

- `CONTAINER_API_KEY` で destroy できるか（調査でも未確認）。できなければウォッチドッグは 5 回目以降 stop に切り替える。最初の smoke で `/root/.hojo/watchdog.log` を確かめ、`watch --enforce-stop` を併用する。
- onstart 内で `CONTAINER_ID` / `CONTAINER_API_KEY` / アカウント環境変数が見えること、onstart の長さ制限（約 4KB とされる。現在約 1.9KB）。
- `show invoices-v1 --charges --raw` の明細形式（`source: "instance-<id>"` を想定し、`instance_id`・`metadata.instance_id` も見る）。キー更新後に `ledger invoices` で確かめる。
- 既定イメージ `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`（5090 対応のため CUDA 12.8）。ホストの CUDA 上限が 12.8 未満の offer は `create` が拒否する（`--image` を変えれば可）。
- 公開 API の offer 検索は 1 回 64 件まで。id では絞れず `ask_contract_id` で絞る（2026-12-16 確認）。
