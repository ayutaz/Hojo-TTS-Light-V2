# Vast.ai 調査（料金・仕組み・既存資産・自動化の設計・予算の初期見積もり）

- 調査日: 2026-12-16（価格は 2026-12-16 08:30〜08:55 UTC 頃に取得した、その時点の値）
- 総予算: $500
- この調査では、インスタンスと volume の作成、入金などの課金操作を一切していない。API キーやトークンの値は表示も記録もしていない。
- 生データと集計スクリプトの置き場所（一時領域）: `/private/tmp/claude-1518468357/s/561026675884/scratchpad/vast/`
  - `data/*.json`: offer の生データ
  - `bin/fetch_all.py`、`bin/agg.py`: 取得と集計のスクリプト
  - `price_table.md`: 集計結果の表
  - `cutetts/`: CuteTTS-jp から取ったファイル
  - `docs/`: 公式ドキュメントの写し

---

## 0. 結論の要約

1. **価格は認証なしで取れる。**
   - `vastai` CLI は使えなかった。空のキーは形式エラー（400）、保存済みのキーは 401 Invalid user key になる。
   - 公開 REST API `GET https://console.vast.ai/api/v0/bundles/?q=<JSON>` は、キーなしで offer を返す（`/api/v0/volumes/search/` も同じ）。
   - 鍵が直るまでのあいだも、価格の監視と費用の見積もりはできる。
2. **既定は RTX 4090 にする。** オンデマンドの中央値は $0.47/h、下位 10% は $0.40/h（verified、1 GPU）。
   - 157M パラメータ級のモデルには、A100 や H100 は割高になる（DLPerf/$ で 4090 の約半分）。
   - RTX 5090 は DLPerf/$ が最良（中央値 256）。下位 10% の価格（約 $0.50/h）で取れるなら、学習に使う候補になる。
   - 評価の生成は自己回帰でバッチ 1 のため GPU が埋まらない。安い RTX 3090（中央値 $0.24/h）で足りる。
3. **時給の表示に入っていない費用がある。**
   - ディスク（確保した量、$/GB/月）と転送（$/TB）は時給の表示に含まれない。
   - ディスクの単価は中央値 $0.31/GB/月。300 GB 確保すると約 $0.13/h になり、4090 の時給の約 3 割が上乗せされる。
   - 下りの転送は中央値 $10.7/TB で、ホストによって $0〜$47/TB と幅がある。1,000 時間分の生音声（約 0.66 TB）を取り込むと $2〜$30 かかる。
4. **終わったら stop ではなく destroy する。**
   - stop してもストレージの課金は続く。さらに、再開時に同じ GPU が空いている保証がない（公式に明記）。
   - Vast の volume は作ったマシンに固定されるので、チェックポイントの退避先には向かない。
   - **退避先は HF Hub の private repo を主にする**（Free で計 100 GB まで無料）。超える分は Backblaze B2 か Cloudflare R2 に置く。
5. **既存の資産を流用できる。**
   - ayutaz/CuteTTS-jp: `scripts/vastai_bootstrap.sh` と SKILL の Vast 手順。12.5 Hz の LM と diffusion head という同じ形のモデルの実測値がある。
   - ~/Documents/cadex/robot-project/vastai: 標準ライブラリだけで書いた Vast REST クライアント。label による安全装置、N+1 台の sweep、回収の検証が入っていて、テスト付き。
   - 新しい道具は、この 2 つを土台にして作るのが早い。
6. **初期の見積もり**（RTX 4090。実測で計算し直す前提）:
   - 1,000 時間分の VAE latent 生成: 約 12〜28 時間、約 $10〜25
   - 30k step の学習: 約 1〜3.5 時間、約 $0.6〜2
   - 評価 1 回: 約 $0.3〜0.5
   - $500 あれば、30k step 級の実験を 80 本前後、本番の長時間学習を数本、20% の予備費を確保しても回せる。

---

## 1. 現在の価格（verified、1 GPU、借りられる状態の offer）

### 1.1 取得の方法と注意

- 取得元は `https://console.vast.ai/api/v0/bundles/` で、認証なし。条件は `vastai search offers` の既定と同じにした（`verified=true`、`external=false`、`rentable=true`、`rented=false`、`num_gpus=1`）。
- 1 回の検索は 64 件で打ち切られる。そこで `dph_total` の価格帯を分けて、全件を集めた（`bin/fetch_all.py`）。
- 各列の意味:
  - **OD**（on-demand）: 価格は `dph_total`。GPU 代と、既定のディスク約 8 GB 分を含む。
  - **bid**（interruptible）: 価格は `min_bid`（その時点の最低入札額）。
- 未検証（unverified/deverified）のホストを含めると、4090 は $0.07/h という表示もあった。ただし DLPerf が 10 しかないなどの異常値なので除いた。
- 価格は需給で毎日動く。表は 2026-12-16 時点の 1 回分にすぎない。

### 1.2 GPU 別の集計

| GPU | VRAM | OD 件数 | OD 下位10% $/h | **OD 中央値 $/h** | OD 最安 | bid 下位10% | bid 中央値 | 信頼性 中央値 | DLPerf 中央値 | DLPerf/$ 中央値 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 24 GB | 42 | 0.170 | **0.243** | 0.166 | 0.131 | 0.147 | 0.994 | 44 | 177 |
| **RTX 4090** | 24 GB | 56 | 0.402 | **0.474** | 0.364 | 0.200 | 0.340 | 0.996 | 97 | 207 |
| RTX 5090 | 32 GB | 62 | 0.501 | **0.750** | 0.465 | 0.347 | 0.537 | 0.994 | 199 | **256** |
| RTX 6000 Ada | 48 GB | 9 | 0.539 | **0.629** | 0.536 | 0.261 | 0.347 | 0.997 | 113 | 180 |
| (参考) RTX A6000 | 48 GB | 10 | 0.476 | 0.504 | 0.402 | 0.180 | 0.356 | 0.995 | 55 | 106 |
| (参考) L40S | 45 GB | 4 | 0.641 | 0.735 | 0.601 | 0.400 | 0.400 | 0.997 | 94 | 133 |
| **A100 80GB**（PCIe と SXM4） | 80 GB | 15 | 0.871 | **1.060** | 0.804 | 0.408 | 0.864 | 0.994 | 128 | 119 |
| (参考) A100 40GB | 40 GB | 25 | 0.542 | 0.704 | 0.328 | 0.209 | 0.375 | 0.994 | 95 | 130 |
| **H100 80GB**（PCIe と SXM） | 80 GB | 13 | 2.217 | **3.405** | 2.162 | — | — | 0.995 | 335 | 94 |
| (参考) H100 NVL | 94 GB | 4 | 3.043 | 3.256 | 3.003 | 2.280 | 2.333 | 0.988 | 366 | 111 |

補足:

- **4090 を条件で絞った場合**: 信頼性 0.99 以上、下り 500 Mbps 以上、ディスク空き 200 GB 以上で絞ると 31 件。下位 10% は $0.404、中央値は $0.474。
- **4090 の DLPerf**: 下位 10% が 96、中央値が 97、上位 10% が 126。
- **4090 の 1 台あたりの CPU とメモリ**（中央値）: 実効 21 コア、RAM 63 GB。
- **3090 の CPU**（中央値）: 実効 12 コア。前処理の律速は CPU 側なので、コア数も確かめて選ぶ。
- **日本にある offer**: 4090 が $0.42、A100 PCIe が $0.64 などがある。転送の速さが要るときの候補になる。
- **過去の実績**: CuteTTS-jp では 2026-09 に RTX 3090 を $0.12〜0.17/h で借りている。今回の 3090 の下位 10%（$0.17）と合う。

### 1.3 ストレージと転送の単価（全 GPU、OD 240 件）

| 項目 | 最小 | 下位10% | **中央値** | 上位90% | 最大 |
|---|---:|---:|---:|---:|---:|
| ディスク `storage_cost`（$/GB/月） | 0.04 | 0.20 | **0.31** | 0.67 | 1.00 |
| 下り `internet_down_cost_per_tb`（$/TB） | 0 | 2.67 | **10.7** | 38.8 | 46.7 |
| 上り `internet_up_cost_per_tb`（$/TB） | 0 | 4.00 | **12.0** | 40.0 | 102.4 |
| local volume の offer（$/GB/月、64 件） | 0.067 | — | **0.20** | — | 0.467 |

- `inet_*_cost` は API 上の単位が $/GB で、CLI は 1024 倍して $/TB で表示する。
- ディスクの課金の例（中央値 $0.31/GB/月 の場合）:

  | 確保量 | 1 時間あたり | 1 か月あたり |
  |---:|---:|---:|
  | 50 GB | $0.021 | $15.5 |
  | 150 GB | $0.064 | $46.5 |
  | 300 GB | $0.127 | $93 |

  時給 $0.47 の 4090 に 300 GB 付けると、ディスク分が約 27% 上乗せされる。**ディスクは必要最小限で確保する。後から拡張できない。**
- 転送の課金の例:
  - 1,000 時間分の生音声（gol 相当で約 0.66 TB）の取り込みは、下り単価の中央値で約 $7、上位 10% のホストなら約 $26 になる。
  - 前処理のように大量に取り込むジョブでは、`inet_down_cost` が安いホストを選ぶこと自体が節約になる。

---

## 2. Vast.ai の仕組み

ドキュメントはすべて 2026-12-16 に取得した現行版で、各ページに更新日の記載はない。

### 2.1 stop と destroy

| 状態・操作 | GPU 料金 | ストレージ料金 | 帯域料金 | 備考 |
|---|---|---|---|---|
| running | かかる | かかる | かかる | |
| **stop（stopped）** | かからない | **かかり続ける** | かかる | 停止中の単価は稼働中より高いことが多い（ホストの設定） |
| exited（コンテナが異常終了） | 明記なし | 続くと推測（未確認） | | |
| offline（ホストが切断中） | かからない | かからない | | |
| Loading（起動中） | かからない | | | |
| **destroy** | 止まる | 止まる | | 取り消せない。ディスクも消える |

- 出典:
  - https://docs.vast.ai/guides/instances/pricing （"Storage charges continue even when instances are stopped"）
  - https://docs.vast.ai/guides/reference/billing
  - https://docs.vast.ai/cli/reference/show-instances
- **stop から再開できる保証はない。**
  - start は、同じマシンの GPU が空いている場合に限って成功する。
  - 30 秒を超えて SCHEDULING のままなら、GPU が他人に借りられている可能性が高い。
  - 公式も、終わったときの stop は勧めていない。
  - 出典: https://docs.vast.ai/cli/reference/start-instance 、https://docs.vast.ai/guides/instances/manage-instances
- **契約期限（Lifetime）**: offer ごとに上限の期間（`end_date`）がある。期限が来ると停止し、48 時間後に削除されうる。
- 作成時に `--cancel-unavail` を付けると、スケジュールに失敗したとき「停止状態のインスタンス」を残さず、エラーを返す。**付けることを推奨する**（停止状態で残ると課金が続くため）。

### 2.2 ストレージの決まり方

- 作成時の `--disk`（既定は 10 GB）で確保した容量に、インスタンスが存在するかぎり毎秒課金される。使った量ではなく確保した量で決まる。
- **作成後に拡張も縮小もできない。** 足りなくなったら作り直すか、volume を付ける。

### 2.3 Volume（永続ストレージ）

- **local volume しかない。** 作ったマシンに物理的に固定され、同じマシン上のインスタンスにしか付けられない。サイズも後から変えられない。
- **マシンをまたぐ network volume はない。** 公式も「マシンをまたぐ永続データにはオブジェクトストレージを使え」と書いている（https://docs.vast.ai/examples/migrations/runpod-to-vast ）。
  - CLI には `create network-volume` があるが、公開の検索 API は 404 を返した。
- 操作:
  - 単体で作る: `vastai search volumes` → `vastai create volume <offer> -s <GB>`
  - インスタンスと同時に作る: `create instance --create-volume <ask> --volume-size N --mount-path /data`
  - 既存のものを付ける: `--link-volume <id>`
  - 削除: `delete volume`
  - 別マシンへ複製: `vastai clone volume`
- 料金: offer ごとに違う。今回の検索では中央値 $0.20/GB/月（$0.067〜0.467）。
- **この研究での評価**: マシンに縛られ、借りたい GPU がそのマシンで空いているとは限らない。中断からの再開の手段にならないので、**使わない**。

### 2.4 テンプレート、onstart、SSH

- **起動の形式**
  - `--ssh`: SSH のみ。
  - `--jupyter`: Jupyter と SSH。
  - entrypoint/args: イメージをそのまま動かす。
  - `--direct`: 直接接続で、プロキシより速い。開いたポートのあるマシンが必要。
  - ssh/jupyter 形式では、イメージの ENTRYPOINT は実行されない。起動時の処理は `--onstart <file>` か `--onstart-cmd "<script>"` に書く。
- **環境変数**
  - `--env '-e K=V -p 8080:8080'` で渡す。
  - ssh 形式では、渡した値が SSH のセッションから見えない。onstart で `env >> /etc/environment` が要る。
  - 機密の値は、アカウント設定の Environment Variables に入れるよう公式は勧めている。
  - **この研究では、HF トークンは `--env` でも、アカウント全体の環境変数でも渡さない。** SSH の標準入力から `~/.cache/huggingface/token` に書く（CuteTTS-jp で実績がある方法）。
- **SSH**
  - 鍵を登録する: `vastai create ssh-key ~/.ssh/id_ed25519.pub`（Mac に `id_ed25519.pub` はある）
  - 接続先を取る: `vastai ssh-url <id>`
  - 動いているインスタンスに鍵を足す: `vastai attach ssh <id> <key>`
  - 既定では tmux に入る。`touch ~/.no_auto_tmux` で無効にできる。
  - scp はプロキシ経由で 1 GB 未満が推奨。大きいものは `--direct`、または `tar | ssh` か rsync を使う。
- **テンプレート**: `--template_hash` で作成できる。`create template` で、イメージ・onstart・env・ディスクを固定できる。ただし onstart をリポジトリ側で管理するなら、テンプレートは必須ではない。

### 2.5 データの移動とクラウド連携

- **`vastai copy SRC DST`**
  - rsync を使う。`C.<id>:path`、`local:path`、`V.<vol>:path`、`s3.<conn>:path` などに対応する。
  - 停止中のインスタンスともやり取りできる。
  - `/root` や `/` をコピー先にすると、SSH の権限が壊れる。
- **`vastai cloud copy --src --dst --instance --connection --transfer "Instance To Cloud"|"Cloud To Instance"`**
  - 対応先: Google Drive、S3、Backblaze B2、Dropbox、HF Storage Buckets（model/dataset の repo は不可）。
  - 接続は Web の Settings → Cloud Connections で作る。
  - `--schedule HOURLY|DAILY|WEEKLY` で定期実行できる。
  - 認証情報は一時的にホストに置かれる。
- **`vastai execute <id> '<cmd>'`**: ls/rm/du だけ。停止中の掃除用。
- **`vastai logs <id> --tail N`**: コンテナのログ。onstart の出力を見るのに使う。
- **`vastai label instance <id> <label>`**: label を付ける。作成時の `--label` でも付けられる。**台帳と安全装置の鍵にする。**
- **`vastai show instances --raw`**: JSON を返す。`actual_status`、`dph_total`、`start_date`、`label`、ssh の接続先を含む。
- **`vastai show invoices-v1 --raw -s YYYY-MM-DD`**: 請求履歴（旧来の `show invoices` は非推奨）。台帳の突き合わせに使う。

### 2.6 自動停止

- **stop/destroy を予約する機能は見つからなかった。** 定期実行（`--schedule`）があるのは cloud copy、execute、change bid、reboot だけ。
- **インスタンスの中から自分を消すことはできる。**
  - 中には `CONTAINER_ID` とインスタンス専用の `CONTAINER_API_KEY` が入っている。
  - `vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY` で止められる（destroy も同様と書かれている）。
  - **destroy の権限があるかは、smoke で確かめる。**
  - CLI がイメージに無ければ、curl で `DELETE https://console.vast.ai/api/v0/instances/$CONTAINER_ID/` に Bearer トークンを付けて送る（cadex の offers.py と同じ API）。
- **残高が $0 以下になったとき**
  - インスタンスは自動で stop される。
  - カードを登録していないと、インスタンス・volume・データが削除される。
  - **残高には余裕を持たせる。** 退避していないチェックポイントは消えうる。

### 2.7 interruptible（bid）、on-demand、reserved

- **interruptible**
  - `--bid_price` で入札して借りる。
  - より高い入札や on-demand の要求が来ると stop される。プロセスは kill されるが、ディスクは残る。
  - 優先順位が戻れば自動で再開するが、長く待つことがある。止まっているあいだもストレージの課金は続く。
  - 今回の価格では、4090 の bid の中央値（$0.34）は OD の約 72%、下位 10%（$0.20）は約 42%。
- **on-demand**: ホストが決めた固定価格で、中断されない。
- **reserved**: 1、3、6 か月の前払いで最大 50% 引き。$500 の規模では縛りが強すぎるので、**使わない**。
- **この研究での使い分け**
  - 学習: on-demand。チェックポイントの退避と再開の経路を固めるまでは、interruptible を使わない。
  - 前処理: 書庫 1 本ずつ再開できる作り（CuteTTS-jp の P1e 方式）なら、interruptible を試してよい。
  - interruptible で止まって待つあいだもストレージ代はかかる。**一定時間（例: 30 分）再開しなければ destroy して、別の台でやり直す**ように監視する。

### 2.8 課金の単位と請求

- 秒単位で、最低時間も切り上げもない。クレジットの前払いが必須（カード・暗号資産）。使ったクレジットは返金されない。
- 帯域料金は $/h の表示に含まれない。そのため、表示から想像するより残高が速く減ることがある（公式の注意書き）。

---

## 3. 手元とGitHubにある既存資産

### 3.1 一覧

| 資産 | 場所 | 中身 | 再利用 |
|---|---|---|---|
| **CuteTTS-jp の Vast 手順** | GitHub `ayutaz/CuteTTS-jp`（下に内訳） | 下の表 | **高い。** 手順・落とし穴・実測値をそのまま使える。モデルが同じ形（12.5 Hz の latent、LM と diffusion head） |
| **cadex の Vast ツール** | `~/Documents/cadex/robot-project/vastai/`（Python 約 2,200 行。`tests/test_vastai_*.py` が 9 本）、`docs/training-vastai.md`、`.claude/skills/q8-vastai-gpu-training/SKILL.md` | 下の表 | **中程度。** offers.py と config.SSHTarget はほぼそのまま使える。remote.py は cadex の学習器（受領書・sha256）に強く結びついているので、学習の起動部分は書き直す |
| piper-plus の計画書 | `~/Desktop/piper-plus/docs/design/zero-shot-public-model-release-plan-2026-10-10.md`（piper-plus-* の worktree にも同じ文書） | 計画の段階「P3 Vast.ai 小規模 smoke」と、「Vast は 401 Invalid user key で復旧の確認が要る」という記述だけ。コードは無い | 低い（方針の参考だけ） |
| vastai CLI | `~/.local/bin/vastai`（v1.4.1、uv tool） | `search offers/volumes`、`create instance`（`--cancel-unavail`、`--label`、`--onstart-cmd`、`--bid_price`）、`show invoices-v1`、`copy`、`cloud copy` | 鍵を更新すれば使える。上流に AI エージェント向けの SKILL.md がある（`vast-ai/vast-cli/master/vastai/SKILL.md`） |

CuteTTS-jp の内訳:

| ファイル | 中身 |
|---|---|
| `scripts/vastai_bootstrap.sh` | git clone か pull、`uv sync --all-extras`、`hf download` で checkpoint を取得、pytest で健全性を確認、VRAM ベンチ（任意） |
| `scripts/s1_preprocess.sh` | 生音声の取得から latent の生成、HF への公開までを、インスタンス上で完結させる |
| `scripts/s1_train.sh` | HF から latent を取得して学習し、診断する |
| `.claude/skills/cutetts-ja-pipeline/SKILL.md` の「vast.ai で回す」節 | 運用の手順 |
| `docs/japanese-training/execution-log.md` | 費用と時間の実測 |

cadex の Vast ツールの内訳:

| ファイル | 中身 |
|---|---|
| `offers.py` | REST の search/create/destroy/list。`create_many`（N+1 台）。費用の見積もり（GPU 代とディスク代） |
| `sweep.py` | 複数台への割り振り、壊れた台を退かせる処理、失敗した回の再投入 |
| `remote.py` | ssh/rsync、起動、進捗、sha256 による回収の検証、再開 |
| `config.py` | `.env` と SSH 接続先の設定 |
| `cli.py` | コマンドの入口 |

### 3.2 CuteTTS-jp から引き継ぐ運用知識

**手順**

- **環境構築**: `ssh -p <port> root@<host> 'bash -s' < scripts/vastai_bootstrap.sh`。uv だけで揃える。torch の index は pyproject.toml に宣言する。
- **コードを送る**: `git -c core.autocrlf=false archive HEAD | gzip | ssh ... 'tar xzf -'`
  - autocrlf が有効だと、shell スクリプトが CRLF になって静かに壊れる。
  - gitignore 済みの評価セット（`data/eval/*.json`）は別に送る。送り忘れて FileNotFoundError を踏んだことがある。
- **実行**
  - `setsid nohup bash job.sh > job.log 2>&1 < /dev/null &` で切り離す。
  - `python -u` を使い、**リモート側で `| tail` や `| grep` に通さない**（バッファされて、終わるまで 1 行も出ない）。
- **HF トークン**: `ssh ... 'mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token'` で、標準入力から流し込む。
- **大きいデータ**: 215 GB の生音声は Mac に落とさない。インスタンス上で取得して latent にし、HF（gated dataset）に上げる。以後は約 2 GB の取得だけで学習できる。
- **評価**: 同じインスタンス上で `--shard 3` に分けて並列に回す。単独だと GPU 使用率は 15〜71%、3 並列で 98% になった。
- **片付け**: `yes | vastai destroy instance <id>`。自分が作っていないインスタンスには触らない。

**cadex 側の教訓**

- vast のアカウントは他の作業と共有されているかもしれない。cadex では別の作業のインスタンス（L40S）が動いていた。label の接頭辞で見分ける。
- 表で選んだ offer の ID はすぐ無効になる（`no_such_ask`）。検索した直後に借りる。
- 回線が 1 Gbps 未満の台は、イメージの取得に 30 分以上かかった。
- GPU が壊れた台（`cuInit` が `CUDA_ERROR_UNKNOWN`）や、SSH の鍵が通らない台（13 台中 2 台）があった。予備を 1 台足して吸収する。
- 起動直後に `Connection refused` が出るのは普通。5 分までは再試行する。
- 見積もりは smoke の時間で出さない。JIT コンパイルの分だけ 7 倍に出た。
- バックグラウンドの終了通知は届かないことがあった（35〜45 分止まった）。15 分ごとに自分で見に行く。

### 3.3 CuteTTS-jp の実測値（見積もりの根拠）

| 作業 | GPU | 実測 |
|---|---|---|
| latent cache の生成（Pass A、6,112 発話・8.13 h） | ローカルの 16 GB GPU | **実時間の 44.5 倍**。VRAM のピークは 2.48 GB。全量 10,654 h なら 239 GPU 時間と外挿 |
| gol 5 ゲームの前処理（326 h、215 GB を取得して latent にし、HF に上げる） | Vast の RTX 3090 | **約 9 時間・$2.8**（取得込みで実時間の約 36 倍） |
| latent から波形に戻し、F0 を求める | A10、16 workers | 実時間の約 50 倍。**律速は CPU** |
| 学習 30,000 step（batch 4） | Vast の RTX 3090 | **1.35 時間（162 ms/step）**、評価を含めて約 $0.6 |
| CER 評価（600 文）と抑揚の評価 | Vast の RTX 3090 | 約 40 分と約 10 分 |
| 学習率の掃引（4 水準と評価） | Vast の RTX 3090（$0.123/h） | 約 6.5 時間・$0.80 |

- **Hojo-TTS-Light V2 も同じ形をしている**: 12.5 Hz、LM 86.5M と diffusion head 70.5M（README）。CuteTTS-jp のモデル（OPPOer/CuteTTS 由来）と同じ 12.5 Hz の latent・LM・diffusion head の構成なので、実測値を出発点に使える。
- **要確認**: 音声コーデック（VAE）が CuteTTS と同じなら、HF の `tts-dataset/cutetts-ja-latents`（265.7 h、gated）をそのまま使え、latent 生成を省ける。

---

## 4. Mac から管理する道具の設計案

### 4.1 方針

- **名前と形**: `tools/vast/`（仮）に、uv で動く Python パッケージ `hojo_vast` を置く。標準ライブラリの urllib で REST を直接叩き、`vastai` CLI には頼らない。
  - cadex の offers.py を土台にする。CLI の出力形式の変化に影響されず、テストもしやすい。
- **安全装置**
  - **label の接頭辞を `hojo-v2-` に固定する。** destroy、ssh、起動は、この接頭辞を持ち、台帳に ID がある台にだけ送る。
- **課金が始まる操作**
  - 課金が始まるのは `create` だけで、既定は dry-run（中身を見せるだけ）にする。
  - 実際に借りるのは `--yes` を付けたとき。そのとき、台帳の累計に今回の見積もりの上限を足して、予算の上限（$500 から予備費を引いた額）を超えるなら拒む。
- **秘密情報**: キーは `~/.config/vastai/vast_api_key` を読むだけにする。表示もログ出力もしない。HF トークンは SSH の標準入力で渡す。

### 4.2 コマンドと流れ

| 段階 | コマンド（案） | 中身 |
|---|---|---|
| 検索と費用比較 | `offers --gpu 4090,5090,3090 --hours 3 --disk 80 --down-gb 10 --up-gb 5` | 公開 API（認証なし）で検索する。**総額 =（`dph_base` + disk × `storage_cost` / 730）× 時間 + 下り GB × `inet_down_cost` + 上り GB × `inet_up_cost`** を計算し、安い順に並べる。信頼性 0.99 以上、下り 1 Gbps 以上、`cuda_max_good` が 12.8 以上、`end_date` が十分先、を既定の条件にする |
| 作成 | `create --exp <name> --gpu 4090 --max-hours 6 --disk 80 [--yes]` | 検索した直後に安い順に借りる。`--cancel-unavail`、`--ssh --direct`、`--label hojo-v2-<exp>-<YYYYMMDD-HHMM>`、`--onstart-cmd`（自滅タイマーを入れる。4.3 節）を付ける。台帳に「予定の上限額」を書く |
| SSH | `ssh <exp>` / `wait <exp>` | `ssh-url` を取り、ConnectTimeout と ServerAliveInterval を付ける。起動直後の refused は 5 分まで再試行する |
| 環境構築 | `bootstrap <exp>` | CuteTTS-jp の bootstrap に合わせ、`uv sync`（torch 2.7.1 cu128。5090 にも対応）、`nvidia-smi` の確認、`pytest -m "not slow"` を行う |
| コードの同期 | `sync <exp>` | `git -c core.autocrlf=false archive HEAD` と未追跡の評価セットを `tar \| ssh` で送る。commit の hash を台帳に記録する |
| HF からの取得 | `fetch <exp> --repo ...` | リモートで `HF_HUB_ENABLE_HF_TRANSFER=1 hf download` を実行する |
| 学習 | `run <exp> -- python -u train.py ...` | `tmux new -d -s job` か `setsid nohup` で動かし、pid とログのファイルを残す。標準出力にパイプを通さない |
| ログ | `logs <exp> [-f]` / `status <exp>` | `tail` と progress.json（step、loss、秒/step）と `nvidia-smi --query-gpu=utilization.gpu` を見る |
| チェックポイント退避 | 学習コードの保存フック、またはリモート側の `ckpt_push.sh`（N 分ごと） | `hf upload <private repo> ckpt/ --revision <exp>` で上げ、sha256 を記録する。最新の 2 本と節目のものだけを残し、古いものは消す |
| 再開 | `resume <exp> --from hf://...` | 新しい台を作り、bootstrap と同期をし、HF から最新のチェックポイントを取って `--resume` で再開する |
| 結果の取得 | `pull <exp>` | `tar \| ssh` か rsync で artifacts を取り、sha256 を確かめる |
| 停止・削除 | `destroy <exp>` | **pull と退避が確かめられるまで拒む**（`--force` で上書き）。destroy した後、`show instances` で消えたことを確かめ、台帳を閉じる |

### 4.3 削除忘れ対策（二重にする）

**インスタンス側の自滅タイマー（onstart で起動）**

```sh
# onstart-cmd（概略。値は create 時に埋める）
echo "$(date +%s)" > /root/.hojo_started
nohup bash -c '
  DEADLINE=$(( $(date +%s) + MAX_HOURS*3600 ))
  while sleep 60; do
    now=$(date +%s)
    # 1) 最大稼働時間を超えた
    [ $now -ge $DEADLINE ] && reason=deadline
    # 2) 学習が終わってから IDLE_MIN 分たった（job.pid が無く、GPU 使用率がずっと 5% 未満）
    ...
    if [ -n "$reason" ]; then
      timeout 900 /root/ckpt_push.sh --final || true      # 退避を試みる（最大 15 分）
      curl -s -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" \
        https://console.vast.ai/api/v0/instances/$CONTAINER_ID/
    fi
  done' > /root/watchdog.log 2>&1 &
```

- `MAX_HOURS` は、見積もりの 1.5 倍に 1 時間を足した値を既定にする。
- 削除の前に退避を試みる。それでも、**学習中も定期的に退避しておく**ことを前提にする（自滅したときに失うのは、最後の退避以後の分だけにする）。
- `CONTAINER_API_KEY` で destroy できるかは、smoke の最初に確かめる。できなければ stop にして、Mac 側の監視で destroy する。

**Mac 側の見張り（launchd か cron で 10〜15 分ごと）**

- `show instances --raw` から `hojo-v2-*` の台を取り、次の場合に通知する（osascript）。
  - 稼働時間が台帳の `max_hours` を超えた
  - 心拍ファイル（リモートの `/root/.hojo_heartbeat`。学習ループが更新する）が 30 分更新されていない
  - `actual_status` が `stopped` または `exited` のまま 30 分たった
- 猶予の後、台帳に ID があり、かつ退避が済んでいる台だけを destroy する。
- **台帳に無い `hojo-v2-*` の台は消さず、通知だけにする。** `hojo-v2-` 以外の台には何もしない。
- 1 日 1 回、`show invoices-v1 --raw` で実際の請求と台帳を突き合わせ、累計と残予算を出す。

### 4.4 費用台帳

- 形式は `docs/vastai/ledger.jsonl`（または `runs/ledger.jsonl`）で、1 行が 1 インスタンス。
  - `exp`、`instance_id`、`label`、`gpu`、`offer_id`、`machine_id`
  - `dph_total`、`disk_gb`、`storage_cost`、`inet_down_cost`、`inet_up_cost`
  - `created_at`、`destroyed_at`、`max_hours`、`est_cost`、`actual_cost`（請求から）、`git_commit`、`notes`
- `ledger report` で次を出す。
  - 実験ごとの費用
  - 累計（概算と請求額の両方）
  - 残予算（$500 から累計を引いた額）
  - 予約済みの上限（動いている台の `max_hours` 分）
- 概算は「表示の $/h × 時間 + ディスク + 転送の推定」。請求と突き合わせるまでは「概算」と明記する（cadex の教訓）。

### 4.5 チェックポイントの退避先

前提: 157M パラメータ。fp32 の重みだけで約 0.63 GB、AdamW の状態を含む完全なチェックポイントで約 1.9 GB。

| 退避先 | 保存の料金 | 取り出しの料金 | 50 GB を 3 か月置いた場合 | 長所 | 短所 |
|---|---|---|---|---|---|
| **HF Hub private repo** | Free は private 計 100 GB まで無料。PRO（$9/月）は 1 TB まで、超過分は $18/TB/月 | 無料 | **$0**（100 GB 以内） | `hf upload`/`hf download` が環境構築とつながる。revision でバージョンを管理できる。gated のデータと同じ認証で済む | 上限はアカウント全体の合計（既存の private repo と合算）。巨大ファイルの扱いは HF 側の上限による |
| Backblaze B2 | $6.95/TB/月（10 GB 無料） | 平均保存量の 3 倍まで無料、超過分は $0.01/GB | 約 $0.85 | 安い。`cloud copy` で直接扱える | 鍵の管理が要る。rclone などの導入が要る |
| Cloudflare R2 | $0.0185/GB/月（10 GB 無料。2027-01 からの新価格） | 無料 | 約 $2.2 | 取り出しが無料。S3 互換 | `cloud copy` が直接対応していない（S3 互換として使う） |
| Vast local volume | 約 $0.20/GB/月（offer による） | 同じマシンでは無料 | 約 $30 | 速い | **マシンに固定され、再開の手段にならない** |
| stop したインスタンスのディスク | 約 $0.31/GB/月（停止中は高いことが多い） | — | 約 $47 以上 | 手間がない | **再開できる保証がない。高い** |
| Mac のローカル | 無料 | Vast の上り料金（約 $12/TB） | 約 $0.6（転送分） | 手元に残る | Mac の回線とディスクに縛られる |

- **推奨: HF private repo を主にする。**
  - 実験ごとに 1 つの repo を作るか、1 つの repo で revision を分ける。
  - 最新の 2 本と節目のものを残し、それ以外は消す（`hf repo` で古い revision を消すか、`delete_file`）。
- 100 GB を超えそうなら、完全なチェックポイントは B2 に置き、HF には重みだけを置く。
- 転送の費用は、インスタンスの上り単価（中央値 $12/TB）でかかる。2 GB を 1 時間ごとに上げても 1 日 $0.6 未満で、無視できる大きさ。

---

## 5. 予算配分の初期見積もり（RTX 4090）

### 5.1 前提

- 価格: 4090 のオンデマンド中央値 $0.474/h（下位 10% は $0.40）。ディスク $0.31/GB/月。転送は下り $10.7/TB、上り $12/TB。
- 速度
  - 4090 の DLPerf（97）は 3090（44）の約 2.2 倍。
  - ただし小さいモデルではデータの読み込みや CPU が律速になりやすい。**実効は 3090 の 1.5〜2 倍**と置く。
- Hojo-TTS-Light V2 の LM と diffusion head は、CuteTTS-jp と同じ規模・同じ 12.5 Hz と仮定する。**最初の smoke（30〜100 step）ではなく、本番の最初の数百 step の秒/step で計算し直す。**

### 5.2 作業ごとの見積もり

| 作業 | 根拠 | 時間 | 費用（4090、ディスク・転送込み） |
|---|---|---:|---:|
| **1,000 h 分の VAE latent 生成** | 実時間の 44.5 倍（GPU 側の実測）と、取得込みで約 36 倍（3090 での実測）から 22〜28 時間。4090 でワーカーを複数並べると、CPU のコア数次第で約 12 時間まで縮む。VRAM は 2.5 GB で足りる | **12〜28 時間**（中心 20 時間） | GPU $0.47 × 20 時間 = $9.5。ディスク 300 GB 分 $0.13 × 20 時間 = $2.5。生音声の取り込み約 0.66 TB で $1.8〜7（安いホストを選ぶ）。出力の latent は約 6 GB（1,600 B/s）で上り分は無視できる。**計 約 $10〜25**（中心 $15） |
| **30k step の学習**（batch 4） | 3090 で 162 ms/step、1.35 時間。4090 では 80〜110 ms/step と置く | 0.7〜0.9 時間と準備 0.3〜0.5 時間 = **約 1〜1.4 時間** | ディスク 50 GB で 1 時間あたり約 $0.50 → **約 $0.5〜0.7** |
| 30k step の学習（batch 16） | 計算量は約 4 倍。24 GB に収まる前提（収まらなければ 5090 か 6000 Ada） | **約 3〜3.5 時間** | **約 $1.5〜1.8** |
| **評価の生成 1 回**（600 文の CER、抑揚、少数の試聴用） | 3090 で CER 約 40 分（3 分割並列）、抑揚約 10 分。Hojo の RTF は 0.032 なので、生成そのものより ASR が律速 | **約 0.5〜1 時間** | 4090 で $0.25〜0.5。3090 なら $0.15〜0.3 |
| 30k step の実験 1 本（学習と評価） | 上の 2 つを足す | 1.5〜4.5 時間 | **約 $0.8〜2.3** |

### 5.3 $500 の配分案（初期）

| 区分 | 金額 | 中身 |
|---|---:|---|
| A. 計測と smoke | $15 | 鍵の確認、自滅タイマーの確認、bootstrap と退避と再開の経路の確認、秒/step と前処理の速度の実測（4090 と 5090 と 3090 を少しずつ） |
| B. latent 生成（1,000 h） | $40 | 本番 1 回（約 $15）。やり直し 1 回分と、VAE の版の違いへの備えを含む。既存の latent を使えるなら減らす |
| C. 30k step 級の比較実験 | $160 | 平均 $2 で約 80 本 |
| D. 本番の長時間学習 | $60 | 例: 300k step を batch 16 で回すと約 30 時間、$15〜18。条件か乱数を変えて 3 本 |
| E. 本番の評価と試聴用の生成 | $35 | チェックポイントの比較、試聴セット |
| F. 外部ストレージと転送 | $10 | HF Free の範囲を基本にする。B2 は予備 |
| G. 予備費（約 20%） | $100 | 削除忘れ、失敗した回、価格の上昇、待機中のストレージ代 |
| H. 未配分 | $80 | 結果を見て C か D に回す |
| **計** | **$500** | |

- **削除忘れの大きさの目安**: 4090 を 1 台、週末（48 時間）放置すると約 $25。stop にしたまま 300 GB を 1 か月置くと約 $93。
- **見直しの時期**
  - A の実測が出たら、単価（秒/step、前処理の倍率）を差し替えて C と D の本数を計算し直す。
  - 累計が $250 に達した時点で、残りの配分を見直す。

---

## 6. 注意点と未確認の事項

1. **API キーが無効（401）**: 利用者が更新するまで、作成・一覧・請求は使えない。検索は公開 API でできる。CuteTTS-jp の SKILL には「残高 0。入金は利用者が行う」とある。
2. **アカウントを共有している可能性**: cadex のインスタンスが同じアカウントにあるかもしれない。**`hojo-v2-` 以外の label の台には、一覧で見えても触らない。**
3. **CONTAINER_API_KEY で destroy できるか**（未確認）: smoke で確かめる。できなければ、自滅は stop にして、Mac 側の見張りで destroy する。
4. **`exited` 状態の課金**（明記なし）: ストレージの課金は続く前提で扱う。
5. **offer の ID はすぐ無効になる**: 検索した直後に借りる。
6. **起動しない台・鍵が通らない台・GPU が壊れた台がある**: 複数台を使うときは予備を 1 台足す。壊れた台は `machine_id` で外す。
7. **5090（Blackwell）**: CUDA 12.8 以上の torch が要る。requirements の torch 2.7.1 cu128 なら対応している。`cuda_max_good` が 12.8 以上の台を選ぶ。
8. **秘密情報**
   - HF トークンは `--env` やテンプレートに書かない。
   - `cloud copy` の認証情報は一時的にホストに置かれるので、範囲を絞った鍵を使う。
   - 音声そのものを公開 repo に上げない（CuteTTS-jp の方針。latent も音声と同じ扱いにする）。
9. **価格は 1 回の取得にすぎない**: 実際に借りる直前に、`offers` で計算し直す。
