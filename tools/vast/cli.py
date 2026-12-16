"""`python -m tools.vast <subcommand>` の引数解析と各処理。"""

from __future__ import annotations

import argparse
import json
import os
import secrets as _rand
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from tools.vast import config
from tools.vast.cost import Prices, Usage, estimate
from tools.vast.labels import NotManaged, is_managed, make_label, require_managed, validate_exp_id
from tools.vast.ledger import (
    BudgetExceeded,
    Ledger,
    check_budget,
    format_summary,
    invoice_records,
    invoice_totals,
    snapshot_records,
)
from tools.vast.offers import (
    SORT_KEYS,
    SearchSpec,
    build_public_query,
    filter_offers,
    format_table,
    parse_offer,
    sort_offers,
)
from tools.vast.onstart import build_onstart, extend_command
from tools.vast.redact import redact
from tools.vast.runner import CommandError, Runner, SubprocessRunner, fmt_argv
from tools.vast.ssh import (
    Target,
    check_name,
    check_path,
    clean_repo_url,
    exec_script,
    hf_token_script,
    hushlogin_script,
    logs_script,
    path_size_script,
    pull_size_script,
    relay_dst_local_argv,
    relay_dst_remote_cmd,
    relay_src_local_argv,
    relay_src_remote_cmd,
    rsync_pull_argv,
    rsync_push_argv,
    run_script,
    setup_script,
    ssh_base,
    ssh_script_argv,
    status_script,
    tar_pull_argvs,
    tar_push_argvs,
    target_from_instance,
)
from tools.vast.vastapi import VastCLI, VastError
from tools.vast.watch import WatchState, check, format_views

RELAY_TIMEOUT_SEC = 12 * 3600


def out(msg: str = "") -> None:
    print(redact(msg))


def err(msg: str) -> None:
    print(redact(msg), file=sys.stderr)


@dataclass
class Ctx:
    settings: config.Settings
    runner: Runner
    vast: VastCLI
    ledger: Ledger
    now: Callable[[], float] = time.time
    confirm: Callable[[str], str] = field(default=input)
    is_tty: bool = field(default_factory=lambda: sys.stdin.isatty())

    @property
    def known_hosts(self) -> Path:
        return self.settings.state_dir / "known_hosts"


def make_ctx(args: argparse.Namespace) -> Ctx:
    s = config.Settings.from_env()
    if getattr(args, "budget", None) is not None:
        s.budget_usd = args.budget
    if getattr(args, "ledger", None):
        s.ledger_path = Path(args.ledger)
    if getattr(args, "ssh_key", None):
        s.ssh_key = args.ssh_key
    runner = SubprocessRunner(verbose=getattr(args, "verbose", False))
    return Ctx(
        settings=s, runner=runner, vast=VastCLI(runner, s.vastai_bin), ledger=Ledger(s.ledger_path)
    )


# ---------------------------------------------------------------- helpers


def _confirm(ctx: Ctx, args: argparse.Namespace, prompt: str, expect: str) -> bool:
    if getattr(args, "yes", False):
        return True
    if not ctx.is_tty:
        err("非対話環境です。実行するには --yes を付けてください。")
        return False
    ans = ctx.confirm(f"{prompt}\n確認のため '{expect}' と入力: ").strip()
    return ans == expect


def _target(ctx: Ctx, args: argparse.Namespace) -> tuple[dict[str, Any], Target]:
    inst = require_managed(ctx.vast.show_instance(args.instance_id))
    return inst, target_from_instance(inst, prefer_direct=not getattr(args, "proxy", False))


def _ssh_script(
    ctx: Ctx, t: Target, script: str, timeout: float | None = None, check: bool = True
) -> str:
    ctx.settings.state_dir.mkdir(parents=True, exist_ok=True)
    res = ctx.runner.run(
        ssh_script_argv(t, ctx.known_hosts, ctx.settings.ssh_key),
        input_text=script,
        timeout=timeout,
        check=check,
    )
    return res.stdout + (res.stderr if res.returncode else "")


def _remote_dir(args: argparse.Namespace) -> str:
    return getattr(args, "remote_dir", None) or config.DEFAULT_REMOTE_DIR


def _summary(ctx: Ctx):
    return ctx.ledger.summarize(ctx.settings.budget_usd)


def _known_map(ctx: Ctx) -> dict[int, str]:
    return {iid: ic.exp_id for iid, ic in _summary(ctx).instances.items()}


def _usage(args: argparse.Namespace) -> Usage:
    return Usage(
        hours=args.hours,
        disk_gb=args.disk,
        download_gb=getattr(args, "download_gb", 0.0) or 0.0,
        upload_gb=getattr(args, "upload_gb", 0.0) or 0.0,
        stopped_hours=getattr(args, "stopped_hours", 0.0) or 0.0,
    )


# ---------------------------------------------------------------- commands


def cmd_search(ctx: Ctx, args: argparse.Namespace) -> int:
    gpus = args.gpu or config.DEFAULT_GPUS
    spec = SearchSpec(
        gpu_names=config.vast_gpu_names(gpus),
        min_vram_gb=args.min_vram,
        min_disk_gb=args.disk,
        min_reliability=args.min_reliability,
        max_dph=args.max_price,
        verified=not args.unverified,
        min_cuda=args.min_cuda if args.min_cuda > 0 else None,
        min_inet_down_mbps=args.min_down if args.min_down > 0 else None,
        min_inet_up_mbps=args.min_up if args.min_up > 0 else None,
    )
    # 公開 API は 1 回 64 件で打ち切られるので、GPU 名ごとに安い順で取って合わせる
    raw: list[dict[str, Any]] = []
    for name in spec.gpu_names:
        one = SearchSpec(**{**spec.__dict__, "gpu_names": [name]})
        raw.extend(ctx.vast.search_public(build_public_query(one, args.disk, order="dph_total")))
    offers = filter_offers([parse_offer(r) for r in raw], spec)
    usage = Usage(args.hours, args.disk, args.download_gb, args.upload_gb) if args.hours else None
    offers = sort_offers(offers, args.sort, usage)[: args.limit]
    if args.json:
        out(
            json.dumps(
                [o.__dict__ | {"dlperf_per_dollar": o.dlperf_per_dollar} for o in offers], indent=1
            )
        )
        return 0
    out(
        f"公開 API (認証不要) で検索: {len(raw)} 件取得 (GPU 種別ごとに安い順 64 件まで), storage={args.disk:g}GB 込みの $/h, 並び: {args.sort}"
    )
    out(
        f"回線: down>={args.min_down:g} up>={args.min_up:g} Mbps (down/up 列は Mbps, dn$/TB は下りの転送単価)"
    )
    out(format_table(offers, usage))
    if not offers:
        out("該当なし。条件を緩めてください。")
    return 0


def cmd_estimate(ctx: Ctx, args: argparse.Namespace) -> int:
    if args.offer:
        o = parse_offer(ctx.vast.offer_public(args.offer, args.disk))
        prices = o.prices
        out(f"offer {o.id}: {o.gpu_name} x{o.num_gpus} ${o.dph_total:.3f}/h (loc {o.geolocation})")
    else:
        if args.dph is None:
            err("--offer か --dph のどちらかを指定してください")
            return 2
        prices = Prices(args.dph, args.storage_cost, args.inet_down_cost, args.inet_up_cost)
    e = estimate(prices, _usage(args), ctx.settings.safety_factor)
    out(f"計算     ${e.compute:8.2f}  ({args.hours:g}h x ${prices.gpu_dph:.3f}/h)")
    out(
        f"ストレージ ${e.storage:8.2f}  ({args.disk:g}GB x ${prices.storage_gb_month:.3f}/GB/月, {args.hours + args.stopped_hours:g}h)"
    )
    out(f"転送     ${e.transfer:8.2f}  (受信 {args.download_gb:g}GB, 送信 {args.upload_gb:g}GB)")
    out(
        f"合計     ${e.total:8.2f}  安全係数 x{ctx.settings.safety_factor:g} -> ${e.total_with_margin:.2f}"
    )
    s = _summary(ctx)
    out(
        f"残予算 (台帳, 見込み控除後) ${s.remaining:.2f} -> 実行後 ${s.remaining - e.total_with_margin:.2f}"
    )
    return 0


def cmd_create(ctx: Ctx, args: argparse.Namespace) -> int:
    exp = validate_exp_id(args.exp_id)
    label = make_label(exp, args.max_hours)
    onstart = build_onstart(args.max_hours, args.on_timeout, _remote_dir(args))
    raw = ctx.vast.offer_public(args.offer, args.disk)
    o = parse_offer(raw)
    usage = Usage(args.max_hours, args.disk, args.download_gb, args.upload_gb)
    e = o.estimate(usage, ctx.settings.safety_factor)
    # 上限時間いっぱい動いた場合の費用で予算を判定する
    cost_cap = max(e.total_with_margin, o.dph_total * args.max_hours * ctx.settings.safety_factor)
    s = _summary(ctx)
    out(
        f"offer      : {o.id} {o.gpu_name} x{o.num_gpus} VRAM {o.vram_gb:.0f}GB {o.geolocation} rel={o.reliability:.3f}"
    )
    out(
        f"料金       : ${o.dph_total:.3f}/h (計算 ${o.dph_base:.3f}/h), ストレージ ${o.storage_gb_month:.3f}/GB/月, 転送 受信${o.inet_down_gb:.4f} 送信${o.inet_up_gb:.4f}/GB"
    )
    out(f"回線       : down {o.inet_down:.0f} Mbps / up {o.inet_up:.0f} Mbps")
    out(f"label      : {label}")
    out(f"image/disk : {args.image} / {args.disk:g}GB")
    out(f"watchdog   : {args.max_hours:g}h 経過で {args.on_timeout} (onstart {len(onstart)} 文字)")
    out(f"見積もり   : ${e.total:.2f} (安全係数込み上限 ${cost_cap:.2f})")
    out(
        f"台帳       : 発生済み ${s.spent:.2f}, 稼働中の残り見込み ${s.committed:.2f}, 残り ${s.remaining:.2f} / 総予算 ${s.budget_usd:.2f}"
    )
    if o.cuda and o.cuda + 1e-9 < config.DEFAULT_MIN_CUDA and args.image == config.DEFAULT_IMAGE:
        err(
            f"中止: このホストの CUDA 上限 {o.cuda:g} は既定イメージ (CUDA {config.DEFAULT_MIN_CUDA:g}) に足りません"
        )
        return 3
    if args.max_cost is not None and cost_cap > args.max_cost:
        err(f"中止: 上限見込み ${cost_cap:.2f} が --max-cost ${args.max_cost:.2f} を超えます")
        return 3
    try:
        after = check_budget(s, cost_cap, ctx.settings.reserve_usd)
        out(
            f"予算ガード : OK (実行後の残り ${after:.2f}, 余裕 ${ctx.settings.reserve_usd:.2f} を確保)"
        )
    except BudgetExceeded as ex:
        err(f"予算ガード : NG {ex}")
        return 3
    if not args.yes:
        out("\n[dry-run] 作成していません。実行するには --yes を付けてください。")
        if args.show_onstart:
            out("---- onstart ----\n" + onstart)
        return 0
    iid = ctx.vast.create_instance(
        o.id, image=args.image, disk_gb=args.disk, label=label, onstart_cmd=onstart
    )
    ctx.ledger.append(
        "create",
        exp_id=exp,
        instance_id=iid,
        offer_id=o.id,
        gpu=o.gpu_name,
        num_gpus=o.num_gpus,
        dph_total=o.dph_total,
        storage_gb_month=o.storage_gb_month,
        disk_gb=args.disk,
        max_hours=args.max_hours,
        on_timeout=args.on_timeout,
        estimate_usd=round(cost_cap, 4),
        image=args.image,
        label=label,
    )
    out(f"作成しました: instance {iid} (台帳に記録: {ctx.ledger.path})")
    out(f"次: python -m tools.vast status {iid}  /  setup {iid} --commit <sha>")
    return 0


def cmd_setup(ctx: Ctx, args: argparse.Namespace) -> int:
    _, t = _target(ctx, args)
    repo_url = None
    if not args.no_clone:
        url = (
            args.repo_url
            or ctx.runner.run(
                ["git", "-C", str(config.REPO_ROOT), "remote", "get-url", "origin"]
            ).stdout
        )
        repo_url = clean_repo_url(url)
    commit = args.commit
    if commit is None and not args.no_clone:
        commit = (
            ctx.runner.run(["git", "-C", str(config.REPO_ROOT), "rev-parse", "HEAD"]).stdout.strip()
            or None
        )
        out(f"--commit 未指定のため手元の HEAD を使います: {commit} (push 済みであること)")
    script = setup_script(
        _remote_dir(args),
        repo_url,
        commit,
        install_deps=not args.no_deps,
        uv_version=os.environ.get("HOJO_VAST_UV_VERSION") or None,
    )
    if args.print_script:
        out(script)
        return 0
    if args.push_hf_token:
        tok = os.environ.get("HF_TOKEN")
        if not tok:
            err("--push-hf-token: 手元の環境変数 HF_TOKEN が空です")
            return 2
        # トークンは ssh の標準入力でだけ渡す (引数・ログ・台帳に残さない)。リモートでは 600 のファイルに置く。
        _ssh_script(ctx, t, hf_token_script(tok))
        out("HF_TOKEN をリモートの /root/.hojo/secrets.env (600) に置きました。")
    text = _ssh_script(ctx, t, script, timeout=3600)
    out(text)
    return 0 if "SETUP_OK" in text else 1


def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GiB"


def _sync_files(ctx: Ctx, excludes: list[str]) -> tuple[list[str], list[int]]:
    """git ls-files (追跡中 + .gitignore に無い未追跡) のうち、作業ツリーにあるファイルと大きさ。"""
    root = config.REPO_ROOT
    listed = ctx.runner.run(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ]
    ).stdout.split("\0")
    files: list[str] = []
    sizes: list[int] = []
    for f in dict.fromkeys(listed):  # 重複 (未マージ等) を除き順序は保つ
        if not f or any(f.startswith(x.rstrip("/") + "/") or f == x for x in excludes):
            continue
        p = root / f
        if not p.is_symlink() and (not p.exists() or p.is_dir()):
            continue  # 作業ツリーで消したファイル・サブモジュール等は送らない
        files.append(f)
        sizes.append(p.lstat().st_size)
    return files, sizes


def cmd_sync(ctx: Ctx, args: argparse.Namespace) -> int:
    _, t = _target(ctx, args)
    files, sizes = _sync_files(ctx, args.exclude)
    out(
        f"{len(files)} ファイルを同期 (.gitignore 準拠, git ls-files) -> {t.login}:{_remote_dir(args)}"
    )
    if args.dry_run:
        for f, n in zip(files, sizes, strict=True):
            out(f"{n:>12}  {f}")
        out(
            f"合計 {len(files)} ファイル {_human(sum(sizes))} (dry-run: 送っていません, {args.method})"
        )
        return 0
    ctx.settings.state_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb", dir=ctx.settings.state_dir, suffix=".files", delete=False
    ) as fh:
        if args.method == "tar":
            fh.write(b"".join(f.encode() + b"\0" for f in files))
        else:
            fh.write(("\n".join(files) + "\n").encode())
        list_path = Path(fh.name)
    try:
        if args.method == "tar":
            # tar.gz を ssh の標準入力に流し、リモートで展開する (Vast の案内文が出ても壊れない)
            src, dst = tar_push_argvs(
                t,
                ctx.known_hosts,
                ctx.settings.ssh_key,
                config.REPO_ROOT,
                list_path,
                _remote_dir(args),
            )
            ctx.runner.stream(src, dst, timeout=3600)
        else:
            # rsync は案内文で壊れることがある。~/.hushlogin と LogLevel=ERROR で消えるか試す用
            _ssh_script(ctx, t, hushlogin_script(_remote_dir(args)))
            argv = rsync_push_argv(
                t,
                ctx.known_hosts,
                ctx.settings.ssh_key,
                config.REPO_ROOT,
                list_path,
                _remote_dir(args),
                False,
                quiet=True,
            )
            ctx.runner.run(argv, capture=False, timeout=3600)
    finally:
        list_path.unlink(missing_ok=True)
    out(f"送信しました: 合計 {_human(sum(sizes))}")
    return 0


def cmd_run(ctx: Ctx, args: argparse.Namespace) -> int:
    command = " ".join(args.command).strip()
    if command.startswith("-- "):
        command = command[3:]
    if not command:
        err("実行するコマンドを `--` の後に指定してください")
        return 2
    exp = ctx.ledger.exp_for_instance(args.instance_id) or "run"
    session = args.session or f"{exp}_{datetime.now().strftime('%m%d_%H%M%S')}"
    check_name(session)
    _, t = _target(ctx, args)
    out(_ssh_script(ctx, t, run_script(_remote_dir(args), session, command)))
    out(f"ログ: python -m tools.vast logs {args.instance_id} --session {session} -f")
    return 0


def cmd_logs(ctx: Ctx, args: argparse.Namespace) -> int:
    _, t = _target(ctx, args)
    while True:
        out(
            _ssh_script(
                ctx, t, logs_script(_remote_dir(args), args.session, args.lines), check=False
            )
        )
        if not args.follow:
            return 0
        time.sleep(args.interval)


def cmd_status(ctx: Ctx, args: argparse.Namespace) -> int:
    inst, t = _target(ctx, args)
    s = _summary(ctx)
    views, _ = check([inst], s, WatchState(ctx.settings.state_dir / "_unused.json"), ctx.now())
    out(format_views(views))
    if inst.get("actual_status") == "running" and not args.no_ssh:
        out(_ssh_script(ctx, t, status_script(_remote_dir(args)), timeout=60, check=False))
    return 0


def cmd_pull(ctx: Ctx, args: argparse.Namespace) -> int:
    _, t = _target(ctx, args)
    exp = ctx.ledger.exp_for_instance(args.instance_id) or f"instance{args.instance_id}"
    dest_root = Path(args.dest).expanduser() if args.dest else Path.home() / "hojo-vast-runs" / exp
    ok: list[str] = []
    for rel in args.path or ["logs/vast", "outputs", "checkpoints"]:
        sub = dest_root / Path(rel).parent
        out(f"pull {rel} -> {sub}")
        if args.dry_run and args.method == "tar":
            out(_ssh_script(ctx, t, pull_size_script(_remote_dir(args), rel), check=False).strip())
            ok.append(rel)
            continue
        sub.mkdir(parents=True, exist_ok=True)
        try:
            if args.method == "tar":
                # リモートで tar.gz を作って標準出力へ。目印の行より前 (Vast の案内文) は捨てる
                marker = f"HOJO_TAR_{_rand.token_hex(8)}"
                src, dst = tar_pull_argvs(
                    t,
                    ctx.known_hosts,
                    ctx.settings.ssh_key,
                    _remote_dir(args),
                    rel,
                    dest_root.resolve(),
                    args.exclude,
                    marker,
                )
                ctx.runner.stream(src, dst, strip_until=marker.encode(), timeout=6 * 3600)
            else:
                _ssh_script(ctx, t, hushlogin_script(_remote_dir(args)))
                argv = rsync_pull_argv(
                    t,
                    ctx.known_hosts,
                    ctx.settings.ssh_key,
                    _remote_dir(args),
                    rel,
                    sub,
                    args.exclude,
                    args.dry_run,
                    quiet=True,
                )
                ctx.runner.run(argv, capture=False, timeout=6 * 3600)
            ok.append(rel)
        except CommandError as e:
            err(f"  失敗 (存在しないパスかも): {e.returncode}")
    if ok and not args.dry_run:
        ctx.ledger.append(
            "pull", instance_id=args.instance_id, exp_id=exp, paths=ok, dest=str(dest_root)
        )
    return 0 if ok else 1


# ---------------------------------------------------------------- relay / exec


@dataclass(frozen=True)
class Endpoint:
    """relay の端点。instance_id が None なら手元 (Mac)。path は絶対パスに解決済み。"""

    instance_id: int | None
    path: str

    @property
    def label(self) -> str:
        return f"{'local' if self.instance_id is None else self.instance_id}:{self.path}"


def parse_endpoint(spec: str, remote_dir: str, cwd: Path | None = None) -> Endpoint:
    """`<instance_id>:<path>` / `local:<path>`。相対パスはリモートなら remote_dir、手元なら cwd から。"""
    head, sep, path = spec.partition(":")
    if not sep or not path:
        raise ValueError(f"端点は <instance_id>:<path> か local:<path>: {spec!r}")
    path = check_path(path)
    if head == "local":
        p = Path(path) if path.startswith("/") else (cwd or Path.cwd()) / path
        return Endpoint(None, str(p))
    if not head.isdigit():
        raise ValueError(f"インスタンス id は数字: {spec!r}")
    full = path if path.startswith("/") else f"{remote_dir.rstrip('/')}/{path}"
    return Endpoint(int(head), check_path(full))


def _local_size(path: Path) -> tuple[int, int]:
    if path.is_file():
        return path.stat().st_size, 1
    total = files = 0
    for f in path.rglob("*"):
        if f.is_file() and not f.is_symlink():
            total += f.stat().st_size
            files += 1
    return total, files


def cmd_relay(ctx: Ctx, args: argparse.Namespace) -> int:
    rdir = _remote_dir(args)
    src = parse_endpoint(args.src, rdir)
    dst = parse_endpoint(args.dst, rdir)
    if src.instance_id is None and dst.instance_id is None:
        err("local -> local は扱いません (cp / tar を使ってください)")
        return 2
    targets: dict[int, Target] = {}
    for iid in {e.instance_id for e in (src, dst) if e.instance_id is not None}:
        inst = require_managed(ctx.vast.show_instance(iid))
        targets[iid] = target_from_instance(inst, prefer_direct=not args.proxy)
    for ex in args.exclude:
        if not ex or "\0" in ex or "\n" in ex:
            raise ValueError(f"--exclude が不正: {ex!r}")
    out(f"relay {src.label} -> {dst.label}/ ({'gzip' if args.gzip else '無圧縮'})")
    if args.dry_run:
        if src.instance_id is None:
            p = Path(src.path)
            if not p.exists():
                err(f"送るパスがありません: {p}")
                return 1
            n, files = _local_size(p)
            out(f"{src.path}: {_human(n)}, {files} files")
        else:
            size = _ssh_script(
                ctx, targets[src.instance_id], path_size_script(src.path), check=False
            )
            out(size.strip())
        out("dry-run: 送っていません")
        return 0

    marker: str | None = None
    if src.instance_id is None:
        p = Path(src.path)
        if not p.exists():
            err(f"送るパスがありません: {p}")
            return 1
        src_argv = relay_src_local_argv(p, args.exclude, args.gzip)
    else:
        marker = f"HOJO_TAR_{_rand.token_hex(8)}"
        t = targets[src.instance_id]
        src_argv = [
            *ssh_base(t, ctx.known_hosts, ctx.settings.ssh_key),
            t.login,
            relay_src_remote_cmd(src.path, args.exclude, marker, args.gzip),
        ]
    if dst.instance_id is None:
        Path(dst.path).mkdir(parents=True, exist_ok=True)
        dst_argv = relay_dst_local_argv(Path(dst.path), args.gzip)
    else:
        t = targets[dst.instance_id]
        dst_argv = [
            *ssh_base(t, ctx.known_hosts, ctx.settings.ssh_key),
            t.login,
            relay_dst_remote_cmd(dst.path, args.gzip),
        ]
    ctx.settings.state_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res = ctx.runner.stream(
        src_argv,
        dst_argv,
        strip_until=None if marker is None else marker.encode(),
        timeout=RELAY_TIMEOUT_SEC,
    )
    sec = max(time.monotonic() - t0, 1e-9)
    out(
        f"送信しました: {_human(res.nbytes)} / {sec:.1f} 秒 "
        f"({res.nbytes / sec / 1e6:.1f} MB/s, Mac 経由)"
    )
    ctx.ledger.append(
        "relay",
        src=src.path,
        dst=dst.path,
        src_instance=src.instance_id,
        dst_instance=dst.instance_id,
        bytes=res.nbytes,
        seconds=round(sec, 1),
    )
    return 0


def cmd_exec(ctx: Ctx, args: argparse.Namespace) -> int:
    command = " ".join(args.command).strip()
    if command.startswith("-- "):
        command = command[3:]
    elif command == "--":
        command = ""
    if not command:
        err("実行するコマンドを `--` の後に指定してください")
        return 2
    script = exec_script(_remote_dir(args), command)
    _, t = _target(ctx, args)
    ctx.settings.state_dir.mkdir(parents=True, exist_ok=True)
    res = ctx.runner.run(
        ssh_script_argv(t, ctx.known_hosts, ctx.settings.ssh_key),
        input_text=script,
        timeout=args.timeout,
        check=False,
    )
    if res.stdout:
        print(redact(res.stdout), end="" if res.stdout.endswith("\n") else "\n")
    if res.stderr:
        print(redact(res.stderr), end="" if res.stderr.endswith("\n") else "\n", file=sys.stderr)
    return int(res.returncode)


def _final_snapshot(ctx: Ctx, inst: dict[str, Any]) -> None:
    known = _known_map(ctx)
    recs = snapshot_records([inst], known, ctx.now())
    ctx.ledger.append_many(recs)


def cmd_stop(ctx: Ctx, args: argparse.Namespace) -> int:
    inst = require_managed(ctx.vast.show_instance(args.instance_id))
    out(
        f"stop {args.instance_id} ({inst.get('label')}, {inst.get('actual_status')}). "
        "停止中もストレージ料金は続き、再開時に同じ GPU が空いている保証もありません。終わったなら destroy を推奨。"
    )
    if not _confirm(
        ctx, args, f"インスタンス {args.instance_id} を停止します。", str(args.instance_id)
    ):
        out("中止しました。")
        return 1
    _final_snapshot(ctx, inst)
    ctx.vast.stop_instance(args.instance_id)
    ctx.ledger.append(
        "stop",
        instance_id=args.instance_id,
        exp_id=ctx.ledger.exp_for_instance(args.instance_id) or "unknown",
    )
    out("停止しました。")
    return 0


def _pulled(ctx: Ctx, instance_id: int) -> bool:
    return any(
        r.get("event") == "pull" and int(r.get("instance_id", -1)) == instance_id
        for r in ctx.ledger.read()
    )


def cmd_destroy(ctx: Ctx, args: argparse.Namespace) -> int:
    inst = require_managed(ctx.vast.show_instance(args.instance_id))
    if ctx.ledger.exp_for_instance(args.instance_id) is None and not args.force:
        err("台帳に無い hojo-v2 インスタンスです。本当に破棄するなら --force を付けてください。")
        return 2
    if not _pulled(ctx, args.instance_id) and not args.force:
        err(
            "このインスタンスから pull した記録がありません。先に `pull` するか、退避済みなら --force を付けてください。"
        )
        return 2
    out(
        f"destroy {args.instance_id} ({inst.get('label')}, {inst.get('actual_status')}). "
        "ディスク上のデータは全て消えます。先に `pull` か HF Hub への退避を済ませてください。"
    )
    if not _confirm(
        ctx,
        args,
        f"インスタンス {args.instance_id} を破棄します (取り消し不可)。",
        f"destroy {args.instance_id}",
    ):
        out("中止しました。")
        return 1
    _final_snapshot(ctx, inst)
    ctx.vast.destroy_instance(args.instance_id)
    ctx.ledger.append(
        "destroy",
        instance_id=args.instance_id,
        exp_id=ctx.ledger.exp_for_instance(args.instance_id) or "unknown",
    )
    out("破棄しました。正確な額は `ledger invoices` で実課金から更新してください。")
    return 0


def cmd_extend(ctx: Ctx, args: argparse.Namespace) -> int:
    inst, t = _target(ctx, args)
    s = _summary(ctx)
    led = s.instances.get(args.instance_id)
    if led is None:
        err("台帳に無いインスタンスは延長できません")
        return 2
    extra = float(inst.get("dph_total") or led.dph_total) * args.hours * ctx.settings.safety_factor
    try:
        check_budget(s, extra, ctx.settings.reserve_usd)
    except BudgetExceeded as ex:
        err(f"予算ガード : NG {ex}")
        return 3
    new_max = led.max_hours + args.hours
    out(f"#{args.instance_id}: 上限 {led.max_hours:g}h -> {new_max:g}h (追加見込み ${extra:.2f})")
    if not args.yes:
        out("[dry-run] 延長していません。--yes で実行します。")
        return 0
    out(_ssh_script(ctx, t, extend_command(args.hours) + "\n"))
    ctx.ledger.append("extend", instance_id=args.instance_id, exp_id=led.exp_id, max_hours=new_max)
    return 0


def cmd_ledger(ctx: Ctx, args: argparse.Namespace) -> int:
    action = args.action
    if action == "sync":
        insts = [i for i in ctx.vast.show_instances() if is_managed(i.get("label"))]
        n = ctx.ledger.append_many(snapshot_records(insts, _known_map(ctx), ctx.now()))
        out(f"{n} 件の概算スナップショットを記録しました。")
    elif action == "invoices":
        s = _summary(ctx)
        since = args.since
        if since is None:
            ts = [i.created_ts for i in s.instances.values() if i.created_ts]
            since = (
                min(ts)[:10]
                if ts
                else (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
            )
        charges = ctx.vast.charges(
            since, (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
        )
        totals = invoice_totals(charges)
        recs = invoice_records(totals, _known_map(ctx))
        ctx.ledger.append_many(recs)
        out(
            f"課金明細 {len(charges)} 件 ({since}〜) から {len(recs)} インスタンスの実課金を記録しました。"
        )
        unknown = sorted(set(totals) - set(_known_map(ctx)))
        if unknown:
            out(f"台帳に無いインスタンスの課金: {unknown} (必要なら `ledger add` で手入力)")
    elif action == "add":
        if args.usd is None or not args.exp_id:
            err("ledger add には --exp-id と --usd が必要です")
            return 2
        ctx.ledger.append(
            "manual", exp_id=validate_exp_id(args.exp_id), usd=args.usd, note=args.note or ""
        )
        out("記録しました。")
    s = _summary(ctx)
    if args.json:
        out(
            json.dumps(
                {
                    "budget": s.budget_usd,
                    "spent": round(s.spent, 4),
                    "committed": round(s.committed, 4),
                    "remaining": round(s.remaining, 4),
                    "by_exp": {k: round(v, 4) for k, v in s.by_exp().items()},
                },
                indent=1,
                ensure_ascii=False,
            )
        )
    else:
        out(f"台帳: {ctx.ledger.path}")
        out(format_summary(s))
    return 0


def cmd_watch(ctx: Ctx, args: argparse.Namespace) -> int:
    all_insts = ctx.vast.show_instances()
    insts = [i for i in all_insts if is_managed(i.get("label"))]
    others = len(all_insts) - len(insts)
    if args.record:
        ctx.ledger.append_many(snapshot_records(insts, _known_map(ctx), ctx.now()))
    s = _summary(ctx)
    state = WatchState.load(ctx.settings.state_dir / "watch_state.json")
    views, alerts = check(
        insts,
        s,
        state,
        ctx.now(),
        idle_minutes=args.idle_minutes,
        reserve_usd=ctx.settings.reserve_usd,
    )
    state.save()
    if not args.quiet or alerts:
        out(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        out(format_views(views))
        out(
            f"予算: 発生済み ${s.spent:.2f} / 見込み控除後の残り ${s.remaining:.2f} / 総予算 ${s.budget_usd:.2f}"
        )
        if others:
            out(f"(label が hojo-v2- 以外のインスタンス {others} 台は対象外として無視)")
    for a in alerts:
        out(str(a))
    if args.enforce_stop:
        for a in alerts:
            v = next((x for x in views if x.id == a.instance_id), None)
            if (
                a.kind == "OVER_TIME"
                and v
                and v.max_hours is not None
                and v.id in s.instances  # 台帳にある自分の台だけ
                and v.elapsed_h - v.max_hours > args.grace_minutes / 60
            ):
                out(f"--enforce-stop: #{v.id} を停止します")
                ctx.vast.stop_instance(v.id)
                ctx.ledger.append(
                    "stop",
                    instance_id=v.id,
                    exp_id=v.exp_id or "unknown",
                    note="watch enforce-stop",
                )
    if args.notify and alerts:
        worst = [a for a in alerts if a.level in ("CRIT", "WARN")]
        if worst:
            msg = "; ".join(str(a) for a in worst[:3]).replace('"', "'")
            ctx.runner.run(
                ["osascript", "-e", f'display notification "{msg}" with title "hojo-vast"'],
                check=False,
            )
    if any(a.level == "CRIT" for a in alerts):
        return 2
    if any(a.level == "WARN" for a in alerts):
        return 1
    return 0


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.vast",
        description="Vast.ai GPU インスタンスを安全に管理する (課金操作は既定で dry-run, 実行は --yes)",
    )
    p.add_argument(
        "--ledger", help=f"台帳 JSONL (既定 {config.DEFAULT_LEDGER.relative_to(config.REPO_ROOT)})"
    )
    p.add_argument(
        "--budget",
        type=float,
        help=f"総予算 USD (既定 {config.DEFAULT_BUDGET_USD:g}, env HOJO_VAST_BUDGET)",
    )
    p.add_argument("--ssh-key", help="SSH 秘密鍵のパス (env HOJO_VAST_SSH_KEY)")
    p.add_argument(
        "-v", "--verbose", action="store_true", help="実行する外部コマンドを表示 (秘密は伏せ字)"
    )
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")

    def inst_cmd(name: str, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("instance_id", type=int)
        sp.add_argument("--remote-dir", default=config.DEFAULT_REMOTE_DIR)
        sp.add_argument(
            "--proxy", action="store_true", help="direct 接続ではなく Vast の SSH プロキシを使う"
        )
        return sp

    sp = sub.add_parser("search", help="GPU offer を検索して並べる")
    sp.add_argument(
        "--gpu", action="append", help="3090/4090/5090/6000ada/a100/h100 (複数可, 既定は全部)"
    )
    sp.add_argument("--min-vram", type=float, default=0.0, help="最小 VRAM (GB)")
    sp.add_argument(
        "--disk",
        type=float,
        default=config.DEFAULT_DISK_GB,
        help="必要ディスク GB (ストレージ料金の算出にも使う)",
    )
    sp.add_argument("--min-reliability", type=float, default=0.98)
    sp.add_argument("--max-price", type=float, help="$/h 上限 (ストレージ込み)")
    sp.add_argument(
        "--min-cuda",
        type=float,
        default=config.DEFAULT_MIN_CUDA,
        help="ホストの対応 CUDA 下限 (0 で無効)",
    )
    sp.add_argument(
        "--min-down",
        type=float,
        default=config.DEFAULT_MIN_DOWN_MBPS,
        help=f"下り回線の下限 Mbps (既定 {config.DEFAULT_MIN_DOWN_MBPS:g}, 0 で無効)",
    )
    sp.add_argument(
        "--min-up",
        type=float,
        default=config.DEFAULT_MIN_UP_MBPS,
        help=f"上り回線の下限 Mbps (既定 {config.DEFAULT_MIN_UP_MBPS:g} = 無効)",
    )
    sp.add_argument("--sort", choices=sorted(SORT_KEYS), default="price")
    sp.add_argument(
        "--hours", type=float, default=0.0, help="指定すると est$ 列 (この時間の総額) を出す"
    )
    sp.add_argument("--download-gb", type=float, default=0.0)
    sp.add_argument("--upload-gb", type=float, default=0.0)
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("--unverified", action="store_true", help="未検証ホストも含める")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("estimate", help="費用見積もり (offer 指定または単価の手入力)")
    sp.add_argument("--offer", type=int)
    sp.add_argument("--dph", type=float, help="計算部分の $/h")
    sp.add_argument("--storage-cost", type=float, default=0.0, help="$/GB/月")
    sp.add_argument("--inet-down-cost", type=float, default=0.0, help="受信 $/GB")
    sp.add_argument("--inet-up-cost", type=float, default=0.0, help="送信 $/GB")
    sp.add_argument("--hours", type=float, required=True)
    sp.add_argument("--disk", type=float, default=config.DEFAULT_DISK_GB)
    sp.add_argument("--download-gb", type=float, default=0.0)
    sp.add_argument("--upload-gb", type=float, default=0.0)
    sp.add_argument(
        "--stopped-hours", type=float, default=0.0, help="停止したまま置く時間 (ストレージのみ課金)"
    )
    sp.set_defaults(func=cmd_estimate)

    sp = sub.add_parser(
        "create", help="インスタンス作成 (既定 dry-run。--yes と予算チェック通過で作成)"
    )
    sp.add_argument("--offer", type=int, required=True, help="search で得た offer id")
    sp.add_argument("--exp-id", required=True, help="実験 ID (ラベルと台帳に使う)")
    sp.add_argument(
        "--max-hours",
        type=float,
        default=config.DEFAULT_MAX_HOURS,
        help="これを過ぎるとウォッチドッグが自分を止める",
    )
    sp.add_argument("--on-timeout", choices=["destroy", "stop"], default="destroy")
    sp.add_argument("--disk", type=float, default=config.DEFAULT_DISK_GB)
    sp.add_argument("--image", default=config.DEFAULT_IMAGE)
    sp.add_argument("--download-gb", type=float, default=0.0)
    sp.add_argument("--upload-gb", type=float, default=0.0)
    sp.add_argument("--max-cost", type=float, help="この実験 1 回の上限 USD")
    sp.add_argument("--remote-dir", default=config.DEFAULT_REMOTE_DIR)
    sp.add_argument(
        "--show-onstart", action="store_true", help="dry-run 時に onstart スクリプトを表示"
    )
    sp.add_argument("--yes", action="store_true", help="実際に作成する (課金が始まる)")
    sp.set_defaults(func=cmd_create)

    sp = inst_cmd("setup", "SSH で uv 環境構築・git clone/checkout・CUDA 確認")
    sp.add_argument("--commit", help="checkout するコミット (既定: 手元の HEAD)")
    sp.add_argument("--repo-url", help="既定: origin (認証情報は除去)")
    sp.add_argument(
        "--no-clone", action="store_true", help="clone せず (sync 済み前提) 依存と CUDA 確認だけ"
    )
    sp.add_argument("--no-deps", action="store_true")
    sp.add_argument(
        "--print-script", action="store_true", help="リモートで実行するスクリプトを表示するだけ"
    )
    sp.add_argument(
        "--push-hf-token",
        action="store_true",
        help="手元の環境変数 HF_TOKEN を ssh の標準入力経由でリモートの 600 ファイルに置く (Vast のアカウント環境変数を使わない場合)",
    )
    sp.set_defaults(func=cmd_setup)

    sp = inst_cmd("sync", "コード同期 (.gitignore 準拠。既定は tar を ssh に流す)")
    sp.add_argument("--exclude", action="append", default=[], help="除外する相対パス (複数可)")
    sp.add_argument(
        "--dry-run", action="store_true", help="送るファイルの一覧と合計サイズを出すだけ"
    )
    sp.add_argument(
        "--method",
        choices=["tar", "rsync"],
        default="tar",
        help="tar (既定) / rsync (Vast の案内文で壊れることがある。~/.hushlogin と LogLevel=ERROR を試す)",
    )
    sp.set_defaults(func=cmd_sync)

    sp = inst_cmd("run", "tmux セッション内でコマンド実行 (ログは logs/vast/<session>.log)")
    sp.add_argument("--session", help="tmux セッション名 (既定: <exp>_<時刻>)")
    sp.add_argument("command", nargs=argparse.REMAINDER, help="-- の後に実行するコマンド")
    sp.set_defaults(func=cmd_run)

    sp = inst_cmd("logs", "ログ末尾を表示")
    sp.add_argument("--session")
    sp.add_argument("-n", "--lines", type=int, default=50)
    sp.add_argument("-f", "--follow", action="store_true")
    sp.add_argument("--interval", type=float, default=15.0)
    sp.set_defaults(func=cmd_logs)

    sp = inst_cmd("status", "GPU 使用率・VRAM・経過時間・現在の費用・ウォッチドッグ")
    sp.add_argument("--no-ssh", action="store_true", help="Vast API の情報だけ")
    sp.set_defaults(func=cmd_status)

    sp = inst_cmd("pull", "結果・チェックポイントを取得 (既定は tar を ssh から受ける)")
    sp.add_argument(
        "--path",
        action="append",
        help="リモートの相対パス (複数可, 既定 logs/vast outputs checkpoints)",
    )
    sp.add_argument("--dest", help="既定 ~/hojo-vast-runs/<exp_id>")
    sp.add_argument("--exclude", action="append", default=[])
    sp.add_argument(
        "--dry-run", action="store_true", help="リモートの大きさとファイル数を出すだけ (tar)"
    )
    sp.add_argument(
        "--method",
        choices=["tar", "rsync"],
        default="tar",
        help="tar (既定) / rsync (Vast の案内文で壊れることがある)",
    )
    sp.set_defaults(func=cmd_pull)

    sp = sub.add_parser(
        "relay",
        help="インスタンス間 (または手元との間) で Mac を経由して tar を流す (ディスクに貯めない)",
        description=(
            "SRC の basename を DST ディレクトリの中に置く。SRC/DST は <instance_id>:<path> か "
            "local:<path>。相対パスはリモートなら --remote-dir、手元なら cwd から"
        ),
    )
    sp.add_argument("src")
    sp.add_argument("dst")
    sp.add_argument("--exclude", action="append", default=[], help="tar の除外パターン (複数可)")
    sp.add_argument("--gzip", action="store_true", help="gzip で圧縮して流す (既定は無圧縮)")
    sp.add_argument("--dry-run", action="store_true", help="送り側の大きさとファイル数を出すだけ")
    sp.add_argument("--remote-dir", default=config.DEFAULT_REMOTE_DIR)
    sp.add_argument(
        "--proxy", action="store_true", help="direct 接続ではなく Vast の SSH プロキシを使う"
    )
    sp.set_defaults(func=cmd_relay)

    sp = inst_cmd("exec", "tmux を使わず同期でコマンドを実行し、終了コードを返す (短い処理用)")
    sp.add_argument("--timeout", type=float, default=3600.0, help="秒 (既定 3600)")
    sp.add_argument("command", nargs=argparse.REMAINDER, help="-- の後に実行するコマンド")
    sp.set_defaults(func=cmd_exec)

    for name, fn, h in (
        ("stop", cmd_stop, "停止 (確認つき。ストレージ料金は続く)"),
        ("destroy", cmd_destroy, "破棄 (確認つき。データ消失)"),
    ):
        sp = sub.add_parser(name, help=h, description=h)
        sp.add_argument("instance_id", type=int)
        sp.add_argument("--yes", action="store_true", help="確認を省略")
        if name == "destroy":
            sp.add_argument(
                "--force", action="store_true", help="pull 記録・台帳記録が無くても破棄する"
            )
        sp.set_defaults(func=fn)

    sp = inst_cmd("extend", "ウォッチドッグの上限時間を延長 (予算チェックつき, 既定 dry-run)")
    sp.add_argument("--hours", type=float, required=True)
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(func=cmd_extend)

    sp = sub.add_parser(
        "ledger", help="費用台帳: show / sync (概算) / invoices (実課金) / add (手入力)"
    )
    sp.add_argument(
        "action", nargs="?", choices=["show", "sync", "invoices", "add"], default="show"
    )
    sp.add_argument("--since", help="invoices の開始日 YYYY-MM-DD (既定: 台帳の最初の create)")
    sp.add_argument("--exp-id")
    sp.add_argument("--usd", type=float)
    sp.add_argument("--note")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_ledger)

    sp = sub.add_parser(
        "watch", help="稼働中一覧と警告 (上限時間超過・予算超過・GPU 遊休)。launchd/cron 向け"
    )
    sp.add_argument("--idle-minutes", type=float, default=30.0)
    sp.add_argument("--notify", action="store_true", help="macOS の通知センターに出す")
    sp.add_argument("--record", action="store_true", help="概算スナップショットを台帳に追記")
    sp.add_argument(
        "--enforce-stop",
        action="store_true",
        help="上限+猶予を超えたインスタンスを stop する (ウォッチドッグの保険)",
    )
    sp.add_argument("--grace-minutes", type=float, default=20.0)
    sp.add_argument("--quiet", action="store_true", help="警告が無ければ何も出さない")
    sp.set_defaults(func=cmd_watch)
    return p


def main(argv: list[str] | None = None, ctx: Ctx | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if ctx is None:
        ctx = make_ctx(args)
    try:
        return int(args.func(ctx, args) or 0)
    except NotManaged as e:
        err(f"拒否: {e}")
        return 4
    except (VastError, CommandError, ValueError) as e:
        err(f"エラー: {e}")
        return 1
    except KeyboardInterrupt:
        err("中断しました")
        return 130


__all__ = ["main", "build_parser", "Ctx", "Endpoint", "fmt_argv", "parse_endpoint"]
