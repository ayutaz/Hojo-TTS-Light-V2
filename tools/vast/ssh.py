"""SSH / tar / rsync のコマンド組み立てとリモートで動かすスクリプト。

リモートスクリプトは `ssh ... bash -s` の標準入力で渡す (引用の事故を避け、ps に残さない)。
Vast の SSH は接続のたびに案内文 ("Welcome to vast.ai ... Have fun!") を標準出力に出し、rsync の
通信を壊す (2026-12-16 実機で exit 255)。そのため sync / pull は既定で tar を ssh の標準入出力に流す。
"""

from __future__ import annotations

import re
import secrets as _rand
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from tools.vast import config
from tools.vast.redact import contains_secret

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_PATH = re.compile(r"^[A-Za-z0-9_./-]+$")
_UV_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


@dataclass(frozen=True)
class Target:
    host: str
    port: int
    user: str = "root"

    @property
    def login(self) -> str:
        return f"{self.user}@{self.host}"


def target_from_instance(inst: dict[str, Any], prefer_direct: bool = True) -> Target:
    """`show instance --raw` から接続先を決める。direct (公開 IP) を優先し、無ければ Vast の SSH プロキシ。"""
    if prefer_direct:
        ip = inst.get("public_ipaddr")
        ports = inst.get("ports") or {}
        mapping = ports.get("22/tcp") if isinstance(ports, dict) else None
        if ip and mapping:
            try:
                return Target(str(ip).strip(), int(mapping[0]["HostPort"]))
            except (KeyError, IndexError, TypeError, ValueError):
                pass
    host, port = inst.get("ssh_host"), inst.get("ssh_port")
    if not host or not port:
        raise ValueError(
            "SSH 接続先が未確定です (インスタンス起動中の可能性)。少し待って再実行してください"
        )
    return Target(str(host), int(port))


def ssh_base(
    t: Target, known_hosts: Path, key: str | None = None, quiet: bool = False
) -> list[str]:
    argv = [
        "ssh",
        "-p",
        str(t.port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=4",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "BatchMode=yes",
    ]
    if quiet:
        argv += ["-o", "LogLevel=ERROR"]
    if key:
        argv += ["-i", key, "-o", "IdentitiesOnly=yes"]
    return argv


def ssh_script_argv(t: Target, known_hosts: Path, key: str | None = None) -> list[str]:
    return [*ssh_base(t, known_hosts, key), t.login, "bash", "-s"]


def rsync_e(t: Target, known_hosts: Path, key: str | None = None, quiet: bool = False) -> str:
    return shlex.join(ssh_base(t, known_hosts, key, quiet))


def check_name(name: str) -> str:
    if not _SAFE_NAME.match(name):
        raise ValueError(f"名前に使えない文字があります: {name!r}")
    return name


def check_rel_path(p: str) -> str:
    if not _SAFE_PATH.match(p) or p.startswith("/") or ".." in p.split("/"):
        raise ValueError(f"相対パスのみ (.. 不可、英数字と _ . / - のみ): {p!r}")
    return p.rstrip("/")


def clean_repo_url(url: str) -> str:
    """URL に埋め込まれた認証情報 (https://user:token@...) を取り除く。"""
    url = url.strip()
    if "://" in url:
        parts = urlsplit(url)
        netloc = parts.hostname or ""
        if parts.port:
            netloc += f":{parts.port}"
        url = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    if contains_secret(url):
        raise ValueError("リポジトリ URL に秘密情報らしき文字列があります")
    return url


# ---- リモートスクリプト ----


def setup_script(
    remote_dir: str,
    repo_url: str | None,
    commit: str | None,
    install_deps: bool = True,
    uv_version: str | None = None,
) -> str:
    """uv は手元と同じ版に固定する (pyproject の build-system が uv_build>=0.9.5,<0.10 のため)。"""
    q = shlex.quote
    uv_want = uv_version or config.UV_VERSION
    if not _UV_VERSION.match(uv_want):
        raise ValueError(f"uv の版の形式が不正です: {uv_want!r}")
    lines = [
        "set -euo pipefail",
        "export DEBIAN_FRONTEND=noninteractive",
        "need=''; for c in tmux rsync git curl; do command -v $c >/dev/null || need=\"$need $c\"; done",
        'if [ -n "$need" ]; then (apt-get update -qq && apt-get install -y -qq $need >/dev/null) || echo "WARN: apt install failed:$need"; fi',
        "export PATH=$HOME/.local/bin:$PATH",
        f"UV_WANT={uv_want}",
        'if [ "$(uv --version 2>/dev/null | cut -d\' \' -f2)" != "$UV_WANT" ]; then',
        f'  curl -LsSf https://astral.sh/uv/{uv_want}/install.sh | env UV_NO_MODIFY_PATH=1 sh || echo "WARN: uv $UV_WANT install failed"',
        "fi",
        "export PATH=$HOME/.local/bin:$PATH",
        "hash -r",
        'echo "uv: $(command -v uv) $(uv --version)"',
        f"DIR={q(remote_dir)}",
        'mkdir -p "$(dirname "$DIR")"',
    ]
    if repo_url:
        lines += [
            f'if [ -d "$DIR/.git" ]; then git -C "$DIR" fetch -q --all --tags; else git clone -q {q(repo_url)} "$DIR"; fi',
        ]
        if commit:
            lines.append(f'git -C "$DIR" checkout -q {q(commit)}')
        else:
            lines.append(
                "git -C \"$DIR\" pull -q --ff-only || echo 'WARN: git pull failed (detached?)'"
            )
        lines.append('echo "commit: $(git -C "$DIR" rev-parse HEAD)"')
    lines += ['mkdir -p "$DIR" "$DIR/logs/vast"', 'cd "$DIR"']
    if install_deps:
        lines += [
            "if [ -f pyproject.toml ]; then uv sync --extra train --extra eval --extra jp --extra export",
            "elif [ -f requirements.txt ]; then [ -d .venv ] || uv venv -q --system-site-packages .venv; uv pip install -q -p .venv/bin/python -r requirements.txt",
            "else [ -d .venv ] || uv venv -q --system-site-packages .venv; fi",
        ]
    lines += [
        "echo '== nvidia-smi'",
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
        "PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python",
        "echo '== torch.cuda'",
        "$PY - <<'PYEOF'\n"
        "import torch\n"
        "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())\n"
        "assert torch.cuda.is_available(), 'CUDA not available'\n"
        "print('device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))\n"
        "x = torch.randn(2048, 2048, device='cuda'); print('matmul ok', float((x @ x).abs().mean()))\n"
        "PYEOF",
        "echo SETUP_OK",
    ]
    return "\n".join(lines) + "\n"


def hf_token_script(token: str) -> str:
    """HF トークンを 600 のファイルに置くスクリプト。ssh の標準入力でだけ送る (引数にもログにも出さない)。"""
    if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token):
        raise ValueError("HF_TOKEN の形式が想定外です (hf_ で始まる英数字)")
    return (
        "set -eu\nmkdir -p /root/.hojo && chmod 700 /root/.hojo\n"
        "umask 077\n"
        f"printf 'export HF_TOKEN=%s\\n' '{token}' > /root/.hojo/secrets.env\n"
        "chmod 600 /root/.hojo/secrets.env\n"
    )


def run_script(remote_dir: str, session: str, command: str) -> str:
    """tmux セッションでコマンドを動かす。SSH が切れても続き、出力は logs/vast/<session>.log へ。"""
    check_name(session)
    if contains_secret(command):
        raise ValueError(
            "コマンドに秘密情報らしき文字列があります。トークンは Vast の環境変数で渡してください"
        )
    eof = f"HOJO_RUN_{_rand.token_hex(6)}"
    q = shlex.quote
    log = f"logs/vast/{session}.log"
    body = "\n".join(
        [
            f"cd {q(remote_dir)}",
            'export PATH="$HOME/.local/bin:$PATH"',
            "[ -f /root/.hojo/env ] && . /root/.hojo/env",
            "[ -f /root/.hojo/secrets.env ] && . /root/.hojo/secrets.env",
            "[ -f .venv/bin/activate ] && . .venv/bin/activate",
            f'echo "== start $(date -u +%FT%TZ) session={session} commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)" >> {log}',
            f"( {command} ) >> {log} 2>&1",
            "rc=$?",
            f"echo $rc > logs/vast/{session}.exit",
            f'echo "== end $(date -u +%FT%TZ) rc=$rc" >> {log}',
        ]
    )
    return (
        "\n".join(
            [
                "set -euo pipefail",
                f"cd {q(remote_dir)}",
                "mkdir -p logs/vast",
                f"if tmux has-session -t {session} 2>/dev/null; then echo 'tmux session {session} already exists' >&2; exit 3; fi",
                f"rm -f logs/vast/{session}.exit",
                f"cat > logs/vast/{session}.sh <<'{eof}'",
                body,
                eof,
                f"tmux new-session -d -s {session} 'bash logs/vast/{session}.sh'",
                f"echo started session={session} log={remote_dir}/{log}",
            ]
        )
        + "\n"
    )


def logs_script(remote_dir: str, session: str | None, lines: int) -> str:
    q = shlex.quote
    if session:
        check_name(session)
        pick = f"f=logs/vast/{session}.log"
    else:
        pick = "f=$(ls -t logs/vast/*.log 2>/dev/null | head -1)"
    return (
        "\n".join(
            [
                f"cd {q(remote_dir)} || exit 1",
                pick,
                '[ -n "$f" ] && [ -f "$f" ] || { echo \'no log\'; exit 1; }',
                'echo "== $f"',
                f'tail -n {int(lines)} "$f"',
                'e=${f%.log}.exit; [ -f "$e" ] && echo "== exit code: $(cat $e)" || echo \'== (running or no exit file)\'',
            ]
        )
        + "\n"
    )


def status_script(remote_dir: str) -> str:
    q = shlex.quote
    return (
        "\n".join(
            [
                "echo '== gpu (index, name, util%, mem used MiB, mem total MiB, temp C)'",
                "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true",
                "echo '== tmux'; tmux ls 2>/dev/null || echo '(none)'",
                "f=/root/.hojo/deadline; if [ -s $f ]; then echo \"== watchdog: $(( ($(cat $f)-$(date +%s))/60 )) min left\"; else echo '== watchdog: deadline file missing!'; fi",
                "[ -f /root/.hojo/wd.pid ] && kill -0 $(cat /root/.hojo/wd.pid) 2>/dev/null && echo '== watchdog process: alive' || echo '== watchdog process: NOT RUNNING'",
                f"echo '== disk'; df -h {q(remote_dir)} 2>/dev/null | tail -1 || df -h / | tail -1",
            ]
        )
        + "\n"
    )


# ---- tar 転送 (既定) ----


def tar_push_src_argv(src_root: Path, list_file: Path) -> list[str]:
    """手元で、NUL 区切りの一覧のファイルを tar.gz にして標準出力へ。macOS の拡張属性と ._ ファイルは入れない。"""
    return [
        "env",
        "COPYFILE_DISABLE=1",
        "tar",
        "-czf",
        "-",
        "--no-xattrs",
        "-C",
        str(src_root),
        "--null",
        "-T",
        str(list_file),
    ]


def tar_push_remote_cmd(remote_dir: str) -> str:
    """リモートで標準入力の tar.gz を展開するコマンド (手元のユーザー ID を持ち込まない)。"""
    d = shlex.quote(remote_dir)
    return f"mkdir -p {d} && tar -xzf - --no-same-owner -C {d}"


def tar_pull_remote_cmd(remote_dir: str, rel: str, excludes: list[str], marker: str) -> str:
    """リモートで <remote_dir>/<rel> を tar.gz にして標準出力へ。直前に目印の行を出す (案内文と区別するため)。"""
    rel = check_rel_path(rel)
    check_name(marker)
    q = shlex.quote
    ex = "".join(f" {q('--exclude=' + e)}" for e in excludes)
    return (
        f"cd {q(remote_dir)} && test -e {q(rel)} || "
        f"{{ echo {q('no such path: ' + rel)} >&2; exit 3; }}; "
        f"printf '%s\\n' {marker}; exec tar -czf -{ex} {q(rel)}"
    )


def tar_push_argvs(
    t: Target, known_hosts: Path, key: str | None, src_root: Path, list_file: Path, remote_dir: str
) -> tuple[list[str], list[str]]:
    return (
        tar_push_src_argv(src_root, list_file),
        [*ssh_base(t, known_hosts, key), t.login, tar_push_remote_cmd(remote_dir)],
    )


def tar_pull_argvs(
    t: Target,
    known_hosts: Path,
    key: str | None,
    remote_dir: str,
    rel: str,
    dest_root: Path,
    excludes: list[str],
    marker: str,
) -> tuple[list[str], list[str]]:
    return (
        [
            *ssh_base(t, known_hosts, key),
            t.login,
            tar_pull_remote_cmd(remote_dir, rel, excludes, marker),
        ],
        ["tar", "-xzf", "-", "-C", str(dest_root)],
    )


def pull_size_script(remote_dir: str, rel: str) -> str:
    """pull --dry-run 用: 取得するパスの大きさとファイル数を出す。"""
    rel = check_rel_path(rel)
    q = shlex.quote
    return (
        f"cd {q(remote_dir)} || exit 1\n"
        f'if [ -e {q(rel)} ]; then echo "{rel}: $(du -sh {q(rel)} | cut -f1), '
        f'$(find {q(rel)} -type f | wc -l) files"; else echo {q(rel + ": (なし)")}; fi\n'
    )


# ---- rsync (任意。Vast の案内文で壊れることがある) ----


def hushlogin_script(remote_dir: str) -> str:
    return f"touch ~/.hushlogin\nmkdir -p {shlex.quote(remote_dir)}\n"


def rsync_push_argv(
    t: Target,
    known_hosts: Path,
    key: str | None,
    src_root: Path,
    files_from: Path,
    remote_dir: str,
    dry_run: bool,
    quiet: bool = False,
) -> list[str]:
    argv = [
        "rsync",
        "-az",
        "--partial",
        f"--files-from={files_from}",
        "-e",
        rsync_e(t, known_hosts, key, quiet),
    ]
    if dry_run:
        argv.append("-n")
    argv += [f"{src_root}/", f"{t.login}:{remote_dir}/"]
    return argv


def rsync_pull_argv(
    t: Target,
    known_hosts: Path,
    key: str | None,
    remote_dir: str,
    rel: str,
    dest: Path,
    excludes: list[str],
    dry_run: bool,
    quiet: bool = False,
) -> list[str]:
    rel = check_rel_path(rel)
    argv = ["rsync", "-az", "--partial", "-e", rsync_e(t, known_hosts, key, quiet)]
    for ex in excludes:
        argv.append(f"--exclude={ex}")
    if dry_run:
        argv.append("-n")
    argv += [f"{t.login}:{remote_dir}/{rel}", f"{dest}/"]
    return argv


# ---- relay (インスタンス間を Mac 経由で流す) と exec ----

_SAFE_ANY_PATH = re.compile(r"^/?[A-Za-z0-9_./-]+$")


def check_path(p: str) -> str:
    """絶対パスも許す版の check_rel_path (英数字と _ . / - のみ、.. 不可)。末尾の / は除く。"""
    if not p or not _SAFE_ANY_PATH.match(p) or ".." in p.split("/"):
        raise ValueError(f"パスは英数字と _ . / - のみ (.. 不可): {p!r}")
    return p.rstrip("/") or "/"


def split_parent(path: str) -> tuple[str, str]:
    """`/a/b/c` -> (`/a/b`, `c`)。送り側は parent に cd して base を tar に入れる。"""
    path = check_path(path)
    parent, _, base = path.rpartition("/")
    if not base or base == ".":
        raise ValueError(f"送るパスの末尾が名前ではありません: {path!r}")
    return (parent or ("/" if path.startswith("/") else ".")), base


def relay_src_remote_cmd(path: str, excludes: list[str], marker: str, gzip: bool) -> str:
    """送り側 (リモート): <path> の basename を tar にして標準出力へ。直前に目印の行を出す。"""
    check_name(marker)
    parent, base = split_parent(path)
    q = shlex.quote
    ex = "".join(f" {q('--exclude=' + e)}" for e in excludes)
    flag = "-czf" if gzip else "-cf"
    return (
        f"cd {q(parent)} && test -e {q(base)} || "
        f"{{ echo {q('no such path: ' + path)} >&2; exit 3; }}; "
        f"printf '%s\\n' {marker}; exec tar {flag} -{ex} {q(base)}"
    )


def relay_dst_remote_cmd(dst_dir: str, gzip: bool) -> str:
    """受け側 (リモート): 標準入力の tar を <dst_dir> に展開 (所有者は持ち込まない)。"""
    d = shlex.quote(check_path(dst_dir))
    flag = "-xzf" if gzip else "-xf"
    return f"mkdir -p {d} && tar {flag} - --no-same-owner -C {d}"


def relay_src_local_argv(path: Path, excludes: list[str], gzip: bool) -> list[str]:
    """送り側 (手元): macOS の拡張属性と ._ ファイルを入れずに tar を標準出力へ。"""
    argv = ["env", "COPYFILE_DISABLE=1", "tar", "-czf" if gzip else "-cf", "-", "--no-xattrs"]
    argv += [f"--exclude={e}" for e in excludes]
    return [*argv, "-C", str(path.parent), path.name]


def relay_dst_local_argv(dst_dir: Path, gzip: bool) -> list[str]:
    return ["tar", "-xzf" if gzip else "-xf", "-", "-C", str(dst_dir)]


def path_size_script(path: str) -> str:
    """relay --dry-run 用: 絶対パスの大きさとファイル数を出す。"""
    path = check_path(path)
    q = shlex.quote
    return (
        f'if [ -e {q(path)} ]; then echo "{path}: $(du -sh {q(path)} | cut -f1), '
        f'$(find {q(path)} -type f | wc -l) files"; else echo {q(path + ": (なし)")}; exit 3; fi\n'
    )


def exec_script(remote_dir: str, command: str) -> str:
    """tmux を使わず同期で実行するスクリプト (環境は run_script と同じ)。"""
    if contains_secret(command):
        raise ValueError(
            "コマンドに秘密情報らしき文字列があります。トークンは Vast の環境変数で渡してください"
        )
    q = shlex.quote
    return (
        "\n".join(
            [
                f"cd {q(remote_dir)} || exit 1",
                'export PATH="$HOME/.local/bin:$PATH"',
                "[ -f /root/.hojo/env ] && . /root/.hojo/env",
                "[ -f /root/.hojo/secrets.env ] && . /root/.hojo/secrets.env",
                "[ -f .venv/bin/activate ] && . .venv/bin/activate",
                command,
            ]
        )
        + "\n"
    )
