"""sync / pull の転送 (tar を ssh の標準入出力に流す) と、Vast の案内文の読み飛ばし。

Vast の SSH は接続のたびに "Welcome to vast.ai ... Have fun!" を標準出力に出し、rsync の通信が壊れる
(2026-12-16 実機で exit 255)。既定は tar で送り、pull はリモートが出す目印より前を捨てる。
"""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import instance_raw, set_instance

from tools.vast import config
from tools.vast.cli import main
from tools.vast.runner import CommandError, SubprocessRunner, copy_stream
from tools.vast.ssh import tar_pull_remote_cmd, tar_push_remote_cmd, tar_push_src_argv

BANNER = (
    b"Welcome to vast.ai. If authentication fails, try again after a few seconds, "
    b"and double check your ssh key.\nHave fun!\n"
)


class Chunked(io.RawIOBase):
    """read() が少しずつしか返さない入力 (目印がチャンク境界をまたぐ場合の確認用)。"""

    def __init__(self, data: bytes, n: int) -> None:
        self.data, self.n, self.pos = data, n, 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        out = self.data[self.pos : self.pos + self.n]
        self.pos += len(out)
        return out


# ---------------------------------------------------------------- copy_stream


@pytest.mark.parametrize("n", [1, 3, 7, 1 << 16])
def test_copy_stream_strips_banner_before_marker(n):
    dst = io.BytesIO()
    payload = bytes(range(256)) * 50
    copy_stream(Chunked(BANNER + b"HOJO_X\n" + payload, n), dst, strip_until=b"HOJO_X")
    assert dst.getvalue() == payload


def test_copy_stream_passthrough_without_marker():
    dst = io.BytesIO()
    copy_stream(io.BytesIO(BANNER + b"data"), dst)
    assert dst.getvalue() == BANNER + b"data"


def test_copy_stream_missing_marker_raises():
    with pytest.raises(ValueError):
        copy_stream(io.BytesIO(BANNER), io.BytesIO(), strip_until=b"HOJO_X")
    with pytest.raises(ValueError):  # 目印が出ないまま大量に来たら打ち切る
        copy_stream(io.BytesIO(b"x" * (1 << 20)), io.BytesIO(), strip_until=b"HOJO_X")


# ---------------------------------------------------------------- 実プロセスでの往復


def _need(*cmds: str) -> None:
    for c in cmds:
        if shutil.which(c) is None:
            pytest.skip(f"{c} なし")


def _make_tree(root: Path) -> list[str]:
    (root / "a b").mkdir(parents=True)
    (root / "a b" / "日本語.txt").write_text("こんにちは\n")
    (root / "pkg").mkdir()
    (root / "pkg" / "m.py").write_text("x = 1\n")
    return ["a b/日本語.txt", "pkg/m.py"]


def test_push_roundtrip_with_banner_on_stdout(tmp_path):
    """手元 tar -> (案内文を出す偽 ssh) -> リモート側コマンドで展開。"""
    _need("tar", "bash")
    src, remote = tmp_path / "src", tmp_path / "remote" / "repo"
    files = _make_tree(src)
    lst = tmp_path / "list"
    lst.write_bytes(b"\0".join(f.encode() for f in files) + b"\0")
    fake_ssh = [
        "bash",
        "-c",
        f"printf '%s' {BANNER.decode()!r}; " + tar_push_remote_cmd(str(remote)),
    ]
    res = SubprocessRunner().stream(tar_push_src_argv(src, lst), fake_ssh, timeout=60)
    assert res.returncode == 0
    assert (remote / "a b" / "日本語.txt").read_text() == "こんにちは\n"
    assert (remote / "pkg" / "m.py").read_text() == "x = 1\n"
    assert not list(remote.rglob("._*"))  # macOS の AppleDouble が入らない


def test_pull_roundtrip_strips_banner(tmp_path):
    _need("tar", "bash")
    remote, dest = tmp_path / "remote", tmp_path / "dest"
    (remote / "checkpoints" / "skip").mkdir(parents=True)
    (remote / "checkpoints" / "step1.pt").write_bytes(bytes(range(256)) * 400)
    (remote / "checkpoints" / "skip" / "big.bin").write_bytes(b"0" * 10)
    dest.mkdir()
    marker = "HOJO_TAR_test"
    cmd = tar_pull_remote_cmd(str(remote), "checkpoints", ["skip"], marker)
    fake_ssh = ["bash", "-c", f"printf '%s' {BANNER.decode()!r}; " + cmd]
    res = SubprocessRunner().stream(
        fake_ssh, ["tar", "-xzf", "-", "-C", str(dest)], strip_until=marker.encode(), timeout=60
    )
    assert res.returncode == 0
    assert (dest / "checkpoints" / "step1.pt").read_bytes() == bytes(range(256)) * 400
    assert not (dest / "checkpoints" / "skip").exists()


def test_pull_missing_remote_path_fails(tmp_path):
    _need("tar", "bash")
    (tmp_path / "remote").mkdir()
    (tmp_path / "dest").mkdir()
    cmd = tar_pull_remote_cmd(str(tmp_path / "remote"), "outputs", [], "HOJO_TAR_m")
    with pytest.raises(CommandError):
        SubprocessRunner().stream(
            ["bash", "-c", cmd],
            ["tar", "-xzf", "-", "-C", str(tmp_path / "dest")],
            strip_until=b"HOJO_TAR_m",
            timeout=60,
        )


def test_remote_cmds_are_valid_bash():
    _need("bash")
    for cmd in (
        tar_push_remote_cmd("/workspace/Hojo TTS"),
        tar_pull_remote_cmd("/workspace/r", "logs/vast", ["*.pt", "a b"], "HOJO_TAR_x"),
    ):
        r = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- CLI (FakeRunner)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    files = _make_tree(root)
    monkeypatch.setattr(config, "REPO_ROOT", root)
    monkeypatch.setattr(config, "DEFAULT_LEDGER", root / "docs" / "costs" / "ledger.jsonl")
    return root, files


def _set_ls_files(fake, files):
    fake.add(["ls-files"], "\0".join([*files, "deleted_in_worktree.py"]) + "\0")


def test_sync_uses_tar_over_ssh_not_rsync(ctx, fake, repo, capsys):
    root, files = repo
    set_instance(fake, instance_raw(500))
    _set_ls_files(fake, files)
    assert main(["sync", "500"], ctx=ctx) == 0
    ls = [c for c in fake.calls if "ls-files" in c][0]
    assert "-z" in ls and "--others" in ls and "--exclude-standard" in ls
    assert [c for c in fake.calls if c[0] == "rsync"] == []
    ((src, dst, strip),) = fake.streams
    assert src[:2] == ["env", "COPYFILE_DISABLE=1"] and "--no-xattrs" in src
    assert "--null" in src and str(root) in src
    assert dst[0] == "ssh" and "root@ssh5.vast.ai" in dst
    assert "tar -xzf -" in dst[-1] and "mkdir -p /workspace/" in dst[-1]
    assert strip is None
    out = capsys.readouterr().out
    assert "2 ファイルを同期" in out  # 作業ツリーに無いファイルは送らない


def test_sync_dry_run_lists_files_and_total(ctx, fake, repo, capsys):
    _, files = repo
    set_instance(fake, instance_raw(500))
    _set_ls_files(fake, files)
    assert main(["sync", "500", "--dry-run"], ctx=ctx) == 0
    assert fake.streams == [] and [c for c in fake.calls if c[0] in ("ssh", "rsync")] == []
    out = capsys.readouterr().out
    assert "a b/日本語.txt" in out and "pkg/m.py" in out
    total = len("こんにちは\n".encode()) + len(b"x = 1\n")
    assert f"合計 2 ファイル {total} B" in out


def test_sync_exclude_still_works(ctx, fake, repo, capsys):
    _, files = repo
    set_instance(fake, instance_raw(500))
    _set_ls_files(fake, files)
    assert main(["sync", "500", "--dry-run", "--exclude", "pkg"], ctx=ctx) == 0
    out = capsys.readouterr().out
    assert "pkg/m.py" not in out and "合計 1 ファイル" in out


def test_sync_rsync_method_is_optional_and_quiet(ctx, fake, repo):
    _, files = repo
    set_instance(fake, instance_raw(500))
    _set_ls_files(fake, files)
    assert main(["sync", "500", "--method", "rsync"], ctx=ctx) == 0
    (rs,) = [c for c in fake.calls if c[0] == "rsync"]
    assert "LogLevel=ERROR" in rs[rs.index("-e") + 1]
    assert any(i and ".hushlogin" in i for i in fake.inputs)
    assert fake.streams == []


def test_pull_uses_tar_with_marker(ctx, fake, tmp_path, capsys):
    set_instance(fake, instance_raw(500))
    ctx.ledger.append("create", exp_id="exp1", instance_id=500, dph_total=0.5, max_hours=4)
    dest = tmp_path / "runs"
    rc = main(
        ["pull", "500", "--path", "checkpoints", "--dest", str(dest), "--exclude", "*.tmp"],
        ctx=ctx,
    )
    assert rc == 0
    assert [c for c in fake.calls if c[0] == "rsync"] == []
    ((src, dst, strip),) = fake.streams
    assert src[0] == "ssh" and strip and strip.decode() in src[-1]
    assert "tar -czf -" in src[-1] and "'--exclude=*.tmp'" in src[-1]
    assert dst == ["tar", "-xzf", "-", "-C", str(dest)]
    assert ctx.ledger.read()[-1]["event"] == "pull"


def test_pull_dry_run_only_reports_size(ctx, fake, tmp_path):
    set_instance(fake, instance_raw(500))
    assert main(["pull", "500", "--dry-run", "--dest", str(tmp_path / "d")], ctx=ctx) == 0
    assert fake.streams == []
    scripts = [i for i in fake.inputs if i]
    assert scripts and all("du -s" in s for s in scripts)
    assert not ctx.ledger.path.exists()  # dry-run は pull を記録しない


def test_pull_failure_is_reported(ctx, fake, tmp_path):
    set_instance(fake, instance_raw(500))
    fake.add(["tar", "-xzf", "-"], returncode=2, stderr="no such path")
    assert main(["pull", "500", "--path", "outputs", "--dest", str(tmp_path)], ctx=ctx) == 1


def test_streams_are_checked_for_secrets(fake):
    for runner in (fake, SubprocessRunner()):
        with pytest.raises(ValueError):
            runner.stream(["echo", "hf_" + "a" * 30], ["cat"])
