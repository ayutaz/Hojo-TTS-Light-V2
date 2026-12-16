"""relay (Mac 経由でインスタンス間に tar を流す) と exec (同期実行) の確認。

実インスタンスには接続しない。FakeRunner で argv を確かめ、往復は bash で「案内文を出す偽 ssh」を作って
SubprocessRunner.stream で実際に流す。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from conftest import instance_raw, set_instance

from tools.vast import config
from tools.vast.cli import main, parse_endpoint
from tools.vast.runner import Result, SubprocessRunner
from tools.vast.ssh import (
    check_path,
    exec_script,
    relay_dst_local_argv,
    relay_dst_remote_cmd,
    relay_src_local_argv,
    relay_src_remote_cmd,
    split_parent,
)

BANNER = (
    "Welcome to vast.ai. If authentication fails, try again after a few seconds, "
    "and double check your ssh key.\nHave fun!\n"
)


def _two(fake):
    set_instance(fake, instance_raw(iid=111, label="hojo-v2-p2a-max6h"))
    set_instance(fake, instance_raw(iid=222, label="hojo-v2-p2b-max6h", ssh_port=23456))


# ---------------------------------------------------------------- 引数とパス


def test_parse_endpoint_resolves_paths(tmp_path):
    e = parse_endpoint("111:/workspace/data/p2/gol-m0/", "/workspace/repo")
    assert (e.instance_id, e.path) == (111, "/workspace/data/p2/gol-m0")
    e = parse_endpoint("111:data/x", "/workspace/repo/")
    assert e.path == "/workspace/repo/data/x"
    e = parse_endpoint("local:data/p2", "/workspace/repo", cwd=tmp_path)
    assert e.instance_id is None and e.path == str(tmp_path / "data" / "p2")
    e = parse_endpoint("local:/abs/p", "/workspace/repo")
    assert e.path == "/abs/p"


@pytest.mark.parametrize(
    "spec", ["111", "111:", "abc:/x", "111:/a/../b", "111:/a b", "local:../x", "111:/a;rm"]
)
def test_parse_endpoint_rejects(spec):
    with pytest.raises(ValueError):
        parse_endpoint(spec, "/workspace/repo")


def test_check_path_and_split_parent():
    assert check_path("/a/b/") == "/a/b"
    assert split_parent("/a/b") == ("/a", "b")
    assert split_parent("/b") == ("/", "b")
    assert split_parent("b") == (".", "b")
    for bad in ("..", "/a/..", "a/../b", "/a/$(x)"):
        with pytest.raises(ValueError):
            check_path(bad)


def test_local_to_local_refused(ctx, fake, tmp_path):
    rc = main(["relay", f"local:{tmp_path}/a", f"local:{tmp_path}/b"], ctx=ctx)
    assert rc == 2
    assert fake.streams == []


def test_unmanaged_label_refused(ctx, fake):
    set_instance(fake, instance_raw(iid=111, label="other-project"))
    set_instance(fake, instance_raw(iid=222, label="hojo-v2-p2b-max6h"))
    rc = main(["relay", "111:/workspace/data/x", "222:/workspace/data/"], ctx=ctx)
    assert rc == 4
    assert fake.streams == []
    assert not ctx.ledger.path.exists()


# ---------------------------------------------------------------- argv (FakeRunner)


def test_remote_to_remote_argv_and_ledger(ctx, fake, capsys):
    _two(fake)
    recv = "mkdir -p /workspace/data/p2 && tar -xf - --no-same-owner -C /workspace/data/p2"
    fake.responses.insert(0, ([recv], Result(0, "", "", nbytes=5_000_000)))
    rc = main(
        [
            "relay",
            "111:/workspace/data/p2/gol-m0",
            "222:/workspace/data/p2/",
            "--exclude",
            "records",
        ],
        ctx=ctx,
    )
    assert rc == 0
    (src, dst, strip) = fake.streams[-1]
    assert src[0] == "ssh" and "12345" in src and dst[0] == "ssh" and "23456" in dst
    remote_src = src[-1]
    assert strip is not None and strip.decode() in remote_src
    assert "cd /workspace/data/p2 && test -e gol-m0" in remote_src
    assert "exec tar -cf - --exclude=records gol-m0" in remote_src
    assert dst[-1] == recv
    out = capsys.readouterr().out
    assert "4.8 MiB" in out and "MB/s" in out
    rows = ctx.ledger.read()
    assert rows[-1]["event"] == "relay"
    assert rows[-1]["src_instance"] == 111 and rows[-1]["dst_instance"] == 222
    assert rows[-1]["src"] == "/workspace/data/p2/gol-m0" and rows[-1]["bytes"] == 5_000_000
    # relay は台帳の費用集計にも destroy の pull 確認にも数えない
    assert ctx.ledger.summarize(500.0).instances == {}
    rc = main(["destroy", "111", "--yes"], ctx=ctx)
    assert rc != 0
    assert not [c for c in fake.calls if c[:2] == ["vastai", "destroy"]]


def test_gzip_flags(ctx, fake):
    _two(fake)
    rc = main(["relay", "111:/w/a", "222:/w/b", "--gzip"], ctx=ctx)
    assert rc == 0
    src, dst, _ = fake.streams[-1]
    assert "exec tar -czf - a" in src[-1]
    assert "tar -xzf - --no-same-owner -C /w/b" in dst[-1]


def test_remote_to_local(ctx, fake, tmp_path):
    set_instance(fake, instance_raw(iid=111, label="hojo-v2-p2a-max6h"))
    dest = tmp_path / "scratch" / "mecari"
    rc = main(["relay", "111:data/p2/merged/mecari/input.jsonl", f"local:{dest}"], ctx=ctx)
    assert rc == 0
    src, dst, strip = fake.streams[-1]
    assert strip is not None
    assert f"cd {config.DEFAULT_REMOTE_DIR}/data/p2/merged/mecari" in src[-1]
    assert dst == ["tar", "-xf", "-", "-C", str(dest)]
    assert dest.is_dir()  # 受け側の mkdir は Python で


def test_local_to_remote(ctx, fake, tmp_path):
    set_instance(fake, instance_raw(iid=222, label="hojo-v2-p2b-max6h", ssh_port=23456))
    (tmp_path / "text").mkdir()
    rc = main(["relay", f"local:{tmp_path}/text", "222:/workspace/data/p2/merged"], ctx=ctx)
    assert rc == 0
    src, dst, strip = fake.streams[-1]
    assert strip is None  # 手元の送り側には案内文が無い
    assert src[:3] == ["env", "COPYFILE_DISABLE=1", "tar"] and "--no-xattrs" in src
    assert src[-3:] == ["-C", str(tmp_path), "text"]
    assert dst[-1].startswith("mkdir -p /workspace/data/p2/merged && tar -xf -")


def test_local_missing_source(ctx, fake, tmp_path):
    set_instance(fake, instance_raw(iid=222, label="hojo-v2-p2b-max6h"))
    rc = main(["relay", f"local:{tmp_path}/nope", "222:/w"], ctx=ctx)
    assert rc == 1 and fake.streams == []


def test_dry_run_sends_nothing(ctx, fake, tmp_path, capsys):
    _two(fake)
    fake.add(["bash", "-s"], "/w/a: 1.0G, 3 files\n")
    rc = main(["relay", "111:/w/a", "222:/w/b", "--dry-run"], ctx=ctx)
    assert rc == 0 and fake.streams == []
    assert "1.0G" in capsys.readouterr().out
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").write_bytes(b"0" * 2048)
    rc = main(["relay", f"local:{tmp_path}/d", "222:/w/b", "--dry-run"], ctx=ctx)
    assert rc == 0 and fake.streams == []
    assert "1 files" in capsys.readouterr().out
    assert not ctx.ledger.path.exists()


def test_stream_failure_exits_1(ctx, fake):
    _two(fake)
    fake.add(
        ["mkdir -p /w/b && tar -xf - --no-same-owner -C /w/b"], returncode=2, stderr="tar: broken"
    )
    rc = main(["relay", "111:/w/a", "222:/w/b"], ctx=ctx)
    assert rc == 1
    assert not ctx.ledger.path.exists()


# ---------------------------------------------------------------- exec


def test_exec_runs_sync_and_returns_code(ctx, fake, capsys):
    set_instance(fake, instance_raw(iid=111, label="hojo-v2-p2a-max6h"))
    fake.add(["bash", "-s"], stdout="hello\n", returncode=7, stderr="warn\n")
    rc = main(["exec", "111", "--", "python", "-m", "x", "--flag"], ctx=ctx)
    assert rc == 7
    ssh_call = [c for c in fake.calls if c[0] == "ssh"][-1]
    assert ssh_call[-2:] == ["bash", "-s"]
    script = fake.inputs[fake.calls.index(ssh_call)]
    assert script is not None
    assert f"cd {config.DEFAULT_REMOTE_DIR}" in script and "tmux" not in script
    assert script.rstrip().endswith("python -m x --flag")
    cap = capsys.readouterr()
    assert "hello" in cap.out and "warn" in cap.err


def test_exec_requires_command_and_managed(ctx, fake):
    set_instance(fake, instance_raw(iid=111, label="hojo-v2-p2a-max6h"))
    assert main(["exec", "111"], ctx=ctx) == 2
    set_instance(fake, instance_raw(iid=333, label="someone-else"))
    assert main(["exec", "333", "--", "ls"], ctx=ctx) == 4


def test_exec_refuses_secret():
    with pytest.raises(ValueError):
        exec_script("/w", "echo hf_" + "a" * 34)


# ---------------------------------------------------------------- 実プロセスでの往復


def _need(*cmds: str) -> None:
    for c in cmds:
        if shutil.which(c) is None:
            pytest.skip(f"{c} なし")


def _fake_ssh(cmd: str) -> list[str]:
    """案内文を標準出力に出してからコマンドを動かす偽 ssh。"""
    return ["bash", "-c", f"printf '%s' {BANNER!r}; " + cmd]


def _tree(root: Path) -> dict[str, bytes]:
    files = {
        "latents/shard-00000.bin": bytes(range(256)) * 300,
        "latents/shard-00000.idx": b"gol:a/b.wav\t0\t3\n",
        "manifest/shard-00000.jsonl": '{"text_raw": "こんにちは"}\n'.encode(),
        "records/skip.jsonl": b"x\n",
    }
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return files


@pytest.mark.parametrize("gzip", [False, True])
def test_roundtrip_remote_to_remote_dir(tmp_path, gzip):
    _need("tar", "bash")
    src_root = tmp_path / "A" / "p2"
    files = _tree(src_root / "gol-m0")
    dst_dir = tmp_path / "B" / "p2"
    marker = "HOJO_TAR_relaytest"
    src = _fake_ssh(relay_src_remote_cmd(str(src_root / "gol-m0"), ["records"], marker, gzip))
    dst = _fake_ssh(relay_dst_remote_cmd(str(dst_dir), gzip))
    res = SubprocessRunner().stream(src, dst, strip_until=marker.encode(), timeout=60)
    assert res.returncode == 0 and res.nbytes > 0
    for rel, data in files.items():
        got = dst_dir / "gol-m0" / rel
        if rel.startswith("records"):
            assert not got.exists()
        else:
            assert got.read_bytes() == data


def test_roundtrip_single_file_to_local_and_back(tmp_path):
    _need("tar", "bash")
    remote = tmp_path / "remote" / "merged" / "mecari"
    remote.mkdir(parents=True)
    payload = ('{"utterance_id": "gol:x", "text_raw": "日本語"}\n' * 1000).encode()
    (remote / "input.jsonl").write_bytes(payload)
    local = tmp_path / "local"
    local.mkdir()
    marker = "HOJO_TAR_relayfile"
    src = _fake_ssh(relay_src_remote_cmd(str(remote / "input.jsonl"), [], marker, False))
    res = SubprocessRunner().stream(
        src, relay_dst_local_argv(local, False), strip_until=marker.encode(), timeout=60
    )
    assert res.returncode == 0
    assert (local / "input.jsonl").read_bytes() == payload

    # 手元 -> リモート (送り側に案内文は無い)
    (local / "text").mkdir()
    (local / "text" / "shard-00000.jsonl").write_bytes(payload)
    back = tmp_path / "remote" / "merged"
    res = SubprocessRunner().stream(
        relay_src_local_argv(local / "text", [], False),
        _fake_ssh(relay_dst_remote_cmd(str(back), False)),
        timeout=60,
    )
    assert res.returncode == 0
    assert (back / "text" / "shard-00000.jsonl").read_bytes() == payload
    assert not list(back.rglob("._*"))


def test_roundtrip_missing_source_fails(tmp_path):
    _need("tar", "bash")
    marker = "HOJO_TAR_missing"
    src = _fake_ssh(relay_src_remote_cmd(str(tmp_path / "nope"), [], marker, False))
    res = SubprocessRunner().stream(
        src,
        _fake_ssh(relay_dst_remote_cmd(str(tmp_path / "out"), False)),
        strip_until=marker.encode(),
        check=False,
        timeout=60,
    )
    assert res.returncode != 0
