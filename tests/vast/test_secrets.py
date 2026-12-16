"""キー・トークンが表示・引数・台帳・ログに出ないこと。"""

from __future__ import annotations

import pytest
from conftest import instance_raw, set_instance

from tools.vast.cli import main
from tools.vast.redact import assert_no_secret_in_argv, redact, strip_secret_fields
from tools.vast.runner import FakeRunner, SubprocessRunner
from tools.vast.ssh import clean_repo_url, hf_token_script, run_script

HF = "hf_" + "AbCdEf0123456789" * 2
VAST = "0123456789abcdef" * 4


def test_redact_patterns():
    text = f"token {HF} key {VAST} Authorization: Bearer {VAST[:40]} --api-key {VAST}"
    r = redact(text)
    assert HF not in r and VAST not in r and VAST[:40] not in r
    assert "REDACTED" in r


def test_redact_env_values(monkeypatch):
    monkeypatch.setenv("VAST_API_KEY", "some-odd-key-format-xyz")
    assert "some-odd-key-format-xyz" not in redact("leak: some-odd-key-format-xyz")


def test_argv_guard():
    with pytest.raises(ValueError):
        assert_no_secret_in_argv(["vastai", "--api-key", "x"])
    with pytest.raises(ValueError):
        assert_no_secret_in_argv(["vastai", "--api-key=x"])
    with pytest.raises(ValueError):
        assert_no_secret_in_argv(["curl", "-H", f"Authorization: Bearer {VAST}"])
    assert_no_secret_in_argv(["vastai", "show", "instances", "--raw"])


def test_real_runner_refuses_secret_argv():
    with pytest.raises(ValueError):
        SubprocessRunner().run(["echo", HF])


def test_strip_secret_fields():
    data = {"id": 1, "api_key": VAST, "nested": [{"token": "x", "ok": 2}]}
    assert strip_secret_fields(data) == {"id": 1, "nested": [{"ok": 2}]}


def test_vast_output_with_key_is_stripped(ctx, fake, capsys):
    inst = instance_raw(500)
    inst["api_key"] = VAST
    inst["extra"] = f"echo {HF}"
    set_instance(fake, inst)
    main(["status", "500", "--no-ssh"], ctx=ctx)
    cap = capsys.readouterr()
    assert VAST not in cap.out + cap.err and HF not in cap.out + cap.err


def test_hf_token_goes_only_through_stdin(ctx, fake, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", HF)
    set_instance(fake, instance_raw(500))
    fake.add(["bash", "-s"], "SETUP_OK\n")
    main(["setup", "500", "--no-clone", "--push-hf-token"], ctx=ctx)
    assert all(HF not in " ".join(c) for c in fake.calls)
    assert any(i and HF in i for i in fake.inputs)  # 標準入力でだけ渡る
    assert not ctx.ledger.path.exists() or HF not in ctx.ledger.path.read_text()


def test_hf_token_script_validates():
    with pytest.raises(ValueError):
        hf_token_script("not-a-token'; rm -rf /")
    assert "chmod 600" in hf_token_script(HF)


def test_run_refuses_secret_in_command():
    with pytest.raises(ValueError):
        run_script("/workspace/x", "s1", f"HF_TOKEN={HF} python train.py")


def test_repo_url_credentials_removed():
    assert clean_repo_url(f"https://user:{HF}@github.com/a/b.git") == "https://github.com/a/b.git"
    assert clean_repo_url("git@github.com:a/b.git") == "git@github.com:a/b.git"


def test_fake_runner_also_guards():
    with pytest.raises(ValueError):
        FakeRunner().run(["vastai", "--api-key", VAST])
