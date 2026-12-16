"""onstart ウォッチドッグ・リモートスクリプト・HF private 強制。"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from conftest import NOW, ROOT, instance_raw

from tools.vast import config
from tools.vast.ledger import summarize
from tools.vast.onstart import build_onstart, extend_command
from tools.vast.redact import assert_no_secret_in_argv
from tools.vast.ssh import (
    logs_script,
    run_script,
    setup_script,
    status_script,
    target_from_instance,
)
from tools.vast.watch import WatchState, check


def _bash_syntax_ok(script: str) -> None:
    if shutil.which("bash") is None:
        pytest.skip("bash なし")
    r = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("action", ["destroy", "stop"])
def test_onstart_watchdog(action):
    s = build_onstart(2.5, action, "/workspace/Hojo-TTS-Light-V2")
    _bash_syntax_ok(s)
    assert "9000" in s  # 2.5h
    assert f"deadline -> {action}" in s
    assert "CONTAINER_API_KEY" in s and "-K -" in s  # キーは標準入力経由
    assert "/workspace/Hojo-TTS-Light-V2/tools/vast/remote/ckpt_sync.sh" in s
    assert len(s) < 3800
    assert_no_secret_in_argv(["vastai", "create", "instance", "1", "--onstart-cmd", s])


def test_onstart_rejects_bad_input():
    with pytest.raises(ValueError):
        build_onstart(0, "destroy")
    with pytest.raises(ValueError):
        build_onstart(1, "reboot")
    with pytest.raises(ValueError):
        build_onstart(1, "destroy", "/tmp/x; rm -rf /")


def test_remote_scripts_parse():
    _bash_syntax_ok(setup_script("/workspace/r", "https://github.com/a/b.git", "abc123"))
    _bash_syntax_ok(run_script("/workspace/r", "exp1_0101", "python train.py --cfg 'a b'"))
    _bash_syntax_ok(logs_script("/workspace/r", None, 20))
    _bash_syntax_ok(status_script("/workspace/r"))
    _bash_syntax_ok(extend_command(1.5))
    _bash_syntax_ok((ROOT / "tools/vast/remote/ckpt_sync.sh").read_text())


def test_run_script_uses_tmux_and_log():
    s = run_script("/workspace/r", "exp1", "python train.py")
    assert "tmux new-session -d -s exp1" in s and "logs/vast/exp1.log" in s
    with pytest.raises(ValueError):
        run_script("/workspace/r", "bad name;", "x")


def test_target_prefers_direct():
    inst = instance_raw(1, public_ipaddr="1.2.3.4", ports={"22/tcp": [{"HostPort": "40022"}]})
    assert target_from_instance(inst).port == 40022
    assert target_from_instance(inst, prefer_direct=False).host == "ssh5.vast.ai"


def test_watch_idle_detection(tmp_path):
    s = summarize(
        [
            {
                "event": "create",
                "instance_id": 500,
                "exp_id": "exp1",
                "dph_total": 0.5,
                "max_hours": 10,
            }
        ],
        500,
    )
    st = WatchState(tmp_path / "w.json")
    idle = [instance_raw(500, gpu_util=0.0, label="hojo-v2-exp1-max10h")]
    _, a1 = check(idle, s, st, NOW, idle_minutes=30)
    assert not [a for a in a1 if a.kind == "IDLE"]
    st.save()
    st2 = WatchState.load(tmp_path / "w.json")
    _, a2 = check(idle, s, st2, NOW + 31 * 60, idle_minutes=30)
    assert [a for a in a2 if a.kind == "IDLE"]
    # 使用率が戻ればリセット
    busy = [instance_raw(500, gpu_util=80.0, label="hojo-v2-exp1-max10h")]
    check(busy, s, st2, NOW + 32 * 60)
    assert "500" not in st2.idle_since


def test_watch_budget_alert():
    s = summarize([{"event": "manual", "exp_id": "x", "usd": 501}], 500)
    st = SimpleNamespace(idle_since={})
    _, alerts = check([], s, st, NOW)  # type: ignore[arg-type]
    assert [a.kind for a in alerts] == ["BUDGET"] and alerts[0].level == "CRIT"


# ---------------------------------------------------------------- HF private 強制


def _load_uploader():
    path = ROOT / "tools/vast/remote/hf_private_upload.py"
    spec = importlib.util.spec_from_file_location("hf_private_upload", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


class FakeHf:
    def __init__(self, private=None):
        self.private = private  # None = 存在しない
        self.calls = []

    def repo_info(self, repo_id, repo_type):
        self.calls.append("repo_info")
        if self.private is None:
            raise type("RepositoryNotFoundError", (Exception,), {})("404")
        return SimpleNamespace(private=self.private)

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        self.calls.append(("create_repo", private))
        self.private = private

    def create_branch(self, **kw):
        self.calls.append("create_branch")

    def upload_folder(self, **kw):
        self.calls.append("upload_folder")
        return "ok"


def test_upload_refuses_public_repo(tmp_path):
    m = _load_uploader()
    api = FakeHf(private=False)
    with pytest.raises(m.NotPrivateError):
        m.upload(api, "u/r", str(tmp_path))
    assert "upload_folder" not in api.calls


def test_upload_missing_repo_needs_create_and_creates_private(tmp_path):
    m = _load_uploader()
    with pytest.raises(m.NotPrivateError):
        m.upload(FakeHf(private=None), "u/r", str(tmp_path))
    api = FakeHf(private=None)
    m.upload(api, "u/r", str(tmp_path), create=True, revision="exp1")
    assert ("create_repo", True) in api.calls and api.calls[-1] == "upload_folder"


def test_upload_private_ok(tmp_path):
    m = _load_uploader()
    api = FakeHf(private=True)
    assert m.upload(api, "u/r", str(tmp_path)) == "ok"


def test_uploader_main_without_token(monkeypatch, tmp_path):
    m = _load_uploader()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert m.main(["--repo", "u/r", "--folder", str(tmp_path)]) == m.EXIT_NO_TOKEN


# ---------------------------------------------------------------- uv の版固定


def test_setup_pins_uv_version():
    s = setup_script("/workspace/r", None, None)
    _bash_syntax_ok(s)
    assert f"https://astral.sh/uv/{config.UV_VERSION}/install.sh" in s
    assert config.UV_VERSION.startswith("0.9.")  # pyproject の uv_build>=0.9.5,<0.10 に合わせる
    s2 = setup_script("/workspace/r", None, None, uv_version="0.9.7")
    assert "UV_WANT=0.9.7" in s2
    with pytest.raises(ValueError):
        setup_script("/workspace/r", None, None, uv_version="latest; rm -rf /")


def test_run_script_prefers_pinned_uv():
    s = run_script("/workspace/r", "exp1", "uv run python x.py")
    assert 'export PATH="$HOME/.local/bin:$PATH"' in s


def test_setup_print_script_uses_env_uv_version(ctx, fake, monkeypatch, capsys):
    from conftest import set_instance

    from tools.vast.cli import main

    monkeypatch.setenv("HOJO_VAST_UV_VERSION", "0.9.6")
    set_instance(fake, instance_raw(500))
    assert main(["setup", "500", "--no-clone", "--print-script"], ctx=ctx) == 0
    assert "UV_WANT=0.9.6" in capsys.readouterr().out
