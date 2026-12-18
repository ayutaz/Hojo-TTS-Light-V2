"""scripts/deploy/make_hf_upload.py のテスト（小さな偽の書き出しを使う。ネットワークに触れない）。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "make_hf_upload", ROOT / "scripts" / "deploy" / "make_hf_upload.py"
)
assert _SPEC is not None and _SPEC.loader is not None
mhu = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = mhu  # dataclass が自分のモジュールを引くため
_SPEC.loader.exec_module(mhu)

GITATTRIBUTES = "*.onnx filter=lfs diff=lfs merge=lfs -text\n*.safetensors filter=lfs diff=lfs merge=lfs -text\n*.model filter=lfs diff=lfs merge=lfs -text\n"
BIG = 1 << 20  # ハードリンクになる大きさ


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_export(root: Path, *, extra: dict[str, bytes] | None = None) -> Path:
    """本物と同じ構成の小さな書き出しを作る。files には本物と同じく .cache も入れる。"""
    files: dict[str, bytes] = {
        ".gitattributes": GITATTRIBUTES.encode(),
        "README.md": b"# upstream card\n",
        "config.json": json.dumps(
            {"model_type": "hojo", "variant": "distill", "export": {"publisher": "hojoai"}}
        ).encode(),
        "export_meta.json": b'{"publisher": "hojoai"}\n',
        "tokenizer/tokenizer.model": b"\x00spm",
        "tokenizer/tokenizer_config.json": b"{}",
        "cuda/llm/model.safetensors": b"L" * BIG,
        "cuda/llm/online_adapters.safetensors": b"A" * 64,
        "cuda/dit/model.safetensors": b"D" * 64,
        "cuda/locenc/model.safetensors": b"E" * BIG,
        "cuda/audio_vae/model.safetensors": b"V" * 64,
        "cuda/audio_vae/config.json": b"{}",
        "cuda/speaker_encoder/model.safetensors": b"S" * 64,
        "cuda/speaker_encoder/config.json": b"{}",
        "onnx/hojo_qwen_prefill.onnx": b"O" * 64,
        "onnx/hojo_qwen_prefill.json": b"{}",
        ".cache/huggingface/download/config.json.metadata": b"x",
        ".cache/huggingface/.gitignore": b"*",
    }
    files.update(extra or {})
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    meta = {
        "format_version": 1,
        "base": {"path": "/workspace/export/j1_prod_step120000", "repo_id": None},
        "training": {"git_commit": None, "git_dirty": None},
        "onnx": {
            "mode": "export",
            "files": ["onnx/hojo_qwen_prefill.json", "onnx/hojo_qwen_prefill.onnx"],
        },
        "extra": {
            "state": "/workspace/runs/j4_stop/final/step-00015000.pt",
            "base_snapshot": "/root/.cache/hojo_jp/packages/pkg",
            "mac": "/Users/someone/hojo-vast-runs/x",
        },
        "files": {rel: {"sha256": _sha(d), "bytes": len(d)} for rel, d in files.items()},
    }
    (root / "hojo_jp_export.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture
def card(tmp_path: Path) -> Path:
    p = tmp_path / "card.md"
    p.write_text("---\nlicense: other\n---\n# 日本語版\n", encoding="utf-8")
    return p


def _check(result: dict, name: str) -> dict:
    return next(c for c in result["checks"] if c["name"] == name)


def test_staging_selects_rewrites_and_passes(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export", extra={"cuda/llm/notes.wav": b"RIFF", ".env": b"X=1"})
    out = tmp_path / "stage"
    before = (exp / "hojo_jp_export.json").read_bytes()

    r = mhu.build_staging(exp, out, card, git_commit="0855d31", drops=["cuda/locenc"])

    assert r["ok"], r["checks"]
    staged = {s["path"] for s in r["staged"]}
    assert not any(p.startswith(".cache") for p in staged)
    assert "cuda/locenc/model.safetensors" not in staged
    assert "cuda/llm/notes.wav" not in staged and ".env" not in staged
    excluded = {e["path"]: e["reason"] for e in r["excluded"]}
    assert excluded["cuda/locenc/model.safetensors"] == "dropped"
    assert excluded[".cache/huggingface/.gitignore"] == "cache"
    assert excluded["cuda/llm/notes.wav"] == "not_allowlisted_ext"
    assert not (out / ".cache").exists()

    # README は --card、config.json は中身を変えない
    assert (out / "README.md").read_bytes() == card.read_bytes()
    assert (out / "config.json").read_bytes() == (exp / "config.json").read_bytes()
    # 大きなファイルはハードリンク、小さなファイルはコピー
    assert os.path.samefile(out / "cuda/llm/model.safetensors", exp / "cuda/llm/model.safetensors")
    assert not os.path.samefile(out / "config.json", exp / "config.json")

    # 元の書き出しは書き換えない
    assert (exp / "hojo_jp_export.json").read_bytes() == before

    meta = json.loads((out / "hojo_jp_export.json").read_text(encoding="utf-8"))
    assert meta["base"]["path"] == "<workspace>/export/j1_prod_step120000"
    assert meta["extra"]["state"] == "<workspace>/runs/j4_stop/final/step-00015000.pt"
    assert meta["extra"]["base_snapshot"] == "<home>/.cache/hojo_jp/packages/pkg"
    assert meta["extra"]["mac"] == "<home>/hojo-vast-runs/x"
    assert meta["training"]["git_commit"] == "0855d31"
    assert "/workspace/" not in json.dumps(meta) and "someone" not in json.dumps(meta)
    # files は staging の実ファイルから計算し直す（.cache・除いたもの・自分自身は入れない）
    assert set(meta["files"]) == staged - {"hojo_jp_export.json"}
    readme_sha = _sha(card.read_bytes())
    assert meta["files"]["README.md"] == {"sha256": readme_sha, "bytes": card.stat().st_size}
    for rel, ent in meta["files"].items():
        data = (out / rel).read_bytes()
        assert ent == {"sha256": _sha(data), "bytes": len(data)}
    keys = {c["key"] for c in r["export_json_changes"]}
    assert {"base.path", "extra.state", "training.git_commit", "files", "files.README.md"} <= keys


def test_drop_removes_onnx_list_entries(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export")
    out = tmp_path / "stage"
    r = mhu.build_staging(exp, out, card, drops=["onnx/hojo_qwen_prefill.json"])
    meta = json.loads((out / "hojo_jp_export.json").read_text(encoding="utf-8"))
    assert meta["onnx"]["files"] == ["onnx/hojo_qwen_prefill.onnx"]
    assert any("git_commit" in w for w in r["warnings"])  # null のまま


def test_draft_card_warns(tmp_path: Path) -> None:
    exp = make_export(tmp_path / "export")
    draft = tmp_path / "draft.md"
    draft.write_text("---\nlicense_name: tbd\n---\n<!-- 下書き -->\n", encoding="utf-8")
    r = mhu.build_staging(exp, tmp_path / "stage", draft, git_commit="0855d31")
    assert r["ok"]  # 警告だけ
    assert any("license_name: tbd" in w for w in r["warnings"])


def test_unknown_drop_is_an_error(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export")
    with pytest.raises(mhu.StagingError):
        mhu.build_staging(exp, tmp_path / "stage", card, drops=["cuda/lcoenc"])


def test_nonempty_out_is_refused(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export")
    out = tmp_path / "stage"
    out.mkdir()
    (out / "x").write_text("x")
    with pytest.raises(mhu.StagingError):
        mhu.build_staging(exp, out, card)


def test_workspace_path_left_in_config_fails(tmp_path: Path, card: Path) -> None:
    # config.json は書き換えないので、残っていれば安全確認で落ちる
    bad = json.dumps({"model_type": "hojo", "note": "/workspace/runs/j4"}).encode()
    exp = make_export(tmp_path / "export", extra={"config.json": bad})
    report = tmp_path / "report.json"
    rc = mhu.main(
        [
            "--export",
            str(exp),
            "--out",
            str(tmp_path / "stage"),
            "--card",
            str(card),
            "--report",
            str(report),
        ]
    )
    assert rc == 1
    r = json.loads(report.read_text(encoding="utf-8"))
    assert not r["ok"]
    paths = _check(r, "absolute_paths")
    assert not paths["ok"] and any("config.json" in d for d in paths["details"])


def test_token_and_email_fail(tmp_path: Path, card: Path) -> None:
    tok = "hf_" + "a1B2" * 9
    exp = make_export(
        tmp_path / "export",
        extra={
            "tokenizer/tokenizer_config.json": json.dumps(
                {"t": tok, "who": "me@example.com"}
            ).encode(),
            "cuda/dit/model.safetensors": b"D" * 32 + b"AKIA" + b"ABCDEFGHIJKLMNOP" + b"D" * 32,
        },
    )
    r = mhu.build_staging(exp, tmp_path / "stage", card)
    assert not r["ok"]
    secrets = _check(r, "secrets")
    assert any("tokenizer_config.json" in d and "hf_token" in d for d in secrets["details"])
    assert any("dit/model.safetensors" in d and "aws_access_key" in d for d in secrets["details"])
    assert not _check(r, "emails")["ok"]
    assert tok not in json.dumps(r)  # トークンそのものは報告に書かない


def test_check_only_detects_wav_and_forbidden_dirs(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export")
    out = tmp_path / "stage"
    assert mhu.build_staging(exp, out, card)["ok"]
    # staging に後から混ぜたものも、--check-only で見つける
    (out / "demo.wav").write_bytes(b"RIFF")
    (out / "latents").mkdir()
    (out / "latents" / "x.npy").write_bytes(b"\x93NUMPY")
    (out / "step-00015000.pt").write_bytes(b"pt")
    (out / ".env").write_text("HF_TOKEN=x")
    report = tmp_path / "check.json"
    rc = mhu.main(["--check-only", str(out), "--report", str(report)])
    assert rc == 1
    details = _check(json.loads(report.read_text(encoding="utf-8")), "forbidden_files")["details"]
    text = "\n".join(details)
    for needle in ("demo.wav", "latents/x.npy", "step-00015000.pt", ".env"):
        assert needle in text


def test_missing_lfs_patterns_fail(
    tmp_path: Path, card: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mhu, "HF_LFS_REQUIRED_BYTES", 1000)  # 偽の重みでも LFS の対象にする
    exp = make_export(tmp_path / "export", extra={".gitattributes": b"*.bin filter=lfs -text\n"})
    r = mhu.build_staging(exp, tmp_path / "stage", card)
    lfs = _check(r, "gitattributes_lfs")
    assert not lfs["ok"]
    assert any("*.safetensors" in d for d in lfs["details"])
    assert any("*.onnx" in d for d in lfs["details"])
    assert any("cuda/llm/model.safetensors" in d for d in lfs["details"])


def test_corrupted_transfer_is_detected(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export")
    (exp / "cuda/dit/model.safetensors").write_bytes(b"X" * 64)  # 書き出し後に壊れた
    r = mhu.build_staging(exp, tmp_path / "stage", card)
    integ = _check(r, "export_integrity")
    assert not integ["ok"] and any("cuda/dit/model.safetensors" in d for d in integ["details"])


def test_report_inside_out_is_refused(tmp_path: Path, card: Path) -> None:
    exp = make_export(tmp_path / "export")
    out = tmp_path / "stage"
    rc = mhu.main(
        [
            "--export",
            str(exp),
            "--out",
            str(out),
            "--card",
            str(card),
            "--report",
            str(out / "r.json"),
        ]
    )
    assert rc == 2


def test_anonymize_str() -> None:
    assert mhu.anonymize_str("/workspace/a/b") == "<workspace>/a/b"
    assert mhu.anonymize_str("/root/.cache/x") == "<home>/.cache/x"
    assert mhu.anonymize_str("/Users/alice/x") == "<home>/x"
    assert mhu.anonymize_str("/home/bob/x") == "<home>/x"
    assert mhu.anonymize_str("HojoAI/Hojo-TTS-Light-V2") == "HojoAI/Hojo-TTS-Light-V2"
