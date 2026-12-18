"""HF に上げる前の staging ディレクトリを作り、安全確認をする。

`python -m hojo_jp.export package` の書き出しから、docs/deployment/publish-checklist.md 4 章で
「上げる」とされたファイルだけを staging に集める。アップロードはしない（ネットワークに触れない）。

    .venv/bin/python scripts/deploy/make_hf_upload.py \
        --export ~/hojo-vast-runs/.../nj4_stop_step15000 \
        --out /path/to/hfstage_nj4 \
        --card docs/deployment/hf/README.md \
        --extra docs/deployment/hf/LICENSE.md \
        --extra docs/deployment/hf/LICENSE-APACHE-2.0.txt \
        --extra docs/deployment/hf/NOTICE.md \
        --git-commit <sha> --drop cuda/locenc --report hfstage_report.json

既存の staging を確かめ直すだけなら `--check-only <dir>`。

- 大きなファイル（1 MiB 以上）はハードリンクで置く（ディスクを使わない）。staging の中のファイルを
  その場で書き換えないこと（元の書き出しも変わる）。ハードリンクが張れないときは止まる。
  `--copy` を付けるとコピーする。
- `README.md` は `--card` で置き換える。`--extra`（複数可）のファイルは staging の直下に同じ名前で置く
  （LICENSE.md など。許すのは EXTRA_ALLOWED_EXTS の拡張子だけ）。
- カードと `--extra` の md・txt に `{{` の印（評価の数値の置き場所など）が残っていると失敗にする。
- `hojo_jp_export.json` は作業機のパスを匿名にし、`files` を
  staging の実ファイルから作り直して書く。`config.json`・`export_meta.json` は中身を変えない。
- 安全確認に 1 つでも失敗すると、終了コードは 1。結果は `--report`（既定は標準出力）に JSON で出す。
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPORT_JSON = "hojo_jp_export.json"
README = "README.md"
GITATTRIBUTES = ".gitattributes"

# publish-checklist.md 4 章の「上げる」もの。README.md は --card で置き換える。
ALLOWED_FILES = {README, "config.json", "export_meta.json", EXPORT_JSON, GITATTRIBUTES}
ALLOWED_DIRS = {
    "tokenizer": {".json", ".model"},
    "cuda/llm": {".safetensors"},
    "cuda/dit": {".safetensors"},
    "cuda/locenc": {".safetensors"},
    "cuda/audio_vae": {".json", ".safetensors"},
    "cuda/speaker_encoder": {".json", ".safetensors"},
    "onnx": {".json", ".onnx"},
}

HARDLINK_MIN_BYTES = 1 << 20
HF_LFS_REQUIRED_BYTES = 10 * 1000 * 1000  # HF は 10 MB を超えるファイルに LFS を求める
REQUIRED_LFS_PATTERNS = ("*.safetensors", "*.onnx")

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac", ".mp4"}
DATA_EXTS = {".npy", ".npz", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
DATA_DIRS = {"latents", "speaker", "manifest", ".cache"}
TEXT_EXTS = {".json", ".md", ".txt", ".yaml", ".yml"}
# --extra で staging の直下に置いてよいファイルの拡張子（LICENSE.md・NOTICE.md・LICENSE-APACHE-2.0.txt など）。
# 書き出しから来る名前（ALLOWED_FILES）とは重ねられない。
EXTRA_ALLOWED_EXTS = {".md", ".txt"}
# カードが確定していないことを示す印（見つかれば警告。失敗にはしない）
CARD_DRAFT_MARKERS = ("license_name: tbd", "下書き", "要確認")
# 埋め忘れの印（`{{NJ4_JA_CER_CHUNK40}}` など）。カードと直下の md・txt に残っていれば失敗。
PLACEHOLDER_OPEN = "{{"
PLACEHOLDER_RE = re.compile(r"\{\{\s*([^{}\s]*)\s*\}\}")

# 作業機の絶対パス。前が英数字・'.'・'<' のもの（URL の途中、匿名化後の <home>/ など）は除く。
_ABS_PATH_TEXT = (
    r"(?<![\w.<>])/(?:workspace|root|Users|home|mnt|private/(?:tmp|var)|var/folders)/"
    r"|\b[A-Za-z]:\\\\?Users\\"
)
ABS_PATH_RE = re.compile(_ABS_PATH_TEXT)
ABS_PATH_BYTES_RE = re.compile(rb"/(?:workspace|root|Users|home)/[\w.\-]")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
TOKEN_PATTERNS = {
    "hf_token": rb"hf_[A-Za-z0-9]{30,}",
    "aws_access_key": rb"AKIA[0-9A-Z]{16}",
    "private_key": rb"-----BEGIN",
}
TOKEN_RE = {k: re.compile(v) for k, v in TOKEN_PATTERNS.items()}
SCAN_CHUNK = 8 << 20
SCAN_OVERLAP = 128

# hojo_jp_export.json の文字列中の絶対パスを置き換える規則（先頭から順に試す）。
_ANON_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"/workspace(?=/|$)"), "<workspace>"),
    (re.compile(r"/root(?=/|$)"), "<home>"),
    (re.compile(r"/Users/[^/\s\"]+"), "<home>"),
    (re.compile(r"/home/[^/\s\"]+"), "<home>"),
    (re.compile(r"/private/(?:tmp|var)(?:/[^\s\"]*)?"), "<tmp>"),
    (re.compile(r"/var/folders(?:/[^\s\"]*)?"), "<tmp>"),
    (re.compile(r"/mnt(?=/|$)"), "<mnt>"),
    (re.compile(r"\b[A-Za-z]:\\+Users\\+[^\\\s\"]+"), "<home>"),
]


class StagingError(RuntimeError):
    """staging を作れない（入力の誤り、ハードリンクの失敗など）。"""


@dataclass
class Check:
    name: str
    ok: bool = True
    details: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.details.append(msg)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "details": self.details}


# --------------------------------------------------------------------------------------
# 選別
# --------------------------------------------------------------------------------------


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def list_files(root: Path) -> list[str]:
    """root 以下の全ファイル（シンボリックリンクを含む）を相対パスで返す。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            out.append(_rel(Path(dirpath) / name, root))
        # ディレクトリへのシンボリックリンクはたどらないが、存在は記録する
        for name in dirnames:
            if (Path(dirpath) / name).is_symlink():
                out.append(_rel(Path(dirpath) / name, root))
    return sorted(out)


def _matches_drop(rel: str, drops: list[str]) -> bool:
    return any(rel == d or rel.startswith(d + "/") for d in drops)


def classify(rel: str, drops: list[str]) -> str | None:
    """上げるなら None、上げないなら理由を返す。"""
    parts = rel.split("/")
    if parts[0] == ".cache" or ".cache" in parts:
        return "cache"
    if _matches_drop(rel, drops):
        return "dropped"
    if rel in ALLOWED_FILES:
        return None
    parent, _, name = rel.rpartition("/")
    exts = ALLOWED_DIRS.get(parent)
    if exts is None:
        return "not_allowlisted"
    if name.startswith("."):
        return "hidden"
    if Path(name).suffix.lower() not in exts:
        return "not_allowlisted_ext"
    return None


# --------------------------------------------------------------------------------------
# sha256 と中身の走査（1 回の読み込みで両方）
# --------------------------------------------------------------------------------------


@dataclass
class FileScan:
    sha256: str
    bytes: int
    token_hits: list[str]
    path_hits: list[str]


def scan_file(path: Path, *, scan_paths: bool) -> FileScan:
    h = hashlib.sha256()
    size = 0
    tokens: set[str] = set()
    paths: set[str] = set()
    tail = b""
    with path.open("rb") as f:
        while True:
            chunk = f.read(SCAN_CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
            buf = tail + chunk
            for kind, rx in TOKEN_RE.items():
                for m in rx.finditer(buf):
                    tokens.add(f"{kind}@{size - len(buf) + m.start()}")
            if scan_paths:
                for m in ABS_PATH_BYTES_RE.finditer(buf):
                    paths.add(
                        f"{m.group(0)[:-1].decode('ascii', 'replace')}@{size - len(buf) + m.start()}"
                    )
            tail = buf[-SCAN_OVERLAP:]
    return FileScan(h.hexdigest(), size, sorted(tokens), sorted(paths))


# --------------------------------------------------------------------------------------
# hojo_jp_export.json の整形
# --------------------------------------------------------------------------------------


def anonymize_str(s: str) -> str:
    for rx, repl in _ANON_RULES:
        s = rx.sub(repl, s)
    return s


def _anonymize(obj: Any, key: str, changes: list[dict[str, Any]]) -> Any:
    if isinstance(obj, dict):
        return {k: _anonymize(v, f"{key}.{k}" if key else k, changes) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_anonymize(v, f"{key}[{i}]", changes) for i, v in enumerate(obj)]
    if isinstance(obj, str):
        new = anonymize_str(obj)
        if new != obj:
            changes.append({"key": key, "action": "anonymize_path", "old": obj, "new": new})
        return new
    return obj


def rewrite_export_json(
    meta: dict[str, Any],
    *,
    staged: dict[str, FileScan],
    excluded: dict[str, str],
    git_commit: str | None,
    drops: list[str],
    warnings: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """匿名化・files の作り直し・git_commit の補完をした新しい dict と、変更の一覧を返す。"""
    changes: list[dict[str, Any]] = []
    old_files = meta.get("files") or {}
    body = {k: v for k, v in meta.items() if k != "files"}
    body = _anonymize(body, "", changes)

    training = body.setdefault("training", {})
    current = training.get("git_commit")
    if git_commit:
        if current is None:
            training["git_commit"] = git_commit
            changes.append(
                {"key": "training.git_commit", "action": "fill", "old": None, "new": git_commit}
            )
        elif current != git_commit:
            warnings.append(
                f"training.git_commit は {current}。--git-commit {git_commit} と違うので書き換えない"
            )
    elif current is None:
        warnings.append("training.git_commit が null のまま（--git-commit で入れられる）")

    onnx = body.get("onnx")
    if isinstance(onnx, dict) and isinstance(onnx.get("files"), list):
        kept = [f for f in onnx["files"] if f in staged]
        removed = [f for f in onnx["files"] if f not in staged]
        if removed:
            onnx["files"] = kept
            changes.append({"key": "onnx.files", "action": "remove", "removed": removed})

    removed_entries = sorted(k for k in old_files if k not in staged)
    if removed_entries:
        changes.append(
            {
                "key": "files",
                "action": "remove",
                "count": len(removed_entries),
                "removed": removed_entries,
            }
        )
    new_files: dict[str, dict[str, Any]] = {}
    for rel in sorted(staged):
        if rel == EXPORT_JSON:
            continue
        sc = staged[rel]
        new_files[rel] = {"sha256": sc.sha256, "bytes": sc.bytes}
        old = old_files.get(rel)
        if old is None:
            changes.append({"key": f"files.{rel}", "action": "add", "sha256": sc.sha256})
        elif old.get("sha256") != sc.sha256 or old.get("bytes") != sc.bytes:
            changes.append(
                {
                    "key": f"files.{rel}",
                    "action": "update",
                    "old_sha256": old.get("sha256"),
                    "new_sha256": sc.sha256,
                }
            )
    body["staging"] = {
        "tool": "scripts/deploy/make_hf_upload.py",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dropped": sorted(drops),
        "excluded_count": len(excluded),
        "paths_anonymized": any(c["action"] == "anonymize_path" for c in changes),
        "files_recomputed": True,
    }
    body["files"] = new_files
    return body, changes


# --------------------------------------------------------------------------------------
# 安全確認
# --------------------------------------------------------------------------------------


def _lfs_patterns(text: str) -> list[str]:
    pats = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pat, *attrs = line.split()
        if "filter=lfs" in attrs:
            pats.append(pat)
    return pats


def _lfs_match(rel: str, patterns: list[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    for pat in patterns:
        if "/" in pat.rstrip("/"):
            if fnmatch.fnmatch(rel, pat.replace("**/", "*")):
                return True
        elif fnmatch.fnmatch(name, pat):
            return True
    return False


def is_text_file(rel: str) -> bool:
    return rel == GITATTRIBUTES or Path(rel).suffix.lower() in TEXT_EXTS


def is_placeholder_target(rel: str) -> bool:
    """埋め忘れの印を探すファイル: staging の直下の md・txt（README.md と --extra の置き場所）。"""
    return "/" not in rel and Path(rel).suffix.lower() in EXTRA_ALLOWED_EXTS


def find_placeholders(text: str) -> list[str]:
    """`{{` を含む行ごとに「行番号: 印の名前」を返す（閉じていない `{{` も拾う）。"""
    out = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if PLACEHOLDER_OPEN not in line:
            continue
        names = PLACEHOLDER_RE.findall(line)
        label = ", ".join(n or "(空)" for n in names) if names else repr(line.strip()[:60])
        out.append(f"{lineno}: 埋めていない印 {label}")
    return out


def run_checks(stage: Path, scans: dict[str, FileScan] | None = None) -> list[Check]:
    """staging ディレクトリを確かめる。scans が無ければここで読む。"""
    files = list_files(stage)
    if scans is None:
        scans = {}
        for rel in files:
            p = stage / rel
            if p.is_file() and not p.is_symlink():
                scans[rel] = scan_file(p, scan_paths=not is_text_file(rel))

    c_names = Check("forbidden_files")
    for rel in files:
        parts = rel.split("/")
        name = parts[-1]
        suffix = Path(name).suffix.lower()
        if (stage / rel).is_symlink():
            c_names.fail(f"{rel}: シンボリックリンク")
        if suffix in AUDIO_EXTS:
            c_names.fail(f"{rel}: 音声ファイル")
        if suffix in DATA_EXTS:
            c_names.fail(f"{rel}: 学習データ・checkpoint の形式（{suffix}）")
        bad_dirs = sorted(DATA_DIRS.intersection(parts[:-1]))
        if bad_dirs:
            c_names.fail(f"{rel}: 上げないディレクトリ（{', '.join(bad_dirs)}）")
        if name.startswith("step-") or any(p.startswith("step-") for p in parts[:-1]):
            c_names.fail(f"{rel}: 学習の checkpoint（step-*）")
        if name == ".env" or name.startswith(".env."):
            c_names.fail(f"{rel}: .env")
        if name.startswith(".") and rel != GITATTRIBUTES:
            c_names.fail(f"{rel}: .gitattributes 以外の隠しファイル")
    if not files:
        c_names.fail("staging が空")

    c_tokens = Check("secrets")
    c_paths = Check("absolute_paths")
    c_email = Check("emails")
    for rel, sc in sorted(scans.items()):
        for hit in sc.token_hits:
            kind, _, off = hit.partition("@")
            c_tokens.fail(f"{rel}: {kind} らしき文字列（offset {off}）")
        for hit in sc.path_hits:
            c_paths.fail(f"{rel}: 作業機のパスらしきバイト列 {hit}")
        if is_text_file(rel):
            text = (stage / rel).read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                for m in ABS_PATH_RE.finditer(line):
                    c_paths.fail(
                        f"{rel}:{lineno}: 作業機の絶対パス {line[m.start() : m.start() + 60]!r}"
                    )
                for m in EMAIL_RE.finditer(line):
                    c_email.fail(f"{rel}:{lineno}: メールアドレスらしき文字列 {m.group(0)!r}")

    c_lfs = Check("gitattributes_lfs")
    ga = stage / GITATTRIBUTES
    if not ga.is_file():
        c_lfs.fail(".gitattributes が無い")
    else:
        pats = _lfs_patterns(ga.read_text(encoding="utf-8"))
        for req in REQUIRED_LFS_PATTERNS:
            if req not in pats:
                c_lfs.fail(f"{req} の LFS 指定が無い")
        for rel, sc in sorted(scans.items()):
            if sc.bytes > HF_LFS_REQUIRED_BYTES and not _lfs_match(rel, pats):
                c_lfs.fail(f"{rel}: {sc.bytes} bytes だが LFS の対象でない")

    c_meta = Check("export_json_files")
    ej = stage / EXPORT_JSON
    if not ej.is_file():
        c_meta.fail(f"{EXPORT_JSON} が無い")
    else:
        meta = json.loads(ej.read_text(encoding="utf-8"))
        listed = meta.get("files") or {}
        actual = {r for r in scans if r != EXPORT_JSON}
        for rel in sorted(set(listed) - actual):
            c_meta.fail(f"files に {rel} があるが staging に無い")
        for rel in sorted(actual - set(listed)):
            c_meta.fail(f"{rel} が files に無い")
        for rel in sorted(actual & set(listed)):
            if listed[rel].get("sha256") != scans[rel].sha256:
                c_meta.fail(f"{rel}: files の sha256 が実ファイルと違う")
            if listed[rel].get("bytes") != scans[rel].bytes:
                c_meta.fail(f"{rel}: files の bytes が実ファイルと違う")

    c_ph = Check("card_placeholders")
    for rel in files:
        if not is_placeholder_target(rel) or (stage / rel).is_symlink():
            continue
        text = (stage / rel).read_text(encoding="utf-8", errors="replace")
        for msg in find_placeholders(text):
            c_ph.fail(f"{rel}:{msg}")

    c_req = Check("required_files")
    for rel in (
        README,
        "config.json",
        "tokenizer/tokenizer.model",
        "cuda/llm/model.safetensors",
        "cuda/llm/online_adapters.safetensors",
        "cuda/dit/model.safetensors",
        "cuda/audio_vae/model.safetensors",
        "cuda/speaker_encoder/model.safetensors",
    ):
        if rel not in scans:
            c_req.fail(f"{rel} が無い（上流のローダが読めない）")

    return [c_names, c_tokens, c_paths, c_email, c_lfs, c_meta, c_ph, c_req]


# --------------------------------------------------------------------------------------
# staging を作る
# --------------------------------------------------------------------------------------


def _place(src: Path, dst: Path, *, copy: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size < HARDLINK_MIN_BYTES or copy:
        shutil.copyfile(src, dst)
        return "copy"
    try:
        os.link(src, dst)
    except OSError as e:
        raise StagingError(
            f"ハードリンクを張れない: {src} -> {dst}（{e}）。同じボリュームに --out を置くか、"
            "--copy を付ける（その分ディスクを使う）"
        ) from e
    return "hardlink"


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _check_extras(extras: list[Path]) -> dict[str, Path]:
    """--extra を確かめ、staging の直下の名前 → 元のパスを返す。"""
    out: dict[str, Path] = {}
    for src in extras:
        src = src.expanduser()
        name = src.name
        if not src.is_file() or src.is_symlink():
            raise StagingError(f"--extra が無い（またはシンボリックリンク）: {src}")
        if Path(name).suffix.lower() not in EXTRA_ALLOWED_EXTS:
            allowed = ", ".join(sorted(EXTRA_ALLOWED_EXTS))
            raise StagingError(f"--extra は {allowed} だけ: {src}")
        if name in ALLOWED_FILES or name.startswith("."):
            raise StagingError(f"--extra の名前 {name} は書き出し・カードと重なる（使えない名前）")
        if name in out:
            raise StagingError(f"--extra の名前が重なる: {name}")
        out[name] = src
    return out


def build_staging(
    export_dir: Path,
    out_dir: Path,
    card: Path,
    *,
    git_commit: str | None = None,
    drops: list[str] | None = None,
    copy: bool = False,
    extras: list[Path] | None = None,
) -> dict[str, Any]:
    export_dir = export_dir.expanduser()
    out_dir = out_dir.expanduser()
    drops = [d.strip("/") for d in (drops or [])]
    if not (export_dir / "config.json").is_file() or not (export_dir / EXPORT_JSON).is_file():
        raise StagingError(
            f"書き出しのディレクトリではない（config.json か {EXPORT_JSON} が無い）: {export_dir}"
        )
    if not card.is_file():
        raise StagingError(f"--card が無い: {card}")
    if _is_within(out_dir, export_dir) or _is_within(export_dir, out_dir):
        raise StagingError("--out と --export は互いの中に置けない")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise StagingError(f"--out が空でない（上書きしない）: {out_dir}")
    if git_commit is not None and not re.fullmatch(r"[0-9a-f]{7,40}", git_commit):
        raise StagingError(f"--git-commit は 16 進の sha: {git_commit!r}")
    extra_map = _check_extras(extras or [])

    all_files = list_files(export_dir)
    for d in drops:
        if not any(_matches_drop(r, [d]) for r in all_files):
            raise StagingError(f"--drop {d} に当たるファイルが無い（打ち間違い？）")

    excluded: dict[str, str] = {}
    to_stage: list[str] = []
    for rel in all_files:
        reason = classify(rel, drops)
        if reason is None and (export_dir / rel).is_symlink():
            reason = "symlink"
        if reason is None:
            to_stage.append(rel)
        else:
            excluded[rel] = reason
    if README not in to_stage:
        to_stage.append(README)  # 書き出しに README が無くてもカードは置く
    for name in extra_map:
        if name in excluded:  # 書き出しにある同名のファイル（上げない）より --extra を優先する
            excluded[name] = "replaced_by_extra"
        to_stage.append(name)

    old_meta = json.loads((export_dir / EXPORT_JSON).read_text(encoding="utf-8"))
    old_files = old_meta.get("files") or {}

    out_dir.mkdir(parents=True, exist_ok=True)
    placed: dict[str, str] = {}
    scans: dict[str, FileScan] = {}
    integrity = Check("export_integrity")
    for rel in to_stage:
        if rel == EXPORT_JSON:
            continue
        dst = out_dir / rel
        if rel == README:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(card, dst)
            placed[rel] = "card"
        elif rel in extra_map:
            shutil.copyfile(extra_map[rel], dst)
            placed[rel] = "extra"
        else:
            placed[rel] = _place(export_dir / rel, dst, copy=copy)
        scans[rel] = scan_file(dst, scan_paths=not is_text_file(rel))
        if rel != README and rel not in extra_map:
            old = old_files.get(rel)
            if old is None:
                integrity.details.append(f"{rel}: 書き出しの files に無い（照合できない）")
            elif old.get("sha256") != scans[rel].sha256:
                integrity.fail(f"{rel}: 書き出し時の sha256 と違う（転送で壊れた？）")

    warnings: list[str] = []
    card_text = card.read_text(encoding="utf-8", errors="replace")
    for marker in CARD_DRAFT_MARKERS:
        if marker in card_text:
            warnings.append(f"カードに下書きの印 {marker!r} が残っている（公開前に確定させる）")
    new_meta, changes = rewrite_export_json(
        old_meta,
        staged=scans,
        excluded=excluded,
        git_commit=git_commit,
        drops=drops,
        warnings=warnings,
    )
    ej = out_dir / EXPORT_JSON
    ej.write_text(json.dumps(new_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    placed[EXPORT_JSON] = "rewritten"
    scans[EXPORT_JSON] = scan_file(ej, scan_paths=False)

    checks = [integrity, *run_checks(out_dir, scans)]
    ok = all(c.ok for c in checks)
    staged = [
        {"path": rel, "bytes": scans[rel].bytes, "sha256": scans[rel].sha256, "how": placed[rel]}
        for rel in sorted(scans)
    ]
    return {
        "ok": ok,
        "export": str(export_dir),
        "out": str(out_dir),
        "card": str(card),
        "extras": {name: str(src) for name, src in extra_map.items()},
        "staged": staged,
        "staged_count": len(staged),
        "staged_bytes": sum(s["bytes"] for s in staged),
        "excluded": [{"path": r, "reason": excluded[r]} for r in sorted(excluded)],
        "export_json_changes": changes,
        "warnings": warnings,
        "checks": [c.as_dict() for c in checks],
    }


def check_only(stage: Path) -> dict[str, Any]:
    checks = run_checks(stage.expanduser())
    return {
        "ok": all(c.ok for c in checks),
        "out": str(stage),
        "checks": [c.as_dict() for c in checks],
    }


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--export", type=Path, help="hojo_jp.export package の書き出しディレクトリ（読むだけ）"
    )
    p.add_argument("--out", type=Path, help="staging ディレクトリ（無いか空であること）")
    p.add_argument("--card", type=Path, help="README.md にするモデルカード（md）")
    p.add_argument("--git-commit", help="training.git_commit が null のときに入れる sha")
    p.add_argument(
        "--drop", action="append", default=[], help="上げない相対パス（複数可。例 cuda/locenc）"
    )
    p.add_argument(
        "--extra",
        action="append",
        type=Path,
        default=[],
        help="staging の直下に置くファイル（複数可。.md・.txt。例 LICENSE.md）",
    )
    p.add_argument("--copy", action="store_true", help="ハードリンクでなくコピーする")
    p.add_argument("--report", type=Path, help="結果の JSON の出力先（--out の外。既定は標準出力）")
    p.add_argument("--check-only", type=Path, metavar="DIR", help="既存の staging を確かめるだけ")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stage = args.check_only or args.out
    if stage is None:
        print("--out か --check-only が要る", file=sys.stderr)
        return 2
    if args.report is not None and _is_within(args.report.expanduser(), stage.expanduser()):
        print("--report は staging の外に置く", file=sys.stderr)
        return 2
    try:
        if args.check_only is not None:
            result = check_only(args.check_only)
        else:
            if args.export is None or args.card is None:
                print("--export と --card が要る", file=sys.stderr)
                return 2
            result = build_staging(
                args.export,
                args.out,
                args.card,
                git_commit=args.git_commit,
                drops=args.drop,
                copy=args.copy,
                extras=args.extra,
            )
    except StagingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report is not None:
        args.report.expanduser().parent.mkdir(parents=True, exist_ok=True)
        args.report.expanduser().write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    failed = [c["name"] for c in result["checks"] if not c["ok"]]
    print(
        f"{'OK' if result['ok'] else 'NG'}: "
        + (f"失敗した確認: {', '.join(failed)}" if failed else "安全確認はすべて通った"),
        file=sys.stderr,
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
