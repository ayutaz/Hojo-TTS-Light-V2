"""秘密情報の伏せ字化と、台帳・コマンドラインへの混入防止。"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from typing import Any

# 値を伏せる対象の環境変数名。
SECRET_ENV_VARS = (
    "VAST_API_KEY",
    "CONTAINER_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)

_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),  # Hugging Face token
    re.compile(r"\b[0-9a-f]{64}\b"),  # Vast API key (64 hex)
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)(--api[-_]key[= ]+)\S+"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\"?\s*[:=]\s*\"?)[^\s\",}]{8,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
]

MASK = "***REDACTED***"

# 台帳レコードに入れてはいけないキー名。
_FORBIDDEN_KEY = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|passwd|credential|authorization)"
)


def _env_secret_values() -> list[str]:
    vals = []
    for name in SECRET_ENV_VARS:
        v = os.environ.get(name)
        if v and len(v) >= 8:
            vals.append(v)
    return vals


def redact(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """文字列中の秘密情報らしきものを伏せ字にする。"""
    if not text:
        return text
    out = text
    for s in [*_env_secret_values(), *extra_secrets]:
        if s and len(s) >= 8:
            out = out.replace(s, MASK)
    for pat in _PATTERNS:
        if pat.groups:
            out = pat.sub(lambda m: m.group(1) + MASK, out)
        else:
            out = pat.sub(MASK, out)
    return out


def contains_secret(text: str) -> bool:
    return redact(text) != text


def assert_no_secret_in_argv(argv: list[str]) -> None:
    """外部コマンドの引数に秘密情報を載せない (ps やシェル履歴に残るため)。"""
    for a in argv:
        if a.lower().startswith("--api-key") or a.lower().startswith("--api_key"):
            raise ValueError("--api-key をコマンドラインに載せることは禁止しています")
        if contains_secret(a):
            raise ValueError(
                "秘密情報らしき文字列がコマンド引数に含まれています (伏せ字化前に停止)"
            )


def sanitize_record(obj: Any) -> Any:
    """台帳に書く前の検査。秘密っぽいキーは拒否し、値は伏せ字化する。"""
    if isinstance(obj, dict):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            if _FORBIDDEN_KEY.search(str(k)):
                raise ValueError(f"台帳に秘密情報のキーは書けません: {k}")
            clean[k] = sanitize_record(v)
        return clean
    if isinstance(obj, list):
        return [sanitize_record(v) for v in obj]
    if isinstance(obj, str):
        return redact(obj)
    return obj


def strip_secret_fields(obj: Any) -> Any:
    """API 応答から秘密っぽいフィールドを取り除く (表示・保存用)。"""
    if isinstance(obj, dict):
        return {
            k: strip_secret_fields(v) for k, v in obj.items() if not _FORBIDDEN_KEY.search(str(k))
        }
    if isinstance(obj, list):
        return [strip_secret_fields(v) for v in obj]
    return obj
