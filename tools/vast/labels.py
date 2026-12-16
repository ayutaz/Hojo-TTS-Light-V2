"""インスタンスのラベル: `hojo-v2-<exp_id>-max<hours>h`。台帳が失われてもラベルから実験 ID と上限時間を復元できる。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tools.vast.config import LABEL_PREFIX, MANAGED_LABEL_PREFIX

EXP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.]{0,47}$")
_LABEL_RE = re.compile(
    rf"^{re.escape(LABEL_PREFIX)}-(?P<exp>[A-Za-z0-9_.]+)-max(?P<h>\d+(?:\.\d+)?)h$"
)


@dataclass(frozen=True)
class Label:
    exp_id: str
    max_hours: float

    def __str__(self) -> str:
        return f"{LABEL_PREFIX}-{self.exp_id}-max{self.max_hours:g}h"


def validate_exp_id(exp_id: str) -> str:
    if not EXP_ID_RE.match(exp_id):
        raise ValueError("実験 ID は英数字・'_'・'.' のみ、48 文字以内 (例: exp012_fm_lr3e4)")
    return exp_id


def make_label(exp_id: str, max_hours: float) -> str:
    return str(Label(validate_exp_id(exp_id), max_hours))


def parse_label(label: str | None) -> Label | None:
    if not label:
        return None
    m = _LABEL_RE.match(label.strip())
    if not m:
        return None
    return Label(m.group("exp"), float(m.group("h")))


class NotManaged(ValueError):
    """`hojo-v2-` 接頭辞の無いインスタンスを操作しようとした。"""


def is_managed(label: object) -> bool:
    return isinstance(label, str) and label.startswith(MANAGED_LABEL_PREFIX)


def require_managed(inst: dict) -> dict:
    """label が `hojo-v2-` で始まらないインスタンスは拒否する (共用アカウントの他プロジェクト保護)。"""
    if not is_managed(inst.get("label")):
        raise NotManaged(
            f"インスタンス {inst.get('id')} の label ({inst.get('label')!r}) が "
            f"'{MANAGED_LABEL_PREFIX}' で始まらないため操作を拒否しました (他プロジェクトの台の可能性)"
        )
    return inst
