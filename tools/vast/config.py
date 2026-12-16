"""既定値と環境変数による上書き。秘密情報はここに置かない。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_NAME = REPO_ROOT.name

# 総予算 (USD)。HOJO_VAST_BUDGET で上書き可能。
DEFAULT_BUDGET_USD = 500.0
# 予算ガードで常に残しておく余裕 (USD)。
DEFAULT_RESERVE_USD = 10.0
# 見積もりに掛ける安全係数 (価格変動・端数・転送料の読み違いの吸収)。
DEFAULT_SAFETY_FACTOR = 1.15

DEFAULT_LEDGER = REPO_ROOT / "docs" / "costs" / "ledger.jsonl"
# watch の状態 (GPU 遊休の開始時刻など)。リポジトリ外に置く。
STATE_DIR = Path(os.environ.get("HOJO_VAST_STATE_DIR", Path.home() / ".cache" / "hojo-vast"))

# Blackwell (RTX 5090) は CUDA 12.8 + torch 2.7 以上が要る。
DEFAULT_IMAGE = "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel"
DEFAULT_REMOTE_DIR = f"/workspace/{REPO_NAME}"
# 既定イメージが CUDA 12.8 なので、ホストのドライバが 12.8 以上に対応している offer だけを使う。
DEFAULT_MIN_CUDA = 12.8
DEFAULT_MAX_HOURS = 4.0
DEFAULT_DISK_GB = 60.0
# search の回線速度の下限 (Mbps)。学習データやチェックポイントの出し入れが多いので速い回線を選ぶ。
DEFAULT_MIN_DOWN_MBPS = 1000.0
DEFAULT_MIN_UP_MBPS = 0.0
# リモートに入れる uv の版。pyproject の build-system (uv_build>=0.9.5,<0.10) と手元の uv に合わせる。
# HOJO_VAST_UV_VERSION で上書き可能。
UV_VERSION = "0.9.5"
# Vast アカウントは別プロジェクトと共用の可能性がある。このツールは label がこの接頭辞で
# 始まるインスタンスにしか触らない (create は必ずこの接頭辞を付ける)。
LABEL_PREFIX = "hojo-v2"
MANAGED_LABEL_PREFIX = LABEL_PREFIX + "-"
# 認証不要の公開 offer 検索 API
PUBLIC_BUNDLES_URL = "https://console.vast.ai/api/v0/bundles/"

# CLI で受け付ける GPU 種別 -> Vast の gpu_name 候補。
GPU_ALIASES: dict[str, list[str]] = {
    "3090": ["RTX 3090"],
    "4090": ["RTX 4090"],
    "5090": ["RTX 5090"],
    "6000ada": ["RTX 6000Ada"],
    "a100": ["A100 PCIE", "A100 SXM4", "A100X", "A100 SXM"],
    "h100": ["H100 PCIE", "H100 SXM", "H100 NVL"],
}
DEFAULT_GPUS = ["3090", "4090", "5090", "6000ada", "a100", "h100"]


def normalize_gpu(name: str) -> str:
    key = name.lower().replace("rtx", "").replace("_", "").replace(" ", "").replace("-", "")
    if key not in GPU_ALIASES:
        raise ValueError(f"未対応の GPU 種別: {name} (選択肢: {', '.join(GPU_ALIASES)})")
    return key


def vast_gpu_names(gpus: list[str]) -> list[str]:
    names: list[str] = []
    for g in gpus:
        names.extend(GPU_ALIASES[normalize_gpu(g)])
    return names


@dataclass
class Settings:
    budget_usd: float = DEFAULT_BUDGET_USD
    reserve_usd: float = DEFAULT_RESERVE_USD
    safety_factor: float = DEFAULT_SAFETY_FACTOR
    ledger_path: Path = DEFAULT_LEDGER
    state_dir: Path = STATE_DIR
    vastai_bin: str = "vastai"
    ssh_key: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Settings:
        s = cls()
        if v := os.environ.get("HOJO_VAST_BUDGET"):
            s.budget_usd = float(v)
        if v := os.environ.get("HOJO_VAST_RESERVE"):
            s.reserve_usd = float(v)
        if v := os.environ.get("HOJO_VAST_LEDGER"):
            s.ledger_path = Path(v)
        if v := os.environ.get("HOJO_VAST_VASTAI_BIN"):
            s.vastai_bin = v
        elif (p := Path.home() / ".local" / "bin" / "vastai").exists():
            s.vastai_bin = str(p)
        if v := os.environ.get("HOJO_VAST_SSH_KEY"):
            s.ssh_key = v
        return s
