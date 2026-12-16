"""稼働中インスタンスの監視: 上限時間超過・予算超過・GPU 遊休を検出する。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tools.vast.labels import is_managed, parse_label
from tools.vast.ledger import Summary, parse_vast_time


@dataclass(frozen=True)
class Alert:
    level: str  # "CRIT" | "WARN" | "INFO"
    kind: str  # OVER_TIME | NEAR_TIME | BUDGET | IDLE | UNLEDGERED | STOPPED_STORAGE
    instance_id: int | None
    message: str

    def __str__(self) -> str:
        who = f"#{self.instance_id} " if self.instance_id is not None else ""
        return f"[{self.level}] {self.kind} {who}{self.message}"


@dataclass
class InstanceView:
    id: int
    exp_id: str | None
    status: str
    gpu_name: str
    gpu_util: float | None
    vram_used_gb: float | None
    vram_total_gb: float | None
    dph_total: float
    elapsed_h: float
    max_hours: float | None

    @property
    def cost_so_far(self) -> float:
        return self.dph_total * self.elapsed_h


@dataclass
class WatchState:
    """GPU 遊休の開始時刻などを保持 (リポジトリ外の ~/.cache/hojo-vast/watch_state.json)。"""

    path: Path
    idle_since: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> WatchState:
        if path.exists():
            try:
                data = json.loads(path.read_text())
                return cls(path, {str(k): float(v) for k, v in data.get("idle_since", {}).items()})
            except (json.JSONDecodeError, ValueError, AttributeError):
                pass
        return cls(path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"idle_since": self.idle_since}, indent=1))


def _num(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def view(inst: dict[str, Any], summary: Summary, now_ts: float) -> InstanceView:
    iid = int(inst["id"])
    lab = parse_label(inst.get("label"))
    led = summary.instances.get(iid)
    exp = led.exp_id if led else (lab.exp_id if lab else None)
    max_h = led.max_hours if (led and led.max_hours) else (lab.max_hours if lab else None)
    start = parse_vast_time(inst.get("start_date"))
    elapsed = max(0.0, (now_ts - start) / 3600.0) if start else 0.0
    gpu_ram = _num(inst.get("gpu_ram"))
    vmem = _num(inst.get("vmem_usage"))
    return InstanceView(
        id=iid,
        exp_id=exp,
        status=str(inst.get("actual_status") or inst.get("cur_state") or "?"),
        gpu_name=str(inst.get("gpu_name") or "?"),
        gpu_util=_num(inst.get("gpu_util")),
        vram_used_gb=vmem,
        vram_total_gb=(gpu_ram / 1024.0 if gpu_ram and gpu_ram > 512 else gpu_ram),
        dph_total=float(inst.get("dph_total") or 0.0),
        elapsed_h=elapsed,
        max_hours=max_h,
    )


def check(
    instances: list[dict[str, Any]],
    summary: Summary,
    state: WatchState,
    now_ts: float,
    *,
    idle_minutes: float = 30.0,
    idle_threshold_pct: float = 1.0,
    near_minutes: float = 15.0,
    reserve_usd: float = 0.0,
) -> tuple[list[InstanceView], list[Alert]]:
    views: list[InstanceView] = []
    alerts: list[Alert] = []
    seen: set[str] = set()
    for inst in instances:
        if not is_managed(inst.get("label")):
            continue  # hojo-v2- 以外 (共用アカウントの他プロジェクト) は見ない
        v = view(inst, summary, now_ts)
        views.append(v)
        key = str(v.id)
        running = v.status == "running"
        if v.id not in summary.instances:
            alerts.append(
                Alert(
                    "WARN",
                    "UNLEDGERED",
                    v.id,
                    f"台帳に無い hojo-v2 インスタンス ({v.status}, ${v.dph_total:.3f}/h)。自動停止の対象外",
                )
            )
        if running and v.max_hours is not None:
            over_min = (v.elapsed_h - v.max_hours) * 60
            if over_min > 0:
                alerts.append(
                    Alert(
                        "CRIT",
                        "OVER_TIME",
                        v.id,
                        f"上限 {v.max_hours:g}h を {over_min:.0f} 分超過 (ウォッチドッグ不発の疑い)",
                    )
                )
            elif over_min > -near_minutes:
                alerts.append(Alert("WARN", "NEAR_TIME", v.id, f"上限まで残り {-over_min:.0f} 分"))
        elif running and v.max_hours is None:
            alerts.append(Alert("WARN", "OVER_TIME", v.id, "上限時間が不明 (ラベル・台帳なし)"))
        if not running and v.status in ("exited", "stopped", "offline"):
            alerts.append(
                Alert(
                    "WARN",
                    "STOPPED_STORAGE",
                    v.id,
                    "停止中もストレージ料金が発生 (退避済みなら destroy)",
                )
            )
        if running and v.gpu_util is not None:
            seen.add(key)
            if v.gpu_util < idle_threshold_pct:
                since = state.idle_since.setdefault(key, now_ts)
                idle_min = (now_ts - since) / 60
                if idle_min >= idle_minutes:
                    alerts.append(
                        Alert(
                            "WARN",
                            "IDLE",
                            v.id,
                            f"GPU 使用率 {v.gpu_util:.0f}% が {idle_min:.0f} 分継続",
                        )
                    )
            else:
                state.idle_since.pop(key, None)
    for k in list(state.idle_since):
        if k not in seen:
            state.idle_since.pop(k)
    if summary.spent > summary.budget_usd:
        alerts.append(
            Alert(
                "CRIT",
                "BUDGET",
                None,
                f"発生済み ${summary.spent:.2f} が総予算 ${summary.budget_usd:.2f} を超過",
            )
        )
    elif summary.remaining < reserve_usd:
        alerts.append(
            Alert(
                "WARN",
                "BUDGET",
                None,
                f"残予算 (見込み控除後) ${summary.remaining:.2f} が余裕 ${reserve_usd:.2f} を下回る",
            )
        )
    return views, alerts


def format_views(views: list[InstanceView]) -> str:
    if not views:
        return "稼働中・停止中のインスタンスはありません。"
    lines = [
        f"{'id':>10} {'exp':<24} {'status':<8} {'gpu':<12} {'util%':>5} {'elapsed':>8} {'max':>5} {'$/h':>6} {'cost$':>7}"
    ]
    for v in views:
        util = "-" if v.gpu_util is None else f"{v.gpu_util:.0f}"
        mx = "?" if v.max_hours is None else f"{v.max_hours:g}h"
        lines.append(
            f"{v.id:>10} {(v.exp_id or '(管理外)')[:24]:<24} {v.status[:8]:<8} {v.gpu_name[:12]:<12} {util:>5} "
            f"{v.elapsed_h:>7.2f}h {mx:>5} {v.dph_total:>6.3f} {v.cost_so_far:>7.2f}"
        )
    return "\n".join(lines)
