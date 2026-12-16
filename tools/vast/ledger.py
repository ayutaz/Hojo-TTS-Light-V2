"""費用台帳 (JSONL, 追記のみ)。秘密情報は書かない (redact.sanitize_record で検査)。

イベント:
- create   : インスタンス作成 (exp_id, instance_id, dph_total, max_hours, estimate_usd ...)
- cost     : インスタンス単位の累計費用。source=snapshot (dph×経過時間の概算) / invoice (実課金)
- manual   : 手入力の費用 (volume など)。exp_id ごとに加算
- extend   : 最大稼働時間の変更
- stop / destroy : 状態変化
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.vast.redact import sanitize_record

LEDGER_VERSION = 1


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class InstanceCost:
    instance_id: int
    exp_id: str
    dph_total: float = 0.0
    max_hours: float = 0.0
    estimate_usd: float = 0.0
    snapshot_usd: float = 0.0
    invoice_usd: float | None = None
    destroyed: bool = False
    stopped: bool = False
    created_ts: str = ""

    @property
    def cost(self) -> float:
        if self.invoice_usd is None:
            return self.snapshot_usd
        # 請求は遅れて反映され、取得期間の取りこぼしもありうるので、大きい方を採る (保守的)
        return max(self.invoice_usd, self.snapshot_usd)

    @property
    def committed(self) -> float:
        """最大稼働時間まで動いた場合に、これから発生しうる費用。"""
        if self.destroyed:
            return 0.0
        projected = max(self.dph_total * self.max_hours, self.estimate_usd)
        return max(0.0, projected - self.cost)


@dataclass
class Summary:
    budget_usd: float
    instances: dict[int, InstanceCost] = field(default_factory=dict)
    manual_by_exp: dict[str, float] = field(default_factory=dict)

    @property
    def spent(self) -> float:
        return sum(i.cost for i in self.instances.values()) + sum(self.manual_by_exp.values())

    @property
    def committed(self) -> float:
        return sum(i.committed for i in self.instances.values())

    @property
    def remaining(self) -> float:
        """予算 - 発生済み - 稼働中インスタンスの残り見込み。"""
        return self.budget_usd - self.spent - self.committed

    def by_exp(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in self.instances.values():
            out[i.exp_id] = out.get(i.exp_id, 0.0) + i.cost
        for exp, usd in self.manual_by_exp.items():
            out[exp] = out.get(exp, 0.0) + usd
        return dict(sorted(out.items()))

    def active(self) -> list[InstanceCost]:
        return [i for i in self.instances.values() if not i.destroyed]


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"台帳 {self.path}:{n} が壊れています: {e}") from e
        return rows

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        rec = {
            "v": LEDGER_VERSION,
            "ts": fields.pop("ts", None) or now_iso(),
            "event": event,
            **fields,
        }
        rec = sanitize_record(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        return rec

    def append_many(self, recs: Iterable[tuple[str, dict[str, Any]]]) -> int:
        n = 0
        for event, fields in recs:
            self.append(event, **fields)
            n += 1
        return n

    def summarize(self, budget_usd: float) -> Summary:
        return summarize(self.read(), budget_usd)

    def exp_for_instance(self, instance_id: int) -> str | None:
        for r in self.read():
            if r.get("event") == "create" and int(r.get("instance_id", -1)) == instance_id:
                return str(r.get("exp_id"))
        return None


def summarize(rows: list[dict[str, Any]], budget_usd: float) -> Summary:
    s = Summary(budget_usd=budget_usd)
    for r in rows:
        ev = r.get("event")
        if ev == "manual":
            exp = str(r.get("exp_id", "misc"))
            s.manual_by_exp[exp] = s.manual_by_exp.get(exp, 0.0) + float(r.get("usd", 0.0))
            continue
        if "instance_id" not in r:
            continue
        iid = int(r["instance_id"])
        inst = s.instances.get(iid)
        if inst is None:
            inst = InstanceCost(instance_id=iid, exp_id=str(r.get("exp_id") or "unknown"))
            s.instances[iid] = inst
        if r.get("exp_id") and inst.exp_id == "unknown":
            inst.exp_id = str(r["exp_id"])
        if ev == "create":
            inst.dph_total = float(r.get("dph_total", 0.0))
            inst.max_hours = float(r.get("max_hours", 0.0))
            inst.estimate_usd = float(r.get("estimate_usd", 0.0))
            inst.created_ts = str(r.get("ts", ""))
            inst.exp_id = str(r.get("exp_id") or inst.exp_id)
        elif ev == "cost":
            usd = float(r.get("usd", 0.0))
            if r.get("source") == "invoice":
                inst.invoice_usd = usd  # 最新の累計で上書き
            else:
                inst.snapshot_usd = max(inst.snapshot_usd, usd)
            if r.get("dph_total") and not inst.dph_total:
                inst.dph_total = float(r["dph_total"])
        elif ev == "extend":
            inst.max_hours = float(r.get("max_hours", inst.max_hours))
        elif ev == "stop":
            inst.stopped = True
        elif ev == "start":
            inst.stopped = False
        elif ev == "destroy":
            inst.destroyed = True
    return s


def check_budget(summary: Summary, new_cost_usd: float, reserve_usd: float) -> float:
    """新しい支出を足しても予算内か。超えるなら BudgetExceeded。戻り値は実行後の残り。"""
    after = summary.remaining - new_cost_usd
    if after < reserve_usd:
        raise BudgetExceeded(
            f"予算超過: 総予算 ${summary.budget_usd:.2f}, 発生済み ${summary.spent:.2f}, "
            f"稼働中の残り見込み ${summary.committed:.2f}, 今回の見積もり ${new_cost_usd:.2f}, "
            f"確保する余裕 ${reserve_usd:.2f} -> 実行後の残り ${after:.2f}"
        )
    return after


def format_summary(s: Summary) -> str:
    lines = ["実験ID別の費用:"]
    for exp, usd in s.by_exp().items():
        lines.append(f"  {exp:<32} ${usd:>9.2f}")
    if len(lines) == 1:
        lines.append("  (記録なし)")
    lines.append("")
    lines.append(f"総予算           ${s.budget_usd:>9.2f}")
    lines.append(f"発生済み (累計)  ${s.spent:>9.2f}")
    lines.append(f"稼働中の残り見込み ${s.committed:>7.2f}")
    lines.append(f"残予算 (見込み控除後) ${s.remaining:>5.2f}")
    act = s.active()
    if act:
        lines.append("")
        lines.append("未破棄のインスタンス:")
        for i in act:
            state = "stopped" if i.stopped else "running?"
            lines.append(
                f"  #{i.instance_id} exp={i.exp_id} {state} ${i.dph_total:.3f}/h max={i.max_hours:g}h 現在=${i.cost:.2f}"
            )
    return "\n".join(lines)


# ---- 外部データからの取り込み ----


def parse_vast_time(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def snapshot_records(
    instances: list[dict[str, Any]], known: dict[int, str], now_ts: float
) -> list[tuple[str, dict[str, Any]]]:
    """`show instances --raw` から cost(snapshot) レコードを作る。"""
    from tools.vast.labels import parse_label

    recs: list[tuple[str, dict[str, Any]]] = []
    for inst in instances:
        iid = int(inst["id"])
        lab = parse_label(inst.get("label"))
        exp = known.get(iid) or (lab.exp_id if lab else None)
        if exp is None:
            continue  # このツール以外で作ったインスタンスは台帳に入れない
        start = parse_vast_time(inst.get("start_date"))
        if start is None:
            continue
        elapsed_h = max(0.0, (now_ts - start) / 3600.0)
        dph = float(inst.get("dph_total") or 0.0)
        recs.append(
            (
                "cost",
                {
                    "instance_id": iid,
                    "exp_id": exp,
                    "source": "snapshot",
                    "usd": round(dph * elapsed_h, 4),
                    "dph_total": dph,
                    "elapsed_h": round(elapsed_h, 3),
                    "status": str(inst.get("actual_status") or ""),
                },
            )
        )
    return recs


def invoice_totals(charges: list[dict[str, Any]]) -> dict[int, float]:
    """請求明細 (show invoices / show invoices-v1 --charges) をインスタンス別に合算。

    形式の揺れに備えて instance_id / source("instance-1234") / metadata.instance_id を順に見る。
    """
    totals: dict[int, float] = {}
    for c in charges:
        iid = _charge_instance_id(c)
        if iid is None:
            continue
        try:
            amt = abs(float(c.get("amount", 0.0)))
        except (TypeError, ValueError):
            continue
        totals[iid] = totals.get(iid, 0.0) + amt
    return totals


def _charge_instance_id(c: dict[str, Any]) -> int | None:
    for k in ("instance_id", "contract_id"):
        if c.get(k) is not None:
            try:
                return int(c[k])
            except (TypeError, ValueError):
                pass
    src = str(c.get("source") or "")
    if "-" in src:
        kind, _, num = src.partition("-")
        if kind.lower() in ("instance", "volume") and num.isdigit():
            return int(num)
    md = c.get("metadata") or {}
    if isinstance(md, dict) and md.get("instance_id") is not None:
        try:
            return int(md["instance_id"])
        except (TypeError, ValueError):
            pass
    return None


def invoice_records(
    totals: dict[int, float], known: dict[int, str]
) -> list[tuple[str, dict[str, Any]]]:
    return [
        (
            "cost",
            {"instance_id": iid, "exp_id": known[iid], "source": "invoice", "usd": round(usd, 4)},
        )
        for iid, usd in sorted(totals.items())
        if iid in known
    ]
