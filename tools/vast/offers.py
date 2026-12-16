"""`vastai search offers` の検索条件組み立て・結果の正規化・並べ替え。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tools.vast.cost import Estimate, Prices, Usage, estimate


@dataclass(frozen=True)
class SearchSpec:
    gpu_names: list[str]
    min_vram_gb: float = 0.0
    min_disk_gb: float = 0.0
    min_reliability: float = 0.98
    max_dph: float | None = None
    num_gpus: int = 1
    verified: bool = True
    min_cuda: float | None = None
    min_inet_down_mbps: float | None = None
    min_inet_up_mbps: float | None = None


def build_query(spec: SearchSpec) -> str:
    names = ", ".join(f'"{n}"' for n in spec.gpu_names)
    parts = [
        f"gpu_name in [{names}]",
        f"num_gpus={spec.num_gpus}",
        "rentable=true",
        f"reliability>={spec.min_reliability}",
    ]
    if spec.verified:
        parts.append("verified=true")
    if spec.min_vram_gb > 0:
        parts.append(f"gpu_ram>={spec.min_vram_gb:g}")
    if spec.min_disk_gb > 0:
        parts.append(f"disk_space>={spec.min_disk_gb:g}")
    if spec.max_dph is not None:
        parts.append(f"dph_total<={spec.max_dph:g}")
    if spec.min_cuda is not None:
        parts.append(f"cuda_vers>={spec.min_cuda:g}")
    if spec.min_inet_down_mbps is not None:
        parts.append(f"inet_down>={spec.min_inet_down_mbps:g}")
    if spec.min_inet_up_mbps is not None:
        parts.append(f"inet_up>={spec.min_inet_up_mbps:g}")
    return " ".join(parts)


def build_public_query(
    spec: SearchSpec, storage_gb: float, limit: int = 64, order: str = "dph_total"
) -> dict[str, Any]:
    """公開 API (認証不要) `GET /api/v0/bundles/?q=<JSON>` 用の検索条件。gpu_ram は MB。"""
    q: dict[str, Any] = {
        "gpu_name": {"in": list(spec.gpu_names)},
        "num_gpus": {"eq": spec.num_gpus},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "external": {"eq": False},
        "reliability2": {"gte": spec.min_reliability},
        "type": "on-demand",
        "order": [[order, "asc"]],
        "limit": int(limit),
        "allocated_storage": float(storage_gb),
    }
    if spec.verified:
        q["verified"] = {"eq": True}
    if spec.min_vram_gb > 0:
        q["gpu_ram"] = {"gte": spec.min_vram_gb * 1024}
    if spec.min_disk_gb > 0:
        q["disk_space"] = {"gte": spec.min_disk_gb}
    if spec.max_dph is not None:
        q["dph_total"] = {"lte": spec.max_dph}
    if spec.min_cuda is not None:
        q["cuda_max_good"] = {"gte": spec.min_cuda}
    if spec.min_inet_down_mbps is not None:
        q["inet_down"] = {"gte": spec.min_inet_down_mbps}
    if spec.min_inet_up_mbps is not None:
        q["inet_up"] = {"gte": spec.min_inet_up_mbps}
    return q


@dataclass(frozen=True)
class Offer:
    id: int
    gpu_name: str
    num_gpus: int
    vram_gb: float
    dph_total: float
    dph_base: float
    storage_gb_month: float
    inet_down_gb: float
    inet_up_gb: float
    dlperf: float
    reliability: float
    disk_space_gb: float
    geolocation: str
    cuda: float
    machine_id: int | None
    inet_down: float = 0.0  # 回線速度 Mbps (公開 API の inet_down)
    inet_up: float = 0.0

    @property
    def prices(self) -> Prices:
        return Prices(self.dph_base, self.storage_gb_month, self.inet_down_gb, self.inet_up_gb)

    @property
    def dlperf_per_dollar(self) -> float:
        return self.dlperf / self.dph_total if self.dph_total > 0 else 0.0

    def estimate(self, usage: Usage, safety_factor: float = 1.0) -> Estimate:
        return estimate(self.prices, usage, safety_factor)


def _f(d: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        v = d.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return default


def parse_offer(raw: dict[str, Any], storage_gb: float | None = None) -> Offer:
    vram = _f(raw, "gpu_ram")
    vram_gb = vram / 1024.0 if vram > 512 else vram  # raw JSON は MB
    dph_total = _f(raw, "dph_total")
    dph_base = _f(raw, "dph_base", default=-1.0)
    if dph_base < 0:
        st_total = _f(raw, "storage_total_cost")
        dph_base = max(0.0, dph_total - st_total)
    return Offer(
        id=int(raw["id"]),
        gpu_name=str(raw.get("gpu_name", "?")),
        num_gpus=int(raw.get("num_gpus") or 1),
        vram_gb=round(vram_gb, 1),
        dph_total=dph_total,
        dph_base=dph_base,
        storage_gb_month=_f(raw, "storage_cost"),
        inet_down_gb=_f(raw, "inet_down_cost"),
        inet_up_gb=_f(raw, "inet_up_cost"),
        dlperf=_f(raw, "dlperf"),
        reliability=_f(raw, "reliability2", "reliability"),
        disk_space_gb=_f(raw, "disk_space"),
        geolocation=str(raw.get("geolocation") or ""),
        cuda=_f(raw, "cuda_max_good"),
        machine_id=raw.get("machine_id"),
        inet_down=_f(raw, "inet_down"),
        inet_up=_f(raw, "inet_up"),
    )


SORT_KEYS: dict[str, tuple[Callable[[Offer, Usage | None], float], bool]] = {
    # key -> (値の取り出し, 降順か)
    "price": (lambda o, u: o.dph_total, False),
    "dlperf_usd": (lambda o, u: o.dlperf_per_dollar, True),
    "dlperf": (lambda o, u: o.dlperf, True),
    "storage": (lambda o, u: o.storage_gb_month, False),
    "transfer": (lambda o, u: o.inet_down_gb + o.inet_up_gb, False),
    "reliability": (lambda o, u: o.reliability, True),
    "down": (lambda o, u: o.inet_down, True),
    "total": (lambda o, u: o.estimate(u).total if u else o.dph_total, False),
}


def filter_offers(offers: list[Offer], spec: SearchSpec) -> list[Offer]:
    """サーバ側検索に加えて手元でも条件を再確認する (クエリ解釈違いの保険)。"""
    out = []
    allowed = {n.lower() for n in spec.gpu_names}
    for o in offers:
        if allowed and o.gpu_name.lower() not in allowed:
            continue
        if o.vram_gb + 0.5 < spec.min_vram_gb:
            continue
        if o.disk_space_gb < spec.min_disk_gb:
            continue
        if o.reliability < spec.min_reliability:
            continue
        if spec.max_dph is not None and o.dph_total > spec.max_dph:
            continue
        if spec.min_cuda is not None and o.cuda + 1e-9 < spec.min_cuda:
            continue
        if spec.min_inet_down_mbps is not None and o.inet_down < spec.min_inet_down_mbps:
            continue
        if spec.min_inet_up_mbps is not None and o.inet_up < spec.min_inet_up_mbps:
            continue
        out.append(o)
    return out


def sort_offers(offers: list[Offer], key: str = "price", usage: Usage | None = None) -> list[Offer]:
    if key not in SORT_KEYS:
        raise ValueError(f"並べ替えキーが不正: {key} (選択肢: {', '.join(SORT_KEYS)})")
    getter, desc = SORT_KEYS[key]
    # 同点は $/h の安い順、次に id で安定させる
    return sorted(offers, key=lambda o: ((-1 if desc else 1) * getter(o, usage), o.dph_total, o.id))


def format_table(offers: list[Offer], usage: Usage | None = None) -> str:
    """既存の列の位置は変えず、回線速度 (down/up Mbps) と下りの転送単価 ($/TB, 1TB=1000GB) は末尾に足す。"""
    head = f"{'id':>10} {'gpu':<12} {'n':>2} {'VRAM':>5} {'$/h':>7} {'st$/GB/mo':>9} {'dn$/GB':>7} {'up$/GB':>7} {'DLPerf':>7} {'DLP/$':>7} {'rel':>6} {'loc':<14}"
    if usage:
        head += f" {'est$':>8}"
    head += f" {'down':>6} {'up':>6} {'dn$/TB':>7}"
    lines = [head]
    for o in offers:
        line = (
            f"{o.id:>10} {o.gpu_name[:12]:<12} {o.num_gpus:>2} {o.vram_gb:>5.0f} {o.dph_total:>7.3f} "
            f"{o.storage_gb_month:>9.3f} {o.inet_down_gb:>7.4f} {o.inet_up_gb:>7.4f} {o.dlperf:>7.1f} "
            f"{o.dlperf_per_dollar:>7.1f} {o.reliability:>6.3f} {o.geolocation[:14]:<14}"
        )
        if usage:
            line += f" {o.estimate(usage).total:>8.2f}"
        line += f" {o.inet_down:>6.0f} {o.inet_up:>6.0f} {o.inet_down_gb * 1000:>7.2f}"
        lines.append(line)
    return "\n".join(lines)
