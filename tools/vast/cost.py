"""費用見積もり。Vast の料金は (GPU 時間単価) + (ストレージ $/GB/月) + (転送 $/GB)。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

HOURS_PER_MONTH = 30.0 * 24.0


@dataclass(frozen=True)
class Prices:
    gpu_dph: float  # 計算部分の $/h (ストレージを含まない dph_base)
    storage_gb_month: float  # $/GB/月
    inet_down_gb: float = 0.0  # インスタンスへの受信 $/GB
    inet_up_gb: float = 0.0  # インスタンスからの送信 $/GB


@dataclass(frozen=True)
class Usage:
    hours: float
    disk_gb: float
    download_gb: float = 0.0
    upload_gb: float = 0.0
    stopped_hours: float = 0.0  # 停止中もストレージは課金される


@dataclass(frozen=True)
class Estimate:
    compute: float
    storage: float
    transfer: float
    total: float
    total_with_margin: float
    hourly_running: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def storage_per_hour(prices: Prices, disk_gb: float) -> float:
    return prices.storage_gb_month * disk_gb / HOURS_PER_MONTH


def estimate(prices: Prices, usage: Usage, safety_factor: float = 1.0) -> Estimate:
    if usage.hours < 0 or usage.disk_gb < 0:
        raise ValueError("時間とディスクは 0 以上")
    st_h = storage_per_hour(prices, usage.disk_gb)
    compute = prices.gpu_dph * usage.hours
    storage = st_h * (usage.hours + usage.stopped_hours)
    transfer = prices.inet_down_gb * usage.download_gb + prices.inet_up_gb * usage.upload_gb
    total = compute + storage + transfer
    return Estimate(
        compute=compute,
        storage=storage,
        transfer=transfer,
        total=total,
        total_with_margin=total * safety_factor,
        hourly_running=prices.gpu_dph + st_h,
    )


def accrued_cost(dph_total: float, elapsed_hours: float) -> float:
    """実行中インスタンスの発生済み概算 (dph_total はストレージ込みの $/h)。"""
    return max(0.0, dph_total) * max(0.0, elapsed_hours)
