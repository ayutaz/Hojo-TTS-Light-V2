from __future__ import annotations

import pytest
from conftest import offer_raw

from tools.vast import config
from tools.vast.cost import Prices, Usage, estimate
from tools.vast.offers import (
    SearchSpec,
    build_public_query,
    build_query,
    filter_offers,
    format_table,
    parse_offer,
    sort_offers,
)


def _offers():
    return [
        parse_offer(
            offer_raw(
                id=1,
                dph_total=0.40,
                dph_base=0.38,
                dlperf=100,
                storage_cost=0.50,
                inet_down_cost=0.02,
                inet_down=800,
            )
        ),
        parse_offer(
            offer_raw(
                id=2,
                dph_total=0.50,
                dph_base=0.48,
                dlperf=200,
                storage_cost=0.10,
                inet_down_cost=0.0,
                inet_down=5000,
            )
        ),
        parse_offer(
            offer_raw(
                id=3,
                dph_total=0.30,
                dph_base=0.29,
                dlperf=45,
                storage_cost=0.20,
                inet_down_cost=0.05,
            )
        ),
    ]


def test_parse_offer_units():
    o = parse_offer(offer_raw())
    assert o.vram_gb == pytest.approx(24.0, abs=0.1)  # MB -> GB
    assert o.dlperf_per_dollar == pytest.approx(240.0)
    assert o.reliability == pytest.approx(0.995)


def test_parse_offer_without_dph_base():
    o = parse_offer(offer_raw(dph_base=None, dph_total=0.5, storage_total_cost=0.02))
    assert o.dph_base == pytest.approx(0.48)


@pytest.mark.parametrize(
    "key,expected",
    [
        ("price", [3, 1, 2]),
        ("dlperf_usd", [2, 1, 3]),  # 400, 250, 150
        ("dlperf", [2, 1, 3]),
        ("storage", [2, 3, 1]),
        ("transfer", [2, 1, 3]),
        ("down", [2, 3, 1]),  # 5000, 2000, 800 Mbps
    ],
)
def test_sort_offers(key, expected):
    assert [o.id for o in sort_offers(_offers(), key)] == expected


def test_sort_by_total_uses_usage():
    # 1000GB 受信すると転送料の差が効く: id3 は 0.05$/GB で最も高くなる
    u = Usage(hours=1, disk_gb=10, download_gb=1000)
    assert [o.id for o in sort_offers(_offers(), "total", u)] == [2, 1, 3]


def test_sort_rejects_unknown_key():
    with pytest.raises(ValueError):
        sort_offers(_offers(), "bogus")


def test_filter_offers_rechecks_conditions():
    spec = SearchSpec(
        gpu_names=["RTX 4090"],
        min_vram_gb=24,
        min_disk_gb=100,
        min_reliability=0.99,
        max_dph=0.45,
        min_cuda=12.8,
    )
    offers = _offers() + [
        parse_offer(offer_raw(id=4, gpu_name="RTX 3090")),
        parse_offer(offer_raw(id=5, dph_total=0.3, reliability2=0.9)),
        parse_offer(offer_raw(id=6, dph_total=0.3, cuda_max_good=12.2)),
    ]
    assert sorted(o.id for o in filter_offers(offers, spec)) == [1, 3]


def test_queries():
    spec = SearchSpec(
        gpu_names=config.vast_gpu_names(["4090", "h100"]), min_vram_gb=24, max_dph=1.0
    )
    q = build_query(spec)
    assert 'gpu_name in ["RTX 4090", "H100 PCIE"' in q and "dph_total<=1" in q
    pq = build_public_query(spec, storage_gb=80)
    assert pq["gpu_ram"] == {"gte": 24 * 1024}
    assert pq["rented"] == {"eq": False} and pq["allocated_storage"] == 80.0
    assert pq["verified"] == {"eq": True}


def test_gpu_alias():
    assert config.normalize_gpu("RTX 6000Ada") == "6000ada"
    assert config.normalize_gpu("A100") == "a100"
    with pytest.raises(ValueError):
        config.normalize_gpu("V100")


def test_estimate_breakdown():
    p = Prices(gpu_dph=0.5, storage_gb_month=0.3, inet_down_gb=0.01, inet_up_gb=0.02)
    e = estimate(
        p,
        Usage(hours=10, disk_gb=72, download_gb=100, upload_gb=50, stopped_hours=2),
        safety_factor=1.1,
    )
    assert e.compute == pytest.approx(5.0)
    assert e.storage == pytest.approx(0.3 * 72 / 720 * 12)
    assert e.transfer == pytest.approx(1.0 + 1.0)
    assert e.total_with_margin == pytest.approx(e.total * 1.1)


# ---------------------------------------------------------------- 回線速度


def test_parse_offer_reads_bandwidth():
    o = parse_offer(offer_raw(inet_down=1234.5, inet_up=678.9))
    assert o.inet_down == pytest.approx(1234.5) and o.inet_up == pytest.approx(678.9)
    o0 = parse_offer({k: v for k, v in offer_raw().items() if k not in ("inet_down", "inet_up")})
    assert o0.inet_down == 0.0 and o0.inet_up == 0.0


def test_public_query_bandwidth_conditions():
    spec = SearchSpec(gpu_names=["RTX 4090"], min_inet_down_mbps=1000, min_inet_up_mbps=500)
    pq = build_public_query(spec, storage_gb=80)
    assert pq["inet_down"] == {"gte": 1000} and pq["inet_up"] == {"gte": 500}
    assert "inet_down>=1000" in build_query(spec) and "inet_up>=500" in build_query(spec)
    pq0 = build_public_query(SearchSpec(gpu_names=["RTX 4090"]), storage_gb=80)
    assert "inet_down" not in pq0 and "inet_up" not in pq0


def test_filter_offers_rechecks_bandwidth():
    spec = SearchSpec(
        gpu_names=["RTX 4090"], min_cuda=None, min_inet_down_mbps=1000, min_inet_up_mbps=500
    )
    offers = [
        parse_offer(offer_raw(id=1, inet_down=2000, inet_up=900)),
        parse_offer(offer_raw(id=2, inet_down=999, inet_up=900)),
        parse_offer(offer_raw(id=3, inet_down=2000, inet_up=100)),
    ]
    assert [o.id for o in filter_offers(offers, spec)] == [1]


def test_format_table_shows_bandwidth_and_tb_price():
    o = parse_offer(offer_raw(id=7, inet_down=2345, inet_up=876, inet_down_cost=0.0125))
    head, row = format_table([o]).splitlines()
    # 既存の列の位置は変えず、末尾に足す
    assert head.split()[:12] == [
        "id", "gpu", "n", "VRAM", "$/h", "st$/GB/mo", "dn$/GB", "up$/GB", "DLPerf", "DLP/$", "rel", "loc",
    ]  # fmt: skip
    assert head.split()[-3:] == ["down", "up", "dn$/TB"]
    assert row.split()[-3:] == ["2345", "876", "12.50"]
    head_u = format_table([o], Usage(hours=1, disk_gb=10)).splitlines()[0]
    assert head_u.split()[-4:] == ["est$", "down", "up", "dn$/TB"]
