from __future__ import annotations

import json

import pytest
from conftest import NOW, instance_raw

from tools.vast.ledger import (
    BudgetExceeded,
    Ledger,
    check_budget,
    invoice_records,
    invoice_totals,
    snapshot_records,
    summarize,
)


def _create(iid, exp, dph=0.5, max_h=4.0, est=2.3):
    return {
        "event": "create",
        "instance_id": iid,
        "exp_id": exp,
        "dph_total": dph,
        "max_hours": max_h,
        "estimate_usd": est,
        "ts": "2026-12-01T00:00:00+00:00",
    }


def test_per_experiment_totals_and_remaining():
    rows = [
        _create(1, "expA"),
        {"event": "cost", "instance_id": 1, "source": "snapshot", "usd": 1.0},
        {"event": "cost", "instance_id": 1, "source": "snapshot", "usd": 1.5},
        {"event": "destroy", "instance_id": 1},
        _create(2, "expB", dph=1.0, max_h=10.0, est=11.5),
        {"event": "cost", "instance_id": 2, "source": "snapshot", "usd": 3.0},
        {"event": "manual", "exp_id": "expA", "usd": 0.25},
    ]
    s = summarize(rows, 500.0)
    assert s.by_exp() == {"expA": pytest.approx(1.75), "expB": pytest.approx(3.0)}
    assert s.spent == pytest.approx(4.75)
    # expB はまだ動いている: 見込み max(1.0*10, 11.5) - 3.0 = 8.5
    assert s.committed == pytest.approx(8.5)
    assert s.remaining == pytest.approx(500 - 4.75 - 8.5)


def test_invoice_and_snapshot_take_the_larger():
    rows = [
        _create(1, "e"),
        {"event": "cost", "instance_id": 1, "source": "snapshot", "usd": 2.0},
        {"event": "cost", "instance_id": 1, "source": "invoice", "usd": 2.4},
        {"event": "destroy", "instance_id": 1},
    ]
    assert summarize(rows, 500).spent == pytest.approx(2.4)
    rows[2]["usd"] = 1.0  # 請求の取りこぼしがあっても概算を下回らない
    assert summarize(rows, 500).spent == pytest.approx(2.0)


def test_extend_increases_commitment():
    rows = [
        _create(1, "e", dph=1.0, max_h=2.0, est=0.0),
        {"event": "extend", "instance_id": 1, "max_hours": 5.0},
    ]
    assert summarize(rows, 500).committed == pytest.approx(5.0)


def test_check_budget_guard():
    s = summarize(
        [
            _create(1, "e", dph=1.0, max_h=100.0, est=0.0),
            {"event": "cost", "instance_id": 1, "source": "snapshot", "usd": 400},
        ],
        500,
    )
    # 発生済み 400 + 残り見込み 0 (100h*1=100 - 400 < 0)
    assert s.remaining == pytest.approx(100.0)
    assert check_budget(s, 50.0, reserve_usd=10.0) == pytest.approx(50.0)
    with pytest.raises(BudgetExceeded):
        check_budget(s, 95.0, reserve_usd=10.0)


def test_ledger_append_roundtrip_and_rejects_secret_keys(tmp_path):
    led = Ledger(tmp_path / "costs" / "ledger.jsonl")
    led.append("manual", exp_id="x", usd=1.0, note="volume")
    rows = led.read()
    assert rows[0]["event"] == "manual" and rows[0]["v"] == 1
    with pytest.raises(ValueError):
        led.append("manual", exp_id="x", usd=1.0, api_key="abc")
    with pytest.raises(ValueError):
        led.append("manual", exp_id="x", usd=1.0, hf_token="abc")
    # 値に紛れた秘密は伏せ字になる
    led.append("manual", exp_id="x", usd=0.0, note="oops hf_" + "a" * 30)
    text = led.path.read_text()
    assert "hf_" + "a" * 30 not in text and "REDACTED" in text
    assert len(led.read()) == 2


def test_snapshot_records_only_known_or_hojo_labels():
    insts = [
        instance_raw(500),
        instance_raw(600, label="cadex-run-1"),
        instance_raw(700, label=None),
    ]
    recs = snapshot_records(insts, known={}, now_ts=NOW)
    assert [r[1]["instance_id"] for r in recs] == [500]
    assert recs[0][1]["usd"] == pytest.approx(0.5)  # 1h x $0.5
    assert recs[0][1]["exp_id"] == "exp1"


def test_invoice_totals_parse_formats():
    charges = [
        {"type": "instance", "source": "instance-500", "amount": 1.25},
        {"type": "instance", "source": "instance-500", "amount": 0.75},
        {"instance_id": 600, "amount": -2.0},
        {"type": "instance", "source": "x", "metadata": {"instance_id": 700}, "amount": 0.5},
        {"type": "credit", "amount": 100},
    ]
    t = invoice_totals(charges)
    assert t == {500: pytest.approx(2.0), 600: pytest.approx(2.0), 700: pytest.approx(0.5)}
    recs = invoice_records(t, {500: "exp1"})
    assert recs == [
        ("cost", {"instance_id": 500, "exp_id": "exp1", "source": "invoice", "usd": 2.0})
    ]


def test_ledger_file_is_jsonl(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.append("create", **{k: v for k, v in _create(1, "e").items() if k not in ("event",)})
    for line in led.path.read_text().splitlines():
        json.loads(line)
