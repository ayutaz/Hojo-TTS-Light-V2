from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.vast import config  # noqa: E402
from tools.vast.cli import Ctx  # noqa: E402
from tools.vast.ledger import Ledger  # noqa: E402
from tools.vast.runner import FakeRunner  # noqa: E402
from tools.vast.vastapi import VastCLI  # noqa: E402

NOW = 1_800_000_000.0


def offer_raw(**kw):
    base = {
        "id": 111,
        "gpu_name": "RTX 4090",
        "num_gpus": 1,
        "gpu_ram": 24564,
        "dph_total": 0.50,
        "dph_base": 0.48,
        "storage_cost": 0.30,
        "inet_down_cost": 0.01,
        "inet_up_cost": 0.02,
        "inet_down": 2000.0,
        "inet_up": 900.0,
        "dlperf": 120.0,
        "reliability2": 0.995,
        "disk_space": 200.0,
        "geolocation": "Japan, JP",
        "cuda_max_good": 12.8,
        "machine_id": 9,
        "rentable": True,
        "rented": False,
    }
    base.update(kw)
    return base


def instance_raw(iid=500, label="hojo-v2-exp1-max4h", **kw):
    base = {
        "id": iid,
        "label": label,
        "actual_status": "running",
        "gpu_name": "RTX 4090",
        "gpu_util": 90.0,
        "gpu_ram": 24564,
        "dph_total": 0.5,
        "start_date": NOW - 3600,
        "ssh_host": "ssh5.vast.ai",
        "ssh_port": 12345,
    }
    base.update(kw)
    return base


@pytest.fixture
def fake() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def ctx(tmp_path, fake) -> Ctx:
    s = config.Settings()
    s.ledger_path = tmp_path / "ledger.jsonl"
    s.state_dir = tmp_path / "state"
    s.vastai_bin = "vastai"
    s.budget_usd = 500.0
    s.reserve_usd = 10.0
    answers: list[str] = []
    c = Ctx(
        settings=s,
        runner=fake,
        vast=VastCLI(fake, "vastai"),
        ledger=Ledger(s.ledger_path),
        now=lambda: NOW,
        confirm=lambda prompt: answers.pop(0) if answers else "",
        is_tty=False,
    )
    c.answers = answers  # type: ignore[attr-defined]
    return c


def set_instance(fake: FakeRunner, inst: dict) -> None:
    fake.add(["show", "instance", str(inst["id"])], json.dumps(inst))


def set_instances(fake: FakeRunner, insts: list[dict]) -> None:
    fake.add(["show", "instances"], json.dumps(insts))


def set_offer(fake: FakeRunner, raw: dict) -> None:
    fake.http["bundles"] = {"offers": [raw]}
