from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from hojo_jp.train.cli import main

from .conftest import train_rows

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "train" / "dummy.yaml"


def test_cli_in_process(tmp_path: Path) -> None:
    out = tmp_path / "run"
    code = main(
        [
            "--config",
            str(CONFIG),
            "--override",
            f"run.output_dir={out}",
            "run.max_steps=3",
            "run.log_every=1",
            "device=cpu",
            "log.tensorboard=false",
        ]
    )
    assert code == 0
    assert len(train_rows(out / "metrics.jsonl")) == 3
    assert (out / "config.yaml").is_file()
    assert list((out / "checkpoints").glob("step-*.pt"))


def test_module_entrypoint(tmp_path: Path) -> None:
    out = tmp_path / "run"
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hojo_jp.train",
            "--config",
            str(CONFIG),
            "--override",
            f"run.output_dir={out}",
            "run.max_steps=2",
            "run.log_every=1",
            "device=cpu",
            "log.tensorboard=false",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert len(train_rows(out / "metrics.jsonl")) == 2
