from __future__ import annotations

from pathlib import Path

import pytest

from hojo_jp.train.config import (
    TrainConfig,
    apply_overrides,
    config_from_dict,
    config_to_dict,
    load_config,
)

REPO = Path(__file__).resolve().parents[2]


def _minimal() -> dict[str, object]:
    return {
        "model": {"target": "a.b:c"},
        "loss": {"target": "a.b:d"},
        "data": {"target": "a.b:e"},
    }


def test_defaults_follow_paper_and_r020_policy() -> None:
    cfg = config_from_dict(_minimal())
    assert cfg.optim.lr == pytest.approx(5e-5)
    assert tuple(cfg.optim.betas) == (0.9, 0.95)
    assert cfg.optim.weight_decay == pytest.approx(0.01)
    assert cfg.optim.grad_clip == pytest.approx(1.0)
    assert cfg.scheduler.warmup_ratio == pytest.approx(0.01)
    # R-020: trainable weights are promoted to fp32 master weights by default.
    assert cfg.precision.master_dtype == "fp32"
    assert cfg.precision.mode == "bf16"
    assert cfg.update_guard.action == "stop"
    assert cfg.device == "auto"


def test_unknown_key_is_rejected() -> None:
    raw = _minimal()
    raw["optim"] = {"lrr": 1.0}
    with pytest.raises(ValueError, match="lrr"):
        config_from_dict(raw)


def test_invalid_enum_is_rejected() -> None:
    raw = _minimal()
    raw["precision"] = {"mode": "int4"}
    with pytest.raises(ValueError, match="mode"):
        config_from_dict(raw)


def test_overrides_parse_yaml_values() -> None:
    raw = apply_overrides(
        _minimal(),
        ["optim.lr=1e-3", "run.max_steps=7", "optim.betas=[0.8,0.9]", "log.wandb=true"],
    )
    cfg = config_from_dict(raw)
    assert cfg.optim.lr == pytest.approx(1e-3)
    assert cfg.run.max_steps == 7
    assert tuple(cfg.optim.betas) == (0.8, 0.9)
    assert cfg.log.wandb is True


def test_override_without_equals_is_error() -> None:
    with pytest.raises(ValueError):
        apply_overrides(_minimal(), ["optim.lr"])


def test_roundtrip_to_dict() -> None:
    cfg = config_from_dict(_minimal())
    again = config_from_dict(config_to_dict(cfg))
    assert again == cfg


def test_param_rules_parse() -> None:
    raw = _minimal()
    raw["params"] = {
        "default_trainable": False,
        "rules": [
            {"match": ["lm.*"], "trainable": True},
            {"match": ["lm.model.embed_tokens.weight"], "rows": [10, None], "lr_scale": 10.0},
        ],
    }
    cfg = config_from_dict(raw)
    assert cfg.params.rules[1].rows == [10, None]


def test_rows_rule_cannot_set_trainable() -> None:
    raw = _minimal()
    raw["params"] = {"rules": [{"match": ["x"], "rows": [0, 2], "trainable": True}]}
    with pytest.raises(ValueError, match="rows"):
        config_from_dict(raw)


@pytest.mark.parametrize("name", ["dummy.yaml", "hojo_j0.template.yaml"])
def test_shipped_configs_parse(name: str) -> None:
    cfg = load_config(REPO / "configs" / "train" / name)
    assert isinstance(cfg, TrainConfig)
