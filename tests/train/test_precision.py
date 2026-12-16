from __future__ import annotations

import pytest
import torch

from hojo_jp.train.config import PrecisionConfig
from hojo_jp.train.dummy import DummyTtsModel
from hojo_jp.train.precision import (
    apply_param_dtypes,
    low_precision_trainable,
    make_policy,
)


def _bf16_model() -> DummyTtsModel:
    model = DummyTtsModel()
    model.lm.to(torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.wav_encoder.parameters():
        p.requires_grad_(False)
    model.wav_encoder.to(torch.bfloat16)
    return model


def test_fp32_master_upcasts_trainable_only() -> None:
    model = _bf16_model()
    report = apply_param_dtypes(model, PrecisionConfig(master_dtype="fp32"))
    assert all(p.dtype == torch.float32 for p in model.lm.parameters())
    # frozen weights keep their dtype (memory), they are never updated.
    assert all(p.dtype == torch.bfloat16 for p in model.wav_encoder.parameters())
    assert report["upcast_params"] > 0
    assert low_precision_trainable(model) == []


def test_keep_reports_low_precision_trainable() -> None:
    model = _bf16_model()
    apply_param_dtypes(model, PrecisionConfig(master_dtype="keep"))
    names = low_precision_trainable(model)
    assert names and all(n.startswith("lm.") for n in names)


def test_model_dtype_cast_all() -> None:
    model = _bf16_model()
    apply_param_dtypes(model, PrecisionConfig(model_dtype="fp32"))
    assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.mark.parametrize(
    ("mode", "dtype", "scaler"),
    [("fp32", None, False), ("bf16", torch.bfloat16, False), ("fp16", torch.float16, True)],
)
def test_policy_cpu(mode: str, dtype: torch.dtype | None, scaler: bool) -> None:
    policy = make_policy(PrecisionConfig(mode=mode), torch.device("cpu"))
    assert policy.autocast_dtype == dtype
    assert policy.make_scaler().is_enabled() is scaler
    lin = torch.nn.Linear(3, 3)
    with policy.autocast():
        out = lin(torch.randn(2, 3))
    assert out.dtype == (dtype or torch.float32)
