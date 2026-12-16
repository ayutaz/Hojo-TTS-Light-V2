from __future__ import annotations

import pytest
import torch

from hojo_jp.train.config import ParamRule, ParamsConfig
from hojo_jp.train.dummy import DummyTtsModel
from hojo_jp.train.params import (
    RowLrScaler,
    apply_trainable,
    build_param_groups,
    match_name,
    resolve_params,
    set_eval_modules,
)

J0_RULES = [
    ParamRule(match=["lm.*", "vae_to_lm.*", "vae_input_norm.*"], trainable=True),
    ParamRule(match=["lm_speaker_linear.*", "stop_predictor.*"], trainable=True),
    ParamRule(match=["stop_predictor.*"], lr_scale=2.0),
    ParamRule(match=["re:.*norm.*\\.bias"], weight_decay=0.0),
]


def test_match_name_glob_and_regex() -> None:
    assert match_name("lm.model.layers.0.weight", "lm.*")
    assert not match_name("vae_to_lm.weight", "lm.*")
    assert match_name("lm.model.norm.bias", "re:.*norm\\.bias")
    assert not match_name("lm.model.norm.bias", "re:norm")  # fullmatch


def test_freeze_and_train_by_pattern() -> None:
    model = DummyTtsModel()
    cfg = ParamsConfig(default_trainable=False, rules=J0_RULES)
    assigned = resolve_params(model, cfg, base_weight_decay=0.01)
    apply_trainable(model, assigned)
    for name, p in model.named_parameters():
        frozen = name.startswith(("audio_diffusion_head.", "wav_encoder.", "speaker_encoder."))
        assert p.requires_grad is (not frozen), name
    by_name = {a.name: a for a in assigned}
    assert by_name["stop_predictor.weight"].lr_scale == 2.0
    assert by_name["lm.model.norm.bias"].weight_decay == 0.0
    assert by_name["lm.model.norm.weight"].weight_decay == pytest.approx(0.01)


def test_later_rule_overrides_earlier() -> None:
    model = DummyTtsModel()
    cfg = ParamsConfig(
        default_trainable=True,
        rules=[
            ParamRule(match=["lm.*"], trainable=False),
            ParamRule(match=["lm.model.norm.*"], trainable=True),
        ],
    )
    assigned = {a.name: a for a in resolve_params(model, cfg, base_weight_decay=0.0)}
    assert assigned["lm.model.layers.0.weight"].trainable is False
    assert assigned["lm.model.norm.weight"].trainable is True


def test_unmatched_rule_is_error() -> None:
    cfg = ParamsConfig(rules=[ParamRule(match=["does_not_exist.*"], trainable=True)])
    with pytest.raises(ValueError, match="does_not_exist"):
        resolve_params(DummyTtsModel(), cfg, base_weight_decay=0.0)


def test_param_groups_split_by_lr_and_decay() -> None:
    model = DummyTtsModel()
    assigned = resolve_params(
        model, ParamsConfig(default_trainable=False, rules=J0_RULES), base_weight_decay=0.01
    )
    apply_trainable(model, assigned)
    groups = build_param_groups(assigned, base_lr=1e-3)
    total = sum(len(g["params"]) for g in groups)
    assert total == sum(1 for p in model.parameters() if p.requires_grad)
    keyed = {(g["lr_scale"], g["weight_decay"]) for g in groups}
    assert (2.0, 0.01) in keyed and (1.0, 0.0) in keyed
    for g in groups:
        assert g["lr"] == pytest.approx(1e-3 * g["lr_scale"])


def test_no_trainable_params_is_error() -> None:
    model = DummyTtsModel()
    assigned = resolve_params(model, ParamsConfig(default_trainable=False), base_weight_decay=0.0)
    with pytest.raises(ValueError, match="trainable"):
        build_param_groups(assigned, base_lr=1e-3)


def _adamw_step(weight: torch.Tensor, grad: torch.Tensor, lr: float) -> torch.Tensor:
    p = torch.nn.Parameter(weight.clone())
    opt = torch.optim.AdamW([p], lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    for _ in range(3):
        p.grad = grad.clone()
        opt.step()
    return p.detach()


def test_row_lr_scale_matches_adamw_with_scaled_lr() -> None:
    torch.manual_seed(0)
    model = torch.nn.Embedding(6, 3)
    w0 = model.weight.detach().clone()
    grad = torch.randn(6, 3)
    cfg = ParamsConfig(
        rules=[
            ParamRule(match=["weight"], rows=[0, 4], lr_scale=0.0),
            ParamRule(match=["weight"], rows=[4, None], lr_scale=10.0),
        ]
    )
    assigned = resolve_params(model, cfg, base_weight_decay=0.1)
    apply_trainable(model, assigned)
    groups = build_param_groups(assigned, base_lr=1e-2)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    scaler = RowLrScaler.from_assignments(assigned)
    assert scaler is not None
    for _ in range(3):
        model.weight.grad = grad.clone()
        scaler.before_step()
        opt.step()
        scaler.after_step()
    # Old rows frozen, new rows behave exactly like AdamW with lr * 10.
    assert torch.equal(model.weight.detach()[:4], w0[:4])
    expected = _adamw_step(w0[4:], grad[4:], lr=1e-1)
    torch.testing.assert_close(model.weight.detach()[4:], expected, rtol=1e-5, atol=1e-6)


def test_eval_modules_kept_in_eval() -> None:
    model = DummyTtsModel(dropout=0.5)
    model.train()
    set_eval_modules(model, ["audio_diffusion_head"])
    assert model.audio_diffusion_head.training is False
    assert model.lm.training is True
