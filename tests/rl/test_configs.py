"""configs/rl/*.yaml parse with the strict trainer schema and match the code's options."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from torch import nn

from hojo_jp.rl.data import build_prompt_data
from hojo_jp.rl.loss import StopAwareGrowLoss
from hojo_jp.rl.rewards import RewardConfig
from hojo_jp.rl.rollout import RolloutConfig
from hojo_jp.train.config import load_config
from hojo_jp.train.model_builder import build_online_tts_model

REPO = Path(__file__).resolve().parents[2]
CONFIGS = sorted((REPO / "configs" / "rl").glob("*.yaml"))


def test_configs_exist() -> None:
    names = {p.name for p in CONFIGS}
    assert {"j1_grow.yaml", "smoke.yaml"} <= names


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_is_consistent(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.model.target == "hojo_jp.rl.model:build_policy_model"
    assert cfg.loss.target == "hojo_jp.rl.loss:StopAwareGrowLoss"
    assert cfg.data.target == "hojo_jp.rl.data:build_prompt_data"

    kw = dict(cfg.loss.kwargs)
    rollout = RolloutConfig.from_mapping(kw.get("rollout"))
    RewardConfig.from_mapping(kw.get("reward"))
    loss_params = set(inspect.signature(StopAwareGrowLoss.__init__).parameters)
    assert set(kw) <= loss_params, set(kw) - loss_params
    # constructs without loading any model (the ASR is lazy)
    StopAwareGrowLoss(reference_model=nn.Linear(1, 1), **kw)

    data_params = set(inspect.signature(build_prompt_data).parameters)
    assert set(cfg.data.kwargs) <= data_params, set(cfg.data.kwargs) - data_params
    model_params = set(inspect.signature(build_online_tts_model).parameters) | {"init"}
    assert set(cfg.model.kwargs) <= model_params, set(cfg.model.kwargs) - model_params

    # model and data must resolve the same package / tokenizer
    for key in ("hf_dir", "tokenizer_extension", "init_strategy", "max_seq_len"):
        assert cfg.model.kwargs.get(key) == cfg.data.kwargs.get(key), key
    # the reward ASR is not an evaluation model
    asr = kw["asr"]
    assert asr["model"] not in ("kotoba-whisper-v2.0", "large-v3", "whisper-large-v3")
    hooks = [h for h in cfg.eval.hooks if h.target.endswith("ReadingCerEvalHook")]
    assert hooks, "keep the in-training reading CER evaluation"
    assert hooks[0].kwargs["asr"]["model"] != asr["model"]
    assert rollout.stop_threshold == hooks[0].kwargs.get("stop_threshold", 0.3)
    # text embeddings frozen (LR too small to move unused rows; see docs/training/rl.md)
    frozen = [r for r in cfg.params.rules if r.trainable is False]
    assert any("lm.model.embed_tokens.*" in r.match for r in frozen)
