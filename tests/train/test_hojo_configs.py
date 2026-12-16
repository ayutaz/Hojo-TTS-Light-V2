"""The J1 configs parse and freeze the codecs under the names the model really uses."""

from __future__ import annotations

from pathlib import Path

import pytest

from hojo_jp.train.config import load_config
from hojo_jp.train.params import match_any

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name", ["j1_smoke.yaml", "j1_base.yaml", "j1_prod.yaml", "j1_prod_k10.yaml"]
)
def test_j1_config_parses(name: str) -> None:
    cfg = load_config(REPO / "configs" / "train" / name, ["data.kwargs.data_dir=/x"])
    assert cfg.model.target == "hojo_jp.train.model_builder:build_online_tts_model"
    assert cfg.loss.target == "hojo_jp.train.losses:FlowMatchingStopLoss"
    assert cfg.data.kwargs["data_dir"] == "/x"
    assert cfg.precision.master_dtype == "fp32"
    assert (cfg.scheduler.warmup_steps or 0) >= 100
    assert cfg.model.kwargs["tokenizer_extension"] == cfg.data.kwargs["tokenizer_extension"]
    frozen = [r for r in cfg.params.rules if r.trainable is False]
    patterns = [p for r in frozen for p in r.match]
    # The VAE appears as lm.wav_encoder.* in named_parameters (shared with the LM wrapper).
    for name_ in ("lm.wav_encoder.encoder.x", "speaker_encoder.y", "audio_head.weight"):
        assert match_any(name_, patterns), name_
    assert not match_any("lm.model.layers.0.mlp.weight", patterns)
    assert not match_any("audio_diffusion_head.x", patterns)
