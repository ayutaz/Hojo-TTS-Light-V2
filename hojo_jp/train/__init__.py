"""Model-agnostic training loop for the Japanese continual training of Hojo-TTS-Light V2.

Entry point: ``python -m hojo_jp.train --config configs/train/<name>.yaml``.
See ``docs/training/trainer.md``.
"""

from hojo_jp.train.config import TrainConfig, load_config
from hojo_jp.train.hooks import EvalContext, EvalHook
from hojo_jp.train.loss import LossModule

__all__ = ["EvalContext", "EvalHook", "LossModule", "TrainConfig", "load_config"]
