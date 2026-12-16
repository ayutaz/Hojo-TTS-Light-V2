"""Audio preprocessing pipeline for Japanese TTS data (see docs/datasets/pipeline.md).

Stages (each can be switched off in the config): resample -> trim -> loudness -> length ->
text -> quality -> asr -> features. Outputs are written shard by shard in a layout
compatible with CuteTTS-jp ``shard-v1`` latent / speaker caches.
"""

from hojo_jp.data.pipeline.types import Decision, Item, RawUtteranceLike, Stage

__all__ = ["Decision", "Item", "RawUtteranceLike", "Stage"]
