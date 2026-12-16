"""Every adapter follows the shared interface (``Source`` + ``start=`` + ``reports``)."""

from __future__ import annotations

import inspect

import pytest

from hojo_jp.data import sources

ADAPTERS = [
    sources.GolSource,
    sources.MoeSpeechSource,
    sources.MoeSpeechPlusZipSource,
    sources.JvsSource,
    sources.JsutSource,
    sources.EmiliaSource,
    sources.TarTsvSource,
    sources.ParquetSource,
]


@pytest.mark.parametrize("cls", ADAPTERS, ids=lambda c: c.__name__)
def test_adapter_signature(cls: type) -> None:
    params = inspect.signature(cls.iter_utterances).parameters
    for name in ("shard", "limit", "start"):
        assert name in params, f"{cls.__name__}.iter_utterances lacks {name}"
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert callable(cls.list_shards)
