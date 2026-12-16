"""Fixtures for hojo_jp.text tests.

render / kana / JSON tests use the Analysis fixtures in ``fixtures/`` and never need
pymecari. Tests that call Mecari use the ``mecari`` fixture, which skips when pymecari
cannot be imported (CI, Windows) or when the model is not already cached: tests never
download a model (``PYMECARI_OFFLINE=1``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hojo_jp.text import Analysis

os.environ.setdefault("PYMECARI_OFFLINE", "1")

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def handmade_dicts() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = json.loads(
        (FIXTURES / "handmade.json").read_text(encoding="utf-8")
    )
    return data


@pytest.fixture(scope="session")
def handmade(handmade_dicts: dict[str, dict[str, Any]]) -> dict[str, Analysis]:
    return {k: Analysis.from_dict(v) for k, v in handmade_dicts.items()}


@pytest.fixture(scope="session")
def mecari() -> Iterator[Any]:
    """A MecariFrontend, or skip when pymecari or the cached model is not available."""
    pymecari = pytest.importorskip("pymecari")
    from hojo_jp.text.mecari import MecariFrontend

    if not pymecari.models.is_cached("prons_pitch"):
        pytest.skip("Mecari model prons_pitch is not cached (set PYMECARI_CACHE_DIR)")
    try:
        frontend = MecariFrontend(readings=pymecari.models.is_cached("readings"))
    except pymecari.PymecariError as exc:  # native library missing etc.
        pytest.skip(f"pymecari is not usable: {exc}")
    yield frontend
    frontend.close()
