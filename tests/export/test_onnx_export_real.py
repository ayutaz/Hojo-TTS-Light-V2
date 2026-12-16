"""Re-export the published torch weights to ONNX and compare with the published graphs.

Findings this test pins down (torch 2.7.1, the producer of the published graphs):
- The rebuilt graphs have the same inputs / outputs / opset, and even the same nodes and
  initializer names as the published ones.
- DiT: identical, including weights (the torch DiT is fp32).
- Qwen prefill / decode: the published graphs were exported from fp32 master weights,
  while the published torch LM is bf16. Rebuilding from the bf16 torch weights therefore
  differs only in the LM initializer values; outputs agree within bf16 rounding.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")
if not hasattr(onnx, "load"):  # repository-root onnx/ namespace dir shadowing PyPI onnx
    pytest.skip("PyPI onnx package is not installed", allow_module_level=True)

from hojo_jp.export import onnx_export, verify  # noqa: E402

pytestmark = pytest.mark.slow

GRAPHS = (
    "hojo_qwen_prefill",
    "hojo_qwen_decode_256",
    "hojo_qwen_decode_512",
    "hojo_qwen_decode_1024",
    "hojo_dit_frame_cached_1",
)


@pytest.fixture(scope="module")
def exported(cpu_model: Any, tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Path]]:
    import shutil

    out = tmp_path_factory.mktemp("onnx_export")
    paths = onnx_export.export_onnx_graphs(cpu_model, out)
    yield paths
    shutil.rmtree(out, ignore_errors=True)


@pytest.fixture(scope="module")
def feeds(cpu_model: Any, snapshot_dir: Path) -> dict[str, dict[str, Any]]:
    return verify.make_reference_feeds(cpu_model, snapshot_dir / "onnx", seed=0)


def test_exports_all_graphs_and_metadata(exported: dict[str, Path], snapshot_dir: Path) -> None:
    assert set(exported) == set(GRAPHS)
    for name in GRAPHS:
        assert exported[name].name == f"{name}.onnx"
        ref_json = snapshot_dir / "onnx" / f"{name}.json"
        if ref_json.is_file():
            new_json = exported[name].with_suffix(".json")
            assert json.loads(new_json.read_text()) == json.loads(ref_json.read_text())


@pytest.mark.parametrize("name", GRAPHS)
def test_io_signature_matches_published(
    exported: dict[str, Path], snapshot_dir: Path, name: str
) -> None:
    new = verify.io_signature(exported[name])
    ref = verify.io_signature(snapshot_dir / "onnx" / f"{name}.onnx")
    assert new == ref
    assert new["opset"] == {"": 17}


@pytest.mark.parametrize("name", GRAPHS)
def test_graph_structure_matches_published(
    exported: dict[str, Path], snapshot_dir: Path, name: str
) -> None:
    diff = verify.compare_graph_structure(exported[name], snapshot_dir / "onnx" / f"{name}.onnx")
    assert diff.structure_equal
    assert diff.initializer_names_equal
    if name.startswith("hojo_dit"):
        assert diff.differing_initializers == []
    else:
        # Only LM weights differ (bf16 torch package vs fp32 masters in the published ONNX).
        assert all(not n.startswith("vae_input_norm") for n in diff.differing_initializers)


@pytest.mark.parametrize("name", GRAPHS)
def test_outputs_match_torch_wrapper(
    exported: dict[str, Path], cpu_model: Any, feeds: dict[str, dict[str, Any]], name: str
) -> None:
    ours = verify.run_onnx(exported[name], feeds[name])
    ref = verify.run_torch_wrapper(cpu_model, name, feeds[name])
    for got, want in zip(ours, ref, strict=True):
        err = verify.error_stats(got, want)
        assert err.max_abs <= 1e-4 * max(1.0, err.ref_max_abs), (name, err)


@pytest.mark.parametrize("name", GRAPHS)
def test_published_weights_in_rebuilt_graph_reproduce_published_outputs(
    exported: dict[str, Path], snapshot_dir: Path, feeds: dict[str, dict[str, Any]], name: str
) -> None:
    ref_path = snapshot_dir / "onnx" / f"{name}.onnx"
    transplanted = verify.transplant_initializers(exported[name], ref_path)
    got = verify.run_onnx(transplanted, feeds[name])
    want = verify.run_onnx(ref_path, feeds[name])
    for a, b in zip(got, want, strict=True):
        assert verify.error_stats(a, b).max_abs <= 1e-6


@pytest.mark.parametrize("name", GRAPHS)
def test_outputs_close_to_published(
    exported: dict[str, Path], snapshot_dir: Path, feeds: dict[str, dict[str, Any]], name: str
) -> None:
    got = verify.run_onnx(exported[name], feeds[name])
    want = verify.run_onnx(snapshot_dir / "onnx" / f"{name}.onnx", feeds[name])
    for a, b in zip(got, want, strict=True):
        err = verify.error_stats(a, b)
        if name.startswith("hojo_dit"):
            assert err.max_abs == 0.0, err
        else:
            assert err.cosine >= 0.999, (name, err)
            assert err.max_abs <= 0.1 * err.ref_max_abs, (name, err)
