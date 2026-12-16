"""Runtime settings (threads, device, CUDA memory) and the ONNX weight reader."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hojo_jp.data.pipeline import runtime
from hojo_jp.data.pipeline.onnx_weights import (
    OnnxReadError,
    load_onnx_tensors,
    parse_onnx_tensors,
)

MODEL_DIR = Path.home() / ".cache" / "hojo_jp" / "models"

# --- runtime --------------------------------------------------------------------


def test_cgroup_v2_quota(tmp_path: Path) -> None:
    (tmp_path / "cpu.max").write_text("3200000 100000\n")
    assert runtime._cgroup_cpu_limit(tmp_path) == 32.0
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert runtime._cgroup_cpu_limit(tmp_path) is None


def test_cgroup_v1_quota(tmp_path: Path) -> None:
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("1600000\n")
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert runtime._cgroup_cpu_limit(tmp_path) == 16.0
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert runtime._cgroup_cpu_limit(tmp_path) is None


def test_available_cpus_is_capped_by_quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runtime.os, "sched_getaffinity", lambda _pid: set(range(128)), raising=False
    )
    (tmp_path / "cpu.max").write_text("3200000 100000\n")
    assert runtime.available_cpus(tmp_path) == 32
    (tmp_path / "cpu.max").write_text("50000 100000\n")  # half a CPU -> still 1
    assert runtime.available_cpus(tmp_path) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert runtime.available_cpus(tmp_path) == 128


def test_threads_per_worker() -> None:
    assert runtime.threads_per_worker(1, cpus=32) == 32
    assert runtime.threads_per_worker(3, cpus=32) == 10
    assert runtime.threads_per_worker(64, cpus=32) == 1
    assert runtime.threads_per_worker(0, cpus=8) == 8


def test_configure_threads_sets_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    before = torch.get_num_threads()
    monkeypatch.setattr(runtime, "available_cpus", lambda *a, **k: 8)
    try:
        assert runtime.configure_threads("auto", num_workers=2) == 4
        assert torch.get_num_threads() == 4
        assert runtime.cpu_threads() == 4
        assert runtime.configure_threads(3) == 3
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
        monkeypatch.setattr(runtime, "_CPU_THREADS", None)
    assert runtime.cpu_threads(7) == 7


def test_resolve_device(monkeypatch: pytest.MonkeyPatch) -> None:
    assert runtime.resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.resolve_device("auto").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert runtime.resolve_device("auto").type == "cuda"
    with pytest.raises(ValueError):
        runtime.resolve_device("tpu")


def test_configure_cuda_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert runtime.configure_cuda_memory(None)["memory_fraction"] is None
    calls: list[float] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", calls.append)
    assert runtime.configure_cuda_memory(0.3)["memory_fraction"] == 0.3
    assert calls == [0.3]
    with pytest.raises(ValueError):
        runtime.configure_cuda_memory(1.5)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.configure_cuda_memory(0.3)["memory_fraction"] is None


# --- ONNX reader ------------------------------------------------------------------
# A tiny protobuf writer, enough to build ModelProto bytes without the onnx package.


def _varint(v: int) -> bytes:
    if v < 0:
        v += 1 << 64
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _ld(field: int, payload: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _vi(field: int, v: int) -> bytes:
    return _varint(field << 3) + _varint(v)


def _tensor(name: str, arr: np.ndarray, *, raw: bool = True) -> bytes:
    codes = {np.float32: 1, np.int64: 7, np.float64: 11, np.int32: 6}
    out = b"".join(_vi(1, d) for d in arr.shape) + _vi(2, codes[arr.dtype.type])
    if raw:
        out += _ld(9, arr.astype(arr.dtype.newbyteorder("<")).tobytes())
    elif arr.dtype == np.float32:
        out += _ld(4, struct.pack(f"<{arr.size}f", *arr.ravel().tolist()))
    elif arr.dtype == np.int64:
        out += _ld(7, b"".join(_varint(int(v)) for v in arr.ravel()))
    return out + _ld(8, name.encode())


def _constant_node(output: str, arr: np.ndarray, *, raw: bool = True) -> bytes:
    attr = _ld(1, b"value") + _ld(5, _tensor("", arr, raw=raw)) + _vi(20, 4)
    return _ld(2, output.encode()) + _ld(4, b"Constant") + _ld(5, attr)


def _if_node(then_graph: bytes) -> bytes:
    attr = _ld(1, b"then_branch") + _ld(6, then_graph) + _vi(20, 5)
    return _ld(1, b"cond") + _ld(2, b"y") + _ld(4, b"If") + _ld(5, attr)


def test_reader_finds_initializers_constants_and_subgraphs() -> None:
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    shape = np.array([-1, 900, 160], dtype=np.int64)
    sub = _ld(1, _constant_node("sub/w", np.full((4,), 2.5, np.float32), raw=False))
    graph = (
        _ld(1, _constant_node("c", np.array(7, dtype=np.int64), raw=False))
        + _ld(1, _if_node(sub))
        + _ld(2, b"g")
        + _ld(5, _tensor("w", w))
        + _ld(5, _tensor("shape", shape))
        + _ld(5, _tensor("d", np.array([1.5, -2.0], dtype=np.float64)))
    )
    model = _vi(1, 7) + _ld(7, graph)
    t = parse_onnx_tensors(model)
    assert set(t) == {"c", "sub/w", "w", "shape", "d"}
    np.testing.assert_array_equal(t["w"], w)
    assert t["w"].dtype == np.float32
    np.testing.assert_array_equal(t["shape"], shape)
    assert t["c"].shape == () and int(t["c"]) == 7
    np.testing.assert_array_equal(t["sub/w"], np.full((4,), 2.5, np.float32))
    np.testing.assert_array_equal(t["d"], [1.5, -2.0])


def test_reader_rejects_garbage() -> None:
    with pytest.raises(OnnxReadError):
        parse_onnx_tensors(_vi(1, 7))  # no graph
    with pytest.raises(OnnxReadError):
        parse_onnx_tensors(b"\x0a\xff")  # truncated


@pytest.mark.parametrize("name", ["dnsmos/sig_bak_ovr.onnx", "silero_vad.onnx"])
def test_reader_matches_onnx_package(name: str) -> None:
    onnx = pytest.importorskip("onnx")
    if not hasattr(onnx, "load"):
        # the repo's upstream onnx/ directory imports as a namespace package from the root
        pytest.skip("the onnx package is not installed")
    from onnx import numpy_helper

    path = MODEL_DIR / name
    if not path.is_file():
        pytest.skip(f"{path} not cached")
    ref: dict[str, Any] = {}

    def walk(g: Any) -> None:
        for i in g.initializer:
            ref[i.name] = numpy_helper.to_array(i)
        for n in g.node:
            for a in n.attribute:
                if n.op_type == "Constant" and a.name == "value":
                    ref[n.output[0]] = numpy_helper.to_array(a.t)
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)

    walk(onnx.load(str(path)).graph)
    got = load_onnx_tensors(path)
    assert set(got) == set(ref)
    for k, v in ref.items():
        assert got[k].dtype == v.dtype and got[k].shape == v.shape, k
        np.testing.assert_array_equal(got[k], v)
