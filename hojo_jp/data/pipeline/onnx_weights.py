"""Read the weight tensors of a small ONNX file without the ``onnx`` package.

The torch ports of DNSMOS (``dnsmos_torch``) and Silero VAD (``silero_torch``) take their
weights from the same ONNX files the onnxruntime path uses, so both paths share one
download and one sha256 check. ``onnx`` is not a dependency of the project (only
``onnxruntime`` is), so this module decodes the protobuf wire format directly. It reads
only what weight extraction needs:

* ``GraphProto.initializer`` tensors, keyed by their name;
* ``Constant`` nodes with a tensor ``value`` attribute, keyed by the node's output name;
* the same, recursively, inside graph attributes (``If`` / ``Loop`` branches).

Field numbers follow ``onnx/onnx.proto`` (IR version 3 and later). Tensors stored in
external data files are refused.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

__all__ = ["OnnxReadError", "load_onnx_tensors", "parse_onnx_tensors"]


class OnnxReadError(ValueError):
    """The bytes are not a model this reader understands."""


# TensorProto.DataType -> numpy dtype
_DTYPES: dict[int, np.dtype] = {
    1: np.dtype("<f4"),  # FLOAT
    2: np.dtype("u1"),  # UINT8
    3: np.dtype("i1"),  # INT8
    4: np.dtype("<u2"),  # UINT16
    5: np.dtype("<i2"),  # INT16
    6: np.dtype("<i4"),  # INT32
    7: np.dtype("<i8"),  # INT64
    9: np.dtype("?"),  # BOOL
    10: np.dtype("<f2"),  # FLOAT16
    11: np.dtype("<f8"),  # DOUBLE
    12: np.dtype("<u4"),  # UINT32
    13: np.dtype("<u8"),  # UINT64
}


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise OnnxReadError("truncated varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise OnnxReadError("varint too long")


def _fields(buf: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    """Yield ``(field number, wire type, value)``; value is an int (varint / fixed) or bytes."""
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
            yield field, wire, value
        elif wire == 1:
            yield field, wire, buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            length, pos = _varint(buf, pos)
            if pos + length > n:
                raise OnnxReadError("truncated length-delimited field")
            yield field, wire, buf[pos : pos + length]
            pos += length
        elif wire == 5:
            yield field, wire, buf[pos : pos + 4]
            pos += 4
        else:
            raise OnnxReadError(f"unsupported wire type {wire}")
    if pos != n:
        raise OnnxReadError("trailing bytes")


def _signed64(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _packed_varints(value: int | bytes) -> list[int]:
    if isinstance(value, int):
        return [_signed64(value)]
    out = []
    pos = 0
    while pos < len(value):
        v, pos = _varint(value, pos)
        out.append(_signed64(v))
    return out


def _tensor(buf: bytes) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw: bytes | None = None
    floats: list[bytes] = []
    doubles: list[bytes] = []
    int32s: list[int] = []
    int64s: list[int] = []
    for field, _wire, value in _fields(buf):
        if field == 1:
            dims.extend(_packed_varints(value))
        elif field == 2:
            assert isinstance(value, int)
            data_type = value
        elif field == 4:  # float_data (packed or not)
            assert isinstance(value, bytes)
            floats.append(value)
        elif field == 5:  # int32_data (also bool / int8 / uint8 / int16 / float16 bits)
            int32s.extend(_packed_varints(value))
        elif field == 7:
            int64s.extend(_packed_varints(value))
        elif field == 8:
            assert isinstance(value, bytes)
            name = value.decode("utf-8")
        elif field == 9:
            assert isinstance(value, bytes)
            raw = value
        elif field == 10:
            assert isinstance(value, bytes)
            doubles.append(value)
        elif field == 13:
            raise OnnxReadError(f"tensor {name!r}: external data is not supported")
        elif field == 14 and isinstance(value, int) and value == 1:
            raise OnnxReadError(f"tensor {name!r}: external data is not supported")
    if data_type not in _DTYPES:
        raise OnnxReadError(f"tensor {name!r}: unsupported data type {data_type}")
    dtype = _DTYPES[data_type]
    shape = tuple(dims)
    if raw is not None:
        arr = np.frombuffer(raw, dtype=dtype).copy()
    elif data_type == 1:
        arr = np.frombuffer(b"".join(floats), dtype="<f4").copy()
    elif data_type == 11:
        arr = np.frombuffer(b"".join(doubles), dtype="<f8").copy()
    elif data_type in (7,):
        arr = np.asarray(int64s, dtype=dtype)
    elif data_type == 10:
        arr = np.asarray(int32s, dtype="<u2").view("<f2")
    else:
        arr = np.asarray(int32s).astype(dtype)
    size = int(np.prod(shape)) if shape else 1
    if arr.size != size:
        raise OnnxReadError(f"tensor {name!r}: {arr.size} values for shape {shape}")
    return name, arr.reshape(shape)


def _attribute(buf: bytes) -> tuple[str, list[bytes], list[bytes]]:
    """(name, tensor payloads, graph payloads) of an AttributeProto."""
    name = ""
    tensors: list[bytes] = []
    graphs: list[bytes] = []
    for field, _wire, value in _fields(buf):
        if field == 1 and isinstance(value, bytes):
            name = value.decode("utf-8")
        elif field == 5 and isinstance(value, bytes):
            tensors.append(value)
        elif field == 6 and isinstance(value, bytes):
            graphs.append(value)
        elif field == 10 and isinstance(value, bytes):  # tensors (repeated)
            tensors.append(value)
        elif field == 11 and isinstance(value, bytes):  # graphs (repeated)
            graphs.append(value)
    return name, tensors, graphs


def _node(buf: bytes, out: dict[str, np.ndarray]) -> None:
    outputs: list[str] = []
    op_type = ""
    attrs: list[tuple[str, list[bytes], list[bytes]]] = []
    for field, _wire, value in _fields(buf):
        if not isinstance(value, bytes):
            continue
        if field == 2:
            outputs.append(value.decode("utf-8"))
        elif field == 4:
            op_type = value.decode("utf-8")
        elif field == 5:
            attrs.append(_attribute(value))
    for attr_name, tensors, graphs in attrs:
        if op_type == "Constant" and attr_name == "value" and tensors and outputs:
            out[outputs[0]] = _tensor(tensors[0])[1]
        for g in graphs:
            _graph(g, out)


def _graph(buf: bytes, out: dict[str, np.ndarray]) -> None:
    for field, _wire, value in _fields(buf):
        if not isinstance(value, bytes):
            continue
        if field == 1:
            _node(value, out)
        elif field == 5:
            name, arr = _tensor(value)
            out[name] = arr


def parse_onnx_tensors(data: bytes) -> dict[str, np.ndarray]:
    """All initializer and ``Constant`` tensors of a serialized ``ModelProto``."""
    out: dict[str, np.ndarray] = {}
    found_graph = False
    for field, _wire, value in _fields(data):
        if field == 7 and isinstance(value, bytes):
            _graph(value, out)
            found_graph = True
    if not found_graph:
        raise OnnxReadError("no graph in the model")
    return out


def load_onnx_tensors(path: str | Path) -> dict[str, np.ndarray]:
    """:func:`parse_onnx_tensors` of a file."""
    return parse_onnx_tensors(Path(path).read_bytes())
