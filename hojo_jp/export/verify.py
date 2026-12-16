"""Compare rebuilt ONNX graphs with reference (published) graphs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hojo_jp.export import onnx_export
from hojo_jp.export._upstream import import_onnx

ModelSource = str | Path | bytes


@dataclass(frozen=True)
class GraphDiff:
    structure_equal: bool  # nodes, IO, opset ... everything except initializer values
    initializer_names_equal: bool
    differing_initializers: list[str]


@dataclass(frozen=True)
class ErrorStats:
    max_abs: float
    mean_abs: float
    ref_max_abs: float
    cosine: float


def _load(source: ModelSource | Any) -> Any:
    onnx = import_onnx()
    if isinstance(source, (str, Path)):
        return onnx.load(str(source))
    if isinstance(source, bytes):
        return onnx.load_from_string(source)
    return source


def io_signature(source: ModelSource) -> dict[str, Any]:
    """Opset, input / output names, element types and shapes.

    Exporter-generated symbolic dim names (``Addpresent_k_0_dim_0`` ...) are shown as
    ``"?"``; user-named dims (``seq``) and static sizes are kept.
    """
    model = _load(source)

    def describe(values: Any) -> list[list[Any]]:
        rows = []
        for value in values:
            tensor = value.type.tensor_type
            dims: list[Any] = []
            for dim in tensor.shape.dim:
                if dim.HasField("dim_value"):
                    dims.append(int(dim.dim_value))
                elif dim.dim_param == "seq":
                    dims.append("seq")
                else:
                    dims.append("?")
            rows.append([value.name, int(tensor.elem_type), dims])
        return rows

    return {
        "opset": {o.domain: int(o.version) for o in model.opset_import},
        "inputs": describe(model.graph.input),
        "outputs": describe(model.graph.output),
    }


def compare_graph_structure(new: ModelSource, ref: ModelSource) -> GraphDiff:
    onnx = import_onnx()
    from onnx import numpy_helper

    a, b = _load(new), _load(ref)

    def without_initializers(model: Any) -> bytes:
        graph = onnx.GraphProto()
        graph.CopyFrom(model.graph)
        del graph.initializer[:]
        header = [(o.domain, o.version) for o in model.opset_import]
        return repr(header).encode() + graph.SerializeToString()

    ia = {t.name: t for t in a.graph.initializer}
    ib = {t.name: t for t in b.graph.initializer}
    differing = [
        name
        for name in ia
        if name in ib
        and not np.array_equal(numpy_helper.to_array(ia[name]), numpy_helper.to_array(ib[name]))
    ]
    return GraphDiff(
        structure_equal=without_initializers(a) == without_initializers(b),
        initializer_names_equal=list(ia) == list(ib),
        differing_initializers=differing,
    )


def transplant_initializers(target: ModelSource, source: ModelSource) -> bytes:
    """``target``'s graph with ``source``'s initializer values (matched by name)."""
    onnx = import_onnx()
    from onnx import numpy_helper

    model = onnx.ModelProto()
    model.CopyFrom(_load(target))
    donor = {t.name: t for t in _load(source).graph.initializer}
    for init in model.graph.initializer:
        if init.name not in donor:
            raise KeyError(f"initializer {init.name} missing in source graph")
        if list(donor[init.name].dims) != list(init.dims):
            raise ValueError(f"initializer {init.name}: shape mismatch")
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(donor[init.name]), init.name))
    data: bytes = model.SerializeToString()
    return data


def run_onnx(source: ModelSource, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    import onnxruntime as ort

    model = str(source) if isinstance(source, Path) else source
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    outputs = session.run(None, {name: feeds[name] for name in names})
    return [np.asarray(o) for o in outputs]


def _wrapper_for(model: Any, name: str) -> torch.nn.Module:
    if name == onnx_export.PREFILL:
        return onnx_export.qwen_prefill(model)
    if name.startswith("hojo_qwen_decode_"):
        return onnx_export.qwen_decode(model, int(name.rsplit("_", 1)[1]))
    if name == onnx_export.DIT:
        return onnx_export.dit_frame(model)
    raise ValueError(f"no torch wrapper for {name}")


def input_names(model: Any, name: str) -> list[str]:
    layers = int(model.lm.model.config.num_hidden_layers)
    if name == onnx_export.PREFILL:
        return ["inputs_embeds"]
    if name.startswith("hojo_qwen_decode_"):
        return ["latent", "position", *onnx_export.kv_names("past", layers)]
    return list(onnx_export.DIT_INPUTS)


def run_torch_wrapper(model: Any, name: str, feeds: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    """The official torch wrapper (fp32, original RMSNorm modules) on the same feeds."""
    module = _wrapper_for(model, name).eval()
    args = [torch.from_numpy(np.ascontiguousarray(feeds[n])) for n in input_names(model, name)]
    with torch.no_grad():
        out = module(*args)
    outputs = out if isinstance(out, tuple) else (out,)
    return [o.detach().float().numpy() for o in outputs]


def error_stats(got: np.ndarray, want: np.ndarray) -> ErrorStats:
    a = np.asarray(got, dtype=np.float64).ravel()
    b = np.asarray(want, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {np.shape(got)} vs {np.shape(want)}")
    diff = np.abs(a - b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(a @ b / denom) if denom > 0 else (1.0 if not diff.any() else 0.0)
    return ErrorStats(
        max_abs=float(diff.max(initial=0.0)),
        mean_abs=float(diff.mean()) if diff.size else 0.0,
        ref_max_abs=float(np.abs(b).max(initial=0.0)),
        cosine=cosine,
    )


def make_reference_feeds(
    model: Any,
    ref_onnx_dir: str | Path | None,
    *,
    seed: int = 0,
    prefix_len: int = 57,
    capacities: Sequence[int] = onnx_export.QWEN_CAPACITIES,
) -> dict[str, dict[str, np.ndarray]]:
    """Realistic inputs for every graph.

    Prefill gets text-embedding rows of random token ids. Decode continues from that prefix
    (KV cache from the reference prefill, padded to each capacity; position = prefix_len).
    DiT gets the prefill hidden state and speaker-conditioned modulation.
    """
    gen = torch.Generator().manual_seed(seed)
    embed = model.lm.model.embed_tokens.weight.detach().float()
    ids = torch.randint(0, int(embed.shape[0]), (prefix_len,), generator=gen)
    inputs_embeds = embed[ids].unsqueeze(0).contiguous()
    feeds: dict[str, dict[str, np.ndarray]] = {
        onnx_export.PREFILL: {"inputs_embeds": inputs_embeds.numpy()}
    }

    ref_prefill = Path(ref_onnx_dir) / f"{onnx_export.PREFILL}.onnx" if ref_onnx_dir else None
    if ref_prefill is not None and ref_prefill.is_file():
        prefill_out = run_onnx(ref_prefill, feeds[onnx_export.PREFILL])
    else:
        prefill_out = run_torch_wrapper(model, onnx_export.PREFILL, feeds[onnx_export.PREFILL])
    hidden, kv = prefill_out[0], prefill_out[1:]

    layers = int(model.lm.model.config.num_hidden_layers)
    latent_dim = int(model.vae_to_lm.in_features)
    latent = (torch.randn(1, latent_dim, generator=gen) * 3.3).numpy()
    for capacity in capacities:
        decode: dict[str, np.ndarray] = {
            "latent": latent,
            "position": np.asarray([prefix_len], dtype=np.int64),
        }
        for name, arr in zip(onnx_export.kv_names("past", layers), kv, strict=True):
            buf = np.zeros((*arr.shape[:2], capacity, arr.shape[3]), dtype=np.float32)
            buf[:, :, :prefix_len] = arr
            decode[name] = buf
        feeds[onnx_export.decode_name(capacity)] = decode

    head = model.audio_diffusion_head
    speaker = torch.randn(1, int(model.lm_speaker_linear.in_features), generator=gen) * 0.1
    with torch.no_grad():
        conditions = onnx_export.dit_conditions(model, speaker)
    channels = int(head.ch_target)
    dit_values = [
        torch.randn(1, channels, generator=gen).numpy(),
        np.ascontiguousarray(hidden.reshape(1, -1)),
        torch.randn(1, channels, generator=gen).numpy(),
        *[c.contiguous().numpy() for c in conditions],
    ]
    feeds[onnx_export.DIT] = dict(zip(onnx_export.DIT_INPUTS, dit_values, strict=True))
    return feeds


def compare_onnx_dirs(
    new_dir: str | Path,
    ref_dir: str | Path,
    model: Any,
    *,
    seed: int = 0,
    names: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-graph report: IO signature, structure, and output errors.

    ``vs_ref``: rebuilt vs reference graph. ``vs_torch``: rebuilt graph vs the official torch
    wrapper. ``transplant_vs_ref``: rebuilt graph carrying the reference weights vs the
    reference graph (isolates graph differences from weight differences). Errors are
    the worst over all outputs (``hidden`` and KV caches).
    """
    new_root, ref_root = Path(new_dir), Path(ref_dir)
    if names is None:
        names = [
            onnx_export.PREFILL,
            *(onnx_export.decode_name(c) for c in onnx_export.QWEN_CAPACITIES),
            onnx_export.DIT,
        ]
    feeds = make_reference_feeds(model, ref_root, seed=seed)
    report: dict[str, dict[str, Any]] = {}

    def worst(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
        stats = [error_stats(a, b) for a, b in pairs]
        return {
            "max_abs": max(s.max_abs for s in stats),
            "rel_max_abs": max(s.max_abs / max(s.ref_max_abs, 1e-12) for s in stats),
            "min_cosine": min(s.cosine for s in stats),
            "hidden": asdict(stats[0]),
        }

    for name in names:
        new_path, ref_path = new_root / f"{name}.onnx", ref_root / f"{name}.onnx"
        diff = compare_graph_structure(new_path, ref_path)
        ours = run_onnx(new_path, feeds[name])
        ref = run_onnx(ref_path, feeds[name])
        torch_out = run_torch_wrapper(model, name, feeds[name])
        moved = run_onnx(transplant_initializers(new_path, ref_path), feeds[name])
        report[name] = {
            "io_signature_equal": io_signature(new_path) == io_signature(ref_path),
            "structure_equal": diff.structure_equal,
            "initializer_names_equal": diff.initializer_names_equal,
            "differing_initializers": len(diff.differing_initializers),
            "vs_ref": worst(list(zip(ours, ref, strict=True))),
            "vs_torch": worst(list(zip(ours, torch_out, strict=True))),
            "transplant_vs_ref": worst(list(zip(moved, ref, strict=True))),
        }
    return report
