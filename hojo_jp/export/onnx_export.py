"""Rebuild the published ORT graphs from torch weights.

The official repository ships only the wrapper modules (``onnx/cpu/sessions/wrappers.py``),
not the export script. This module drives those wrappers through the TorchScript exporter
(``torch.onnx.export(..., dynamo=False)``, opset 17) with the input / output names, dynamic
axes and example shapes of the published graphs. With torch 2.7.1 (the producer recorded in
the published files) the rebuilt graphs are node-for-node identical to the published ones;
only weight values differ when the weights differ.

Graphs rebuilt here: ``hojo_qwen_prefill``, ``hojo_qwen_decode_{256,512,1024}``,
``hojo_dit_frame_cached_1``. ``audio_vae_decode_chunk`` (the frozen VAE decoder) is copied.
"""

from __future__ import annotations

import copy
import json
import shutil
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors.torch import load_file

from hojo_jp.export._upstream import import_upstream, onnx_wrappers
from hojo_jp.export.layout import ADAPTERS_FILE

OPSET = 17
QWEN_CAPACITIES = (256, 512, 1024)
DIT_STEPS = 1
PREFILL_EXAMPLE_SEQ = 96  # recorded as example_seq in hojo_qwen_prefill.json
PREFILL = "hojo_qwen_prefill"
DIT = f"hojo_dit_frame_cached_{DIT_STEPS}"
VAE = "audio_vae_decode_chunk"
DIT_INPUTS = (
    "noise",
    "hidden",
    "previous",
    "times",
    "delta",
    "strength",
    "step_condition",
    "modulation",
)


def decode_name(capacity: int) -> str:
    return f"hojo_qwen_decode_{capacity}"


def kv_names(prefix: str, num_layers: int) -> list[str]:
    """``{prefix}_k_0, {prefix}_v_0, {prefix}_k_1, ...`` (the wrappers' interleaved order)."""
    return [f"{prefix}_{kind}_{i}" for i in range(num_layers) for kind in ("k", "v")]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_cpu_model(hf_dir: str | Path) -> Any:
    """Load a package like ``onnx/infer.py`` does (CPU, fp32, eval).

    The latent adapter (``vae_to_lm`` / ``vae_input_norm``) is stored in fp32 in the package
    but ``OnlineWavTtsModel`` creates it in the LM dtype (bf16); it is reloaded in fp32 here
    so the exported decode graphs carry the stored values (as the published graphs do).
    """
    hf_load = import_upstream("model.hf_load")
    root = Path(hf_dir).expanduser().resolve()
    args = SimpleNamespace(diffusion_steps=DIT_STEPS)
    model = hf_load.load_model_from_hf(root, args, torch.device("cpu"))
    model.to(device=torch.device("cpu"), dtype=torch.float32).eval()
    apply_hf_state(model, load_file(str(root / ADAPTERS_FILE)))
    return model


_MODEL_PREFIXES = (("qwen_backbone.", "lm.model."), ("head.", "audio_diffusion_head."))


def apply_hf_state(model: Any, hf_state: Mapping[str, torch.Tensor]) -> list[str]:
    """Copy package-keyed tensors into a loaded ``OnlineWavTtsModel`` (in place).

    Used to export ONNX from higher-precision (e.g. fp32 master) weights than the bf16
    LM stored in the package. ``locenc*`` keys are ignored (not part of the V2 model).
    """
    targets: dict[str, torch.Tensor] = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    applied: list[str] = []
    with torch.no_grad():
        for key, value in hf_state.items():
            if key.startswith(("locenc.", "locenc_to_lm_proj.")):
                continue
            name = key
            for src, dst in _MODEL_PREFIXES:
                if key.startswith(src):
                    name = dst + key[len(src) :]
                    break
            if name not in targets:
                raise KeyError(f"{key} -> {name} is not a parameter / buffer of the model")
            target = targets[name]
            if tuple(target.shape) != tuple(value.shape):
                raise ValueError(
                    f"{key}: shape {tuple(value.shape)} vs model {tuple(target.shape)}"
                )
            target.copy_(value.to(device=target.device, dtype=target.dtype))
            applied.append(key)
    return applied


def distilled_guidance(model: Any) -> float:
    sample = model.audio_diffusion_head.sample
    keywords = getattr(sample, "keywords", None) or {}
    return float(keywords.get("distilled_cfg_strength", 2.0))


# ---------------------------------------------------------------------------
# Wrappers
# ---------------------------------------------------------------------------


def _for_export(module: torch.nn.Module) -> torch.nn.Module:
    """Deep copy with ONNX-friendly RMSNorm (the published graphs use the same swap)."""
    wrapped = copy.deepcopy(module)
    onnx_wrappers().replace_rms_norm_for_onnx(wrapped)
    return wrapped.eval()


def qwen_prefill(model: Any) -> torch.nn.Module:
    module: torch.nn.Module = onnx_wrappers().QwenPrefill(model)
    return module


def qwen_decode(model: Any, capacity: int) -> torch.nn.Module:
    module: torch.nn.Module = onnx_wrappers().QwenDecodeStep(model, capacity)
    return module


def dit_frame(model: Any, steps: int = DIT_STEPS) -> torch.nn.Module:
    module: torch.nn.Module = onnx_wrappers().DitFrame(model.audio_diffusion_head, steps)
    return module


def dit_conditions(model: Any, speaker: torch.Tensor, steps: int = DIT_STEPS) -> list[torch.Tensor]:
    """``times, delta, strength, step_condition, modulation`` as ``onnx/cpu/engine.py`` feeds them."""
    times, delta, strength, step_condition, modulation, _ = (
        onnx_wrappers().precompute_dit_conditions(
            model.audio_diffusion_head, steps, distilled_guidance(model), speaker
        )
    )
    if times.dim() == 3:
        times = times[:, 0, :]
    return [t.detach().float() for t in (times, delta, strength, step_condition, modulation)]


def _lm_dims(model: Any) -> dict[str, int]:
    cfg = model.lm.model.config
    heads = int(cfg.num_attention_heads)
    return {
        "num_layers": int(cfg.num_hidden_layers),
        "num_kv_heads": int(cfg.num_key_value_heads),
        "head_dim": int(getattr(cfg, "head_dim", cfg.hidden_size // heads)),
        "hidden_size": int(cfg.hidden_size),
    }


def qwen_meta(model: Any, capacity: int | None) -> dict[str, Any]:
    """The ``.json`` written next to the Qwen graphs (read by ``onnx/cpu/sessions/runtime.py``)."""
    dims = _lm_dims(model)
    kv: list[Any] = [
        1,
        dims["num_kv_heads"],
        "seq" if capacity is None else capacity,
        dims["head_dim"],
    ]
    if capacity is None:
        return {"dynamic_seq": True, "example_seq": PREFILL_EXAMPLE_SEQ, **dims, "kv_shape": kv}
    return {"capacity": capacity, **dims, "kv_shape": kv}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _export(
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
    path: Path,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_axes: Mapping[str, Mapping[int, str]] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module,
            args,
            str(path),
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes={k: dict(v) for k, v in (dynamic_axes or {}).items()} or None,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return path


def export_qwen_prefill(model: Any, path: str | Path) -> Path:
    dims = _lm_dims(model)
    gen = torch.Generator().manual_seed(0)
    example = torch.randn(1, PREFILL_EXAMPLE_SEQ, dims["hidden_size"], generator=gen) * 0.03
    present = kv_names("present", dims["num_layers"])
    return _export(
        _for_export(qwen_prefill(model)),
        (example,),
        Path(path),
        ["inputs_embeds"],
        ["hidden", *present],
        {"inputs_embeds": {1: "seq"}, **{name: {2: "seq"} for name in present}},
    )


def export_qwen_decode(model: Any, capacity: int, path: str | Path) -> Path:
    module: Any = _for_export(qwen_decode(model, capacity))
    dims = _lm_dims(model)
    latent = torch.zeros(1, int(model.vae_to_lm.in_features))
    position = torch.tensor([5], dtype=torch.long)
    caches = tuple(module.zero_cache(device=torch.device("cpu")))
    return _export(
        module,
        (latent, position, *caches),
        Path(path),
        ["latent", "position", *kv_names("past", dims["num_layers"])],
        ["hidden", *kv_names("present", dims["num_layers"])],
    )


def export_dit_frame(model: Any, path: str | Path, steps: int = DIT_STEPS) -> Path:
    head = model.audio_diffusion_head
    module = _for_export(dit_frame(model, steps))
    speaker = torch.zeros(1, int(model.lm_speaker_linear.in_features))
    channels = int(head.ch_target)
    args = (
        torch.zeros(1, channels),
        torch.zeros(1, int(head.hidden_dim)),
        torch.zeros(1, channels),
        *dit_conditions(model, speaker, steps),
    )
    return _export(module, args, Path(path), DIT_INPUTS, ["scaled_latent"])


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_onnx_graphs(
    model: Any,
    out_dir: str | Path,
    capacities: Sequence[int] = QWEN_CAPACITIES,
) -> dict[str, Path]:
    """Export prefill, decode (one per KV capacity) and the 1-step DiT into ``out_dir``.

    Returns graph name -> ``.onnx`` path; the Qwen graphs also get their ``.json``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths[PREFILL] = export_qwen_prefill(model, out / f"{PREFILL}.onnx")
    _write_json(out / f"{PREFILL}.json", qwen_meta(model, None))
    for capacity in capacities:
        name = decode_name(capacity)
        paths[name] = export_qwen_decode(model, capacity, out / f"{name}.onnx")
        _write_json(out / f"{name}.json", qwen_meta(model, capacity))
    paths[DIT] = export_dit_frame(model, out / f"{DIT}.onnx")
    return paths


def export_package_onnx(
    hf_dir: str | Path,
    vae_source_dir: str | Path,
    *,
    weights: Mapping[str, torch.Tensor] | None = None,
    model: Any = None,
) -> list[Path]:
    """Fill ``<hf_dir>/onnx`` for ``onnx/infer.py``.

    The model is loaded from ``hf_dir`` with the official loader; ``weights`` (package keys,
    e.g. fp32 masters) then override it so the graphs keep their precision. The VAE graph
    and its metadata are copied from ``vae_source_dir`` (the VAE is frozen).
    """
    root = Path(hf_dir)
    if model is None:
        model = load_cpu_model(root)
    if weights is not None:
        apply_hf_state(model, weights)
    out = root / "onnx"
    written = list(export_onnx_graphs(model, out).values())
    written += sorted(out.glob("*.json"))
    for suffix in (".onnx", ".json"):
        src = Path(vae_source_dir) / f"{VAE}{suffix}"
        if not src.is_file():
            raise FileNotFoundError(f"VAE graph not found: {src}")
        shutil.copyfile(src, out / src.name, follow_symlinks=True)
        written.append(out / src.name)
    return written
