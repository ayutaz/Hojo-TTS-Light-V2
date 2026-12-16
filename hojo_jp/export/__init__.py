"""Write trained weights back to the official HF package layout and ONNX graphs.

See docs/deployment/export.md. Submodules:

- ``layout``: package file layout and the training-key -> package-key mapping
- ``hf_package``: ``export_hf_package`` (safetensors + config + tokenizer + provenance)
- ``onnx_export``: rebuild ``hojo_qwen_prefill`` / ``hojo_qwen_decode_{256,512,1024}`` /
  ``hojo_dit_frame_cached_1`` with the official wrappers (needs the PyPI ``onnx`` package)
- ``verify``: compare rebuilt graphs with reference graphs
"""

from hojo_jp.export.hf_package import ExportResult, export_hf_package, load_package_state
from hojo_jp.export.layout import to_hf_key, to_hf_state_dict

__all__ = [
    "ExportResult",
    "export_hf_package",
    "load_package_state",
    "to_hf_key",
    "to_hf_state_dict",
]
