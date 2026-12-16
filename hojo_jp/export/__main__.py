"""CLI: ``python -m hojo_jp.export {package,onnx,verify-onnx} ...``.

Examples::

    # trained checkpoint -> package (+ ONNX rebuilt from the checkpoint weights)
    python -m hojo_jp.export package --state ckpt.pt --base <snapshot> --out exported_ja
    # rebuild only the ONNX graphs of an existing package
    python -m hojo_jp.export onnx --hf-model exported_ja --vae-source <snapshot>/onnx
    # compare a package's graphs with the published ones
    python -m hojo_jp.export verify-onnx --hf-model exported_ja --ref <snapshot>/onnx
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch


def load_state(path: Path, *, trusted: bool = False) -> dict[str, torch.Tensor]:
    """``.safetensors``, or a torch checkpoint (``{"model": state_dict}`` or a state dict).

    ``trusted`` loads with ``weights_only=False``: only for checkpoints written by our own
    trainer (``hojo_jp.train``), which also hold numpy / python RNG states.
    """
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    obj: Any = torch.load(str(path), map_location="cpu", weights_only=not trusted)
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = obj["model"]
    if not isinstance(obj, dict):
        raise TypeError(f"{path} does not contain a state dict")
    return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def _parse_meta(items: Sequence[str]) -> dict[str, str]:
    meta = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--meta expects key=value, got {item!r}")
        meta[key] = value
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m hojo_jp.export")
    sub = parser.add_subparsers(dest="command", required=True)

    pkg = sub.add_parser("package", help="write a state dict as an HF package")
    pkg.add_argument("--state", type=Path, required=True)
    pkg.add_argument("--base", type=Path, required=True, help="base package / snapshot")
    pkg.add_argument("--out", type=Path, required=True)
    pkg.add_argument("--tokenizer", type=Path, default=None, help="tokenizer dir (default: base)")
    pkg.add_argument("--onnx", choices=("export", "copy", "none"), default="export")
    pkg.add_argument("--allow-missing", action="store_true")
    pkg.add_argument(
        "--trusted-checkpoint",
        action="store_true",
        help="load --state with weights_only=False (only for our own hojo_jp.train checkpoints)",
    )
    pkg.add_argument("--training-commit", default=None)
    pkg.add_argument("--meta", action="append", default=[], help="extra provenance key=value")

    onnx_cmd = sub.add_parser("onnx", help="rebuild <hf-model>/onnx from its torch weights")
    onnx_cmd.add_argument("--hf-model", type=Path, required=True)
    onnx_cmd.add_argument("--vae-source", type=Path, required=True, help="dir with the VAE graph")

    ver = sub.add_parser("verify-onnx", help="compare <hf-model>/onnx with reference graphs")
    ver.add_argument("--hf-model", type=Path, required=True)
    ver.add_argument("--ref", type=Path, required=True, help="reference onnx dir")
    ver.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "package":
        from hojo_jp.export.hf_package import export_hf_package

        meta = _parse_meta(args.meta)
        meta.setdefault("state", str(args.state))
        result = export_hf_package(
            load_state(args.state, trusted=args.trusted_checkpoint),
            args.tokenizer,
            args.out,
            args.base,
            onnx_mode=args.onnx,
            training_commit=args.training_commit,
            extra_meta=meta,
            allow_missing=args.allow_missing,
        )
        print(json.dumps({"out_dir": str(result.out_dir), "vocab_size": result.vocab_size}))
    elif args.command == "onnx":
        from hojo_jp.export.onnx_export import export_package_onnx

        for path in export_package_onnx(args.hf_model, args.vae_source):
            print(path)
    else:
        from hojo_jp.export.onnx_export import load_cpu_model
        from hojo_jp.export.verify import compare_onnx_dirs

        model = load_cpu_model(args.hf_model)
        report = compare_onnx_dirs(args.hf_model / "onnx", args.ref, model, seed=args.seed)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
