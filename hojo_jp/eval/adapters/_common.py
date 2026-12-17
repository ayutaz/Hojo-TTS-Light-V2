"""Helpers shared by the Hojo adapters. Heavy imports stay inside functions."""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HF_REPO_ID = "HojoAI/Hojo-TTS-Light-V2"
SAMPLE_RATE = 24000

# Upstream sampling defaults (infer.py / onnx/infer.py CLI defaults).
GENERATION_DEFAULTS: dict[str, Any] = {
    "stop_threshold": 0.3,
    "max_decode_length": 750,
    "min_decode_length": 1,
    "max_audio_seconds": 300.0,
    "n_samples": 1,
    "feedback": "first",
    "feedback_ema": 0.0,
}


def repo_root(override: str | os.PathLike[str] | None = None) -> Path:
    """Directory holding the upstream ``model/``, ``utils/`` and ``onnx/`` code."""
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    if os.environ.get("HOJO_REPO_ROOT"):
        candidates.append(Path(os.environ["HOJO_REPO_ROOT"]))
    candidates.append(Path(__file__).resolve().parents[3])
    candidates.append(Path.cwd())
    for cand in candidates:
        root = cand.expanduser().resolve()
        if (root / "model").is_dir() and (root / "utils").is_dir():
            return root
    raise FileNotFoundError(
        "upstream Hojo code (model/, utils/) not found; pass repo_root= or set HOJO_REPO_ROOT"
    )


def ensure_sys_path(*paths: Path) -> None:
    for path in reversed(paths):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def resolve_model_dir(model_dir: str | os.PathLike[str] | None) -> Path:
    """Explicit dir > ``$HOJO_MODEL_DIR`` > local HF cache snapshot (never downloads)."""
    chosen = model_dir if model_dir is not None else os.environ.get("HOJO_MODEL_DIR")
    if chosen:
        path = Path(chosen).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"model_dir not found: {path}")
        return path
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(HF_REPO_ID, local_files_only=True)).resolve()
    except Exception as exc:
        raise FileNotFoundError(
            f"{HF_REPO_ID} is not in the local Hugging Face cache; download it first "
            "(download_model_from_hf.sh) or pass model_dir="
        ) from exc


def check_hf_package(model_dir: Path) -> None:
    """Fail early (before importing torch) when the split HF package is incomplete."""
    required = [
        "config.json",
        "tokenizer",
        "cuda/llm/model.safetensors",
        "cuda/llm/online_adapters.safetensors",
        "cuda/dit/model.safetensors",
        "cuda/audio_vae/model.safetensors",
    ]
    missing = [rel for rel in required if not (model_dir / rel).exists()]
    if missing:
        raise FileNotFoundError(f"incomplete Hojo HF package at {model_dir}: missing {missing}")


def resolve_reference(per_call: str | None, default: str | None) -> str:
    ref = per_call if per_call is not None else default
    if ref is None:
        raise ValueError(
            "Hojo-TTS-Light V2 is voice-clone only: pass reference_audio to the factory or the call"
        )
    path = Path(ref).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"reference audio not found: {path}")
    return str(path.resolve())


# -- 参照音声の雑音除去（EXP-009） ---------------------------------------------------------
#
# 背景雑音のある参照では J1 が止まらなくなる（FLEURS の未学習話者で停止の失敗 76%）。
# noisereduce の定常雑音モードで参照を前処理すると 12% に下がり、SIM は下がらなかった。
# 設定を変えたら REF_DENOISE_TAG も変える（キャッシュのファイル名に入る）。

#: ``noisereduce.reduce_noise`` に渡す設定（EXP-009 で効果を確かめた値）。
REF_DENOISE_KWARGS: dict[str, Any] = {"stationary": True, "prop_decrease": 1.0}
REF_DENOISE_TAG = "nr303-stationary-p1.0"
REF_DENOISE_CACHE_ENV = "HOJO_JP_REF_DENOISE_CACHE"

# 同じプロセスで同じファイルを何度も読まないための覚え（(path, mtime_ns, size, dir) -> 出力）
_DENOISED: dict[tuple[str, int, int, str], str] = {}


def ref_denoise_cache_dir(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    """引数 > ``$HOJO_JP_REF_DENOISE_CACHE`` > ``~/.cache/hojo_jp/ref_denoise``。"""
    chosen = cache_dir or os.environ.get(REF_DENOISE_CACHE_ENV)
    if chosen:
        return Path(chosen).expanduser().resolve()
    return Path.home() / ".cache" / "hojo_jp" / "ref_denoise"


def require_noisereduce() -> None:
    """ref_denoise=True のとき、モデルを読む前に依存の有無を確かめる。"""
    try:
        import noisereduce  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ref_denoise=True needs noisereduce (uv sync --extra eval, or "
            "pip install noisereduce==3.0.3)"
        ) from exc


def denoise_waveform(wav: Any, sample_rate: int) -> Any:
    """1 ch の波形に EXP-009 の設定で雑音除去をかけ、float32 で返す。"""
    import noisereduce
    import numpy as np

    out = noisereduce.reduce_noise(y=np.asarray(wav), sr=int(sample_rate), **REF_DENOISE_KWARGS)
    return np.asarray(out, dtype=np.float32)


def prepare_reference(
    path: str,
    *,
    denoise: bool,
    cache_dir: str | os.PathLike[str] | None = None,
) -> str:
    """参照音声の前処理。``denoise=False`` なら ``path`` をそのまま返す。

    ``denoise=True`` なら wav を読み（多 ch は平均）、:data:`REF_DENOISE_KWARGS` で雑音を除き、
    ``<cache_dir>/<内容の sha256>_<REF_DENOISE_TAG>.wav``（元のサンプルレート、float32）に
    書いてそのパスを返す。同じ内容の入力は 2 回目以降キャッシュを使う。
    """
    if not denoise:
        return path
    src = Path(path)
    st = src.stat()
    out_dir = ref_denoise_cache_dir(cache_dir)
    memo_key = (str(src.resolve()), st.st_mtime_ns, st.st_size, str(out_dir))
    cached = _DENOISED.get(memo_key)
    if cached is not None and Path(cached).is_file():
        return cached
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    out = out_dir / f"{digest}_{REF_DENOISE_TAG}.wav"
    if not out.is_file():
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        clean = denoise_waveform(np.ascontiguousarray(mono), int(sr))
        out_dir.mkdir(parents=True, exist_ok=True)
        # 並行するプロセスが途中のファイルを読まないよう、一時ファイルに書いてから置き換える
        tmp = out.with_name(f".{out.stem}.{os.getpid()}.tmp.wav")
        sf.write(str(tmp), clean, int(sr), subtype="FLOAT")
        os.replace(tmp, out)
    _DENOISED[memo_key] = str(out)
    return str(out)


def check_choice(name: str, value: Any, choices: tuple[Any, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


@contextmanager
def temporary_env(values: Mapping[str, str]) -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def load_hf_model(model_dir: Path, *, diffusion_steps: int, device: Any) -> Any:
    """Load the split HF package with the upstream loader (CPU first, caller moves it)."""
    import argparse

    import torch
    from model.hf_load import load_model_from_hf

    args = argparse.Namespace(diffusion_steps=int(diffusion_steps))
    return load_model_from_hf(model_dir, args, torch.device(device))


def strip_prefixes(key: str) -> str:
    """Drop DDP / Fabric wrapper prefixes (same rule as the upstream finetune loader)."""
    changed = True
    while changed:
        changed = False
        for prefix in ("_forward_module.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key
