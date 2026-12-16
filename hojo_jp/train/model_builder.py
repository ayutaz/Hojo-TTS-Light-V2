"""Build ``OnlineWavTtsModel`` for training from the published HF package.

``modeling.load_model_from_checkpoint`` has no ``map_location`` and expects a training
config file, so we follow the inference construction path (as ``scripts/train_probe``):
``configure_hf_env`` -> ``_load_tokenizer`` -> ``_construct_model`` ->
``maybe_wrap_online_tts_model`` -> ``keep_hojo_fp32_modules``. Works on CPU / MPS / CUDA
(the trainer moves the model to the device).

With ``tokenizer_extension: true`` the model is built from the package written by
:func:`hojo_jp.tokenizer.hf_package.export_extended_hf_package` (43 kana appended,
vocabulary 16428, new rows initialised with ``init_strategy``). The package is created
once and cached (``extended_dir``); the dataset resolves the same directory
(:func:`resolve_package`) so model and data always use the same tokenizer.

Official files are not modified.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch import nn

from hojo_jp.export._upstream import ensure_repo_on_path
from hojo_jp.train.losses import bind_dit_conditions, enable_packed_forward

HF_REPO_ID = "HojoAI/Hojo-TTS-Light-V2"
HF_REVISION = "5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3"
# sha256 of cuda/audio_vae/model.safetensors at HF_REVISION (written to shard-v1 meta.json).
HOJO_VAE_SHA256 = "8bccc2c2cdcae3797686fff154e3fbacc6e47ad2186da8b15880da17b981cfe9"
VAE_REL = Path("cuda") / "audio_vae" / "model.safetensors"
_DTYPES = {"fp32": "fp32", "bf16": "bf16"}
# Modules that must stay fp32 (adapters into the LM; DiT / codecs via keep_hojo_fp32_modules).
FP32_MODULES = ("vae_to_lm", "vae_input_norm", "lm_speaker_linear", "stop_predictor")


def cache_root() -> Path:
    return Path(os.environ.get("HOJO_JP_CACHE", Path.home() / ".cache" / "hojo_jp"))


def resolve_hf_dir(hf_dir: str | os.PathLike[str] | None = None) -> Path:
    """``hf_dir`` > ``$HOJO_TTS_HF_DIR`` > HF cache / download of the pinned revision."""
    if hf_dir:
        path = Path(hf_dir).expanduser().resolve()
    elif os.environ.get("HOJO_TTS_HF_DIR"):
        path = Path(os.environ["HOJO_TTS_HF_DIR"]).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download

        try:
            path = Path(snapshot_download(HF_REPO_ID, revision=HF_REVISION, local_files_only=True))
        except Exception:  # noqa: BLE001 - not cached yet
            path = Path(snapshot_download(HF_REPO_ID, revision=HF_REVISION))
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"not a Hojo HF package (config.json missing): {path}")
    return path


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def resolve_package(
    hf_dir: str | os.PathLike[str] | None = None,
    *,
    tokenizer_extension: bool = False,
    extended_dir: str | os.PathLike[str] | None = None,
    init_strategy: str = "related",
    init_seed: int = 0,
) -> Path:
    """Package directory to build from: the original, or the (cached) kana-extended one."""
    src = resolve_hf_dir(hf_dir)
    if not tokenizer_extension:
        return src
    if extended_dir:
        dst = Path(extended_dir).expanduser().resolve()
    else:
        tag = hashlib.sha256(str(src).encode()).hexdigest()[:8]
        dst = cache_root() / "packages" / f"hojo-v2-{tag}-kana-{init_strategy}-s{init_seed}"
    with _file_lock(dst.with_name(dst.name + ".lock")):
        if not (dst / "config.json").is_file():
            from hojo_jp.tokenizer.hf_package import export_extended_hf_package

            tmp = dst.with_name(dst.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            export_extended_hf_package(src, tmp, strategy=init_strategy, seed=init_seed)
            tmp.rename(dst)
            logger.info("wrote kana-extended package {}", dst)
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    init = cfg.get("hojo_jp", {}).get("embedding_init", {})
    if init.get("strategy") != init_strategy or int(init.get("seed", 0)) != init_seed:
        raise ValueError(
            f"{dst} was built with embedding_init={init}, expected strategy={init_strategy} "
            f"seed={init_seed}; use another extended_dir"
        )
    return dst


def load_tokenizer(package_dir: str | os.PathLike[str], max_seq_len: int = 2048) -> Any:
    """The official tokenizer loader (same encoding as ``OnlineWavTtsModel._tokenize_text``)."""
    ensure_repo_on_path()
    from model.tts.core import tokenization

    return tokenization.build_tokenizer(str(Path(package_dir) / "tokenizer"), max_seq_len)


def build_online_tts_model(
    hf_dir: str | None = None,
    *,
    tokenizer_extension: bool = False,
    extended_dir: str | None = None,
    init_strategy: str = "related",
    init_seed: int = 0,
    max_seq_len: int = 2048,
    dtype: str = "fp32",
    work_dir: str | None = None,
    cfg_strength: float = 0.0,
    dt: float = 0.0,
    dit_fp32: bool = True,
) -> nn.Module:
    """``OnlineWavTtsModel`` on CPU, with the DiT conditions bound and packed forward enabled.

    ``dtype``: ``fp32`` (default; trainable weights are fp32 anyway, ADR-004) or ``bf16``
    (frozen LM kept bf16; the adapters in :data:`FP32_MODULES` are still fp32).
    """
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
    package = resolve_package(
        hf_dir,
        tokenizer_extension=tokenizer_extension,
        extended_dir=extended_dir,
        init_strategy=init_strategy,
        init_seed=init_seed,
    )
    ensure_repo_on_path()
    import utils.infer_qwtts_rvq as offline
    from model.hf_load import configure_hf_env, merge_online_tts_weights
    from model.tts.core import modeling

    tmp_root = Path(work_dir) if work_dir else Path(tempfile.gettempdir())
    tmp_root.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="hojo_online_", suffix=".safetensors", dir=tmp_root)
    os.close(fd)
    merged = Path(name)
    try:
        merge_online_tts_weights(package, merged)
        configure_hf_env(package, online_tts_ckpt=merged)
        tokenizer = offline._load_tokenizer(None, max_seq_len)
        lm = modeling._construct_model(
            model_name="",
            torch_dtype=modeling._str_to_torch_dtype(dtype),
            vocab_size=len(tokenizer),
            cache_dir="",
        )
        model: Any = modeling.maybe_wrap_online_tts_model(lm, tokenizer, max_seq_len)
    finally:
        merged.unlink(missing_ok=True)
    modeling.keep_hojo_fp32_modules(model)
    for attr in FP32_MODULES:
        module = getattr(model, attr, None)
        if module is not None:
            module.to(torch.float32)
    bind_dit_conditions(model, cfg_strength, dt, dit_fp32)
    enable_packed_forward(model)
    model.hojo_package_dir = str(package)
    rows = model.lm.get_input_embeddings().weight.shape[0]
    logger.info(
        "built OnlineWavTtsModel from {} (vocab {}, embed rows {}, dtype {})",
        package,
        len(tokenizer),
        rows,
        dtype,
    )
    return model


def compute_silence_latent(
    vae_dir: str | os.PathLike[str], seconds: float = 2.0, device: str = "cpu"
) -> np.ndarray:
    """VAE mu of digital silence (mean over the steady frames), shape [64], float32."""
    ensure_repo_on_path()
    from model.tts.core import modeling

    vae: Any = modeling._load_hojo_audio_vae(str(vae_dir)).to(device).eval()
    with torch.no_grad():
        wav = torch.zeros(1, 1, int(24000 * seconds), device=device)
        mu = vae.encoder(wav)["mu"]  # [1, 64, T], as OnlineWavTtsModel._encode_wav_batch
        frames = mu.squeeze(0).transpose(0, 1).float().cpu()  # [T, 64]
    steady = frames[2:-2] if frames.shape[0] > 6 else frames
    return steady.mean(0).numpy().astype(np.float32)


def silence_latent_for(package_dir: str | os.PathLike[str]) -> np.ndarray:
    """Cached :func:`compute_silence_latent` for the package's VAE (keyed by its sha256)."""
    vae = Path(package_dir) / VAE_REL
    sha = file_sha256(vae)
    path = cache_root() / f"silence_mu_{sha[:16]}.npy"
    if path.is_file():
        return np.load(path)
    mu = compute_silence_latent(vae.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, mu)
    return mu


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()
