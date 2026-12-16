"""Shared helpers for the CPU training-step feasibility probe.

Nothing here modifies the official code under ``model/`` or ``utils/``.
The probe builds the model through the same path as inference
(``configure_hf_env`` + ``modeling._construct_model`` +
``maybe_wrap_online_tts_model``) and reuses the official training forward
``OnlineWavTtsModel._forward_multimodal_batch``.

Environment variables:
  TRAIN_PROBE_WORK  scratch dir for merged weights / checkpoints (never the repo)
  TRAIN_PROBE_DATA  dir with manifest.tsv (``wav<TAB>text``) and 24 kHz wavs
"""

from __future__ import annotations

import functools
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

HF_REPO_ID = "HojoAI/Hojo-TTS-Light-V2"
WORK = Path(os.environ.get("TRAIN_PROBE_WORK", "/tmp/hojo_train_probe")).resolve()
DATA = Path(os.environ.get("TRAIN_PROBE_DATA", str(WORK / "data"))).resolve()

# Module groups used for gradient / update reporting.
GROUPS = (
    ("text_embedding", ("lm.model.embed_tokens.",)),
    ("lm_layers", ("lm.model.layers.", "lm.model.norm.")),
    ("audio_in(vae_to_lm+norm)", ("vae_to_lm.", "vae_input_norm.")),
    ("lm_speaker_linear", ("lm_speaker_linear.",)),
    ("dit", ("audio_diffusion_head.",)),
    ("stop_head", ("stop_predictor.",)),
)


def hf_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(HF_REPO_ID, local_files_only=True))


def setup_env() -> Path:
    """Merge split weights once into WORK and point modeling.py env vars at them."""
    from model.hf_load import configure_hf_env, merge_online_tts_weights

    root = hf_dir()
    WORK.mkdir(parents=True, exist_ok=True)
    merged = WORK / "merged_online.safetensors"
    if not merged.is_file():
        merge_online_tts_weights(root, merged)
    configure_hf_env(root, online_tts_ckpt=merged)
    return root


def build_model(precision: str = "fp32", max_seq_len: int = 2048):
    """Build OnlineWavTtsModel exactly like utils/infer_qwtts_rvq._load_model_for_inference."""
    setup_env()
    import utils.infer_qwtts_rvq as offline
    from model.tts.core import modeling

    tokenizer = offline._load_tokenizer(None, max_seq_len)
    lm = modeling._construct_model(
        model_name="",
        torch_dtype=modeling._str_to_torch_dtype(precision),
        vocab_size=len(tokenizer),
        cache_dir="",
    )
    model = modeling.maybe_wrap_online_tts_model(lm, tokenizer, max_seq_len)
    modeling.keep_hojo_fp32_modules(model)
    return model


def bind_distilled_conditions(model, cfg_strength: float, dt: float) -> None:
    """Minimal fix: give the official DiT loss the cfg/dt conditions it omits.

    The public checkpoint is guidance-step distilled (cfg_strength / step-size
    embeddings enabled), but ``_hojo_dit_loss`` calls ``head._predict`` without
    ``cfg_strength`` / ``dt``. We bind them with functools.partial (same trick
    model/hf_load.py uses for ``head.sample``). ``validate_conditions=False``
    is needed to allow dt=0 (instantaneous velocity / plain flow matching).
    """
    head = model.audio_diffusion_head
    head.__dict__.pop("_predict", None)
    head._predict = functools.partial(
        type(head)._predict.__get__(head),
        cfg_strength=float(cfg_strength),
        dt=float(dt),
        validate_conditions=False,
    )


def load_manifest() -> list[tuple[Path, str]]:
    rows = []
    for line in (DATA / "manifest.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            wav, text = line.split("\t", 1)
            rows.append((DATA / wav, text))
    return rows


def _pad(wavs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    out = torch.zeros(len(wavs), int(lengths.max()))
    for i, w in enumerate(wavs):
        out[i, : w.numel()] = w
    return out, lengths


def make_batch(model, n: int | None = None) -> dict[str, torch.Tensor]:
    """Encode real wavs with the frozen Hojo AudioVAE / ECAPA via the official _compile_batch.

    Reference = another utterance of the same speaker when available, else itself.
    Cached in WORK/batch.pt so every run sees identical inputs.
    """
    cache = WORK / f"batch_{n or 'all'}.pt"
    if cache.is_file():
        return torch.load(cache)
    import soundfile as sf

    rows = load_manifest()[: n or None]
    wavs = [torch.from_numpy(sf.read(str(p), dtype="float32")[0]) for p, _ in rows]
    refs = []
    for i in range(len(rows)):
        j = {0: 1, 1: 0}.get(i, i) if len(rows) > 1 else i
        refs.append(wavs[j])
    wav, wav_len = _pad(wavs)
    ref, ref_len = _pad(refs)
    with torch.no_grad():
        batch = model._compile_batch(
            transcript=[t for _, t in rows],
            wav=wav,
            wav_lengths=wav_len,
            ref_wav=ref,
            ref_wav_lengths=ref_len,
        )
    batch = {k: v.cpu() for k, v in batch.items()}
    torch.save(batch, cache)
    return batch


def group_of(name: str) -> str | None:
    for group, prefixes in GROUPS:
        if name.startswith(prefixes):
            return group
    return None


def set_trainable(model, groups: tuple[str, ...]) -> None:
    for name, p in model.named_parameters():
        p.requires_grad_(group_of(name) in groups)


def count_trainable(model) -> dict[str, int]:
    out: dict[str, int] = {}
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        g = group_of(name) or "other"
        out[g] = out.get(g, 0) + p.numel()
    return out


def grad_norms(model) -> dict[str, float]:
    sq: dict[str, float] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = group_of(name) or "other"
        sq[g] = sq.get(g, 0.0) + float(p.grad.float().pow(2).sum())
    return {k: v ** 0.5 for k, v in sq.items()}


def all_finite_grads(model) -> bool:
    return all(
        bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )


def snapshot_trainable(model) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def update_stats(model, before: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """Per-group relative update ||dW||/||W|| and fraction of elements that changed."""
    acc: dict[str, list[float]] = {}
    params = dict(model.named_parameters())
    for n, w0 in before.items():
        w1 = params[n].detach()
        g = group_of(n) or "other"
        a = acc.setdefault(g, [0.0, 0.0, 0, 0])
        d = (w1.float() - w0.float())
        a[0] += float(d.pow(2).sum())
        a[1] += float(w0.float().pow(2).sum())
        a[2] += int((d != 0).sum())
        a[3] += d.numel()
    return {
        g: {
            "rel_update": (a[0] ** 0.5) / max(a[1] ** 0.5, 1e-12),
            "changed_frac": a[2] / max(a[3], 1),
        }
        for g, a in acc.items()
    }


def optimizer_state_bytes(opt) -> int:
    total = 0
    for state in opt.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


def trainable_state_dict(model) -> dict[str, torch.Tensor]:
    """state_dict restricted to keys inference needs (codec/speaker encoder already excluded)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t
