"""Small stand-ins for OnlineWavTtsModel (no weights) used by the Hojo training tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[2]
LATENT_DIM = 64
SPK_DIM = 8


def load_probe_losses() -> ModuleType:
    """``scripts/train_probe/losses.py`` (the verified reference implementation)."""
    name = "train_probe_losses_ref"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "scripts" / "train_probe" / "losses.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeDistilledHead(nn.Module):
    """Mimics the distilled DiT: ``_predict`` requires cfg_strength and dt."""

    def __init__(self, hidden: int, spk_dim: int = SPK_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(LATENT_DIM * 2 + hidden + 1 + spk_dim, LATENT_DIM)
        self.cfg_embed = nn.Linear(1, LATENT_DIM)
        self.dt_embed = nn.Linear(1, LATENT_DIM)

    def _predict(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        z: torch.Tensor,
        cond: torch.Tensor,
        speaker_embedding: torch.Tensor | None = None,
        cfg_strength: float | None = None,
        dt: float | None = None,
        validate_conditions: bool = True,
    ) -> torch.Tensor:
        if cfg_strength is None:
            raise ValueError("cfg_strength is required when cfg strength embedding is enabled.")
        if dt is None:
            raise ValueError("dt is required")
        if validate_conditions and not 0.0 < dt <= 1.0:
            raise ValueError("dt out of range")
        assert speaker_embedding is not None
        n = x.shape[0]
        feats = torch.cat(
            [x.reshape(n, -1), cond.reshape(n, -1), z, t.reshape(n, 1), speaker_embedding], dim=-1
        )
        c = x.new_full((n, 1), float(cfg_strength))
        d = x.new_full((n, 1), float(dt))
        out = self.proj(feats) + self.cfg_embed(c) + self.dt_embed(d)
        return out.reshape(n, 1, LATENT_DIM)


class FakeOnlineTts(nn.Module):
    """Tiny model with the official training signature and the same loss structure."""

    def __init__(self, vocab: int = 50, hidden: int = 16, spk_dim: int = SPK_DIM) -> None:
        super().__init__()
        self.lm = nn.ModuleDict(
            {"embed": nn.Embedding(vocab, hidden), "layer": nn.Linear(hidden, hidden)}
        )
        self.vae_to_lm = nn.Linear(LATENT_DIM, hidden)
        self.lm_speaker_linear = nn.Linear(spk_dim, hidden)
        self.audio_diffusion_head = FakeDistilledHead(hidden, spk_dim)
        self.stop_predictor = nn.Linear(hidden, 2)

    def _forward_multimodal_batch(
        self,
        input_text_ids: torch.Tensor,
        input_audio_bits: torch.Tensor,
        text_labels: torch.Tensor,
        audio_labels: torch.Tensor,
        audio_loss_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        stop_labels: torch.Tensor,
        speech_mask: torch.Tensor,
        speaker_linear_mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if kwargs:
            raise TypeError(f"unexpected kwargs {sorted(kwargs)}")
        h = self.lm["embed"](input_text_ids)
        h = h + speech_mask.unsqueeze(-1) * self.vae_to_lm(input_audio_bits)
        spk = self.lm_speaker_linear(speaker_embeddings).unsqueeze(1)
        h = h + speaker_linear_mask.unsqueeze(-1) * spk
        h = torch.tanh(self.lm["layer"](h)) * attention_mask.unsqueeze(-1)
        cond = h[audio_loss_mask]
        target = audio_labels[audio_loss_mask].unsqueeze(1)
        prev = input_audio_bits[audio_loss_mask].unsqueeze(1)
        b_idx = audio_loss_mask.nonzero()[:, 0]
        spk_rows = speaker_embeddings[b_idx]
        t = torch.sigmoid(torch.randn(target.shape[0]))
        noise = torch.randn_like(target)
        xt = (1 - t.view(-1, 1, 1)) * noise + t.view(-1, 1, 1) * target
        pred = self.audio_diffusion_head._predict(xt, t, cond, prev, speaker_embedding=spk_rows)
        fm = torch.mean((pred - (target - noise)) ** 2)
        stop = F.cross_entropy(self.stop_predictor(cond).float(), stop_labels[audio_loss_mask])
        return SimpleNamespace(
            loss=fm + stop, stop_loss=stop.detach(), audio_diffusion_loss=fm.detach()
        )


def fake_packed_batch(batch: int = 3, seq: int = 12, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 50, (batch, seq), generator=g)
    bits = torch.randn(batch, seq, LATENT_DIM, generator=g)
    speech = torch.zeros(batch, seq, dtype=torch.bool)
    loss_mask = torch.zeros(batch, seq, dtype=torch.bool)
    stop = torch.zeros(batch, seq, dtype=torch.long)
    spk_mask = torch.zeros(batch, seq, dtype=torch.bool)
    spk_mask[:, 1] = True
    for b in range(batch):
        end = seq - b
        speech[b, 4:end] = True
        loss_mask[b, 6:end] = True
        stop[b, end - 1] = 1
    return {
        "input_text_ids": ids,
        "input_audio_bits": bits,
        "text_labels": torch.full((batch, seq), -100),
        "audio_labels": torch.roll(bits, -1, dims=1),
        "audio_loss_mask": loss_mask,
        "attention_mask": torch.ones(batch, seq, dtype=torch.long),
        "stop_labels": stop,
        "speech_mask": speech,
        "speaker_linear_mask": spk_mask,
        "speaker_embeddings": torch.randn(batch, SPK_DIM, generator=g),
    }


class CharTokenizer:
    """Deterministic stand-in for the Hojo tokenizer (ids < 100)."""

    pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [3 + (ord(c) % 90) for c in text]

    def __len__(self) -> int:
        return 100


def write_shard_store(root: Path, rows: dict[str, Any], row_dim: int, meta: dict[str, Any]) -> None:
    """shard-v1: headerless float16 .bin + id/offset/rows .idx + meta.json."""
    import json

    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    blobs, index, off = [], [], 0
    for key, arr in rows.items():
        a = np.asarray(arr, dtype="<f2").reshape(-1, row_dim)
        b = a.tobytes()
        blobs.append(b)
        index.append(f"{key}\t{off}\t{a.shape[0]}\n")
        off += len(b)
    (root / "shard-00000.bin").write_bytes(b"".join(blobs))
    (root / "shard-00000.idx").write_text("".join(index), encoding="utf-8")
    full = {"cache_format": "shard-v1", "dtype": "float16", "row_dim": row_dim, **meta}
    (root / "meta.json").write_text(json.dumps(full), encoding="utf-8")
