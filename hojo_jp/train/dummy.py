"""Tiny stand-ins for tests and the example config (no weights, CPU in milliseconds).

Parameter names mimic ``OnlineWavTtsModel`` (``lm.model.embed_tokens``, ``vae_to_lm``,
``audio_diffusion_head`` ...) so the same freeze rules can be exercised.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from hojo_jp.train.hooks import EvalContext


class _DummyLmCore(nn.Module):
    def __init__(self, vocab_size: int, hidden: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden)


class _DummyLm(nn.Module):
    def __init__(self, vocab_size: int, hidden: int, num_layers: int) -> None:
        super().__init__()
        self.model = _DummyLmCore(vocab_size, hidden, num_layers)


class DummyTtsModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        hidden: int = 16,
        latent_dim: int = 4,
        speaker_dim: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lm = _DummyLm(vocab_size, hidden, num_layers)
        self.vae_to_lm = nn.Linear(latent_dim, hidden, bias=False)
        self.vae_input_norm = nn.LayerNorm(hidden)
        self.lm_speaker_linear = nn.Linear(speaker_dim, hidden, bias=False)
        self.stop_predictor = nn.Linear(hidden, 2)
        self.audio_diffusion_head = nn.Sequential(
            nn.Linear(hidden + latent_dim, hidden), nn.GELU(), nn.Linear(hidden, latent_dim)
        )
        self.wav_encoder = nn.Linear(latent_dim, latent_dim)
        self.speaker_encoder = nn.Linear(speaker_dim, speaker_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, text_ids: torch.Tensor, latents: torch.Tensor, speaker: torch.Tensor
    ) -> torch.Tensor:
        """Returns per-frame hidden states ``[B, F, H]`` (text pooled into every frame)."""
        core = self.lm.model
        text = core.embed_tokens(text_ids).mean(dim=1, keepdim=True)
        audio = self.vae_input_norm(self.vae_to_lm(self.wav_encoder(latents)))
        spk = self.lm_speaker_linear(self.speaker_encoder(speaker)).unsqueeze(1)
        h = text + audio + spk
        for layer in core.layers:
            h = h + self.dropout(torch.tanh(layer(h)))
        out: torch.Tensor = core.norm(h)
        return out


def build_dummy_model(**kwargs: Any) -> DummyTtsModel:
    return DummyTtsModel(**kwargs)


class DummySpeechDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic synthetic samples (its own generator; does not touch the global RNG)."""

    def __init__(
        self,
        num_samples: int = 64,
        text_len: int = 6,
        frames: int = 5,
        vocab_size: int = 32,
        latent_dim: int = 4,
        speaker_dim: int = 8,
        seed: int = 0,
    ) -> None:
        g = torch.Generator().manual_seed(seed)
        self.text_ids = torch.randint(0, vocab_size, (num_samples, text_len), generator=g)
        self.latents = torch.randn(num_samples, frames, latent_dim, generator=g)
        self.speaker = torch.randn(num_samples, speaker_dim, generator=g)
        stop = torch.zeros(num_samples, frames, dtype=torch.long)
        stop[:, -1] = 1
        self.stop = stop

    def __len__(self) -> int:
        return int(self.text_ids.shape[0])

    def full_batch(self) -> dict[str, torch.Tensor]:
        return {
            "text_ids": self.text_ids,
            "latents": self.latents,
            "speaker": self.speaker,
            "stop": self.stop,
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "text_ids": self.text_ids[idx],
            "latents": self.latents[idx],
            "speaker": self.speaker[idx],
            "stop": self.stop[idx],
        }


def build_dummy_data(**kwargs: Any) -> DummySpeechDataset:
    return DummySpeechDataset(**kwargs)


class DummyTtsLoss:
    """Flow-matching-like MSE through the head + stop CE. Uses the global RNG for noise."""

    def __init__(self, noise: bool = True, stop_weight: float = 1.0) -> None:
        self.noise = noise
        self.stop_weight = stop_weight

    def __call__(
        self, model: nn.Module, batch: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        latents = batch["latents"]
        hidden = model(batch["text_ids"], latents, batch["speaker"])
        inner: Any = getattr(model, "module", model)
        noisy = latents + torch.randn_like(latents) if self.noise else torch.zeros_like(latents)
        pred = inner.audio_diffusion_head(torch.cat([hidden, noisy.to(hidden.dtype)], dim=-1))
        fm = F.mse_loss(pred.float(), latents.float())
        logits = inner.stop_predictor(hidden).float()
        stop = F.cross_entropy(logits.reshape(-1, 2), batch["stop"].reshape(-1))
        return {"total": fm + self.stop_weight * stop, "fm": fm, "stop": stop}

    def batch_size(self, batch: Mapping[str, torch.Tensor]) -> int:
        return int(batch["latents"].shape[0])


class DummyEvalHook:
    """Example eval hook: loss on a fixed batch with a fixed seed."""

    def __init__(self, num_samples: int = 8, seed: int = 123) -> None:
        self.batch = DummySpeechDataset(num_samples=num_samples, seed=seed).full_batch()
        self.seed = seed
        self.loss = DummyTtsLoss()

    def __call__(self, ctx: EvalContext) -> dict[str, float]:
        torch.manual_seed(self.seed)
        batch = {k: v.to(ctx.device) for k, v in self.batch.items()}
        with ctx.precision.autocast():
            out = self.loss(ctx.model, batch)
        return {k: float(v) for k, v in out.items()}
