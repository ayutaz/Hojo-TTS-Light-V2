"""A tiny stand-in for ``OnlineWavTtsModel`` with the real LM block and the official methods.

* ``lm`` is a real (tiny, random) ``Qwen3ForCausalLM`` (sdpa): KV cache, attention masks and
  position ids behave as in the real 7-layer LM.
* ``_build_inputs_embeds``, ``embed_acoustic_latents``, ``_scale/_unscale_acoustic_latents``,
  ``_to_dit_patch`` and ``_pack_target_audio_for_diffusion`` are the official functions of
  ``model.tts.core.modeling.OnlineWavTtsModel`` (borrowed, not copied).
* the DiT, the VAE decoder and the speaker encoder are small fakes with the same signatures
  (``_predict`` requires ``cfg_strength`` / ``dt`` like the distilled head).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hojo_jp.export._upstream import ensure_repo_on_path

ensure_repo_on_path()
from model.tts.core import modeling  # noqa: E402

LATENT = 64
SPK = 256
HOP = 1920
_OFFICIAL = modeling.OnlineWavTtsModel


class CharTokenizer:
    pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [3 + (ord(c) % 90) for c in text]

    def __len__(self) -> int:
        return 100


class FakeHead(nn.Module):
    """Distilled-DiT-like head: ``_predict`` needs cfg_strength / dt; Euler ``sample``."""

    ch_target = LATENT

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT * 2 + hidden + 1 + SPK + 2, 64), nn.SiLU(), nn.Linear(64, LATENT)
        )

    def _predict(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        z: torch.Tensor,
        cond: torch.Tensor,
        dt: Any = None,
        speaker_embedding: torch.Tensor | None = None,
        cfg_strength: Any = None,
        validate_conditions: bool = True,
        **_: Any,
    ) -> torch.Tensor:
        if cfg_strength is None or dt is None:
            raise ValueError("cfg_strength / dt required (distilled head)")
        n = x.shape[0]
        dtv = torch.as_tensor(dt, dtype=x.dtype, device=x.device).reshape(-1)
        dtv = dtv.expand(n) if dtv.numel() == 1 else dtv
        cs = torch.full((n,), float(cfg_strength), dtype=x.dtype, device=x.device)
        assert speaker_embedding is not None
        feats = torch.cat(
            [
                x.reshape(n, -1),
                cond.reshape(n, -1),
                z.to(x.dtype),
                t.reshape(n, 1).to(x.dtype),
                speaker_embedding.to(x.dtype),
                dtv.reshape(n, 1),
                cs.reshape(n, 1),
            ],
            dim=-1,
        )
        return self.net(feats).reshape(n, 1, LATENT)

    def sample(
        self,
        z: torch.Tensor,
        cfg: float,
        num_sampling_steps: int,
        cond: torch.Tensor | None = None,
        speaker_embedding: torch.Tensor | None = None,
        sway_sampling_coefficient: float = 0.0,
        distilled_cfg_strength: Any = None,
        initial_x: torch.Tensor | None = None,
        **_: Any,
    ) -> torch.Tensor:
        assert cfg == 0.0 and cond is not None
        n = z.shape[0]
        x = torch.randn(n, LATENT, device=z.device) if initial_x is None else initial_x
        steps = int(num_sampling_steps)
        for i in range(steps):
            t = torch.full((n,), i / steps, device=z.device)
            v = self._predict(
                x.reshape(n, 1, LATENT),
                t,
                z,
                cond.reshape(n, 1, LATENT),
                dt=1.0 / steps,
                speaker_embedding=speaker_embedding,
                cfg_strength=distilled_cfg_strength,
            )
            x = x + v.reshape(n, LATENT) / steps
        return x


class FakeDecoder(nn.Module):
    """[1, 64, T] -> [1, 1, T*HOP]; frames with a small norm decode to (near) silence."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(LATENT, 1)
        phase = torch.linspace(0, 40 * np.pi, HOP)
        self.register_buffer("carrier", torch.sin(phase))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        frames = z[0].transpose(0, 1)  # [T, 64]
        amp = torch.tanh(self.proj(frames)).abs()  # [T, 1]
        wav = (amp * self.carrier.unsqueeze(0)).reshape(1, 1, -1)
        return wav


class FakeHojo(nn.Module):
    _build_inputs_embeds = _OFFICIAL._build_inputs_embeds
    acoustic_embedding_dtype = _OFFICIAL.acoustic_embedding_dtype
    embed_acoustic_latents = _OFFICIAL.embed_acoustic_latents
    _scale_acoustic_latents = _OFFICIAL._scale_acoustic_latents
    _unscale_acoustic_latents = _OFFICIAL._unscale_acoustic_latents
    _to_dit_patch = _OFFICIAL._to_dit_patch
    _pack_target_audio_for_diffusion = _OFFICIAL._pack_target_audio_for_diffusion

    def __init__(self, hidden: int = 32, seed: int = 0, max_seq_len: int = 512) -> None:
        super().__init__()
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(seed)
        cfg = Qwen3Config(
            vocab_size=100,
            hidden_size=hidden,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
        )
        cfg._attn_implementation = "sdpa"
        self.lm = Qwen3ForCausalLM(cfg)
        self.vae_to_lm = nn.Linear(LATENT, hidden)
        self.vae_input_norm = nn.LayerNorm(hidden)
        self.lm_speaker_linear = nn.Linear(SPK, hidden)
        self.stop_predictor = nn.Linear(hidden, 2)
        with torch.no_grad():  # a stop head that fires now and then
            self.stop_predictor.bias.copy_(torch.tensor([0.0, -1.5]))
        self.audio_diffusion_head = FakeHead(hidden)
        self.wav_encoder = nn.ModuleDict({"decoder": FakeDecoder()})
        self.spk_proj = nn.Linear(16, SPK)
        self.register_buffer("speech_scaling_factor", torch.tensor(0.5))
        self.register_buffer("speech_bias_factor", torch.tensor(0.1))
        self.tokenizer = CharTokenizer()
        self.max_seq_len = max_seq_len
        self.audio_pad_token_id = 0
        self.hojo_package_dir = None
        self.spk_proj.requires_grad_(False)
        self.wav_encoder.requires_grad_(False)

    def _encode_speaker_embeddings(
        self, ref_wav: torch.Tensor, ref_wav_lengths: torch.Tensor | None
    ) -> torch.Tensor:
        """Stand-in ECAPA: band energies of the waveform -> 256-d (normalised by the caller)."""
        out = []
        for i in range(ref_wav.shape[0]):
            n = int(ref_wav_lengths[i]) if ref_wav_lengths is not None else ref_wav.shape[1]
            x = ref_wav[i, :n].to(self.spk_proj.weight.device).float()
            pad = (-x.numel()) % 16
            x = F.pad(x, (0, pad)).reshape(-1, 16)
            out.append(self.spk_proj(x.abs().mean(0)))
        return torch.stack(out)


def make_prompt(
    model: FakeHojo,
    *,
    text: str = "こんにちは",
    ref_frames: int = 6,
    seed: int = 0,
    max_frames: int = 12,
    reward_text: str | None = None,
) -> dict[str, Any]:
    """A prompt item as :class:`hojo_jp.rl.data.RlPromptDataset` builds it."""
    from hojo_jp.train.packing import pack_example, prompt_spec_from_tokenizer, text_segment_ids

    spec = prompt_spec_from_tokenizer(model.tokenizer)
    g = torch.Generator().manual_seed(seed)
    ref = torch.randn(ref_frames, LATENT, generator=g)
    spk = F.normalize(torch.randn(SPK, generator=g), dim=0)
    ids = text_segment_ids(model.tokenizer, spec, text)
    packed = pack_example(spec, ids, torch.zeros(1, LATENT), ref, spk, model.max_seq_len)
    return {
        "prefix_ids": packed["input_text_ids"],
        "prefix_bits": packed["input_audio_bits"],
        "prefix_speech": packed["speech_mask"],
        "prefix_spk": packed["speaker_linear_mask"],
        "speaker": packed["speaker_embeddings"],
        "ref_latents": ref,
        "prefix_len": int(packed["input_text_ids"].shape[0]),
        "gt_frames": max(1, max_frames // 2),
        "max_frames": max_frames,
        "audio_pad_token_id": spec.audio_pad_token_id,
        "pad_token_id": spec.pad_token_id,
        "uid": f"u{seed}",
        "ref_uid": f"r{seed}",
        "text": text,
        "reward_text": reward_text or text,
        "frontend_id": "test",
    }


def length_asr(wav: np.ndarray, sr: int, key: str) -> str:
    """Mock reward ASR: more audio -> more of a fixed sentence (deterministic)."""
    sentence = "こんにちはせかいのみなさん"
    n = max(0, min(len(sentence), int(len(wav) / sr * 4)))
    return sentence[:n]


def build_fake_policy(seed: int = 0, max_seq_len: int = 512, **_: Any) -> FakeHojo:
    from hojo_jp.rl.forward import enable_rl_forward
    from hojo_jp.train.losses import bind_dit_conditions

    m = FakeHojo(seed=seed, max_seq_len=max_seq_len)
    bind_dit_conditions(m, 0.0, 0.0, True)
    return enable_rl_forward(m)  # type: ignore[return-value]
