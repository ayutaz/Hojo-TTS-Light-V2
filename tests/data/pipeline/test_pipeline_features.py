"""Tests of the feature stage (VAE latents + ECAPA speaker embeddings).

All tests except the ``slow`` ones use tiny randomly initialised instances of the real
upstream classes (``AudioVAE`` / ``FbankECAPAEncoder``), so they run on CPU without
weights or network.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from model.audio_codec.model.audio_vae import AudioVAE
from model.audio_codec.model.speaker_encoder import FbankECAPAEncoder

from hojo_jp.data.pipeline.features import (
    FRAME_RATE,
    LATENT_DIM,
    PREPROCESSING_VERSION,
    SPEAKER_EMBEDDING_DIM,
    SPEAKER_REF_MAX_SECONDS,
    SPEAKER_REF_MIN_SECONDS,
    SPEAKER_SAMPLE_RATE,
    VAE_HOP_LENGTH,
    VAE_SAMPLE_RATE,
    FeaturesConfig,
    FeatureStage,
    embed_speakers,
    encode_latents,
    plan_vae_batches,
    prepare_speaker_waveform,
    resolve_device,
    weights_fingerprint,
)
from hojo_jp.data.pipeline.types import Item

# Batched vs. single-utterance fp32 CPU results may differ only by accumulation-order noise.
# The tiny random models produce values of O(1); 1e-5 absolute is far below anything that
# could matter for training (fp16 storage alone rounds at ~1e-3 relative).
BATCH_ATOL = 1e-5

_SNAPSHOT = Path(
    os.environ.get(
        "HOJO_TTS_LIGHT_V2_SNAPSHOT",
        str(
            Path.home()
            / ".cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots"
            / "5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3"
        ),
    )
)
_REAL_VAE_DIR = _SNAPSHOT / "cuda" / "audio_vae"
_REAL_SPK_DIR = _SNAPSHOT / "cuda" / "speaker_encoder"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_vae() -> AudioVAE:
    torch.manual_seed(0)
    vae = AudioVAE(
        sample_rate=24000,
        frame_rate=12.5,
        encoder_dim=4,
        encoder_rates=[3, 5, 8, 16],
        decoder_dim=64,
        decoder_rates=[16, 8, 5, 3],
        depthwise=True,
        posterior_type="sigma",
        fix_std=0.15,
        weight_init_value=0.5,
    )
    return vae.eval()


@pytest.fixture(scope="module")
def tiny_spk() -> FbankECAPAEncoder:
    torch.manual_seed(1)
    enc = FbankECAPAEncoder(
        sample_rate=16000,
        n_mels=80,
        channels=32,
        emb_dim=256,
        scale=8,
        se_bottleneck_dim=8,
        attention_channels=8,
        global_context_att=True,
    )
    return enc.eval()


def _noise(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(n)).astype(np.float32)


def _item(utt_id: str, audio: np.ndarray, sr: int = 24000) -> Item:
    raw = SimpleNamespace(
        source="test",
        utt_id=utt_id,
        speaker_key="spk",
        audio=audio,
        sample_rate=sr,
        text="テスト",
        text_source="script",
        meta={},
    )
    return Item.from_raw(raw)


def _stage(tiny_vae: Any, tiny_spk: Any, **cfg: Any) -> FeatureStage:
    config = FeaturesConfig.from_mapping({"device": "cpu", **cfg})
    return FeatureStage(config, vae=tiny_vae, speaker_encoder=tiny_spk)


def _official_latent(vae: AudioVAE, wav: torch.Tensor) -> torch.Tensor:
    """Re-statement of ``OnlineWavTtsModel._encode_wav_batch`` for one utterance."""
    x = wav.reshape(1, 1, -1)
    right_pad = (-x.shape[-1]) % VAE_HOP_LENGTH
    if right_pad:
        x = F.pad(x, (0, right_pad))
    with torch.inference_mode():
        mu = vae.encoder(x)["mu"]
    return mu.squeeze(0).transpose(0, 1).contiguous().float()


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_defaults_and_from_mapping() -> None:
    cfg = FeaturesConfig.from_mapping({})
    assert cfg.enabled is True
    assert cfg.device == "auto"
    assert cfg.batch_size >= 1
    assert cfg.max_batch_seconds > 0
    cfg2 = FeaturesConfig.from_mapping(
        {"enabled": False, "device": "cpu", "batch_size": 3, "max_batch_seconds": 12.5}
    )
    assert (cfg2.enabled, cfg2.device, cfg2.batch_size, cfg2.max_batch_seconds) == (
        False,
        "cpu",
        3,
        12.5,
    )


def test_config_rejects_unknown_and_bad_values() -> None:
    with pytest.raises(ValueError, match="unknown"):
        FeaturesConfig.from_mapping({"bogus": 1})
    with pytest.raises(ValueError):
        FeaturesConfig.from_mapping({"device": "tpu"})
    with pytest.raises(ValueError):
        FeaturesConfig.from_mapping({"batch_size": 0})
    with pytest.raises(ValueError):
        FeaturesConfig.from_mapping({"max_batch_seconds": -1})


def test_resolve_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")
    with pytest.raises(ValueError):
        resolve_device("tpu")


# ---------------------------------------------------------------------------
# VAE latents
# ---------------------------------------------------------------------------


def test_constants_match_official() -> None:
    from model.tts.core import modeling

    assert SPEAKER_REF_MAX_SECONDS == modeling._SPEAKER_REF_MAX_SECONDS
    assert SPEAKER_REF_MIN_SECONDS == modeling._SPEAKER_REF_MIN_SECONDS
    assert VAE_HOP_LENGTH == modeling._AUDIO_VAE_HOP_LENGTH
    assert LATENT_DIM == modeling._AUDIO_LATENT_DIM
    assert SPEAKER_EMBEDDING_DIM == modeling._LM_SPEAKER_EMBEDDING_DIM
    assert VAE_SAMPLE_RATE == 24000 and SPEAKER_SAMPLE_RATE == 16000
    assert FRAME_RATE == 12.5


def test_latent_matches_official_encode_wav_batch(tiny_vae: AudioVAE) -> None:
    """Our single-utterance path equals upstream ``OnlineWavTtsModel._encode_wav_batch``."""
    from model.tts.core.modeling import OnlineWavTtsModel

    lengths = [700, 1920, 24000 + 5]
    wavs = [torch.from_numpy(_noise(n, i)) for i, n in enumerate(lengths)]
    padded = torch.zeros(len(wavs), max(lengths))
    for i, w in enumerate(wavs):
        padded[i, : w.numel()] = w
    fake_self = SimpleNamespace(
        lm=torch.nn.Linear(1, 1),
        wav_encoder={"encoder": tiny_vae.encoder},
    )
    official = OnlineWavTtsModel._encode_wav_batch(
        fake_self,  # type: ignore[arg-type]
        padded,
        torch.tensor(lengths),
    )
    ours = [encode_latents(tiny_vae, [w])[0] for w in wavs]
    for n, o, r in zip(lengths, ours, official, strict=True):
        assert o.shape == (math.ceil(n / VAE_HOP_LENGTH), LATENT_DIM)
        assert o.dtype == torch.float32
        torch.testing.assert_close(o, r, atol=0.0, rtol=0.0)


def test_vae_batched_matches_single(tiny_vae: AudioVAE) -> None:
    """The encoder is causal, so right padding inside a batch does not change the first
    ceil(n/1920) frames of each utterance (up to fp32 accumulation noise)."""
    lengths = [1, 1919, 1920, 1921, 5000, 3 * 24000 + 7, 4 * 24000]
    wavs = [torch.from_numpy(_noise(n, 10 + i)) for i, n in enumerate(lengths)]
    single = [encode_latents(tiny_vae, [w])[0] for w in wavs]
    batched = encode_latents(tiny_vae, wavs)
    assert len(batched) == len(wavs)
    max_diff = 0.0
    for n, s, b in zip(lengths, single, batched, strict=True):
        assert b.shape == s.shape == (math.ceil(n / VAE_HOP_LENGTH), LATENT_DIM)
        max_diff = max(max_diff, float((s - b).abs().max()))
    assert max_diff <= BATCH_ATOL, max_diff
    # sanity: the reference frames are not trivially zero
    assert float(single[-1].abs().mean()) > 1e-3


def test_plan_vae_batches_sorts_and_limits() -> None:
    lengths = [100, 5000, 300, 4000, 200, 10_000]
    plan = plan_vae_batches(lengths, batch_size=2, max_batch_samples=10_000)
    flat = [i for b in plan for i in b]
    assert sorted(flat) == list(range(len(lengths)))
    for b in plan:
        assert 1 <= len(b) <= 2
        # padded cost of the batch stays under the limit unless it is a single item
        if len(b) > 1:
            assert max(lengths[i] for i in b) * len(b) <= 10_000
    # longest-first ordering groups similar lengths together
    assert plan[0] == [5]
    assert [lengths[i] for i in plan[1]] == [5000, 4000]


# ---------------------------------------------------------------------------
# ECAPA speaker embeddings
# ---------------------------------------------------------------------------


def test_prepare_speaker_waveform_matches_official() -> None:
    from model.tts.core.modeling import _repeat_past_min_seconds

    max16 = int(SPEAKER_REF_MAX_SECONDS * SPEAKER_SAMPLE_RATE)
    for n in [300, 24000, 47_999, 3 * 24000 + 11, 8 * 24000, 8 * 24000 + 1, 11 * 24000]:
        wav = torch.from_numpy(_noise(n, n))
        # Official: resample the whole utterance, crop to 8 s, repeat to > 2 s.
        full = AF.resample(wav, 24000, 16000)
        ref = _repeat_past_min_seconds(full[:max16], 16000)
        ours = prepare_speaker_waveform(wav, 24000)
        assert ours.shape == ref.shape, n
        torch.testing.assert_close(ours, ref, atol=1e-6, rtol=0.0)


def test_embedding_matches_official_encode_speaker_embeddings(
    tiny_spk: FbankECAPAEncoder,
) -> None:
    from model.tts.core.modeling import OnlineWavTtsModel

    for n in [12_000, 3 * 24000 + 5, 9 * 24000]:
        wav = torch.from_numpy(_noise(n, 100 + n))
        fake_self = SimpleNamespace(speaker_encoder=tiny_spk)
        ref = OnlineWavTtsModel._encode_speaker_embeddings(
            fake_self,  # type: ignore[arg-type]
            wav.unsqueeze(0),
            torch.tensor([n]),
        )[0]
        ours = embed_speakers(tiny_spk, [prepare_speaker_waveform(wav, 24000)])[0]
        assert ours.shape == (SPEAKER_EMBEDDING_DIM,)
        torch.testing.assert_close(ours, ref, atol=1e-5, rtol=0.0)
        assert abs(float(ours.norm()) - 1.0) < 1e-4


def test_ecapa_equal_length_batch_matches_single(tiny_spk: FbankECAPAEncoder) -> None:
    n = int(SPEAKER_REF_MAX_SECONDS * SPEAKER_SAMPLE_RATE)
    waves = [torch.from_numpy(_noise(n, 200 + i)) for i in range(3)]
    single = [embed_speakers(tiny_spk, [w])[0] for w in waves]
    batched = embed_speakers(tiny_spk, waves, batch_size=8)
    for s, b in zip(single, batched, strict=True):
        torch.testing.assert_close(b, s, atol=BATCH_ATOL, rtol=0.0)


def test_ecapa_padding_would_change_result(tiny_spk: FbankECAPAEncoder) -> None:
    """Documents why unequal lengths are never padded together: instance norm and
    attentive pooling see the zeros."""
    w = torch.from_numpy(_noise(40_000, 300))
    padded = F.pad(w, (0, 20_000))
    with torch.inference_mode():
        a = tiny_spk(w.unsqueeze(0), 16000)["embedding"][0]
        b = tiny_spk(padded.unsqueeze(0), 16000)["embedding"][0]
    assert float((a - b).abs().max()) > 1e-3


def test_embed_speakers_mixed_lengths_keep_order(tiny_spk: FbankECAPAEncoder) -> None:
    lens = [40_000, 128_000, 50_000, 128_000, 40_000]
    waves = [torch.from_numpy(_noise(n, 400 + i)) for i, n in enumerate(lens)]
    single = [embed_speakers(tiny_spk, [w])[0] for w in waves]
    out = embed_speakers(tiny_spk, waves, batch_size=4)
    for s, b in zip(single, out, strict=True):
        torch.testing.assert_close(b, s, atol=BATCH_ATOL, rtol=0.0)


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------


def test_stage_fills_items_and_matches_single(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    stage = _stage(tiny_vae, tiny_spk, batch_size=4, max_batch_seconds=30.0)
    assert stage.name == "features"
    lengths = [24000 * 3, 5000, 24000 * 9 + 3, 1920 * 7]
    items = [_item(f"u{i}", _noise(n, 500 + i)) for i, n in enumerate(lengths)]
    stage.process(items)
    for it, n in zip(items, lengths, strict=True):
        assert not it.rejected
        assert it.decisions[-1].stage == "features" and it.decisions[-1].ok
        assert isinstance(it.latent, np.ndarray) and it.latent.dtype == np.float32
        assert it.latent.shape == (math.ceil(n / VAE_HOP_LENGTH), LATENT_DIM)
        assert isinstance(it.speaker_embedding, np.ndarray)
        assert it.speaker_embedding.dtype == np.float32
        assert it.speaker_embedding.shape == (SPEAKER_EMBEDDING_DIM,)
        assert it.metrics["features.latent_frames"] == it.latent.shape[0]
        ref = _official_latent(tiny_vae, torch.from_numpy(it.audio)).numpy()
        np.testing.assert_allclose(it.latent, ref, atol=BATCH_ATOL, rtol=0)
    assert stage.timings["vae"] > 0.0 and stage.timings["ecapa"] > 0.0
    assert stage.timings["audio_seconds"] == pytest.approx(sum(lengths) / 24000)


def test_stage_resamples_non_24k_input(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    stage = _stage(tiny_vae, tiny_spk)
    audio48 = _noise(48_000 * 2, 600)
    it = _item("x", audio48, sr=48_000)
    stage.process([it])
    assert not it.rejected
    wav24 = AF.resample(torch.from_numpy(audio48), 48_000, 24_000)
    ref = _official_latent(tiny_vae, wav24).numpy()
    assert it.latent is not None
    np.testing.assert_allclose(it.latent, ref, atol=BATCH_ATOL, rtol=0)


def test_stage_rejects_empty_and_nonfinite_audio(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    stage = _stage(tiny_vae, tiny_spk)
    bad = _noise(24000, 700)
    bad[10] = np.nan
    items = [
        _item("empty", np.zeros(0, np.float32)),
        _item("nan", bad),
        _item("ok", _noise(24000, 1)),
    ]
    stage.process(items)
    assert items[0].rejection is not None and items[0].rejection.reason == "empty_audio"
    assert items[1].rejection is not None and items[1].rejection.reason == "nonfinite_audio"
    assert not items[2].rejected and items[2].latent is not None


class _NaNEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, include_logvar: bool = True) -> dict[str, torch.Tensor]:
        frames = x.shape[-1] // VAE_HOP_LENGTH
        return {"mu": torch.full((x.shape[0], LATENT_DIM, frames), float("nan"))}


class _NaNVAE(torch.nn.Module):
    hop_length = VAE_HOP_LENGTH
    sample_rate = VAE_SAMPLE_RATE

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _NaNEncoder()


class _InfSpeaker(torch.nn.Module):
    sample_rate = SPEAKER_SAMPLE_RATE

    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, wav: torch.Tensor, sample_rate: int | None = None) -> dict[str, torch.Tensor]:
        return {"embedding": torch.full((wav.shape[0], SPEAKER_EMBEDDING_DIM), float("inf"))}


def test_stage_rejects_nonfinite_outputs(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    s1 = _stage(_NaNVAE(), tiny_spk)
    a = _item("a", _noise(24000, 2))
    s1.process([a])
    assert a.rejection is not None and a.rejection.reason == "nonfinite_latent"
    assert a.latent is None

    s2 = _stage(tiny_vae, _InfSpeaker())
    b = _item("b", _noise(24000, 3))
    s2.process([b])
    assert b.rejection is not None and b.rejection.reason == "nonfinite_speaker_embedding"
    assert b.speaker_embedding is None


def test_stage_disabled_does_nothing(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    stage = _stage(tiny_vae, tiny_spk, enabled=False)
    it = _item("a", _noise(24000, 4))
    stage.process([it])
    assert it.decisions == [] and it.latent is None


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------


def test_weights_fingerprint(tmp_path: Path) -> None:
    payload = os.urandom(3 * 1024 * 1024 + 17)
    (tmp_path / "model.safetensors").write_bytes(payload)
    assert weights_fingerprint(tmp_path) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(FileNotFoundError):
        weights_fingerprint(tmp_path / "missing")


def test_provenance_with_injected_models(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    prov = _stage(tiny_vae, tiny_spk).provenance
    for key in (
        "vae_sha256",
        "speaker_encoder_sha256",
        "vae_dir",
        "speaker_dir",
        "latent_dim",
        "frame_rate",
        "hop",
        "speaker_sample_rate",
        "preprocessing_version",
    ):
        assert key in prov
    assert prov["latent_dim"] == 64 and prov["hop"] == 1920
    assert prov["frame_rate"] == 12.5 and prov["speaker_sample_rate"] == 16000
    assert prov["preprocessing_version"] == PREPROCESSING_VERSION
    assert prov["vae_sha256"] is None and prov["vae_dir"] is None


# ---------------------------------------------------------------------------
# real weights (skipped when the snapshot is absent)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(
    not (_REAL_VAE_DIR / "model.safetensors").is_file()
    or not (_REAL_SPK_DIR / "model.safetensors").is_file(),
    reason="Hojo-TTS-Light-V2 weights not present",
)
def test_real_weights_end_to_end() -> None:
    cfg = FeaturesConfig.from_mapping(
        {"device": "cpu", "vae_dir": str(_REAL_VAE_DIR), "speaker_dir": str(_REAL_SPK_DIR)}
    )
    stage = FeatureStage(cfg)
    t = np.arange(int(2.5 * 24000)) / 24000.0
    audio = (0.3 * np.sin(2 * np.pi * 220.0 * t) + 0.01 * _noise(t.size, 9)).astype(np.float32)
    items = [_item("a", audio), _item("b", audio[:24000])]
    stage.process(items)
    for it in items:
        assert not it.rejected
        assert it.latent is not None and it.speaker_embedding is not None
        assert it.latent.shape[1] == 64
        assert np.isfinite(it.latent).all()
        assert abs(float(np.linalg.norm(it.speaker_embedding)) - 1.0) < 1e-3
    prov = stage.provenance
    assert prov["vae_sha256"] == weights_fingerprint(_REAL_VAE_DIR)
    assert len(prov["speaker_encoder_sha256"]) == 64
    stage.close()


# ---------------------------------------------------------------------------
# VAE batch failures (2026-12-16 Vast run: "VAE batch of 32 failed; retrying one by one")
# ---------------------------------------------------------------------------


class _FailingEncoder(torch.nn.Module):
    """Wraps the tiny encoder; raises like CUDA when a batch is larger than ``limit``."""

    def __init__(self, inner: torch.nn.Module, limit: int, exc: type[Exception], msg: str):
        super().__init__()
        self.inner = inner
        self.limit = limit
        self.exc = exc
        self.msg = msg
        self.failures = 0
        self.batch_sizes: list[int] = []

    def forward(self, x: torch.Tensor) -> Any:
        if x.shape[0] * x.shape[-1] > self.limit:
            self.failures += 1
            raise self.exc(self.msg)
        self.batch_sizes.append(int(x.shape[0]))
        return self.inner(x)


class _WrappedVae(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.hop_length = VAE_HOP_LENGTH
        self.sample_rate = VAE_SAMPLE_RATE


def test_vae_out_of_memory_splits_batch_and_caps_later_batches(
    tiny_vae: AudioVAE, tiny_spk: Any, caplog: pytest.LogCaptureFixture
) -> None:
    enc = _FailingEncoder(
        tiny_vae.encoder,
        limit=3 * 24000,  # 3 padded seconds
        exc=torch.OutOfMemoryError,
        msg="CUDA out of memory. Tried to allocate 20.00 GiB",
    )
    stage = _stage(_WrappedVae(enc), tiny_spk, batch_size=8, max_batch_seconds=600.0)
    lengths = [24000] * 8
    items = [_item(f"u{i}", _noise(n, 900 + i)) for i, n in enumerate(lengths)]
    with caplog.at_level("WARNING"):
        stage.process(items)
    assert all(not it.rejected for it in items)
    for it in items:
        ref = _official_latent(tiny_vae, torch.from_numpy(it.audio)).numpy()
        np.testing.assert_allclose(it.latent, ref, atol=BATCH_ATOL, rtol=0)
    # 8 -> 4 -> 2 (fits): split in halves, not one by one
    assert enc.failures == 2 and set(enc.batch_sizes) == {2}
    text = caplog.text
    assert "OutOfMemoryError" in text and "Tried to allocate 20.00 GiB" in text
    # the learned cap keeps the next shard's batches from failing again
    enc.failures = 0
    stage.process([_item(f"v{i}", _noise(24000, 950 + i)) for i in range(8)])
    assert enc.failures == 0
    # 2 items of 1 s, each padded to 13 VAE frames
    assert stage.vae_batch_cap_seconds == pytest.approx(2 * 13 * VAE_HOP_LENGTH / 24000)


def test_vae_other_runtime_error_is_logged_and_retried_one_by_one(
    tiny_vae: AudioVAE, tiny_spk: Any, caplog: pytest.LogCaptureFixture
) -> None:
    enc = _FailingEncoder(
        tiny_vae.encoder, limit=25_000, exc=RuntimeError, msg="Sizes of tensors must match"
    )
    stage = _stage(_WrappedVae(enc), tiny_spk, batch_size=4)
    items = [_item(f"u{i}", _noise(24000, 990 + i)) for i in range(3)]
    with caplog.at_level("WARNING"):
        stage.process(items)
    assert all(not it.rejected for it in items)
    assert enc.batch_sizes == [1, 1, 1]
    assert "RuntimeError: Sizes of tensors must match" in caplog.text
    assert stage.vae_batch_cap_seconds is None  # only out-of-memory lowers the cap


def test_vae_out_of_memory_on_single_item_raises(tiny_vae: AudioVAE, tiny_spk: Any) -> None:
    enc = _FailingEncoder(tiny_vae.encoder, limit=10, exc=torch.OutOfMemoryError, msg="oom")
    stage = _stage(_WrappedVae(enc), tiny_spk)
    with pytest.raises(torch.OutOfMemoryError):
        stage.process([_item("u0", _noise(24000, 1))])
