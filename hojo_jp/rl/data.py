"""RL prompts (text + reference) from the merged training data (``DATA_DIR``).

A prompt is the voice-clone prefix of the official layout (``_compile_batch`` /
``_build_voice_clone_prefix``)::

    prefix text | speaker slot | <|im_end|>\\n<|im_start|> | ref latents |
    "<|im_end|>\\ntext input:\\n{text}\\n<|endofprompt|>"

built from precomputed data only:

* text: the D-style rendering of the Mecari analysis (what J1 was trained on);
* reference: another utterance of the same ``voice_cluster_id`` (``latents/``), re-drawn every
  epoch from (seed, epoch, index) exactly as the SFT data
  (:meth:`PrecomputedTtsDataset.reference_index`);
* speaker embedding: ``speaker/`` of the reference utterance (ECAPA, L2-normalised), which is
  what ``_build_voice_clone_prefix`` computes from the reference waveform.

So no reference **waveform** is needed: the LM prompt takes VAE latents and the ECAPA vector,
and the similarity reward compares against the stored ECAPA vector (``sim_reference: stored``,
default) or against the ECAPA of the VAE-decoded reference latents (``decoded``).

Per prompt the item also carries the reward text (``text_raw``, the original sentence; the
reward compares readings, as the evaluation) and a frame budget for the rollout,
``ceil(gt_frames * budget_ratio) + budget_extra``; the reference is shortened so that
prefix + budget fits ``max_seq_len``.

Prompt selection: ``split`` (train), ``min/max_target_frames``, a reward text, and optionally
``max_text_asr_cer``: drop rows whose ``asr_text`` (kotoba-whisper on the real audio, written
by the pipeline) disagrees with ``text_raw`` by more than this surface CER (script and speech
differ -> the CER reward would punish a correct rendering). ``max_prompts`` keeps a seeded
random subset (RL needs ~10-20k prompts, the corpus has ~750k).
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from hojo_jp.train.data import TrainData
from hojo_jp.train.datasets import (
    LATENT_DIM,
    LengthBucketBatchSampler,
    PrecomputedTtsDataset,
    ShardStore,
    _read_jsonl,
    _uid,
    check_vae_sha256,
    load_pipeline_rows,
    open_speaker_store,
)
from hojo_jp.train.packing import PromptSpec, pack_example, text_segment_ids

PROMPT_TENSOR_KEYS = ("prefix_ids", "prefix_bits", "prefix_speech", "prefix_spk", "speaker")


def _surface(text: str) -> str:
    out = unicodedata.normalize("NFKC", str(text))
    return "".join(c for c in out if c.isalnum())


def _surface_cer(ref: str, hyp: str) -> float:
    from hojo_jp.rl.rewards import score_units

    r, h = _surface(ref), _surface(hyp)
    if not r:
        return 1.0
    return score_units(r, h).distance / len(r)


def select_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    reward_text_key: str = "text_raw",
    max_text_asr_cer: float | None = None,
    asr_text_key: str = "asr_text",
    max_prompts: int | None = None,
    split: str | None = "train",
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Rows usable as RL prompts (cheap filters first, then the seeded subset)."""
    keep: list[dict[str, Any]] = []
    dropped: dict[str, int] = {}
    for row in rows:
        if split is not None and row.get("split") != split:
            dropped["other_split"] = dropped.get("other_split", 0) + 1
            continue
        if not str(row.get(reward_text_key) or "").strip():
            dropped["no_reward_text"] = dropped.get("no_reward_text", 0) + 1
            continue
        keep.append(dict(row))
    if max_prompts is not None and len(keep) > max_prompts * 2:
        # pre-subsample (2x headroom for the later filters) to keep the ASR check cheap
        rng = np.random.default_rng([seed, 31337])
        idx = np.sort(rng.choice(len(keep), size=max_prompts * 2, replace=False))
        keep = [keep[i] for i in idx]
    if max_text_asr_cer is not None:
        out = []
        for row in keep:
            asr = row.get(asr_text_key)
            if asr is None:
                out.append(row)  # nothing to compare with: keep
                continue
            if _surface_cer(str(row[reward_text_key]), str(asr)) <= max_text_asr_cer:
                out.append(row)
            else:
                dropped["text_asr_mismatch"] = dropped.get("text_asr_mismatch", 0) + 1
        keep = out
    logger.info("rl prompts: kept {} rows before dataset filters, dropped {}", len(keep), dropped)
    return keep


class RlPromptDataset(Dataset[dict[str, Any]]):
    """Index with ``(index, epoch)``; items are prompts (see the module docstring)."""

    def __init__(
        self,
        base: PrecomputedTtsDataset,
        reward_texts: Mapping[str, str],
        *,
        budget_ratio: float = 1.6,
        budget_extra: int = 12,
        max_prompts: int | None = None,
        seed: int = 0,
    ) -> None:
        if base.pad_silence_frames:
            raise ValueError("build the base dataset with pad_silence_frames=0")
        self.base = base
        self.spec: PromptSpec = base.spec
        self.reward_texts = dict(reward_texts)
        self.budget_ratio = float(budget_ratio)
        self.budget_extra = int(budget_extra)
        idx = [i for i, ex in enumerate(base.examples) if ex.uid in self.reward_texts]
        if max_prompts is not None and len(idx) > max_prompts:
            rng = np.random.default_rng([seed, 4099])
            idx = sorted(rng.choice(idx, size=max_prompts, replace=False).tolist())
        if not idx:
            raise ValueError("no RL prompt left after filtering")
        self.indices = np.asarray(idx, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def lengths(self) -> list[int]:
        return [self.base.examples[int(i)].frames for i in self.indices]

    def max_frames(self, gt_frames: int) -> int:
        return int(math.ceil(gt_frames * self.budget_ratio)) + self.budget_extra

    def __getitem__(self, key: int | tuple[int, int]) -> dict[str, Any]:
        index, epoch = (key, 0) if isinstance(key, int) else (int(key[0]), int(key[1]))
        b = self.base
        bi = int(self.indices[index])
        ex = b.examples[bi]
        ref_ex = b.examples[b.reference_index(bi, epoch)]
        budget = self.max_frames(ex.frames)
        text_ids = text_segment_ids(b.tokenizer, self.spec, ex.text)
        ref = b.latents.read(ref_ex.uid)
        room = b.max_seq_len - self.spec.fixed_len() - len(text_ids) - budget
        ref_frames = min(ref.shape[0], b.max_ref_frames, max(room, b.min_ref_frames))
        ref = np.ascontiguousarray(ref[:ref_frames])
        speaker = b.speakers.read(ref_ex.uid).reshape(-1)
        # pack_example with a 1-frame target: its inputs are exactly the prefix
        packed = pack_example(
            self.spec,
            text_ids,
            torch.zeros(1, LATENT_DIM),
            torch.from_numpy(ref),
            torch.from_numpy(speaker),
            b.max_seq_len,
        )
        prefix_len = int(packed["input_text_ids"].shape[0])
        return {
            "prefix_ids": packed["input_text_ids"],
            "prefix_bits": packed["input_audio_bits"],
            "prefix_speech": packed["speech_mask"],
            "prefix_spk": packed["speaker_linear_mask"],
            "speaker": packed["speaker_embeddings"],
            "ref_latents": torch.from_numpy(ref),
            "prefix_len": prefix_len,
            "gt_frames": int(ex.frames),
            "max_frames": int(budget),
            "audio_pad_token_id": int(self.spec.audio_pad_token_id),
            "pad_token_id": int(self.spec.pad_token_id),
            "uid": ex.uid,
            "ref_uid": ref_ex.uid,
            "text": ex.text,
            "reward_text": self.reward_texts[ex.uid],
            "frontend_id": ex.frontend_id,
        }

    @staticmethod
    def collate(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {"prompts": list(items)}


def prompt_train_data(ds: RlPromptDataset, *, bucket_size_multiplier: int = 20) -> TrainData:
    """TrainData with length-bucketed prompt batches (similar lengths -> shorter AR loops)."""
    lengths = ds.lengths()

    def sampler_factory(batch_size: int, **kw: Any) -> LengthBucketBatchSampler:
        return LengthBucketBatchSampler(
            lengths, batch_size, bucket_size_multiplier=bucket_size_multiplier, **kw
        )

    return TrainData(dataset=ds, collate_fn=ds.collate, batch_sampler_factory=sampler_factory)


def build_prompt_data(
    data_dir: str | None = None,
    *,
    manifest: str | None = None,
    latents_dir: str | None = None,
    speaker_dir: str | None = None,
    hf_dir: str | None = None,
    tokenizer_extension: bool = False,
    extended_dir: str | None = None,
    init_strategy: str = "related",
    init_seed: int = 0,
    expected_vae_sha256: str | None = None,
    style: str = "D",
    split: str | None = "train",
    max_seq_len: int = 2048,
    min_target_frames: int = 25,
    max_target_frames: int = 200,
    max_ref_frames: int = 125,
    min_ref_frames: int = 25,
    ref_fallback: str = "drop",
    reward_text_key: str = "text_raw",
    max_text_asr_cer: float | None = 0.2,
    asr_text_key: str = "asr_text",
    max_prompts: int | None = 50000,
    budget_ratio: float = 1.6,
    budget_extra: int = 12,
    bucket_size_multiplier: int = 20,
    seed: int = 0,
) -> TrainData:
    """Data factory for ``data.target`` (same inputs as ``hojo_jp.train.datasets.build_train_data``)."""
    from hojo_jp.train.model_builder import (
        HOJO_VAE_SHA256,
        VAE_REL,
        file_sha256,
        load_tokenizer,
        resolve_package,
    )

    if data_dir is not None:
        root = Path(data_dir).expanduser()
        rows = load_pipeline_rows(root)
        latents_dir = latents_dir or str(root / "latents")
        speaker_dir = speaker_dir or str(root / "speaker")
    elif manifest is not None:
        if latents_dir is None or speaker_dir is None:
            raise ValueError("manifest needs latents_dir and speaker_dir")
        rows = list(_read_jsonl(Path(manifest).expanduser()))
    else:
        raise ValueError("give data_dir (pipeline output) or manifest + latents_dir + speaker_dir")

    latents = ShardStore(latents_dir)
    package = resolve_package(
        hf_dir,
        tokenizer_extension=tokenizer_extension,
        extended_dir=extended_dir,
        init_strategy=init_strategy,
        init_seed=init_seed,
    )
    expected = expected_vae_sha256
    if expected is None:
        vae = package / VAE_REL
        expected = file_sha256(vae) if vae.is_file() else HOJO_VAE_SHA256
    check_vae_sha256(latents.meta, expected, str(latents_dir))
    speakers = open_speaker_store(speaker_dir)
    tokenizer = load_tokenizer(package, max_seq_len)

    selected = select_rows(
        rows,
        reward_text_key=reward_text_key,
        max_text_asr_cer=max_text_asr_cer,
        asr_text_key=asr_text_key,
        max_prompts=max_prompts,
        split=split,
        seed=seed,
    )
    # The reference pool must stay the whole voice cluster, not only the selected prompts.
    selected_ids = {_uid(r) for r in selected}
    base = PrecomputedTtsDataset(
        rows,
        latents,
        speakers,
        tokenizer,
        style=style,
        split=split,
        max_seq_len=max_seq_len,
        min_target_frames=min_target_frames,
        max_target_frames=max_target_frames,
        max_ref_frames=max_ref_frames,
        min_ref_frames=min_ref_frames,
        pad_silence_frames=0,
        silence_latent=None,
        ref_fallback=ref_fallback,
        seed=seed,
    )
    texts = {_uid(r): str(r[reward_text_key]) for r in selected if _uid(r) in selected_ids}
    ds = RlPromptDataset(
        base,
        texts,
        budget_ratio=budget_ratio,
        budget_extra=budget_extra,
        max_prompts=max_prompts,
        seed=seed,
    )
    logger.info("rl prompt dataset: {} prompts (of {} kept utterances)", len(ds), len(base))
    return prompt_train_data(ds, bucket_size_multiplier=bucket_size_multiplier)


__all__ = [
    "PROMPT_TENSOR_KEYS",
    "RlPromptDataset",
    "build_prompt_data",
    "prompt_train_data",
    "select_rows",
]
