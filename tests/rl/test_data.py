"""RL prompts from a tiny shard-v1 store (no weights, no Mecari)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hojo_jp.rl.data import RlPromptDataset, prompt_train_data, select_rows
from hojo_jp.train.datasets import PrecomputedTtsDataset, ShardStore, open_speaker_store
from hojo_jp.train.model_builder import HOJO_VAE_SHA256
from hojo_jp.train.packing import PromptSpec, pack_example, text_segment_ids

from ..train.hojo_fakes import CharTokenizer, write_shard_store

SPEC = PromptSpec(
    prefix_ids=(5, 6, 7),
    after_speaker_ids=(8, 9),
    text_template="<|im_end|>\ntext input:\n{text}\n<|endofprompt|>",
    audio_pad_token_id=0,
    pad_token_id=1,
    ignore_index=-100,
)
UTTS = {  # uid: (cluster, split, frames)
    "u0": ("A", "train", 30),
    "u1": ("A", "train", 40),
    "u2": ("A", "train", 26),
    "u3": ("B", "train", 35),
    "u4": ("B", "train", 50),
    "u5": ("A", "val", 30),
}


def write_tiny(root: Path) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    latents = {u: rng.normal(size=(n, 64)) for u, (_, _, n) in UTTS.items()}
    spk = {}
    for u in UTTS:
        v = rng.normal(size=256)
        spk[u] = v / np.linalg.norm(v)
    write_shard_store(root / "latents", latents, 64, {"vae_checkpoint_sha256": HOJO_VAE_SHA256})
    write_shard_store(root / "speaker", spk, 256, {"embedding_dim": 256})
    rows = []
    for u, (cluster, split, _) in UTTS.items():
        rows.append(
            {
                "utt_id": u,
                "text_raw": f"今日は{u}です",
                "asr_text": f"今日は{u}です",
                "speaker_id": f"spk-{cluster}",
                "voice_cluster_id": cluster,
                "split": split,
                "text_rendered": f"キョーワ{u}デス",
                "frontend_id": "pre-D+abc",
            }
        )
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def tiny_dataset(root: Path, *, max_seq_len: int = 512, **kw: Any) -> RlPromptDataset:
    rows = write_tiny(root)
    base = PrecomputedTtsDataset(
        rows,
        ShardStore(root / "latents"),
        open_speaker_store(root / "speaker"),
        CharTokenizer(),
        spec=SPEC,
        max_seq_len=max_seq_len,
        min_target_frames=10,
        max_target_frames=60,
        max_ref_frames=40,
        min_ref_frames=4,
        seed=3,
    )
    texts = {r["utt_id"]: r["text_raw"] for r in select_rows(rows)}
    return RlPromptDataset(base, texts, **kw)


def test_prompt_item_is_the_official_prefix(tmp_path: Path) -> None:
    ds = tiny_dataset(tmp_path, budget_ratio=1.5, budget_extra=4)
    assert len(ds) == 5  # the val utterance is not a prompt
    item = ds[(0, 0)]
    base = ds.base
    ex = base.examples[int(ds.indices[0])]
    assert item["uid"] == ex.uid and item["reward_text"] == f"今日は{ex.uid}です"
    assert item["ref_uid"] != item["uid"]
    assert (
        base.examples[[e.uid for e in base.examples].index(item["ref_uid"])].cluster == ex.cluster
    )
    assert item["max_frames"] == math.ceil(ex.frames * 1.5) + 4
    # prefix == pack_example(...)'s inputs up to the first target frame
    ids = text_segment_ids(CharTokenizer(), SPEC, ex.text)
    target = torch.zeros(3, 64)
    full = pack_example(SPEC, ids, target, item["ref_latents"], item["speaker"], 512)
    n = item["prefix_len"]
    torch.testing.assert_close(full["input_text_ids"][:n], item["prefix_ids"])
    torch.testing.assert_close(full["input_audio_bits"][:n], item["prefix_bits"])
    torch.testing.assert_close(full["speaker_linear_mask"][:n], item["prefix_spk"])
    assert bool(full["audio_loss_mask"][n - 1]) and not bool(full["audio_loss_mask"][: n - 1].any())


def test_reference_trimmed_to_fit_budget(tmp_path: Path) -> None:
    ds = tiny_dataset(tmp_path, max_seq_len=150, budget_ratio=2.0, budget_extra=0)
    for i in range(len(ds)):
        item = ds[(i, 0)]
        assert item["prefix_len"] + item["max_frames"] <= 150 or item["ref_latents"].shape[0] == 4


def test_reference_redrawn_per_epoch_and_sampler(tmp_path: Path) -> None:
    ds = tiny_dataset(tmp_path)
    refs = {ds[(0, e)]["ref_uid"] for e in range(20)}
    assert len(refs) > 1
    td = prompt_train_data(ds)
    assert td.collate_fn is not None and td.batch_sampler_factory is not None
    sampler = td.batch_sampler_factory(batch_size=2, shuffle=True, drop_last=True, seed=0)
    batch = next(iter(sampler))
    assert all(isinstance(k, tuple) and len(k) == 2 for k in batch)
    collated = td.collate_fn([ds[k] for k in batch])
    assert list(collated) == ["prompts"] and len(collated["prompts"]) == 2


def test_select_rows_filters() -> None:
    rows = [
        {"utt_id": "a", "split": "train", "text_raw": "今日は晴れ", "asr_text": "今日は晴れ"},
        {"utt_id": "b", "split": "train", "text_raw": "今日は晴れ", "asr_text": "全然違う文章です"},
        {"utt_id": "c", "split": "train", "text_raw": ""},
        {"utt_id": "d", "split": "val", "text_raw": "x"},
        {"utt_id": "e", "split": "train", "text_raw": "明日"},
    ]
    got = [r["utt_id"] for r in select_rows(rows, max_text_asr_cer=0.2)]
    assert got == ["a", "e"]
    assert [r["utt_id"] for r in select_rows(rows)] == ["a", "b", "e"]
    many = [{"utt_id": str(i), "split": "train", "text_raw": "x"} for i in range(100)]
    a = [r["utt_id"] for r in select_rows(many, max_prompts=10, seed=1)]
    b = [r["utt_id"] for r in select_rows(many, max_prompts=10, seed=1)]
    assert a == b and len(a) == 20


def test_rejects_silence_padded_base(tmp_path: Path) -> None:
    rows = write_tiny(tmp_path)
    base = PrecomputedTtsDataset(
        rows,
        ShardStore(tmp_path / "latents"),
        open_speaker_store(tmp_path / "speaker"),
        CharTokenizer(),
        spec=SPEC,
        max_seq_len=512,
        pad_silence_frames=2,
        silence_latent=np.zeros(64, np.float32),
        min_ref_frames=4,
    )
    with pytest.raises(ValueError, match="pad_silence_frames"):
        RlPromptDataset(base, {"u0": "x"})
