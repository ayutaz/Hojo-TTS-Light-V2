"""Replay of English / Chinese in the training data (EXP-022): language-aware rendering,
the pipeline join of ``text_rendered``, mixing by language in hours, and j2_replay.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.train.config import load_config
from hojo_jp.train.datasets import (
    FRAME_RATE_HZ,
    PrecomputedTtsDataset,
    ShardStore,
    SourceMixer,
    load_pipeline_rows,
    make_source_mixer,
    render_row,
)
from hojo_jp.train.model_builder import HOJO_VAE_SHA256
from hojo_jp.train.packing import PromptSpec

from .hojo_fakes import CharTokenizer, write_shard_store

REPO = Path(__file__).resolve().parents[2]
SPEC = PromptSpec(
    prefix_ids=(5, 6, 7),
    after_speaker_ids=(8, 9),
    text_template="<|im_end|>\ntext input:\n{text}\n<|endofprompt|>",
    audio_pad_token_id=0,
    pad_token_id=1,
    ignore_index=-100,
)


# -- render_row ------------------------------------------------------------------------------


def test_render_row_uses_raw_text_for_english_even_with_an_analysis() -> None:
    row = {
        "language": "en",
        "text_rendered": "Hello, World!",
        "frontend_id": "upstream-raw-en-r1",
        "analysis": {"tokens": []},  # e.g. Mecari ran on it by mistake: must be ignored
    }
    assert render_row(row, "D") == ("Hello, World!", "upstream-raw-en-r1")


def test_render_row_non_japanese_needs_frontend_id() -> None:
    with pytest.raises(KeyError):
        render_row({"language": "zh", "text_rendered": "你好"}, "D")


def test_render_row_japanese_prerendered_unchanged() -> None:
    row = {"text_rendered": "テ'スト", "frontend_id": "pre-D+abc"}  # no language: ja
    assert render_row(row, "D") == ("テ'スト", "pre-D+abc")


# -- pipeline join -----------------------------------------------------------------------------


def test_load_pipeline_rows_joins_rendered_text(tmp_path: Path) -> None:
    root = tmp_path / "pipe"
    for d in ("manifest", "text", "splits", "shards"):
        (root / d).mkdir(parents=True)
    (root / "shards" / "shard-00000.done.json").write_text("{}")
    rows = [
        {"utterance_id": "e:1", "speaker_id": "s", "text_raw": "Hi", "language": "en"},
        {
            "utterance_id": "z:1",
            "speaker_id": "s",
            "text_raw": "你好",
            "language": "zh",
            "text_rendered": "你好。",  # manifest wins over text/
            "frontend_id": "upstream-raw-zh-r1",
        },
    ]
    (root / "manifest" / "shard-00000.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )
    text = [
        {"utterance_id": "e:1", "text_rendered": "Hi", "frontend_id": "upstream-raw-en-r1"},
        {"utterance_id": "z:1", "text_rendered": "x", "frontend_id": "upstream-raw-zh-r1"},
    ]
    (root / "text" / "shard-00000.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in text), "utf-8"
    )
    (root / "splits" / "assignments.jsonl").write_text("")
    out = {r["utterance_id"]: r for r in load_pipeline_rows(root)}
    assert render_row(out["e:1"], "D") == ("Hi", "upstream-raw-en-r1")
    assert render_row(out["z:1"], "D") == ("你好。", "upstream-raw-zh-r1")


# -- mixing by hours -----------------------------------------------------------------------------


def test_mixer_hours_unit_matches_time_shares() -> None:
    # ja: 80 utterances of 50 frames (4 s); en: 20 of 100 frames (8 s); zh: 20 of 25 frames (2 s)
    sources = ["ja"] * 80 + ["en"] * 20 + ["zh"] * 20
    frames = [50] * 80 + [100] * 20 + [25] * 20
    weights = {"ja": 0.85, "en": 0.075, "zh": 0.075}
    mixer = SourceMixer(sources, weights, seed=0, frames=frames, unit="hours")
    secs: dict[str, float] = {"ja": 0.0, "en": 0.0, "zh": 0.0}
    for epoch in range(5):
        for i in mixer.indices(epoch):
            secs[sources[i]] += frames[i] / FRAME_RATE_HZ
    total = sum(secs.values())
    for k, w in weights.items():
        assert secs[k] / total == pytest.approx(w, abs=0.01)
    summary = mixer.summary()
    assert summary["unit"] == "hours"
    assert summary["sources"]["en"]["hours_share"] == pytest.approx(0.075, abs=0.01)
    # by utterances the short zh clips would get only 7.5% of the draws but ~4% of the time
    by_utt = SourceMixer(sources, weights, seed=0, frames=frames)
    assert by_utt.counts["zh"] == by_utt.counts["en"]
    assert by_utt.summary()["sources"]["zh"]["hours_share"] < 0.05


def test_mixer_hours_needs_frames_and_known_unit() -> None:
    with pytest.raises(ValueError, match="frames"):
        SourceMixer(["ja", "en"], {"ja": 1, "en": 1}, unit="hours")
    with pytest.raises(ValueError, match="source_weight_unit"):
        SourceMixer(["ja", "en"], {"ja": 1, "en": 1}, frames=[1, 1], unit="seconds")


def test_mixer_hours_zero_weight_drops_a_language() -> None:
    mixer = SourceMixer(
        ["ja", "ja", "en"], {"ja": 1.0, "en": 0.0}, frames=[10, 10, 10], unit="hours"
    )
    assert mixer.counts == {"en": 0, "ja": 3}


# -- dataset with three languages ------------------------------------------------------------


def _replay_data(tmp_path: Path) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []
    latents: dict[str, np.ndarray] = {}
    spk: dict[str, np.ndarray] = {}
    plan = [("ja", 12, 20), ("en", 4, 30), ("zh", 4, 15)]
    for lang, n, frames in plan:
        for i in range(n):
            uid = f"{lang}:{i}"
            latents[uid] = rng.normal(size=(frames, 64))
            v = rng.normal(size=256)
            spk[uid] = v / np.linalg.norm(v)
            row: dict[str, Any] = {
                "utterance_id": uid,
                "speaker_id": f"{lang}-spk{i % 2}",
                "voice_cluster_id": f"{lang}-vc{i % 2}",
                "split": "train",
                "language": lang,
            }
            if lang == "ja":
                row.update(text_rendered=f"テ'スト{i}", frontend_id="mecari-D+abc")
            else:
                row.update(text_rendered=f"text {i}", frontend_id=f"upstream-raw-{lang}-r1")
            rows.append(row)
    write_shard_store(tmp_path / "latents", latents, 64, {"vae_checkpoint_sha256": HOJO_VAE_SHA256})
    write_shard_store(tmp_path / "speaker", spk, 256, {"embedding_dim": 256})
    return rows


def test_dataset_mixes_languages_by_hours(tmp_path: Path) -> None:
    rows = _replay_data(tmp_path)
    ds = PrecomputedTtsDataset(
        rows,
        ShardStore(tmp_path / "latents"),
        ShardStore(tmp_path / "speaker"),
        CharTokenizer(),
        spec=SPEC,
        max_seq_len=512,
        max_target_frames=60,
        max_ref_frames=40,
        min_ref_frames=4,
        source_key="language",
    )
    assert ds.stats.kept == 20
    assert set(ds.stats.frontend_ids) == {
        "mecari-D+abc",
        "upstream-raw-en-r1",
        "upstream-raw-zh-r1",
    }
    mixer = make_source_mixer(
        ds,
        {"ja": 0.85, "en": 0.075, "zh": 0.075},
        samples_per_epoch=400,
        seed=1,
        unit="hours",
    )
    assert mixer is not None
    shares = {k: v["hours_share"] for k, v in mixer.summary()["sources"].items()}
    assert shares["ja"] == pytest.approx(0.85, abs=0.01)
    assert shares["en"] == pytest.approx(0.075, abs=0.01)
    item = ds[(ds.sources().index("en"), 0)]
    assert item["meta"]["frontend_id"] == "upstream-raw-en-r1"
    assert item["meta"]["text"].startswith("text ")


# -- config --------------------------------------------------------------------------------------


def test_j2_replay_config() -> None:
    cfg = load_config(REPO / "configs" / "train" / "j2_replay.yaml", ["data.kwargs.data_dir=/x"])
    kw = cfg.data.kwargs
    assert kw["source_key"] == "language"
    assert kw["source_weight_unit"] == "hours"
    assert kw["source_weights"] == {"ja": 0.85, "en": 0.075, "zh": 0.075}
    assert sum(kw["source_weights"].values()) == pytest.approx(1.0)
    # J1 から続ける: the exported J1 package, already kana-extended, for model and data alike
    assert cfg.model.kwargs["hf_dir"] == kw["hf_dir"]
    assert "j1_prod" in str(kw["hf_dir"])
    assert cfg.model.kwargs["tokenizer_extension"] is False and kw["tokenizer_extension"] is False
    assert cfg.precision.master_dtype == "fp32"
    assert cfg.scheduler.total_steps == cfg.run.max_steps
    assert 100 <= (cfg.scheduler.warmup_steps or 0) < cfg.run.max_steps // 10
    hooks = cfg.eval.hooks
    assert hooks and "hojo_ja" in hooks[0].kwargs["eval_set"]  # evaluation stays Japanese


def test_j3_replay_config() -> None:
    cfg = load_config(REPO / "configs" / "train" / "j3_replay.yaml", ["data.kwargs.data_dir=/x"])
    kw = cfg.data.kwargs
    assert kw["source_key"] == "language" and kw["source_weight_unit"] == "hours"
    assert kw["source_weights"] == {"ja": 0.6, "en": 0.2, "zh": 0.2}
    assert sum(kw["source_weights"].values()) == pytest.approx(1.0)
    # J2 から続ける
    assert cfg.model.kwargs["hf_dir"] == kw["hf_dir"]
    assert "j2_replay" in str(kw["hf_dir"])
    assert cfg.model.kwargs["tokenizer_extension"] is False and kw["tokenizer_extension"] is False
    assert cfg.scheduler.total_steps == cfg.run.max_steps


def test_j4_stop_config() -> None:
    cfg = load_config(REPO / "configs" / "train" / "j4_stop.yaml", ["data.kwargs.data_dir=/x"])
    kw = cfg.data.kwargs
    assert kw["pad_silence_frames"] == 0 and kw["silence_latent"] is None
    assert kw["source_weights"] == {"ja": 0.6, "en": 0.2, "zh": 0.2}
    assert cfg.model.kwargs["hf_dir"] == kw["hf_dir"] and "j3_replay" in str(kw["hf_dir"])
    assert cfg.scheduler.total_steps == cfg.run.max_steps == 15000


def test_j5_floor_config() -> None:
    cfg = load_config(REPO / "configs" / "train" / "j5_floor.yaml", ["data.kwargs.data_dir=/x"])
    kw = cfg.data.kwargs
    assert kw["pad_silence_frames"] == 2 and kw["pad_mode"] == "floor"
    assert kw["silence_latent"] == "auto"
    assert cfg.model.kwargs["hf_dir"] == kw["hf_dir"] and "j4_stop" in str(kw["hf_dir"])
    assert cfg.scheduler.total_steps == cfg.run.max_steps == 10000


@pytest.mark.parametrize(
    ("name", "orig", "extra_excluded"),
    [
        ("nj1_prod", "j1_prod", {"libritts_r", "emilia_yodas_en", "aishell3", "emilia_yodas_zh"}),
        ("nj2_replay", "j2_replay", {"emilia_yodas_zh"}),
        ("nj3_replay", "j3_replay", set()),
        ("nj4_stop", "j4_stop", set()),
    ],
)
def test_no_jsut_configs_follow_the_j_lineage(name: str, orig: str, extra_excluded: set) -> None:
    """NJ1-NJ4 are J1-J4 without JSUT: same recipe, the previous NJ stage as the start."""
    cfg = load_config(REPO / "configs" / "train" / f"{name}.yaml", ["data.kwargs.data_dir=/x"])
    ref = load_config(REPO / "configs" / "train" / f"{orig}.yaml", ["data.kwargs.data_dir=/x"])
    kw, rkw = cfg.data.kwargs, ref.data.kwargs
    assert set(kw["exclude_sources"]) == {"jsut"} | extra_excluded
    for key in ("pad_silence_frames", "silence_latent", "source_weights", "source_key", "style"):
        assert kw.get(key) == rkw.get(key), key
    assert cfg.optim.lr == ref.optim.lr and cfg.run.seed == ref.run.seed
    assert cfg.scheduler.total_steps == ref.scheduler.total_steps == cfg.run.max_steps
    assert cfg.model.kwargs["hf_dir"] == kw["hf_dir"]
    if name != "nj1_prod":
        assert "/export/nj" in str(kw["hf_dir"])
    assert cfg.checkpoint.every == ref.checkpoint.every
