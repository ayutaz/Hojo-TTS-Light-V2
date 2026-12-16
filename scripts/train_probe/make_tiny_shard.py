"""Build a tiny precomputed dataset (shard-v1) on a Mac for training-loop checks.

Steps:

1. Synthesize short Japanese sentences with macOS ``say`` (3+ ja_JP voices, or rate
   variants of Kyoko when fewer voices exist) and convert them to 24 kHz mono wav with
   ffmpeg. Texts and speakers go to a transcripts JSONL read by the ``audio_dir`` source
   (``{"path", "text", "speaker", "utt_id"}``).
2. Write a pipeline YAML into the output directory and run
   ``python -m hojo_jp.data.pipeline`` (energy trim, Mecari text, no quality/ASR,
   CPU VAE + ECAPA from the local HF snapshot).
3. Run ``--postprocess`` with ``ratios: {train: 1.0}`` so that every utterance lands in
   ``train`` (``splits/assignments.jsonl``).
4. Print a summary (frames, speaker norms, split / voice cluster distribution, VAE sha256).

Usage (from anywhere; the pipeline is run with the repository as cwd)::

    .venv/bin/python scripts/train_probe/make_tiny_shard.py --out /path/to/tiny_shard --overwrite
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

DEFAULT_HF_DIR = (
    Path.home()
    / ".cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots"
    / "5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3"
)
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
PREFERRED_VOICES = ("Kyoko", "Eddy", "Flo", "Reed", "Sandy", "Shelley", "Rocko")

#: 2-5 second sentences; several contain the newly added kana (ホ ヨ ザ ヲ ぬ ...).
SENTENCES: tuple[str, ...] = (
    "ホテルのロビーで友達を待っています。",
    "ヨットが静かな海に浮かんでいます。",
    "ザルに入れた野菜を水で洗いました。",
    "ヲタク仲間と週末に映画を見ます。",
    "ぬいぐるみを抱いて眠りました。",
    "今日は朝から雨が降っています。",
    "駅の近くに新しいパン屋ができました。",
    "この本はとても面白かったです。",
    "ホームで電車を待つ人が多いです。",
    "夜になると星がよく見えます。",
    "ザクロの実は少し酸っぱいです。",
    "温かいお茶を一杯ください。",
    "ヨーグルトに蜂蜜をかけて食べます。",
    "ぬるいお風呂にゆっくり入ります。",
    "明日の会議は十時に始まります。",
    "公園の桜がきれいに咲きました。",
)


@dataclass(frozen=True)
class Speaker:
    key: str  # speaker_key / directory name
    voice: str  # argument of ``say -v``
    rate: int | None  # words per minute (None = voice default)


def list_ja_voices() -> list[str]:
    """Names of the installed ja_JP voices of ``say``."""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    names: list[str] = []
    for line in out.splitlines():
        m = re.match(r"^(.*?)\s+([a-z]{2}_[A-Z]{2})\s+#", line)
        if m and m.group(2) == "ja_JP":
            names.append(m.group(1).strip())
    return names


def pick_speakers(n: int) -> list[Speaker]:
    """``n`` speakers: preferred ja_JP voices first, then Kyoko rate variants."""
    voices = list_ja_voices()
    base = {v.split(" (")[0]: v for v in voices}
    ordered = [base[name] for name in PREFERRED_VOICES if name in base]
    ordered += [v for v in voices if v not in ordered]
    speakers = [
        Speaker(key=re.sub(r"[^A-Za-z0-9]+", "", v.split(" (")[0]).lower(), voice=v, rate=None)
        for v in ordered[:n]
    ]
    if not speakers and not voices:
        raise RuntimeError("no ja_JP voice found in `say -v '?'`")
    fallback = base.get("Kyoko", ordered[0])
    for rate in (150, 230, 120, 260):
        if len(speakers) >= n:
            break
        speakers.append(Speaker(key=f"kyoko_r{rate}", voice=fallback, rate=rate))
    return speakers


def synthesize(speakers: list[Speaker], per_speaker: int, wav_root: Path) -> Path:
    """Write ``<wav_root>/<speaker>/<nn>.wav`` (24 kHz mono) and ``transcripts.jsonl``."""
    wav_root.mkdir(parents=True, exist_ok=True)
    need = len(speakers) * per_speaker
    if need > len(SENTENCES):
        raise ValueError(f"need {need} sentences, only {len(SENTENCES)} available")
    rows: list[dict[str, Any]] = []
    idx = 0
    for spk in speakers:
        (wav_root / spk.key).mkdir(exist_ok=True)
        for j in range(per_speaker):
            text = SENTENCES[idx]
            idx += 1
            rel = f"{spk.key}/{j:02d}.wav"
            aiff = wav_root / spk.key / f"{j:02d}.aiff"
            cmd = ["say", "-v", spk.voice, "-o", str(aiff)]
            if spk.rate is not None:
                cmd += ["-r", str(spk.rate)]
            subprocess.run([*cmd, text], check=True)
            subprocess.run(
                [FFMPEG, "-y", "-loglevel", "error", "-i", str(aiff)]
                + ["-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(wav_root / rel)],
                check=True,
            )
            aiff.unlink()
            rows.append(
                {"path": rel, "text": text, "speaker": spk.key, "utt_id": f"{spk.key}/{j:02d}"}
            )
    transcripts = wav_root / "transcripts.jsonl"
    with transcripts.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return transcripts


def pipeline_config(out: Path, wav_root: Path, transcripts: Path, hf_dir: Path) -> dict[str, Any]:
    return {
        "name": "tiny-shard-mac",
        "output_dir": str(out),
        "source": {
            "kind": "audio_dir",
            "root": str(wav_root),
            "name": "tiny",
            "transcripts": str(transcripts),
            "patterns": ["*/*.wav"],
            "shard_name": "tiny-say",
        },
        "shard_size": 64,
        "batch_size": 16,
        "stages": {
            "resample": {"target_sample_rate": 24000},
            "trim": {"method": "energy"},
            "loudness": {"target_lufs": -23.0},
            "length": {"min_sec": 1.0, "max_sec": 20.0},
            "text": {"analyzer": "hojo_text"},
            # quality (DNSMOS download) and asr (Whisper) are left out on purpose.
            "features": {
                "device": "cpu",
                "batch_size": 8,
                "vae_dir": str(hf_dir / "cuda" / "audio_vae"),
                "speaker_dir": str(hf_dir / "cuda" / "speaker_encoder"),
            },
        },
        "runtime": {
            "postprocess": {
                # Only a train split: eval splits with ratio > 0 would steal a whole
                # speaker group from this tiny set (ensure_nonempty fallback).
                "ratios": {"train": 1.0},
                "seed": 0,
            }
        },
    }


def run_pipeline(config_path: Path, *extra: str) -> None:
    cmd = [sys.executable, "-m", "hojo_jp.data.pipeline", "--config", str(config_path), *extra]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def read_idx(store: Path) -> list[tuple[str, int]]:
    """``(utterance_id, rows)`` of every ``shard-*.idx`` of a store."""
    rows: list[tuple[str, int]] = []
    for idx in sorted(store.glob("shard-*.idx")):
        for line in idx.read_text("utf-8").splitlines():
            if line.strip():
                uid, _offset, n = line.split("\t")
                rows.append((uid, int(n)))
    return rows


def summarize(out: Path) -> None:
    from hojo_jp.data.pipeline.writer import ShardStoreReader

    manifest = [
        json.loads(line)
        for p in sorted((out / "manifest").glob("shard-*.jsonl"))
        for line in p.read_text("utf-8").splitlines()
        if line.strip()
    ]
    assignments = {
        row["utterance_id"]: row
        for row in (
            json.loads(line)
            for line in (out / "splits" / "assignments.jsonl").read_text("utf-8").splitlines()
            if line.strip()
        )
    }
    meta = json.loads((out / "latents" / "meta.json").read_text("utf-8"))
    frames = dict(read_idx(out / "latents"))
    speaker = ShardStoreReader(out / "speaker")

    print("\n=== tiny shard summary ===")
    print(f"out: {out}")
    print(f"utterances: {len(manifest)}")
    print(f"{'utterance_id':<28}{'speaker':<10}{'dur':>6}{'frames':>8}{'|spk|':>8}  split/cluster")
    cluster_of_speaker: dict[str, set[Any]] = {}
    for row in manifest:
        uid = row["utterance_id"]
        norm = float(np.linalg.norm(speaker.read(uid)[0].astype(np.float32)))
        a = assignments.get(uid, {})
        cluster_of_speaker.setdefault(row["speaker_id"], set()).add(a.get("voice_cluster_id"))
        print(
            f"{uid:<28}{row['speaker_id']:<10}{row['duration']:>6.2f}{frames.get(uid, -1):>8}"
            f"{norm:>8.4f}  {a.get('split')}/{a.get('voice_cluster_id')}"
        )
    print("split:", dict(Counter(str(a["split"]) for a in assignments.values())))
    print(
        "voice_cluster_id:", dict(Counter(str(a["voice_cluster_id"]) for a in assignments.values()))
    )
    consistent = all(len(c) == 1 for c in cluster_of_speaker.values())
    print(f"same speaker -> same voice_cluster_id: {consistent}")
    print(f"vae_checkpoint_sha256: {meta.get('vae_checkpoint_sha256')}")
    print(
        f"latent_dim={meta.get('latent_dim')} dtype={meta.get('dtype')} "
        f"frame_rate={meta.get('frame_rate')}"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, type=Path, help="output dataset directory")
    p.add_argument("--work", type=Path, help="wav directory (default: <out>/_wav)")
    p.add_argument("--hf-dir", type=Path, default=DEFAULT_HF_DIR, help="HF snapshot of Hojo")
    p.add_argument("--overwrite", action="store_true", help="delete --out if it exists")
    p.add_argument("--speakers", type=int, default=4, help="number of speakers (>= 3)")
    p.add_argument("--per-speaker", type=int, default=3, help="utterances per speaker")
    args = p.parse_args()

    out: Path = args.out.expanduser().resolve()
    work: Path = (args.work or out / "_wav").expanduser().resolve()
    hf_dir: Path = args.hf_dir.expanduser().resolve()
    if out.exists():
        if not args.overwrite:
            p.error(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)
    if work.exists():
        shutil.rmtree(work)
    for sub in ("audio_vae", "speaker_encoder"):
        if not (hf_dir / "cuda" / sub / "model.safetensors").is_file():
            p.error(f"missing {hf_dir / 'cuda' / sub / 'model.safetensors'}")
    out.mkdir(parents=True)

    t0 = time.perf_counter()
    speakers = pick_speakers(max(3, args.speakers))
    print("speakers:", [(s.key, s.voice, s.rate) for s in speakers], flush=True)
    transcripts = synthesize(speakers, args.per_speaker, work)
    t_say = time.perf_counter() - t0

    config_path = out / "pipeline.yaml"
    config = pipeline_config(out, work, transcripts, hf_dir)
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), "utf-8")
    t1 = time.perf_counter()
    run_pipeline(config_path)
    t_pipe = time.perf_counter() - t1
    t2 = time.perf_counter()
    run_pipeline(config_path, "--postprocess")
    t_post = time.perf_counter() - t2

    summarize(out)
    print(
        f"time: say+ffmpeg {t_say:.1f}s, pipeline {t_pipe:.1f}s, postprocess {t_post:.1f}s, "
        f"total {time.perf_counter() - t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
