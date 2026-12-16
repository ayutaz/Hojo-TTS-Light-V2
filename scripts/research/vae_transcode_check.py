"""CuteTTS latent -> CuteTTS decoder -> Hojo encoder の「トランスコード」で Hojo latent を作れるかを調べる（CPU）。

    python scripts/research/vae_transcode_check.py --cute <CuteTTS snap> --hojo <Hojo snap> \
        --ds <cutetts-ja-latents snap> --wav *.wav

実音声では、Hojo で直接 encode した latent（hh）とトランスコード latent（tc）を比べる。
データセット latent では、トランスコード後に Hojo decoder で復号し、保存済み speaker 埋め込みと比べる。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_compat_check import (AudioVAE, FbankECAPAEncoder, cos, decode, encode,  # noqa: E402
                              load_component, mel_l1, read_shard, rms_db, spk)

ap = argparse.ArgumentParser()
ap.add_argument("--cute", type=Path, required=True)
ap.add_argument("--hojo", type=Path, required=True)
ap.add_argument("--ds", type=Path, required=True)
ap.add_argument("--wav", type=Path, nargs="+", required=True)
ap.add_argument("--n_ds", type=int, default=8)
a = ap.parse_args()

cute, _ = load_component(AudioVAE, a.cute / "weights" / "audio_vae", "audio_vae")
hojo, _ = load_component(AudioVAE, a.hojo / "cuda" / "audio_vae", "audio_vae")
spk_h, _ = load_component(FbankECAPAEncoder, a.hojo / "cuda" / "speaker_encoder", "speaker_encoder")

agg = {k: [] for k in ("hh_mel", "tc_mel", "cc_mel", "hh_spk", "tc_spk", "cc_spk", "tc_vs_hh_relL2", "tc_vs_hh_cos")}
for p in a.wav:
    w, sr = sf.read(str(p), dtype="float32", always_2d=True)
    w = torchaudio.functional.resample(torch.from_numpy(w.mean(1)), sr, 24000)
    w = w / w.abs().max().clamp_min(1e-6) * 0.9
    lc, lh = encode(cute, w), encode(hojo, w)
    yc = decode(cute, lc)
    lt = encode(hojo, yc[: len(w)])
    e0 = spk(spk_h, w)
    for k, y in (("hh", decode(hojo, lh)), ("tc", decode(hojo, lt)), ("cc", yc)):
        n = min(len(w), len(y))
        agg[f"{k}_mel"].append(mel_l1(w[:n], y[:n]))
        agg[f"{k}_spk"].append(cos(e0, spk(spk_h, y)))
    T = min(len(lt), len(lh))
    agg["tc_vs_hh_relL2"].append(float((lt[:T] - lh[:T]).norm() / lh[:T].norm()))
    agg["tc_vs_hh_cos"].append(cos(lt[:T], lh[:T]))
print(f"real audio n={len(a.wav)} (mean / min / max)")
for k, v in agg.items():
    print(f"  {k:16s} {np.mean(v):.3f} / {np.min(v):.3f} / {np.max(v):.3f}")

recs = read_shard(a.ds / "latents-v2" / "shard-00002.idx", a.ds / "latents-v2" / "shard-00002.bin", 64, 100000)
spk_recs = dict(read_shard(a.ds / "speaker-v2" / "shard-00000.idx", a.ds / "speaker-v2" / "shard-00000.bin", 256, 10**7))
picks = [r for r in recs if 40 <= r[1].shape[0] <= 150 and r[0] in spk_recs]
picks = picks[:: max(1, len(picks) // a.n_ds)][: a.n_ds]  # 1ゲームに偏らないよう間引く
res = []
for uid, lat in picks:
    lat = torch.from_numpy(lat)
    yc = decode(cute, lat)
    yt = decode(hojo, encode(hojo, yc))
    e = torch.from_numpy(spk_recs[uid][0])
    res.append((cos(e, spk(spk_h, yc)), cos(e, spk(spk_h, yt)), cos(e, spk(spk_h, decode(hojo, lat))),
                rms_db(yc), rms_db(yt), mel_l1(yc, yt)))
r = np.array(res)
print(f"dataset latents n={len(r)} games={len({u.split(':')[1] for u, _ in picks})} (mean / min)")
for i, k in enumerate(("spkcos(stored, cuteDec)", "spkcos(stored, transcode->hojoDec)", "spkcos(stored, raw->hojoDec)",
                       "rms_dB cuteDec", "rms_dB transcode", "mel_L1(cuteDec vs transcode)")):
    print(f"  {k:38s} {r[:, i].mean():.3f} / {r[:, i].min():.3f}")
