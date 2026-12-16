"""CuteTTS latent を線形(アフィン)写像で Hojo latent に変換できるかを調べる（CPU）。

    python scripts/research/vae_latent_map.py --cute <CuteTTS snap> --hojo <Hojo snap> --wav *.wav --out <dir>

クリップ単位で学習/評価を分け、評価クリップで R2 と、写像後 latent を Hojo decoder で
復号した音声の mel L1 / speaker cos を出す。
"""

import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vae_compat_check import (AudioVAE, FbankECAPAEncoder, cos, decode, encode,  # noqa: E402
                              load_component, mel_l1, spk)

ap = argparse.ArgumentParser()
ap.add_argument("--cute", type=Path, required=True)
ap.add_argument("--hojo", type=Path, required=True)
ap.add_argument("--wav", type=Path, nargs="+", required=True)
ap.add_argument("--ridge", type=float, default=1e-2)
a = ap.parse_args()

cute, _ = load_component(AudioVAE, a.cute / "weights" / "audio_vae", "audio_vae")
hojo, _ = load_component(AudioVAE, a.hojo / "cuda" / "audio_vae", "audio_vae")
spk_h, _ = load_component(FbankECAPAEncoder, a.hojo / "cuda" / "speaker_encoder", "speaker_encoder")

clips = []
for p in a.wav:
    w, sr = sf.read(str(p), dtype="float32", always_2d=True)
    w = torchaudio.functional.resample(torch.from_numpy(w.mean(1)), sr, 24000)
    w = w / w.abs().max().clamp_min(1e-6) * 0.9
    clips.append((p.name, w, encode(cute, w), encode(hojo, w)))

test = clips[1::4]  # 4本に1本を評価用
train = [c for c in clips if all(c is not t for t in test)]
X = torch.cat([c[2] for c in train]).double()
Y = torch.cat([c[3] for c in train]).double()
X1 = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype)], 1)
W = torch.linalg.solve(X1.T @ X1 + a.ridge * torch.eye(65, dtype=X.dtype), X1.T @ Y)
print(f"train clips={len(train)} frames={len(X)}, test clips={len(test)}")

def r2(pred, y):
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())

Xt = torch.cat([c[2] for c in test]).double()
Yt = torch.cat([c[3] for c in test]).double()
pt = torch.cat([Xt, torch.ones(len(Xt), 1, dtype=Xt.dtype)], 1) @ W
print("affine R2 train=%.3f test=%.3f" % (r2(X1 @ W, Y), r2(pt, Yt)))
print("identity (no map) R2 test=%.3f" % r2(Xt, Yt))

for name, w, lc, lh in test:
    mapped = (torch.cat([lc.double(), torch.ones(len(lc), 1, dtype=torch.float64)], 1) @ W).float()
    e0 = spk(spk_h, w)
    res = {}
    for k, lat, dec in (("cc", lc, cute), ("hh", lh, hojo), ("c->hojoDec", lc, hojo), ("map(c)->hojoDec", mapped, hojo)):
        y = decode(dec, lat)
        n = min(len(w), len(y))
        res[k] = (round(mel_l1(w[:n], y[:n]), 3), round(cos(e0, spk(spk_h, y)), 3))
    res["mel_L1(cc vs hh)"] = round(mel_l1(decode(cute, lc), decode(hojo, lh)), 3)
    print(name, "(mel_L1 vs orig, spkcos):", res)
