"""CuteTTS と Hojo-TTS-Light-V2 の Audio VAE / Speaker Encoder の振る舞い互換性を調べる（CPU）。

使い方（リポジトリのコードを import するが、変更はしない）:
    python scripts/research/vae_compat_check.py \
        --cute  <OPPOer/CuteTTS snapshot> --hojo <HojoAI/Hojo-TTS-Light-V2 snapshot> \
        --ds <tts-dataset/cutetts-ja-latents snapshot> --wav a.wav b.wav ... --out <作業dir>

出力: 数値を標準出力へ。復号した音声は --out にだけ書く（リポジトリへ置かない）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from safetensors.torch import load_file

REPO = Path(__file__).resolve().parents[2]
CODEC = REPO / "model" / "audio_codec" / "model"


def _load_codec_modules():
    # model/__init__.py は推論APIを import して重いので、codec の3ファイルだけを読み込む。
    for name in ("model", "model.audio_codec", "model.audio_codec.model"):
        sys.modules.setdefault(name, types.ModuleType(name))
    mods = {}
    for stem in ("vae", "audio_vae", "speaker_encoder"):
        name = f"model.audio_codec.model.{stem}"
        spec = importlib.util.spec_from_file_location(name, CODEC / f"{stem}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        mods[stem] = mod
    return mods["audio_vae"].AudioVAE, mods["speaker_encoder"].FbankECAPAEncoder


AudioVAE, FbankECAPAEncoder = _load_codec_modules()


def load_component(cls, folder: Path, component: str):
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg.pop("component") == component
    model = cls(**cfg)
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    return model.float().eval(), cfg


MEL = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=256, n_mels=80)


def logmel(w):
    return torch.log10(MEL(w).clamp_min(1e-5))


def mel_l1(a, b):
    n = min(a.shape[-1], b.shape[-1])
    return float((logmel(a[..., :n]) - logmel(b[..., :n])).abs().mean())


def rms_db(w):
    return float(20 * torch.log10(w.pow(2).mean().sqrt().clamp_min(1e-9)))


def spec_flatness(w):
    s = torch.stft(w, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs().pow(2) + 1e-12
    return float((torch.exp(torch.log(s).mean(0)) / s.mean(0)).mean())


@torch.no_grad()
def spk(enc, w24):
    w16 = torchaudio.functional.resample(w24, 24000, 16000)
    return enc(w16.unsqueeze(0))["embedding"][0]


def cos(a, b):
    return float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


@torch.no_grad()
def encode(vae, w):
    x = vae.preprocess(w.view(1, 1, -1))
    return vae.encode(x).mode()[0]  # [T, 64]


@torch.no_grad()
def decode(vae, lat):
    return vae.decode(lat.unsqueeze(0).float())[0, 0]


def read_shard(idx_path: Path, bin_path: Path, row_dim: int, limit: int):
    recs = []
    raw = np.memmap(bin_path, dtype=np.uint8, mode="r")
    for line in idx_path.read_text().splitlines()[:limit]:
        uid, off, frames = line.split("\t")
        off, frames = int(off), int(frames)
        arr = np.frombuffer(raw[off : off + frames * row_dim * 2], dtype=np.float16).reshape(frames, row_dim)
        recs.append((uid, arr.astype(np.float32)))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cute", type=Path, required=True)
    ap.add_argument("--hojo", type=Path, required=True)
    ap.add_argument("--ds", type=Path, required=True)
    ap.add_argument("--wav", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n_ds_decode", type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    cute, ccfg = load_component(AudioVAE, a.cute / "weights" / "audio_vae", "audio_vae")
    hojo, hcfg = load_component(AudioVAE, a.hojo / "cuda" / "audio_vae", "audio_vae")
    spk_c, _ = load_component(FbankECAPAEncoder, a.cute / "weights" / "speaker_encoder", "speaker_encoder") \
        if (a.cute / "weights" / "speaker_encoder" / "model.safetensors").exists() else (None, None)
    spk_h, _ = load_component(FbankECAPAEncoder, a.hojo / "cuda" / "speaker_encoder", "speaker_encoder")
    print("cute vae cfg diff:", {k: (ccfg[k], hcfg[k]) for k in ccfg if ccfg[k] != hcfg[k]})
    print("params cute enc/dec %.1fM/%.1fM, hojo enc/dec %.1fM/%.1fM" % tuple(
        sum(p.numel() for p in m.parameters()) / 1e6 for m in (cute.encoder, cute.decoder, hojo.encoder, hojo.decoder)))

    # ---- 1) 実音声を両方で encode / decode ----
    rows, Lc, Lh = [], [], []
    for p in a.wav:
        w, sr = sf.read(str(p), dtype="float32", always_2d=True)
        w = torchaudio.functional.resample(torch.from_numpy(w.mean(1)), sr, 24000)
        w = w / w.abs().max().clamp_min(1e-6) * 0.9
        lc, lh = encode(cute, w), encode(hojo, w)
        Lc.append(lc); Lh.append(lh)
        out = {
            "cc": decode(cute, lc), "hh": decode(hojo, lh),
            "c->hojoDec": decode(hojo, lc), "h->cuteDec": decode(cute, lh),
        }
        e0 = spk(spk_h, w)
        r = {
            "file": p.name, "T": lc.shape[0],
            "lat_relL2(h-c)/c": float((lh - lc).norm() / lc.norm()),
            "lat_cos": cos(lc, lh),
            "perdim_corr_mean": float(np.mean([np.corrcoef(lc[:, d], lh[:, d])[0, 1] for d in range(64)])),
        }
        for k, y in out.items():
            n = min(len(w), len(y))
            r[f"mel_L1[{k}]"] = mel_l1(w[:n], y[:n])
            r[f"spkcos[{k}]"] = cos(e0, spk(spk_h, y))
            r[f"rms_dB[{k}]"] = rms_db(y)
            sf.write(str(a.out / f"{p.stem}.{k.replace('->', '_to_')}.wav"), y.numpy(), 24000)
        r["mel_L1[cc vs c->hojoDec]"] = mel_l1(out["cc"], out["c->hojoDec"])
        r["rms_dB[orig]"] = rms_db(w)
        if spk_c is not None:
            r["spk_enc_cos(cute vs hojo weights)"] = cos(spk(spk_c, w), e0)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))

    Lc, Lh = torch.cat(Lc), torch.cat(Lh)
    print("latent stats on real audio: cute mean %.4f std %.4f | hojo mean %.4f std %.4f" % (
        Lc.mean(), Lc.std(), Lh.mean(), Lh.std()))
    # 最良の 1対1 対応（置換）でも相関が出るかと、線形写像で説明できるか
    corr = np.corrcoef(Lc.T.numpy(), Lh.T.numpy())[:64, 64:]
    print("max |corr| per cute dim: mean %.3f min %.3f (diag mean %.3f)" % (
        np.abs(corr).max(1).mean(), np.abs(corr).max(1).min(), np.abs(np.diag(corr)).mean()))
    n = Lc.shape[0] // 2
    X = torch.cat([Lc, torch.ones(len(Lc), 1)], 1).double()
    W = torch.linalg.lstsq(X[:n], Lh[:n].double()).solution
    pred = X[n:] @ W
    r2 = 1 - ((pred - Lh[n:].double()) ** 2).sum() / ((Lh[n:].double() - Lh[n:].double().mean(0)) ** 2).sum()
    print("affine map cute->hojo latent: held-out R2 = %.4f" % float(r2))
    # 線形写像で写した latent を Hojo decoder に入れて救えるか（最後の音声で）
    lc_last = torch.cat([Lc[-rows[-1]["T"]:], torch.ones(rows[-1]["T"], 1)], 1).double() @ W
    y = decode(hojo, lc_last.float())
    print("affine-mapped cute latent -> hojo dec: mel_L1 vs orig = %.3f" % mel_l1(w[: len(y)], y[: len(w)]))

    # ---- 2) データセット latent ----
    ds = a.ds
    meta = json.loads((ds / "latents-v2" / "meta.json").read_text())
    print("dataset latents meta:", meta)
    recs = read_shard(ds / "latents-v2" / "shard-00002.idx", ds / "latents-v2" / "shard-00002.bin", 64, 100000)
    allf = np.concatenate([x for _, x in recs])
    fr = np.array([x.shape[0] for _, x in recs])
    print("latents-v2/shard-00002: n_utt=%d frames total=%d (%.2fh) per-utt frames median=%d min=%d max=%d" % (
        len(recs), fr.sum(), fr.sum() / 12.5 / 3600, np.median(fr), fr.min(), fr.max()))
    print("  value mean %.4f std %.4f min %.2f max %.2f absmax-per-dim-median %.2f nan=%d" % (
        allf.mean(), allf.std(), allf.min(), allf.max(), np.median(np.abs(allf).max(0)), np.isnan(allf).sum()))
    spk_recs = dict(read_shard(ds / "speaker-v2" / "shard-00000.idx", ds / "speaker-v2" / "shard-00000.bin", 256, 10**7))
    norms = np.linalg.norm(np.stack(list(spk_recs.values()))[:, 0], axis=1)
    print("speaker-v2/shard-00000: n=%d dim=256 L2 norm mean %.4f min %.4f max %.4f" % (
        len(spk_recs), norms.mean(), norms.min(), norms.max()))
    picks = [r for r in recs if 40 <= r[1].shape[0] <= 150 and r[0] in spk_recs][: a.n_ds_decode]
    for uid, lat in picks:
        lat = torch.from_numpy(lat)
        yc, yh = decode(cute, lat), decode(hojo, lat)
        e_ds = torch.from_numpy(spk_recs[uid][0])
        rr = {
            "uid_tail": uid[-24:], "T": lat.shape[0],
            "rms_dB cuteDec/hojoDec": (rms_db(yc), rms_db(yh)),
            "flatness cuteDec/hojoDec": (spec_flatness(yc), spec_flatness(yh)),
            "mel_L1(cuteDec vs hojoDec)": mel_l1(yc, yh),
            "spkcos(stored emb, cuteDec)": cos(e_ds, spk(spk_h, yc)),
            "spkcos(stored emb, hojoDec)": cos(e_ds, spk(spk_h, yh)),
            "re-encode relL2 hojoEnc(cuteDec) vs lat": float((encode(hojo, yc)[: lat.shape[0]] - lat).norm() / lat.norm()),
            "re-encode relL2 cuteEnc(cuteDec) vs lat": float((encode(cute, yc)[: lat.shape[0]] - lat).norm() / lat.norm()),
        }
        print(json.dumps(rr))
        sf.write(str(a.out / f"ds_{uid[-12:-4]}.cuteDec.wav"), yc.numpy(), 24000)
        sf.write(str(a.out / f"ds_{uid[-12:-4]}.hojoDec.wav"), yh.numpy(), 24000)


if __name__ == "__main__":
    main()
