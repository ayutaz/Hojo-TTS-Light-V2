"""Silence-tail padding and stop-label placement probe.

Checks (no official code is modified):
  1. mu of pure digital silence encoded by the frozen Hojo AudioVAE.
  2. wav-level padding (N*1920 zero samples appended before encoding) -> are the
     tail latents close to the pure-silence mu?
  3. where the official _compile_batch puts the stop label with / without padding.
  4. max_seq_len truncation: is a stop label placed at the cut position?
  5. one optimizer step on the padded batch stays finite.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

HOP = 1920


def stop_rows(batch):
    out = []
    for b in range(batch["stop_labels"].shape[0]):
        m = batch["audio_loss_mask"][b]
        idx = m.nonzero().flatten()
        stop = batch["stop_labels"][b].nonzero().flatten().tolist()
        out.append({"target_frames": int(m.sum()), "loss_mask_first_last": [int(idx[0]), int(idx[-1])],
                    "stop_index": stop, "seq_len": int(batch["attention_mask"][b].sum())})
    return out


def main(pad_frames: int = 6):
    model = C.build_model("fp32")
    model.eval()
    res = {"pad_frames": pad_frames}
    with torch.no_grad():
        sil = model._encode_wav_batch(torch.zeros(1, 24000 * 2), None)[0]  # [T,64]
    sil_mean = sil[2:-2].mean(0)
    res["silence_mu_frames"] = int(sil.shape[0])
    res["silence_mu_within_std"] = float(sil[2:-2].std(0).mean())
    res["silence_mu_norm"] = float(sil_mean.norm())

    rows = C.load_manifest()
    wavs = [torch.from_numpy(sf.read(str(p), dtype="float32")[0]) for p, _ in rows]
    per_utt = []
    with torch.no_grad():
        for w in wavs:
            plain = model._encode_wav_batch(w[None], None)[0]
            padded = model._encode_wav_batch(
                torch.cat([w, torch.zeros(pad_frames * HOP)])[None], None)[0]
            d_plain = (plain - sil_mean).norm(dim=-1)
            d_pad = (padded - sil_mean).norm(dim=-1)
            speech_ref = float(d_plain[len(d_plain) // 4: 3 * len(d_plain) // 4].median())
            n = plain.shape[0]
            per_utt.append({
                "frames_plain": n, "frames_padded": int(padded.shape[0]),
                "median_dist_to_silence_mid_utt": speech_ref,
                "dist_to_silence_last6_plain": [round(float(x), 2) for x in d_plain[-6:]],
                "dist_to_silence_tail_padded": [round(float(x), 2) for x in d_pad[-pad_frames:]],
                "prefix_change_after_padding_maxabs": float((padded[: n - 2] - plain[: n - 2]).abs().max()),
            })
    res["per_utterance"] = per_utt

    # official packing with and without wav-level padding
    def compile_(ws, max_len=None):
        old = model.max_seq_len
        if max_len:
            model.max_seq_len = max_len
        wav, lens = C._pad(ws)
        ref, rlen = C._pad([ws[{0: 1, 1: 0}.get(i, i)] for i in range(len(ws))])
        with torch.no_grad():
            b = model._compile_batch([t for _, t in rows[: len(ws)]], wav, lens, ref, rlen)
        model.max_seq_len = old
        return b

    res["stop_plain"] = stop_rows(compile_(wavs))
    padded_wavs = [torch.cat([w, torch.zeros(pad_frames * HOP)]) for w in wavs]
    pb = compile_(padded_wavs)
    res["stop_padded"] = stop_rows(pb)
    # truncation: cut every sample at 120 tokens (shorter than prompt+target)
    res["stop_truncated_max_seq_len_120"] = stop_rows(compile_(wavs, max_len=120))

    # one step on the padded batch
    C.bind_distilled_conditions(model, 0.0, 0.0)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5,
                            betas=(0.9, 0.95), weight_decay=0.01)
    torch.manual_seed(0)
    out = model._forward_multimodal_batch(**pb)
    out.loss.backward()
    res["padded_step"] = {"loss": float(out.loss), "fm": float(out.audio_diffusion_loss),
                          "stop": float(out.stop_loss), "finite": C.all_finite_grads(model)}
    opt.step()
    (C.WORK / "results").mkdir(parents=True, exist_ok=True)
    (C.WORK / "results" / "silence.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
