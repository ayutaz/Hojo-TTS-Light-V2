"""Mac smoke test wrapper for Hojo-TTS-Light V2 (no CUDA).

公式コード (model/, onnx/, utils/, infer.py) は変更せず、モデルを 1 回だけ読み込んで
複数の文 x 参照音声を合成し、wav と metrics.jsonl を書き出す。

backend:
  onnx     : onnx/cpu/engine.py の StreamingEngine (ORT: DiT/VAE/Qwen prefill+decode)。README の CPU 経路と同じ。
  torchcpu : 同じ CPU StreamingEngine で ONNX_* を全部 0 にした純 torch 経路 (diffusion_steps=1 のみ)。
  offline  : utils/infer_qwtts_rvq.generate_voice_clone (非ストリーミング, steps 1/2/4 可, --device cpu|mps)。

例:
  python scripts/smoke/run_smoke.py --backend onnx --hf_model $M \
      --sentences scripts/smoke/sentences.json --refs ja=ref_ja.wav en=ref_en.wav --out_dir out/onnx
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("onnx", "torchcpu", "offline"), required=True)
    p.add_argument("--hf_model", required=True)
    p.add_argument("--sentences", required=True, help="JSON: [{id, lang, script, text}]")
    p.add_argument("--refs", nargs="+", required=True, help="name=path.wav")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cpu", help="offline backend only: cpu or mps")
    p.add_argument("--diffusion_steps", type=int, default=1)
    p.add_argument("--stop_threshold", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=None, help="OMP/ORT intra-op threads")
    p.add_argument("--filter", default=None, help="only sentence ids containing this substring")
    return p.parse_args()


def peak_rss_gb():
    # macOS: ru_maxrss is bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def main():
    args = parse_args()
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        os.environ["ORT_INTRA_OP_THREADS"] = str(args.threads)
    # onnx/infer.py と同じ既定値。
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("ORT_INTRA_OP_THREADS", os.environ["OMP_NUM_THREADS"])
    os.environ.setdefault("ORT_INTER_OP_THREADS", "1")
    if args.backend == "torchcpu":
        for k in ("ONNX_DIT", "ONNX_VAE", "ONNX_QWEN", "ONNX_PREFILL"):
            os.environ[k] = "0"
    hf_model = Path(args.hf_model).expanduser().resolve()
    os.environ["HF_MODEL"] = str(hf_model)
    for path in (ROOT, ROOT / "onnx"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import soundfile as sf
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)

    import utils.infer_qwtts_rvq as offline
    from model.hf_load import load_model_from_hf

    sentences = json.loads(Path(args.sentences).read_text(encoding="utf-8"))
    if args.filter:
        sentences = [s for s in sentences if args.filter in s["id"]]
    refs = dict(r.split("=", 1) for r in args.refs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    load_args = argparse.Namespace(diffusion_steps=args.diffusion_steps)
    if args.backend == "offline":
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")
    model = load_model_from_hf(hf_model, load_args, torch.device("cpu"))
    model.to(device=device, dtype=torch.float32).eval()
    load_s = time.perf_counter() - t0
    print(
        f"[smoke] model loaded in {load_s:.1f}s on {device}, peak_rss={peak_rss_gb():.2f}GB",
        flush=True,
    )

    engine = None
    if args.backend in ("onnx", "torchcpu"):
        from cpu.engine import StreamingEngine

        engine = StreamingEngine(model, diffusion_steps=args.diffusion_steps, dit_mode="cached")
    options = dict(
        stop_threshold=args.stop_threshold,
        max_audio_seconds=300,
        max_decode_length=750,
        min_decode_length=1,
        n_samples=1,
        feedback="first",
        feedback_ema=0.0,
    )

    def synth(text, ref):
        """Return (waveform np.ndarray, metrics dict)."""
        metrics = {}
        if engine is not None:
            chunks = []
            started = time.perf_counter()
            with torch.inference_mode():
                for chunk in engine.generate_stream(
                    text, ref, seed=args.seed, metrics=metrics, qwen_decode="static", **options
                ):
                    chunks.append(chunk.waveform.reshape(-1).cpu())
            metrics["wall_seconds"] = time.perf_counter() - started
            wav = torch.cat(chunks).numpy()
        else:
            torch.manual_seed(args.seed)
            started = time.perf_counter()
            with torch.inference_mode():
                latents, reason = offline.generate_voice_clone(
                    model,
                    text,
                    ref,
                    cfg_strength=0.0,
                    diffusion_steps=args.diffusion_steps,
                    sway_coefficient=0.0,
                    **options,
                )
                t_lat = time.perf_counter()
                wav = offline._decode_latents(model, latents).numpy()
            if device.type == "mps":
                torch.mps.synchronize()
            metrics.update(
                frames=int(latents.shape[0]), stop_reason=reason, ar_seconds=t_lat - started
            )
            metrics["synthesis_seconds"] = metrics["wall_seconds"] = time.perf_counter() - started
        metrics["audio_seconds"] = metrics["frames"] * 0.08
        metrics["rtf"] = metrics["synthesis_seconds"] / max(metrics["audio_seconds"], 1e-6)
        return wav, metrics

    # Warm-up (公式 CLI も同文で 1 回 warm-up する)。
    first_ref = next(iter(refs.values()))
    wt = time.perf_counter()
    synth(sentences[0]["text"], first_ref)
    print(f"[smoke] warm-up {time.perf_counter() - wt:.1f}s", flush=True)

    with open(out_dir / "metrics.jsonl", "w", encoding="utf-8") as log:
        for ref_name, ref_path in refs.items():
            for s in sentences:
                wav, m = synth(s["text"], ref_path)
                name = f"{ref_name}__{s['id']}.wav"
                sf.write(out_dir / name, wav, 24000, subtype="PCM_16")
                row = {
                    "backend": args.backend,
                    "device": str(device),
                    "diffusion_steps": args.diffusion_steps,
                    "ref": ref_name,
                    **s,
                    "wav": str(out_dir / name),
                    **m,
                    "peak_rss_gb": peak_rss_gb(),
                }
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                fp = m.get("first_pcm_seconds")
                print(
                    f"[smoke] {name}: frames={m['frames']} audio={m['audio_seconds']:.2f}s "
                    f"rtf={m['rtf']:.3f} first_pcm="
                    f"{'-' if fp is None else f'{fp * 1000:.1f}ms'} stop={m['stop_reason']}",
                    flush=True,
                )
    print(f"[smoke] done. load={load_s:.1f}s peak_rss={peak_rss_gb():.2f}GB", flush=True)


if __name__ == "__main__":
    main()
