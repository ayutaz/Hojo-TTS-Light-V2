"""CPU feasibility probe: forward -> loss -> backward -> AdamW step -> save -> reload.

Subcommands (each writes JSON to $TRAIN_PROBE_WORK/results/<name>.json):
  official   run the unmodified official training forward (expected to fail)
  sweep      eval FM loss on real data for DiT conditions (cfg_strength, dt)
  step       one optimizer step per freeze configuration (fp32 and bf16 weights)
  saveload   save -> reload (training layout) and export -> load_model_from_hf (inference)
  overfit    N steps on one fixed batch, fixed-seed eval loss every k steps
  amp        fp32 vs CPU bf16 autocast: loss / grad differences and speed
  gs         guidance-step distillation loss (paper Eq. 16) with a self-teacher

Usage:
  TRAIN_PROBE_WORK=... TRAIN_PROBE_DATA=... python scripts/train_probe/probe.py step
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

RESULTS = C.WORK / "results"
FM_COND = {"cfg_strength": 0.0, "dt": 0.0}  # condition used for plain FM loss


def check_disk(min_gb: float = 8.0) -> None:
    free = shutil.disk_usage(str(Path.home())).free / 2**30
    if free < min_gb:
        raise SystemExit(f"free disk {free:.1f} GB < {min_gb} GB; stopping")


def dump(name: str, payload) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def to(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def forward(model, batch, seed: int, autocast: bool = False):
    torch.manual_seed(seed)
    ctx = (
        torch.autocast(device_type=batch["input_text_ids"].device.type, dtype=torch.bfloat16)
        if autocast
        else contextlib.nullcontext()
    )
    with ctx:
        return model._forward_multimodal_batch(**batch)


@torch.no_grad()
def eval_loss(model, batch, seeds=(101, 102, 103)):
    was = model.training
    model.eval()
    fm, st = [], []
    for s in seeds:
        out = forward(model, batch, s)
        fm.append(float(out.audio_diffusion_loss))
        st.append(float(out.stop_loss))
    model.train(was)
    return sum(fm) / len(fm), sum(st) / len(st)


def make_opt(params, lr, fused=None):
    # Paper Sec 3.2: AdamW lr 5e-5, betas (0.9, 0.95), wd 0.01, clip 1.0.
    kw = {} if fused is None else {"fused": fused}
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, **kw)


def train_step(model, batch, opt, seed, clip=1.0, autocast=False):
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    out = forward(model, batch, seed, autocast)
    t1 = time.perf_counter()
    out.loss.backward()
    t2 = time.perf_counter()
    gn = C.grad_norms(model)
    finite = C.all_finite_grads(model) and math.isfinite(float(out.loss))
    total = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], clip
    )
    opt.step()
    t3 = time.perf_counter()
    return {
        "loss": float(out.loss),
        "fm_loss": float(out.audio_diffusion_loss),
        "stop_loss": float(out.stop_loss),
        "grad_norm_total_preclip": float(total),
        "grad_norm_by_group": gn,
        "finite": finite,
        "sec_forward": t1 - t0,
        "sec_backward": t2 - t1,
        "sec_optim": t3 - t2,
    }


def prepared(precision="fp32", cfg=FM_COND):
    model = C.build_model(precision)
    batch = C.make_batch(model)
    C.bind_distilled_conditions(model, cfg["cfg_strength"], cfg["dt"])
    model.train()
    return model, batch


# ----------------------------------------------------------------- official


def cmd_official(args):
    model = C.build_model("fp32")
    batch = C.make_batch(model)
    model.train()
    try:
        out = model._forward_multimodal_batch(**batch)
        res = {"ok": True, "loss": float(out.loss)}
    except Exception as exc:  # noqa: BLE001
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    dump("official", res)


# -------------------------------------------------------------------- sweep


def cmd_sweep(args):
    model = C.build_model("fp32")
    batch = C.make_batch(model)
    rows = []
    for cfg in (0.0, 1.0, 2.0, 5.0):
        for dt in (0.0, 0.25, 0.5, 1.0):
            C.bind_distilled_conditions(model, cfg, dt)
            fm, st = eval_loss(model, batch, seeds=tuple(range(201, 206)))
            rows.append({"cfg_strength": cfg, "dt": dt, "fm_loss": fm, "stop_loss": st})
            print(rows[-1], flush=True)
    # Reference point: same DiT architecture with re-initialized weights.
    C.bind_distilled_conditions(model, 0.0, 0.0)
    head = model.audio_diffusion_head
    saved = copy.deepcopy(head.state_dict())
    torch.manual_seed(0)
    for m in head.modules():
        if isinstance(m, torch.nn.Linear):
            m.reset_parameters()
    fm, _ = eval_loss(model, batch, seeds=tuple(range(201, 206)))
    head.load_state_dict(saved)
    dump("sweep", {"rows": rows, "random_init_dit_fm_loss": fm})


# --------------------------------------------------------------------- step

FREEZE_CONFIGS = {
    "full": ("text_embedding", "lm_layers", "audio_in(vae_to_lm+norm)",
             "lm_speaker_linear", "dit", "stop_head"),
    "no_text_embedding": ("lm_layers", "audio_in(vae_to_lm+norm)",
                          "lm_speaker_linear", "dit", "stop_head"),
    "dit_only": ("dit",),
    "lm_side_only": ("lm_layers", "audio_in(vae_to_lm+norm)",
                     "lm_speaker_linear", "stop_head"),
}


def cmd_step(args):
    out = {}
    for precision in ("fp32", "bf16"):
        model, batch = prepared(precision)
        base = copy.deepcopy({k: v for k, v in model.state_dict().items()})
        for name, groups in FREEZE_CONFIGS.items():
            if precision == "bf16" and name != "full":
                continue
            model.load_state_dict(base)
            C.set_trainable(model, groups)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = make_opt(params, args.lr)
            before = C.snapshot_trainable(model)
            res = train_step(model, batch, opt, seed=0)
            res["trainable_params"] = C.count_trainable(model)
            res["trainable_total"] = sum(res["trainable_params"].values())
            res["param_dtypes"] = sorted({str(p.dtype) for p in params})
            res["optimizer_state_MB"] = C.optimizer_state_bytes(opt) / 2**20
            res["param_MB"] = sum(p.numel() * p.element_size() for p in params) / 2**20
            res["update"] = C.update_stats(model, before)
            # loss after the step (same seed => same t/noise/dropout)
            with torch.no_grad():
                res["loss_after_same_seed"] = float(forward(model, batch, 0).loss)
            out[f"{precision}/{name}"] = res
            print(name, precision, json.dumps(res)[:400], flush=True)
            del opt
    # fused AdamW on CPU (official create_optimizer uses fused=True)
    try:
        p = torch.nn.Parameter(torch.randn(4, 4))
        p.grad = torch.randn(4, 4)
        o = make_opt([p], 1e-3, fused=True)
        o.step()
        out["fused_adamw_cpu"] = "ok"
    except Exception as exc:  # noqa: BLE001
        out["fused_adamw_cpu"] = f"{type(exc).__name__}: {exc}"
    dump("step", out)


# ----------------------------------------------------------------- saveload


def export_hf_package(model, src: Path, dst: Path) -> dict:
    """Write trained weights back into the published split layout (cuda/llm, cuda/dit, adapters).

    Key mapping (training layout -> HF package):
      lm.model.*              -> qwen_backbone.*          (bf16, as published)
      lm_speaker_linear.*, stop_predictor.*, speech_*_factor -> same name (llm file)
      audio_diffusion_head.*  -> head.*                   (fp32, dit file)
      vae_to_lm.*, vae_input_norm.* -> same name          (fp32, online_adapters)
    Unchanged files (config, tokenizer, audio_vae, speaker_encoder) are copied.
    """
    from safetensors.torch import load_file, save_file

    sd = model.state_dict()
    pub_llm = load_file(str(src / "cuda/llm/model.safetensors"))
    pub_dit = load_file(str(src / "cuda/dit/model.safetensors"))
    pub_ad = load_file(str(src / "cuda/llm/online_adapters.safetensors"))

    def mapped(k: str) -> str | None:
        if k.startswith("lm.model."):
            return "qwen_backbone." + k[len("lm.model."):]
        if k.startswith("audio_diffusion_head."):
            return "head." + k[len("audio_diffusion_head."):]
        if k.startswith(("lm_speaker_linear.", "stop_predictor.", "vae_to_lm.",
                         "vae_input_norm.")) or k in ("speech_scaling_factor", "speech_bias_factor"):
            return k
        return None  # lm.lm_head (tied), audio_head (unused), codec keys

    new = {}
    for k, v in sd.items():
        mk = mapped(k)
        if mk is not None:
            new[mk] = v
    llm, dit, ad = {}, {}, {}
    for target, pub in ((llm, pub_llm), (dit, pub_dit), (ad, pub_ad)):
        for k, ref in pub.items():
            if k not in new:
                raise KeyError(f"exported state is missing {k}")
            target[k] = new[k].detach().to(dtype=ref.dtype).contiguous().cpu()
            if tuple(target[k].shape) != tuple(ref.shape):
                raise ValueError(f"shape mismatch for {k}")
    unused = sorted(set(new) - set(pub_llm) - set(pub_dit) - set(pub_ad))
    if dst.exists():
        shutil.rmtree(dst)
    for rel in ("config.json", "tokenizer", "cuda/audio_vae", "cuda/speaker_encoder"):
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        d.symlink_to(src / rel)  # unchanged files: symlink, no extra disk
    (dst / "cuda/llm").mkdir(parents=True, exist_ok=True)
    (dst / "cuda/dit").mkdir(parents=True, exist_ok=True)
    save_file(llm, str(dst / "cuda/llm/model.safetensors"))
    save_file(dit, str(dst / "cuda/dit/model.safetensors"))
    save_file(ad, str(dst / "cuda/llm/online_adapters.safetensors"))
    return {"llm_keys": len(llm), "dit_keys": len(dit), "adapter_keys": len(ad),
            "training_keys_not_exported": unused}


def cmd_saveload(args):
    model, batch = prepared("fp32")
    opt = make_opt([p for p in model.parameters() if p.requires_grad], args.lr)
    for s in range(args.steps):
        train_step(model, batch, opt, seed=s)
    model.eval()
    with torch.no_grad():
        ref_out = forward(model, batch, 7)
    ref = (float(ref_out.audio_diffusion_loss), float(ref_out.stop_loss))
    res = {"steps_before_save": args.steps}

    # (1) training layout: torch.save(model.state_dict()) -> fresh model -> load_state_dict
    ckpt = C.WORK / "probe_ckpt.pt"
    check_disk()
    sd = C.trainable_state_dict(model)
    torch.save({"model": sd, "optimizer": opt.state_dict()}, ckpt)
    res["ckpt_MB"] = ckpt.stat().st_size / 2**20
    res["ckpt_num_keys"] = len(sd)
    res["ckpt_key_prefixes"] = sorted({k.split(".")[0] for k in sd})
    fresh = C.build_model("fp32")
    C.bind_distilled_conditions(fresh, **FM_COND)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    inc = fresh.load_state_dict(payload["model"])
    res["reload_missing"] = len(inc.missing_keys)
    res["reload_unexpected"] = len(inc.unexpected_keys)
    res["reload_missing_examples"] = inc.missing_keys[:5]
    fresh.eval()
    with torch.no_grad():
        got = forward(fresh, batch, 7)
    res["train_layout_fm_stop"] = [float(got.audio_diffusion_loss), float(got.stop_loss)]
    res["train_layout_ref_fm_stop"] = list(ref)
    res["train_layout_bitwise_equal"] = (
        float(got.audio_diffusion_loss) == ref[0] and float(got.stop_loss) == ref[1]
    )
    max_diff = 0.0
    fsd = fresh.state_dict()
    for k, v in sd.items():
        max_diff = max(max_diff, float((fsd[k].float() - v.float()).abs().max()) if v.numel() else 0.0)
    res["train_layout_max_param_diff"] = max_diff
    # optimizer state reload
    opt2 = make_opt([p for p in fresh.parameters() if p.requires_grad], args.lr)
    opt2.load_state_dict(payload["optimizer"])
    res["optimizer_reload_ok"] = True
    del fresh, opt2, payload
    ckpt.unlink()  # disk budget: one checkpoint at a time
    check_disk()

    # (2) inference layout: export -> official model/hf_load.load_model_from_hf on CPU
    src = C.hf_dir()
    dst = C.WORK / "exported_hf"
    check_disk()
    res["export"] = export_hf_package(model, src, dst)
    from types import SimpleNamespace

    from model.hf_load import load_model_from_hf

    margs = SimpleNamespace(diffusion_steps=1)
    loaded = load_model_from_hf(dst, margs, torch.device("cpu"))
    # compare every inference-relevant tensor against the trained model (cast to loaded dtype)
    lsd = loaded.state_dict()
    tsd = model.state_dict()
    n_same, n_cmp, worst = 0, 0, ("", 0.0)
    for k, v in lsd.items():
        if k not in tsd:
            continue
        n_cmp += 1
        a = tsd[k].to(v.dtype)
        if torch.equal(a, v):
            n_same += 1
        else:
            d = float((a.float() - v.float()).abs().max())
            if d > worst[1]:
                worst = (k, d)
    res["hf_load_compared_keys"] = n_cmp
    res["hf_load_identical_after_dtype_cast"] = n_same
    res["hf_load_worst_key"] = worst
    res["hf_load_lm_dtype"] = str(next(loaded.lm.parameters()).dtype)
    # how much of the fp32 training delta survives the bf16 export of the LM?
    pub = C.build_model("fp32").state_dict()
    surv, tot = 0, 0
    for k, v in tsd.items():
        if k.startswith("lm.model.layers."):
            d = v - pub[k]
            moved = d != 0
            tot += int(moved.sum())
            surv += int(((v.to(torch.bfloat16) != pub[k].to(torch.bfloat16)) & moved).sum())
    res["lm_changed_elements_fp32"] = tot
    res["lm_changed_elements_surviving_bf16_export"] = surv
    # output equivalence: trained model with LM cast to bf16 vs loaded model
    # (loaded model has distilled guidance bound to sample(); compare training forward)
    C.bind_distilled_conditions(loaded, **FM_COND)
    loaded.eval()
    m_bf = model
    m_bf.lm.to(torch.bfloat16)
    for name in ("vae_to_lm", "vae_input_norm", "lm_speaker_linear", "stop_predictor"):
        getattr(m_bf, name).to(torch.bfloat16)
    with torch.no_grad():
        a = forward(m_bf, batch, 7)
        b = forward(loaded, batch, 7)
    res["hf_load_fm_stop"] = [float(b.audio_diffusion_loss), float(b.stop_loss)]
    res["trained_bf16cast_fm_stop"] = [float(a.audio_diffusion_loss), float(a.stop_loss)]
    res["hf_load_output_equal"] = (
        float(a.audio_diffusion_loss) == float(b.audio_diffusion_loss)
        and float(a.stop_loss) == float(b.stop_loss)
    )
    shutil.rmtree(dst)
    dump("saveload", res)


# ------------------------------------------------------------------ overfit


def cmd_overfit(args):
    device = torch.device(args.device)
    model, batch = prepared("fp32")
    model.to(device)
    batch = to(batch, device)
    C.set_trainable(model, FREEZE_CONFIGS[args.trainable])
    opt = make_opt([p for p in model.parameters() if p.requires_grad], args.lr)
    log = []
    fm0, st0 = eval_loss(model, batch)
    log.append({"step": 0, "eval_fm": fm0, "eval_stop": st0})
    print(log[-1], flush=True)
    t_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        r = train_step(model, batch, opt, seed=step)
        row = {"step": step, "loss": r["loss"], "fm": r["fm_loss"], "stop": r["stop_loss"],
               "gnorm": r["grad_norm_total_preclip"], "finite": r["finite"],
               "sec": r["sec_forward"] + r["sec_backward"] + r["sec_optim"]}
        if step % args.eval_every == 0 or step == args.steps:
            row["eval_fm"], row["eval_stop"] = eval_loss(model, batch)
        log.append(row)
        if step % args.eval_every == 0 or step <= 3:
            print(row, flush=True)
        if not r["finite"]:
            break
    wall = time.perf_counter() - t_start
    dump(f"overfit_{args.device}_{args.trainable}_lr{args.lr:g}",
         {"device": args.device, "lr": args.lr, "trainable": args.trainable,
          "steps": args.steps, "wall_sec": wall, "sec_per_step": wall / max(args.steps, 1),
          "log": log})


# ---------------------------------------------------------------------- amp


def cmd_amp(args):
    model, batch = prepared("fp32")
    res = {}
    grads = {}
    for mode in ("fp32", "bf16_autocast"):
        model.zero_grad(set_to_none=True)
        times = []
        fwd_times = []
        for rep in range(max(1, args.steps)):
            model.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            out = forward(model, batch, 0, autocast=(mode != "fp32"))
            fwd_times.append(time.perf_counter() - t0)
            out.loss.backward()
            times.append(time.perf_counter() - t0)
            print(mode, rep, fwd_times[-1], times[-1], flush=True)
        grads[mode] = {n: p.grad.detach().float().clone()
                       for n, p in model.named_parameters() if p.grad is not None}
        res[mode] = {"loss": float(out.loss), "fm": float(out.audio_diffusion_loss),
                     "stop": float(out.stop_loss), "sec_fwd_bwd_median": sorted(times)[len(times) // 2],
                     "sec_fwd_median": sorted(fwd_times)[len(fwd_times) // 2],
                     "grad_norm_by_group": C.grad_norms(model),
                     "finite": C.all_finite_grads(model)}
    cos = {}
    for g, _ in C.GROUPS:
        a = torch.cat([grads["fp32"][n].flatten() for n in grads["fp32"] if C.group_of(n) == g])
        b = torch.cat([grads["bf16_autocast"][n].flatten() for n in grads["fp32"] if C.group_of(n) == g])
        cos[g] = float(F.cosine_similarity(a, b, dim=0))
    res["grad_cosine_fp32_vs_bf16"] = cos
    dump("amp", res)


# ----------------------------------------------------------------------- gs


def gs_loss(model, batch, *, omega: float, delta: float, seed: int, teacher_nfe: int = 10):
    """Guidance-step distillation (paper Eq. 15/16) with the model's own
    (cfg=0, dt=0) mode as teacher: target = (x^T_{t+Δt} - x_t)/Δt where x^T is
    Euler-integrated with v^g = v^c + ω (v^c - v^u), uncond = zeroed z/speaker.
    """
    torch.manual_seed(seed)
    head = model.audio_diffusion_head
    pred_fn = type(head)._predict.__get__(head)
    emb = model._build_inputs_embeds(
        input_text_ids=batch["input_text_ids"], input_audio_bits=batch["input_audio_bits"],
        speech_mask=batch["speech_mask"], speaker_linear_mask=batch["speaker_linear_mask"],
        speaker_embeddings=batch["speaker_embeddings"])
    h = model.lm.model(inputs_embeds=emb, attention_mask=batch["attention_mask"],
                       use_cache=False, return_dict=True).last_hidden_state
    target, cond, prev, spk = model._pack_target_audio_for_diffusion(
        h, batch["audio_labels"], batch["audio_loss_mask"], batch["speaker_embeddings"])
    x1 = target.float().unsqueeze(1)
    prev = prev.float().unsqueeze(1)
    z = cond.float()
    n = x1.size(0)
    t = torch.rand(n) * (1.0 - delta)
    noise = torch.randn_like(x1)
    xt = (1 - t.view(-1, 1, 1)) * noise + t.view(-1, 1, 1) * x1
    with torch.no_grad():
        zd, sd = z.detach(), spk.float()
        x, tt = xt.clone(), t.clone()
        k = max(1, round(teacher_nfe * delta))
        h_ = delta / k
        for _ in range(k):
            vc = pred_fn(x, tt, zd, prev, dt=0.0, speaker_embedding=sd, cfg_strength=0.0,
                         validate_conditions=False)
            vu = pred_fn(x, tt, torch.zeros_like(zd), prev, dt=0.0,
                         speaker_embedding=torch.zeros_like(sd), cfg_strength=0.0,
                         validate_conditions=False)
            x = x + h_ * (vc + omega * (vc - vu))
            tt = tt + h_
        tgt = (x - xt) / delta
    pred = pred_fn(xt, t, z, prev, dt=delta, speaker_embedding=spk.float(),
                   cfg_strength=omega, validate_conditions=False)
    loss = torch.mean((pred - tgt) ** 2)
    stop = F.cross_entropy(model.stop_predictor(h[batch["audio_loss_mask"]]).float(),
                           batch["stop_labels"][batch["audio_loss_mask"]])
    return loss, stop


def cmd_gs(args):
    model, batch = prepared("fp32")
    res = {}
    with torch.no_grad():
        for omega in (1.0, 2.0):
            for delta in (1.0, 0.5, 0.25):
                l, _ = gs_loss(model, batch, omega=omega, delta=delta, seed=3)
                res[f"init_gs_loss_w{omega}_dt{delta}"] = float(l)
    opt = make_opt([p for p in model.parameters() if p.requires_grad], args.lr)
    opt.zero_grad()
    t0 = time.perf_counter()
    l, s = gs_loss(model, batch, omega=2.0, delta=1.0, seed=4)
    (l + s).backward()
    res["fwd_bwd_sec"] = time.perf_counter() - t0
    res["grad_norm_by_group"] = C.grad_norms(model)
    res["finite"] = C.all_finite_grads(model)
    opt.step()
    dump("gs", res)


# ------------------------------------------------------- objective variants
#
#   fm : official _forward_multimodal_batch with DiT conditions bound to
#        (cfg_strength=0, dt=0) -> plain flow matching (paper Eq. 2-4) + stop CE.
#   j0 : DiT/VAE/ECAPA frozen; LM side trained through the frozen DiT with a
#        1-step regression  || x0 + v(x0, t=0, dt=1, w=2) - x1 ||^2  + stop CE.
#   sc : fm loss + shortcut self-consistency on dt in {1/4, 1/2, 1} at w=2:
#        dt=1/4 target = Eq.16 guided teacher (model's own dt=0 mode, CFG w=2),
#        dt>1/4 target = mean of two stop-grad half steps of the model itself.

GUIDANCE = 2.0  # config.json inference_defaults.cfg_strength (bound by hf_load)


def raw_predict(model):
    head = model.audio_diffusion_head
    return type(head)._predict.__get__(head)


def lm_pack(model, batch):
    emb = model._build_inputs_embeds(
        input_text_ids=batch["input_text_ids"], input_audio_bits=batch["input_audio_bits"],
        speech_mask=batch["speech_mask"], speaker_linear_mask=batch["speaker_linear_mask"],
        speaker_embeddings=batch["speaker_embeddings"])
    h = model.lm.model(inputs_embeds=emb, attention_mask=batch["attention_mask"],
                       use_cache=False, return_dict=True).last_hidden_state
    target, cond, prev, spk = model._pack_target_audio_for_diffusion(
        h, batch["audio_labels"], batch["audio_loss_mask"], batch["speaker_embeddings"])
    stop = F.cross_entropy(model.stop_predictor(h[batch["audio_loss_mask"]]).float(),
                           batch["stop_labels"][batch["audio_loss_mask"]])
    return (target.float().unsqueeze(1), cond.float(), prev.float().unsqueeze(1),
            spk.float(), stop)


def euler_generate(model, z, prev, spk, steps, omega=GUIDANCE, x0=None):
    """Same arithmetic as AudioDiTHead._euler_sample_core (distilled, cfg=0)."""
    pred = raw_predict(model)
    x = torch.randn_like(prev) if x0 is None else x0
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((z.size(0),), i * dt, device=z.device)
        x = x + dt * pred(x, t, z, prev, dt=dt, speaker_embedding=spk,
                          cfg_strength=omega, validate_conditions=False)
    return x


def objective(model, batch, mode, seed):
    """Returns (total_loss, parts dict)."""
    if mode == "fm":
        out = forward(model, batch, seed)
        return out.loss, {"fm": float(out.audio_diffusion_loss), "stop": float(out.stop_loss)}
    torch.manual_seed(seed)
    x1, z, prev, spk, stop = lm_pack(model, batch)
    pred = raw_predict(model)
    if mode == "j0":
        x0 = torch.randn_like(x1)
        xh = euler_generate(model, z, prev, spk, 1, x0=x0)
        reg = torch.mean((xh - x1) ** 2)
        return reg + stop, {"j0_reg": float(reg), "stop": float(stop)}
    if mode == "sc":
        out = forward(model, batch, seed)  # official FM (dt=0, w=0) + stop
        n = x1.size(0)
        d = torch.tensor([0.25, 0.5, 1.0], device=x1.device)[torch.randint(0, 3, (n,), device=x1.device)]
        t = torch.rand(n, device=x1.device) * (1.0 - d)
        noise = torch.randn_like(x1)
        tv = t.view(-1, 1, 1)
        xt = (1 - tv) * noise + tv * x1
        with torch.no_grad():
            zd = z.detach()
            # level dt=1/4: guided teacher from the model's own dt=0 mode (Eq. 15/16), 3 Euler substeps
            x, tt = xt.clone(), t.clone()
            for _ in range(3):
                vc = pred(x, tt, zd, prev, dt=0.0, speaker_embedding=spk, cfg_strength=0.0,
                          validate_conditions=False)
                vu = pred(x, tt, torch.zeros_like(zd), prev, dt=0.0,
                          speaker_embedding=torch.zeros_like(spk), cfg_strength=0.0,
                          validate_conditions=False)
                x = x + (0.25 / 3) * (vc + GUIDANCE * (vc - vu))
                tt = tt + 0.25 / 3
            tgt_base = (x - xt) / 0.25
            # levels dt=1/2, 1: two half steps of the model itself (shortcut self-consistency)
            half = (d / 2).clamp_min(0.25)
            v1 = pred(xt, t, zd, prev, dt=half, speaker_embedding=spk, cfg_strength=GUIDANCE,
                      validate_conditions=False)
            xm = xt + half.view(-1, 1, 1) * v1
            v2 = pred(xm, t + half, zd, prev, dt=half, speaker_embedding=spk,
                      cfg_strength=GUIDANCE, validate_conditions=False)
            tgt_sc = 0.5 * (v1 + v2)
            tgt = torch.where((d == 0.25).view(-1, 1, 1), tgt_base, tgt_sc)
        p = pred(xt, t, z, prev, dt=d, speaker_embedding=spk, cfg_strength=GUIDANCE,
                 validate_conditions=False)
        sc = torch.mean((p - tgt) ** 2)
        return out.loss + sc, {"fm": float(out.audio_diffusion_loss),
                               "stop": float(out.stop_loss), "sc": float(sc)}
    raise ValueError(mode)


@torch.no_grad()
def eval_metrics(model, batch):
    """Teacher-forced metrics on the fixed batch (eval mode, fixed seeds)."""
    was = model.training
    model.eval()
    fm, st = eval_loss(model, batch)
    torch.manual_seed(999)
    x1, z, prev, spk, _ = lm_pack(model, batch)
    res = {"eval_fm": fm, "eval_stop": st}
    for steps in (1, 4):
        outs = []
        for k in range(3):
            g = torch.Generator().manual_seed(1000 + k)
            x0 = torch.randn(x1.shape, generator=g).to(x1.device)
            outs.append(euler_generate(model, z, prev, spk, steps, x0=x0))
        o = torch.stack(outs)
        res[f"gen{steps}_mse"] = float(((o - x1.unsqueeze(0)) ** 2).mean())
        res[f"gen{steps}_noise_std"] = float(o.std(dim=0).mean())
    res["target_std"] = float(x1.std())
    model.train(was)
    return res


def cmd_compare(args):
    """Overfit one fixed batch with objective --mode; log inference-path metrics."""
    device = torch.device(args.device)
    model, batch = prepared("fp32")
    model.to(device)
    batch = to(batch, device)
    heldout = None
    if args.holdout:
        # train on rows [:2] (same speaker, refs each other), evaluate also on rows [2:]
        heldout = {k: v[2:] for k, v in batch.items()}
        batch = {k: v[:2] for k, v in batch.items()}
    groups = FREEZE_CONFIGS["lm_side_only" if args.mode == "j0" else args.trainable]
    C.set_trainable(model, groups)
    opt = make_opt([p for p in model.parameters() if p.requires_grad], args.lr)
    def ho():
        return {} if heldout is None else {
            f"ho_{k}": v for k, v in eval_metrics(model, heldout).items()}

    log = [{"step": 0, **eval_metrics(model, batch), **ho()}]
    print(log[-1], flush=True)
    t_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss, parts = objective(model, batch, args.mode, seed=step)
        loss.backward()
        gn = C.grad_norms(model)
        finite = C.all_finite_grads(model) and math.isfinite(float(loss))
        total = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        row = {"step": step, "loss": float(loss), **parts, "gnorm": float(total),
               "finite": finite, "sec": time.perf_counter() - t0}
        if step == 1:
            row["grad_norm_by_group"] = gn
        if step % args.eval_every == 0 or step == args.steps:
            row.update(eval_metrics(model, batch))
            row.update(ho())
        log.append(row)
        if step % args.eval_every == 0 or step <= 2:
            print(row, flush=True)
        if not finite:
            break
    wall = time.perf_counter() - t_start
    dump(f"compare_{args.mode}_{args.device}_lr{args.lr:g}_s{args.steps}"
         + ("_holdout" if args.holdout else ""),
         {"mode": args.mode, "device": args.device, "lr": args.lr, "steps": args.steps,
          "trainable": C.count_trainable(model), "wall_sec": wall,
          "sec_per_step": wall / max(args.steps, 1), "log": log})



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["official", "sweep", "step", "saveload", "overfit", "amp", "gs", "compare"])
    ap.add_argument("--mode", default="fm", choices=["fm", "j0", "sc"])
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--trainable", default="full", choices=list(FREEZE_CONFIGS))
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
