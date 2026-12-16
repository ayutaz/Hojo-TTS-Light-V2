"""学習の checkpoint を、分割合成あり・なしで 120 文評価する（学習とは別のプロセス）。

学習中の評価（``hojo_jp.train.tts_eval.ReadingCerEvalHook``）と同じコードを、checkpoint から
作り直したモデルで呼ぶ。モデルの作り方と評価の設定は checkpoint に保存された学習の config
（``state["config"]``。ジョブが参照音声を書き換えた後のもの）から取るので、学習と同じ
tokenizer 拡張・同じ評価セット・同じ ASR・同じ seed になる。

    # 学習中の H100 で、別プロセスとして（学習は止めない）
    HOJO_TTS_HF_DIR=/workspace/ckpt/Hojo-TTS-Light-V2 .venv/bin/python \\
        scripts/eval_checkpoint_chunking.py \\
        --checkpoint /workspace/runs/j1_prod/checkpoints/step-00020000.pt \\
        --chunk-max-chars 0 40

``--chunk-max-chars`` の 0 は「分割しない」。値ごとに 1 回ずつ評価する（モデルと ASR は
1 回だけ読む）。出力（既定 ``<run>/offline_eval/step-XXXXXXXX/``）:

* ``<variant>/eval/step-XXXXXXXX/rows_<条件>.jsonl``: 文ごとの結果（分割したときは塊ごとの
  text と stop_reason も ``chunks`` に入る）。音声は ``<variant>/eval/.../audio/``。
* ``<variant>/eval_reading.jsonl``: 条件ごとの集計（学習中の評価と同じ形式）。
* ``summary.jsonl`` と ``summary.md``: 分割あり・なしの比較表。

手順と注意: docs/evaluation/chunked-synthesis.md
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HOOK_TARGET = "hojo_jp.train.tts_eval:ReadingCerEvalHook"
DEFAULT_HF_DIR = "/workspace/ckpt/Hojo-TTS-Light-V2"


# --------------------------------------------------------------------------- config


def reading_hook_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """学習の config から ``ReadingCerEvalHook`` の kwargs を取り出す（無ければ ValueError）。"""
    for hook in (config.get("eval") or {}).get("hooks") or []:
        if str(hook.get("target", "")).endswith(":ReadingCerEvalHook"):
            return dict(hook.get("kwargs") or {})
    raise ValueError(f"no {HOOK_TARGET} in the config's eval.hooks")


def offline_hook_kwargs(
    base: Mapping[str, Any],
    *,
    reference_audio: str | None = None,
    conditions: Sequence[str] | None = None,
    limit: int | None = None,
    save_audio: int | None = None,
    asr_device: str | None = None,
    eval_set: str | None = None,
) -> dict[str, Any]:
    """学習中の評価の kwargs を、別プロセスでの全文評価向けに書き換える。

    * 毎回 120 文すべて（``quick_per_category=None``）。
    * 学習中の評価で付けた分割合成の設定は外す（:func:`variant_kwargs` で付け直す）。
    """
    kw = {k: v for k, v in base.items() if not k.startswith("chunk_")}
    kw["quick_per_category"] = None
    kw["full_every"] = 0
    if reference_audio is not None:
        kw["reference_audio"] = reference_audio
    if conditions:
        wanted = list(conditions)
        have = list(kw.get("conditions") or [])
        if not have:
            from hojo_jp.train.tts_eval import DEFAULT_CONDITIONS

            have = [dict(c) for c in DEFAULT_CONDITIONS]
        picked = [dict(c) for c in have if c.get("name") in wanted]
        missing = sorted(set(wanted) - {c["name"] for c in picked})
        if missing:
            raise ValueError(
                f"unknown conditions {missing}; config has {[c['name'] for c in have]}"
            )
        kw["conditions"] = picked
    if limit is not None:
        kw["limit"] = int(limit)
    if save_audio is not None:
        kw["save_audio"] = int(save_audio)
    if asr_device is not None and isinstance(kw.get("asr"), Mapping):
        kw["asr"] = {**kw["asr"], "device": asr_device}
    if eval_set is not None:
        kw["eval_set"] = eval_set
    return kw


def variant_kwargs(
    base: Mapping[str, Any],
    chunk_max_chars: int,
    *,
    clause_end: str = "none",
    sentence_gap_s: float | None = None,
    clause_gap_s: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """``(ラベル, kwargs)``。``chunk_max_chars <= 0`` は分割なし（``nochunk``）。"""
    kw = dict(base)
    if chunk_max_chars <= 0:
        return "nochunk", kw
    kw["chunk_max_chars"] = int(chunk_max_chars)
    kw["chunk_clause_end"] = clause_end
    if sentence_gap_s is not None:
        kw["chunk_sentence_gap_s"] = float(sentence_gap_s)
    if clause_gap_s is not None:
        kw["chunk_clause_gap_s"] = float(clause_gap_s)
    label = f"chunk{int(chunk_max_chars)}"
    if clause_end != "none":
        label += f"_{clause_end}"
    return label, kw


def subset_eval_set(path: str, categories: Sequence[str], out_path: Path) -> str:
    """指定カテゴリだけの評価セットを書き出す（seed は文の位置で決まるので全文評価とは変わる）。"""
    from hojo_jp.eval.manifest import load_eval_set, save_eval_set
    from hojo_jp.train.tts_eval import _resolve

    full = load_eval_set(_resolve(path))
    ids = [it.id for it in full.items if it.category in set(categories)]
    if not ids:
        raise ValueError(f"no items in categories {list(categories)}")
    save_eval_set(full.subset(ids), out_path)
    return str(out_path)


# --------------------------------------------------------------------------- model


def resolve_checkpoint(path: str) -> Path:
    """ファイルならそのまま、ディレクトリなら最新の ``step-*.pt``。"""
    p = Path(path).expanduser()
    if p.is_dir():
        from hojo_jp.train.checkpoint import CheckpointManager

        latest = CheckpointManager(p).latest()
        if latest is None:
            raise FileNotFoundError(f"no step-*.pt under {p}")
        return latest
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    return p


def build_model(config: Mapping[str, Any], model_state: Mapping[str, Any], mode: str) -> Any:
    """学習と同じ builder（``config.model``）でモデルを作り、checkpoint の重みを載せる。"""
    from hojo_jp.train.registry import import_object

    model_cfg = config["model"]
    model = import_object(model_cfg["target"])(**dict(model_cfg.get("kwargs") or {}))
    for spec in config.get("transforms") or []:  # LoRA など（J1 では無し）
        model = functools.partial(import_object(spec["target"]), **dict(spec.get("kwargs") or {}))(
            model
        )
    state = dict(model_state)
    result = model.load_state_dict(state, strict=(mode == "full"))
    unexpected = list(getattr(result, "unexpected_keys", []))
    if unexpected:
        raise ValueError(f"checkpoint tensors not in the model: {unexpected[:5]}")
    print(f"[eval] loaded {len(state)} tensors (mode={mode})", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# --------------------------------------------------------------------------- run


def run_variants(
    model: Any,
    *,
    step: int,
    config: Mapping[str, Any],
    variants: Sequence[tuple[str, Mapping[str, Any]]],
    out_dir: Path,
    device: Any,
    asr_backend: Any = None,
) -> list[dict[str, Any]]:
    """各 variant について ``ReadingCerEvalHook`` を 1 回呼ぶ。返り値は variant ごとの集計。"""
    import torch

    from hojo_jp.train.hooks import EvalContext
    from hojo_jp.train.precision import PrecisionPolicy
    from hojo_jp.train.tts_eval import ReadingCerEvalHook

    results = []
    for label, kwargs in variants:
        kw = dict(kwargs)
        if asr_backend is not None:
            kw["asr"] = asr_backend  # 1 回読んだ ASR を使い回す
        hook = ReadingCerEvalHook(**kw)
        ctx = EvalContext(
            step=step,
            model=model,
            device=device,
            precision=PrecisionPolicy("fp32", device, None, False),  # 合成は autocast を切る
            output_dir=out_dir / label / "eval" / f"step-{step:08d}",
            is_main_process=True,
            config=config,
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            metrics = hook(ctx) or {}
        print(f"[eval] {label}: {time.perf_counter() - t0:.1f}s", flush=True)
        results.append(
            {
                "variant": label,
                "step": step,
                "chunking": hook.chunking.describe() if hook.chunking else None,
                "metrics": dict(metrics),
            }
        )
    return results


def format_table(results: Sequence[Mapping[str, Any]]) -> str:
    """variant × 条件の読み CER（全体・カテゴリ別）と停止の失敗率の Markdown 表。"""
    conds: list[str] = []
    cats: list[str] = []
    for r in results:
        for key in r["metrics"]:
            name, _, metric = key.partition("/")
            if metric == "n" and name not in conds:  # NaN の指標はフックが落とすので n で拾う
                conds.append(name)
            if metric.startswith("cer_reading/"):
                cat = metric.split("/", 1)[1]
                if cat not in cats:
                    cats.append(cat)
    head = ["variant", "条件", "読み CER [95% CI]", *cats, "停止失敗", "塊の停止失敗", "塊数"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def pct(v: Any) -> str:
        return "-" if v is None or v != v else f"{100 * float(v):.1f}%"

    for r in results:
        m = r["metrics"]
        for c in conds:
            ci = f"{pct(m.get(f'{c}/cer_reading'))} [{pct(m.get(f'{c}/cer_reading_ci_lo'))}, "
            ci += f"{pct(m.get(f'{c}/cer_reading_ci_hi'))}]"
            n_chunks = m.get(f"{c}/n_chunks_mean")
            row = [
                r["variant"],
                c,
                ci,
                *[pct(m.get(f"{c}/cer_reading/{k}")) for k in cats],
                pct(m.get(f"{c}/stop_fail_rate")),
                pct(m.get(f"{c}/chunk_stop_fail_rate")),
                "-" if n_chunks is None else f"{float(n_chunks):.2f}",
            ]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_summary(results: Sequence[Mapping[str, Any]], out_dir: Path, checkpoint: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "summary.jsonl").open("a", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps({"checkpoint": checkpoint, **r}, ensure_ascii=False) + "\n")
    table = format_table(results)
    (out_dir / "summary.md").write_text(f"checkpoint: `{checkpoint}`\n\n{table}", encoding="utf-8")
    return table


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--checkpoint",
        required=True,
        help="step-XXXXXXXX.pt、または checkpoints/ ディレクトリ（最新を使う）",
    )
    p.add_argument(
        "--chunk-max-chars",
        type=int,
        nargs="+",
        default=[0, 40],
        help="評価する分割の上限（0 = 分割なし）。既定: 0 40",
    )
    p.add_argument("--chunk-clause-end", default="none", choices=("none", "period", "keep"))
    p.add_argument("--chunk-sentence-gap-s", type=float, default=None)
    p.add_argument("--chunk-clause-gap-s", type=float, default=None)
    p.add_argument("--out", help="出力先（既定 <run>/offline_eval/step-XXXXXXXX）")
    p.add_argument("--conditions", nargs="+", help="条件の名前（既定: config のすべて。例 D raw）")
    p.add_argument(
        "--categories", nargs="+", help="カテゴリを絞る（例 long。seed が全文評価と変わる）"
    )
    p.add_argument("--limit", type=int, help="先頭 N 文だけ（動作確認用）")
    p.add_argument("--save-audio", type=int, help="条件ごとに保存する音声の数（既定: config の値）")
    p.add_argument("--reference-audio", help="参照音声（既定: config の値）")
    p.add_argument("--device", default=None, help="既定 cuda（無ければ cpu）。例 cuda:0")
    p.add_argument("--asr-device", help="ASR の device（既定: config の値）")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not os.environ.get("HOJO_TTS_HF_DIR") and Path(DEFAULT_HF_DIR).is_dir():
        os.environ["HOJO_TTS_HF_DIR"] = DEFAULT_HF_DIR

    import torch

    from hojo_jp.train.checkpoint import CheckpointManager

    ckpt = resolve_checkpoint(args.checkpoint)
    print(f"[eval] checkpoint {ckpt}", flush=True)
    state = CheckpointManager.load(ckpt)
    config: dict[str, Any] = dict(state["config"])
    step = int(state["step"])
    mode = str(state.get("model_state_mode", "trainable"))
    model_state = state["model"]
    del state  # optimizer の状態を先に手放す
    gc.collect()

    run_dir = ckpt.parent.parent
    out_dir = Path(args.out) if args.out else run_dir / "offline_eval" / f"step-{step:08d}"
    base = offline_hook_kwargs(
        reading_hook_kwargs(config),
        reference_audio=args.reference_audio,
        conditions=args.conditions,
        limit=args.limit,
        save_audio=args.save_audio,
        asr_device=args.asr_device,
    )
    if args.categories:
        base["eval_set"] = subset_eval_set(
            str(base["eval_set"]), args.categories, out_dir / "eval_set_subset.json"
        )
    variants = [
        variant_kwargs(
            base,
            n,
            clause_end=args.chunk_clause_end,
            sentence_gap_s=args.chunk_sentence_gap_s,
            clause_gap_s=args.chunk_clause_gap_s,
        )
        for n in args.chunk_max_chars
    ]
    labels = [label for label, _ in variants]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"duplicate variants: {labels}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(config, model_state, mode)
    del model_state
    gc.collect()
    model.to(device).eval()

    asr_backend = None
    if isinstance(base.get("asr"), Mapping):
        from hojo_jp.eval.asr import load_asr

        asr_backend = load_asr(base["asr"])

    results = run_variants(
        model,
        step=step,
        config=config,
        variants=variants,
        out_dir=out_dir,
        device=device,
        asr_backend=asr_backend,
    )
    table = write_summary(results, out_dir, str(ckpt))
    print(table)
    print(f"[eval] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
