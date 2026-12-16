"""公式 CLI（``infer.py`` / ``onnx/infer.py``）で速さ（RTF と初回音声）を測る。

EXP-000（Mac CPU, ``onnx/infer.py``）と EXP-001（CUDA, ``infer.py``）と同じ測り方:

* 1 文 1 プロセスで ``--diffusion_steps 1 --perf_log`` を付けて公式 CLI を起動する。CLI は
  同じ文で warm-up してから本番を 1 回測り、標準出力に
  ``[infer_qwtts_rvq] STREAM_COMPLETE {json}`` を出す。この JSON を読む。
* ``rtf`` は ``synthesis_seconds / audio_seconds``、初回音声（``first_pcm_seconds``）は
  参照の登録（``registration_seconds``）を含まない（公式の定義）。
* ``stop_reason`` は ``stop_at_<frame>_p<prob>``（停止ヘッドで止まった）か、それ以外
  （``text_budget_<n>_max_stop_p<p>`` / ``max_seq_len`` / オフライン経路の
  ``max_decode_length``）。``stop_at_`` で始まらないものを上限到達（``n_hit_max``）と数える。

出力（``run_bench``）: ``out_dir/rows.jsonl``（1 文 1 行）、``out_dir/summary.json``、
``out_dir/audio/<id>.wav``、``out_dir/logs/<id>.log``。rows.jsonl にある id は飛ばすので、
途中で止まっても同じ引数で再実行すれば続きから測る（失敗した文を測り直すときは、その行を
rows.jsonl から消す）。

CLI::

    python -m hojo_jp.eval.official_bench --script onnx --hf-model PKG --system-name j1 \\
        --reference-audio ref.wav --out results/speed_onnx/j1 \\
        --texts-from data/eval/hojo_ja_cat_v1_D.json --per-category 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .adapters._common import repo_root as _repo_root
from .manifest import load_eval_set

# script キー -> リポジトリ直下からの相対パス（テストでは絶対パスに差し替える）。
_SCRIPTS: dict[str, str] = {"cuda": "infer.py", "onnx": "onnx/infer.py"}
# summary.json に書く公式の名前（_SCRIPTS を差し替えても変えない）。
_SCRIPT_NAMES: dict[str, str] = {"cuda": "infer.py", "onnx": "onnx/infer.py"}
_TASKS: dict[str, str] = {"cuda": "speed_cuda", "onnx": "speed_onnx"}

_MARKER = "STREAM_COMPLETE "
_STOP_HEAD_PREFIX = "stop_at_"
_NUMERIC_KEYS = (
    "rtf",
    "first_pcm_ms",
    "registration_ms",
    "synthesis_s",
    "audio_s",
    "frames",
    "stop_reason",
)


# ---------------------------------------------------------------------------
# 1 文の実行
# ---------------------------------------------------------------------------


def parse_stream_complete(log: str) -> dict[str, Any] | None:
    """ログ中の最後の ``STREAM_COMPLETE `` の後ろの JSON を返す（無い・壊れていれば None）。"""
    idx = log.rfind(_MARKER)
    if idx < 0:
        return None
    rest = log[idx + len(_MARKER) :].split("\n", 1)[0].strip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(rest)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _resolve_script(script: str, root: Path) -> Path:
    if script in _SCRIPTS:
        path = Path(_SCRIPTS[script])
        return path if path.is_absolute() else root / path
    path = Path(script)
    if path.is_file():
        return path.resolve()
    raise ValueError(f"script must be one of {sorted(_SCRIPTS)} or an existing file: {script!r}")


def _as_text(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _ms(seconds: Any) -> float | None:
    return None if seconds is None else float(seconds) * 1000.0


def _empty_row(rc: int | None, wall_s: float, log_path: Path | None, error: str) -> dict[str, Any]:
    row: dict[str, Any] = {"rc": rc, "wall_s": wall_s}
    row.update(dict.fromkeys(_NUMERIC_KEYS))
    row.update(log=None if log_path is None else str(log_path), error=error)
    return row


def run_official(
    script: str,
    *,
    hf_model: str | os.PathLike[str],
    text: str,
    reference_audio: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    repo_root: str | os.PathLike[str] | None = None,
    python: str = sys.executable,
    seed: int = 42,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    timeout: float = 900,
    log_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """公式 CLI を 1 回起動して ``STREAM_COMPLETE`` の値を 1 行にまとめる。

    ``script`` は ``"cuda"``（``infer.py``）か ``"onnx"``（``onnx/infer.py``）。既存のファイル
    パスを渡せばそれを使う。cwd はリポジトリ直下。標準出力と標準エラーは ``log_path`` に保存する。
    失敗（rc≠0、タイムアウト、STREAM_COMPLETE が無い）のときは数値を None にして ``error`` を書く。
    """
    root = _repo_root(repo_root)
    script_path = _resolve_script(script, root)
    log_file = None if log_path is None else Path(log_path)
    cmd = [
        str(python),
        str(script_path),
        "--hf_model",
        str(hf_model),
        "--diffusion_steps",
        "1",
        "--text",
        text,
        "--reference_audio",
        str(reference_audio),
        "--output_path",
        str(output_path),
        "--seed",
        str(seed),
        "--perf_log",
        *[str(a) for a in extra_args],
    ]
    child_env = dict(os.environ)
    child_env["PYTHONUNBUFFERED"] = "1"
    if env:
        child_env.update({k: str(v) for k, v in env.items()})

    started = time.perf_counter()
    rc: int | None
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        rc, stdout, stderr, timed_out = proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        rc, stdout, stderr, timed_out = None, _as_text(exc.stdout), _as_text(exc.stderr), True
    wall_s = time.perf_counter() - started

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(
            "$ "
            + " ".join(cmd)
            + f"\n# cwd={root} rc={rc} wall_s={wall_s:.3f}\n"
            + "----- stdout -----\n"
            + stdout
            + "\n----- stderr -----\n"
            + stderr,
            encoding="utf-8",
        )

    if timed_out:
        return _empty_row(rc, wall_s, log_file, f"timeout after {timeout}s")
    if rc != 0:
        tail = next((ln for ln in reversed(stderr.splitlines()) if ln.strip()), "")
        return _empty_row(rc, wall_s, log_file, f"rc={rc}: {tail}"[:500])
    metrics = parse_stream_complete(stdout) or parse_stream_complete(stderr)
    if metrics is None or metrics.get("rtf") is None:
        return _empty_row(rc, wall_s, log_file, "STREAM_COMPLETE not found in output")

    def _float(key: str) -> float | None:
        value = metrics.get(key)
        return None if value is None else float(value)

    frames = metrics.get("frames")
    return {
        "rc": rc,
        "wall_s": wall_s,
        "rtf": _float("rtf"),
        "first_pcm_ms": _ms(metrics.get("first_pcm_seconds")),
        "registration_ms": _ms(metrics.get("registration_seconds")),
        "synthesis_s": _float("synthesis_seconds"),
        "audio_s": _float("audio_seconds"),
        "frames": None if frames is None else int(frames),
        "stop_reason": metrics.get("stop_reason"),
        "log": None if log_file is None else str(log_file),
        "error": None,
    }


# ---------------------------------------------------------------------------
# 文の選び方
# ---------------------------------------------------------------------------


def bench_texts(
    eval_set_path: str | os.PathLike[str],
    *,
    per_category: int = 2,
    categories: Iterable[str] | None = None,
    field: str = "synth_text",
) -> list[tuple[str, str]]:
    """カテゴリごとに評価セットの並び順で先頭 ``per_category`` 件の ``(id, 入力)`` を返す。

    カテゴリの順は ``categories`` の順（省略時は評価セットに最初に現れた順）。``field`` の値が
    無い項目は ``text`` を使う。
    """
    eval_set = load_eval_set(Path(eval_set_path))
    by_cat: dict[str, list[tuple[str, str]]] = {}
    for item in eval_set.items:
        value = getattr(item, field, None) or item.text
        by_cat.setdefault(item.category, []).append((item.id, str(value)))
    order = list(categories) if categories is not None else list(by_cat)
    out: list[tuple[str, str]] = []
    for cat in order:
        out.extend(by_cat.get(cat, [])[:per_category])
    return out


# ---------------------------------------------------------------------------
# まとめて測る
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear"))


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _gpu_name() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    names = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    return names[0] if out.returncode == 0 and names else None


def host_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "gpu": _gpu_name(),
    }


def _thread_env(script: str, env: Mapping[str, str] | None) -> dict[str, str | None]:
    """子プロセスが見るスレッド数。onnx/infer.py は未設定なら OMP=4、ORT intra=OMP にする。"""
    merged: dict[str, str] = dict(os.environ)
    if env:
        merged.update({k: str(v) for k, v in env.items()})
    omp = merged.get("OMP_NUM_THREADS")
    intra = merged.get("ORT_INTRA_OP_THREADS")
    if script == "onnx":
        omp = omp or "4"
        intra = intra or omp
    return {"OMP_NUM_THREADS": omp, "ORT_INTRA_OP_THREADS": intra}


def read_rows(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """rows.jsonl を読む（壊れた行は飛ばす）。"""
    rows: list[dict[str, Any]] = []
    p = Path(path)
    if not p.is_file():
        return rows
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "id" in obj:
            rows.append(obj)
    return rows


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """rows から summary.json の数値部分を作る（成功 = error が無く rtf がある行）。"""
    ok = [r for r in rows if r.get("error") is None and r.get("rtf") is not None]
    rtf = [float(r["rtf"]) for r in ok]
    fpcm = [float(r["first_pcm_ms"]) for r in ok if r.get("first_pcm_ms") is not None]
    reg = [float(r["registration_ms"]) for r in ok if r.get("registration_ms") is not None]
    audio = [float(r["audio_s"]) for r in ok if r.get("audio_s") is not None]
    hit_max = sum(
        1 for r in ok if not str(r.get("stop_reason") or "").startswith(_STOP_HEAD_PREFIX)
    )
    return {
        "n": len(rows),
        "n_ok": len(ok),
        "rtf_mean": _mean(rtf),
        "rtf_p50": _percentile(rtf, 50),
        "rtf_p95": _percentile(rtf, 95),
        "first_pcm_ms_mean": _mean(fpcm),
        "first_pcm_ms_p50": _percentile(fpcm, 50),
        "first_pcm_ms_p95": _percentile(fpcm, 95),
        "registration_ms_p50": _percentile(reg, 50),
        "audio_s_total": float(sum(audio)),
        "n_hit_max": hit_max,
    }


def _write_json(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_bench(
    script: str,
    *,
    hf_model: str | os.PathLike[str],
    texts: Sequence[tuple[str, str]],
    reference_audio: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    system: Mapping[str, Any],
    python: str = sys.executable,
    repo_root: str | os.PathLike[str] | None = None,
    seed: int = 42,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    keep_audio: bool = True,
    timeout: float = 900,
) -> dict[str, Any]:
    """``texts`` の各文を ``run_official`` で測り、rows.jsonl と summary.json を書く。

    rows.jsonl に既にある id は測らない（再開）。summary は ``texts`` の id の行（同じ id が
    複数あれば最後の行）から作る。戻り値は summary。
    """
    if script not in _TASKS:
        raise ValueError(f"script must be one of {sorted(_TASKS)}: {script!r}")
    ids = [tid for tid, _ in texts]
    if len(set(ids)) != len(ids):
        raise ValueError("text ids must be unique")
    out = Path(out_dir)
    audio_dir, log_dir = out / "audio", out / "logs"
    for d in (out, audio_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = {str(r["id"]) for r in read_rows(rows_path)}

    for tid, text in texts:
        if tid in done:
            print(f"[official_bench] skip {tid} (already in rows.jsonl)", flush=True)
            continue
        wav = audio_dir / f"{tid}.wav"
        row = run_official(
            script,
            hf_model=hf_model,
            text=text,
            reference_audio=reference_audio,
            output_path=wav,
            repo_root=repo_root,
            python=python,
            seed=seed,
            extra_args=extra_args,
            env=env,
            timeout=timeout,
            log_path=log_dir / f"{tid}.log",
        )
        if not keep_audio:
            wav.unlink(missing_ok=True)
        record = {"id": tid, "text": text, **row}
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        status = (
            f"rtf={row['rtf']:.3f} first_pcm={row['first_pcm_ms']:.0f}ms stop={row['stop_reason']}"
            if row["error"] is None and row["first_pcm_ms"] is not None
            else f"ERROR {row['error']}"
        )
        print(f"[official_bench] {tid}: {status} (wall {row['wall_s']:.1f}s)", flush=True)

    latest: dict[str, dict[str, Any]] = {}
    for r in read_rows(rows_path):
        latest[str(r["id"])] = r
    rows = [latest[tid] for tid in ids if tid in latest]
    summary: dict[str, Any] = {
        "task": _TASKS[script],
        "system": dict(system),
        "script": _SCRIPT_NAMES[script],
        "hf_model": str(hf_model),
        "reference_audio": str(reference_audio),
        **summarize_rows(rows),
        "seed": seed,
        "extra_args": [str(a) for a in extra_args],
        "host": host_info(),
        "env": _thread_env(script, env),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(summary, out / "summary.json")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_text_arg(value: str) -> tuple[str, str]:
    tid, sep, text = value.partition("=")
    if not sep or not tid.strip() or not text:
        raise argparse.ArgumentTypeError(f"--text expects ID=TEXT, got {value!r}")
    return tid.strip(), text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m hojo_jp.eval.official_bench",
        description="公式 CLI（infer.py / onnx/infer.py）で RTF と初回音声を 1 文 1 プロセスで測る。",
    )
    p.add_argument("--script", required=True, choices=sorted(_TASKS))
    p.add_argument("--hf-model", required=True, help="公式形式のパッケージ（onnx は onnx/ を含む）")
    p.add_argument("--system-name", required=True, help="summary.json の system.name")
    p.add_argument(
        "--texts-label", default=None, help="summary.json の system.texts（例 ja_D / en）"
    )
    p.add_argument("--reference-audio", required=True)
    p.add_argument("--out", required=True, help="出力ディレクトリ")
    p.add_argument(
        "--texts-from", default=None, help="評価セット JSON（例 data/eval/hojo_ja_cat_v1_D.json）"
    )
    p.add_argument("--per-category", type=int, default=2)
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--field", choices=("synth_text", "text"), default="synth_text")
    p.add_argument(
        "--text",
        dest="texts",
        action="append",
        type=_parse_text_arg,
        default=[],
        metavar="ID=TEXT",
        help="文を直接指定（複数可。--texts-from の文の後ろに足す）",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--repo-root", default=None)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument(
        "--extra-arg",
        dest="extra_args",
        action="append",
        default=[],
        help="公式 CLI にそのまま渡す引数（複数可。値が - で始まるときは --extra-arg=--foo）",
    )
    p.add_argument("--no-keep-audio", dest="keep_audio", action="store_false")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    texts: list[tuple[str, str]] = []
    if args.texts_from:
        texts.extend(
            bench_texts(
                args.texts_from,
                per_category=args.per_category,
                categories=args.categories,
                field=args.field,
            )
        )
    texts.extend(args.texts)
    if not texts:
        print("error: no texts (give --texts-from and/or --text ID=TEXT)", file=sys.stderr)
        return 2
    # final.py（speed_cuda）と同じ形: {"name", "package", "texts"}
    system: dict[str, str] = {"name": args.system_name, "package": str(args.hf_model)}
    if args.texts_label:
        system["texts"] = args.texts_label
    summary = run_bench(
        args.script,
        hf_model=args.hf_model,
        texts=texts,
        reference_audio=args.reference_audio,
        out_dir=args.out,
        system=system,
        python=args.python,
        repo_root=args.repo_root,
        seed=args.seed,
        extra_args=args.extra_args,
        keep_audio=args.keep_audio,
        timeout=args.timeout,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["n_ok"] == summary["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
