"""J1 の最終評価一式: 1 つの設定（``configs/eval/suites/j1_final.yaml``）で全項目を回し、1 つの
ディレクトリに jsonl と ``summary.md`` でまとめる。手順: docs/evaluation/j1-final.md

項目（``tasks``。H100 側で回す。Mac 側の ONNX の速さは ``scripts/j1_final_eval_mac.sh``）:

* ``speed_cuda``: 公式 ``infer.py --perf_log`` を 1 文 1 プロセスで（EXP-001 と同じ測り方）。
  :mod:`hojo_jp.eval.official_bench`。
* ``reading``: hojo_ja_cat_v1（120 文、D 案入力）の読み CER。分割合成の上限ごとに 1 回。
  :func:`hojo_jp.eval.runner.run_evaluation`。
* ``zeroshot_fleurs`` / ``zeroshot_gol`` / ``zeroshot_cv``: 学習に入っていない話者（FLEURS ja の test、gol の
  held-out ゲーム = split test、Common Voice ja の split test）。参照音声は同じ話者の別発話（:mod:`hojo_jp.eval.sets.zeroshot`。
  学習データには音声が無いので、目的・参照とも保存済みの VAE latent を VAE で戻した音声）。
  CER（runner）と話者類似度 SIM（評価用の話者モデル。:func:`score_sim`）。``gt``（目的発話の
  VAE 再構成）も同じ手順で測り、ASR の床と SIM の上限の目安にする。
* ``en_zh``: 英語・中国語の能力が残っているか（EXP-022）。:mod:`hojo_jp.eval.multilingual`。

出力（``out_dir``）::

    meta.json                         設定（環境変数を展開した後）、git、ホスト
    results.jsonl                     (task, system, variant) ごとの集計 1 行（summarize が作る）
    comparisons.jsonl                 対応ありの比較（J1 - 学習前。id で対応づけ）
    summary.md                        表
    speed_cuda/<system>/<texts>/      rows.jsonl, summary.json, logs/, audio/
    reading/<system>/<variant>/       report.json, report.md, audio/
    zeroshot_<name>/set/              eval_set.json, pairs.jsonl, build_info.json, audio/{ref,target}/
    zeroshot_<name>/<system|gt>/      report.json, sim.jsonl, sim_summary.json, audio/
    en_zh/<system>/                   rows.jsonl, summary.json, audio/
    mac/speed_onnx/...                Mac 側の script が書く

音声はこのディレクトリの下に置く（git に入れない。外部に公開しない）。各項目は終わると
``done.json`` を置き、もう一度回すと飛ばす（``--force`` で回し直す）。

    python -m hojo_jp.eval.final run --config configs/eval/suites/j1_final.yaml --out /workspace/eval/j1_final
    python -m hojo_jp.eval.final summarize /workspace/eval/j1_final
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import platform
import statistics
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

TASK_ORDER: tuple[str, ...] = (
    "speed_cuda",
    "reading",
    "zeroshot_fleurs",
    "zeroshot_gol",
    "zeroshot_cv",
    "en_zh",
)
ZEROSHOT_PREFIX = "zeroshot_"
GT_SYSTEM = "gt"
DONE = "done.json"

Log = Callable[[str], None]


# --------------------------------------------------------------------------- config


def _expand(obj: Any) -> Any:
    """文字列の ``$VAR`` / ``${VAR}`` と ``~`` を展開する（未定義の変数はそのまま残る）。"""
    if isinstance(obj, str):
        return os.path.expanduser(os.path.expandvars(obj))
    if isinstance(obj, Mapping):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def _unexpanded(obj: Any, where: str = "") -> list[str]:
    if isinstance(obj, str):
        return [f"{where}: {obj}"] if "$" in obj else []
    if isinstance(obj, Mapping):
        return [x for k, v in obj.items() for x in _unexpanded(v, f"{where}.{k}".strip("."))]
    if isinstance(obj, list):
        return [x for i, v in enumerate(obj) for x in _unexpanded(v, f"{where}[{i}]")]
    return []


def load_suite(path: str | Path) -> dict[str, Any]:
    """設定を読み、環境変数を展開する。必須のキーが無ければ ValueError。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    cfg = _expand(raw)
    for key in ("systems", "tasks"):
        if not isinstance(cfg.get(key), dict) or not cfg[key]:
            raise ValueError(f"{path}: '{key}' must be a non-empty mapping")
    for name, sys_cfg in cfg["systems"].items():
        if name == GT_SYSTEM:
            raise ValueError(f"system name {GT_SYSTEM!r} is reserved")
        if not isinstance(sys_cfg, dict) or not sys_cfg.get("package"):
            raise ValueError(f"systems.{name}.package is required")
    for task, task_cfg in cfg["tasks"].items():
        if task not in TASK_ORDER:
            raise ValueError(f"unknown task {task!r}; known: {TASK_ORDER}")
        for name in (task_cfg or {}).get("systems") or []:
            if name not in cfg["systems"]:
                raise ValueError(f"tasks.{task}.systems: unknown system {name!r}")
    return cfg


# --------------------------------------------------------------------------- helpers


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_done(path: Path) -> bool:
    return (path / DONE).is_file()


def _mark_done(path: Path, **info: Any) -> None:
    _write_json(path / DONE, {"finished_at": _now(), **info})


def stop_failed(reason: Any) -> bool:
    """学習中の評価（``hojo_jp.train.tts_eval.summarize``）と同じ: ``stop_at_*`` 以外は失敗。"""
    return not str(reason).startswith("stop_at")


# --------------------------------------------------------------------------- SIM


def score_sim(
    pairs: Sequence[tuple[str, str, str]],
    embedders: Mapping[str, Any],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``(id, 生成音声, 参照音声)`` の組ごとに、各話者モデルで cos 類似度を出す。

    返り値は (行, 集計)。行は ``{"id", "audio", "reference", "sim_<name>": float | None}``。
    集計は ``{name: {"n", "mean", "ci95", "median", "n_failed"}}``。参照の埋め込みは
    :func:`hojo_jp.eval.speaker.pairwise_similarity` がファイル単位でキャッシュする。
    """
    from .speaker import pairwise_similarity
    from .stats import bootstrap_mean_ci

    rows: list[dict[str, Any]] = [
        {"id": i, "audio": str(a), "reference": str(r)} for i, a, r in pairs
    ]
    summary: dict[str, Any] = {}
    for name, emb in embedders.items():
        values: list[float] = []
        failed = 0
        for row in rows:
            try:
                (v,) = pairwise_similarity(emb, [(row["audio"], row["reference"])])
            except Exception as exc:  # 失敗は行に残し、平均から外す
                row[f"sim_{name}"] = None
                row[f"sim_{name}_error"] = f"{type(exc).__name__}: {exc}"[:200]
                failed += 1
                continue
            row[f"sim_{name}"] = v
            values.append(v)
        lo, hi = bootstrap_mean_ci(values, seed=seed) if values else (math.nan, math.nan)
        summary[name] = {
            "n": len(values),
            "n_failed": failed,
            "mean": statistics.fmean(values) if values else None,
            "ci95": [lo, hi],
            "median": statistics.median(values) if values else None,
        }
    return rows, summary


def load_embedders(specs: Sequence[Mapping[str, Any]], log: Log) -> dict[str, Any]:
    """``[{name, optional?, label?, ...options}]`` から話者モデルを読む。

    ``optional: true`` のものは読めなければ警告して飛ばす（例: UniSpeech の重みが無い
    ``wavlm_ecapa``）。``label`` は列名（既定は name）。
    """
    from .speaker import load_speaker_embedder

    out: dict[str, Any] = {}
    for spec in specs:
        opts = dict(spec)
        name = str(opts.pop("name"))
        label = str(opts.pop("label", name))
        optional = bool(opts.pop("optional", False))
        try:
            out[label] = load_speaker_embedder(name, **opts)
            log(f"[final] SIM model {label} ({name}) loaded")
        except Exception as exc:
            if not optional:
                raise
            log(f"[final] SIM model {label} skipped: {type(exc).__name__}: {exc}")
    if not out:
        raise RuntimeError("no speaker model for SIM could be loaded")
    return out


# --------------------------------------------------------------------------- context


class Suite:
    """読み込んだモデル（合成器・ASR・話者モデル）を項目の間で使い回す。"""

    def __init__(
        self, cfg: Mapping[str, Any], out_dir: Path, *, limit: int | None, log: Log
    ) -> None:
        self.cfg = cfg
        self.out = out_dir
        self.limit = limit
        self.log = log
        self.seed = int(cfg.get("seed", 42))
        self._synths: dict[str, Any] = {}
        self._asr: dict[str, Any] = {}
        self._embedders: dict[str, Any] | None = None

    # -- models -------------------------------------------------------------------------

    def system(self, name: str) -> dict[str, Any]:
        return dict(self.cfg["systems"][name])

    def synth(self, name: str, *, chunk_max_chars: int | str | None = None) -> Any:
        """``hojo_torch`` の合成器（1 system 1 回だけ読む）。分割合成の設定は呼ぶたびに差し替える。"""
        from .chunking import make_chunk_config

        if name not in self._synths:
            from .synth import load_synthesizer

            sys_cfg = self.system(name)
            synth_cfg = dict(self.cfg.get("synth") or {})
            opts = {**dict(synth_cfg.get("options") or {}), **dict(sys_cfg.get("options") or {})}
            opts["model_dir"] = sys_cfg["package"]
            spec = str(sys_cfg.get("spec", synth_cfg.get("spec", "hojo_torch")))
            t0 = time.perf_counter()
            self._synths[name] = load_synthesizer(spec, opts)
            self.log(f"[final] loaded {name} ({spec}) in {time.perf_counter() - t0:.1f}s")
        synth = self._synths[name]
        # system の chunk（例 {clause_end: period}）は synth.chunk に重ねる
        chunk_opts = {
            **dict((self.cfg.get("synth") or {}).get("chunk") or {}),
            **dict(self.system(name).get("chunk") or {}),
        }
        if isinstance(chunk_max_chars, str) and chunk_max_chars.strip().lower() == "auto":
            n: int | str | None = "auto"
        else:
            n = int(chunk_max_chars) if chunk_max_chars else None
            n = n if n and n > 0 else None
        synth.chunking = make_chunk_config(
            n,
            **{k: v for k, v in chunk_opts.items() if k != "max_chars"},
        )
        return synth

    def asr(self, key: str) -> Any:
        """``asr.<key>``（例 ``ja``）の ASR。1 回だけ読む。"""
        if key not in self._asr:
            from .asr import load_asr

            spec = (self.cfg.get("asr") or {}).get(key)
            if not spec:
                raise ValueError(f"asr.{key} is not configured")
            self._asr[key] = load_asr(dict(spec))
        return self._asr[key]

    def embedders(self) -> dict[str, Any]:
        if self._embedders is None:
            self._embedders = load_embedders(list(self.cfg.get("sim") or []), self.log)
        return self._embedders

    def free_synths(self) -> None:
        """合成器を手放す（GPU のメモリを空ける）。"""
        self._synths.clear()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    # -- shared pieces ------------------------------------------------------------------

    def task_cfg(self, task: str) -> dict[str, Any]:
        return dict(self.cfg["tasks"].get(task) or {})

    def systems_for(self, task: str, only: Sequence[str] | None) -> list[str]:
        names = list(self.task_cfg(task).get("systems") or [])
        return [n for n in names if not only or n in only]

    def eval_config(
        self,
        *,
        experiment_id: str,
        eval_set: str,
        system: str | None,
        output_dir: Path,
        mode: str,
        data_root: str | None = None,
        frontend: str | None = None,
        reference_audio: str | None = None,
        limit: int | None = None,
        suite_limit: bool = True,
        extra_system: Mapping[str, Any] | None = None,
    ) -> Any:
        from .config import EvalConfig

        if system is None:
            sys_info: dict[str, Any] = {"name": GT_SYSTEM, "frontend": "none"}
        else:
            sys_cfg = self.system(system)
            sys_info = {
                "name": system,
                "checkpoint": sys_cfg["package"],
                "frontend": frontend or sys_cfg.get("frontend") or "unknown",
                "description": sys_cfg.get("description", ""),
            }
            if sys_cfg.get("options"):
                # 合成器への上乗せ（例 ref_denoise）も結果に残す
                sys_info["options"] = dict(sys_cfg["options"])
        sys_info.update(extra_system or {})
        synth_cfg = dict(self.cfg.get("synth") or {})
        return EvalConfig(
            experiment_id=experiment_id,
            eval_set=eval_set,
            system=sys_info,
            asr={"primary": dict((self.cfg.get("asr") or {})["ja"])},
            mode=mode,
            data_root=data_root,
            output_dir=str(output_dir),
            limit=limit if limit is not None or not suite_limit else self.limit,
            synth=(
                {
                    "spec": synth_cfg.get("spec", "hojo_torch"),
                    "reference_audio": reference_audio,
                    "seed": self.seed,
                }
                if mode == "synth"
                else None
            ),
            metrics={
                "reading_converter": self.cfg.get("reading_converter", "pyopenjtalk_cutetts"),
                "f0": False,
                "speaker": None,
                "max_duration_s": None,
            },
            seed=self.seed,
        )


# --------------------------------------------------------------------------- tasks


def task_speed_cuda(s: Suite, systems: Sequence[str], force: bool) -> None:
    from .official_bench import bench_texts, run_bench

    t = s.task_cfg("speed_cuda")
    for name in systems:
        sys_cfg = s.system(name)
        wanted = list(sys_cfg.get("speed_texts") or t.get("texts") or ["ja_D", "en"])
        sets: dict[str, list[tuple[str, str]]] = {}
        if "ja_D" in wanted:
            sets["ja_D"] = bench_texts(
                str(t.get("eval_set", "data/eval/hojo_ja_cat_v1_D.json")),
                per_category=int(t.get("per_category", 2)),
                field="synth_text",
            )
        if "en" in wanted:
            sets["en"] = [(f"en{i + 1}", str(x)) for i, x in enumerate(t.get("en_texts") or [])]
        for label, texts in sets.items():
            if not texts:
                continue
            if s.limit is not None:
                texts = texts[: s.limit]
            out = s.out / "speed_cuda" / name / label
            if _is_done(out) and not force:
                s.log(f"[final] skip speed_cuda/{name}/{label} (done)")
                continue
            s.log(f"[final] speed_cuda {name} {label}: {len(texts)} texts")
            run_bench(
                "cuda",
                hf_model=sys_cfg["package"],
                texts=texts,
                reference_audio=str(t.get("reference_audio") or s.cfg["reference_audio"]),
                out_dir=out,
                system={"name": name, "package": sys_cfg["package"], "texts": label},
                seed=s.seed,
            )
            _mark_done(out)


def task_reading(s: Suite, systems: Sequence[str], force: bool) -> None:
    from .runner import run_evaluation

    t = s.task_cfg("reading")
    chunks = [int(c) for c in (t.get("chunk_max_chars") or [40])]
    for name in systems:
        for chunk in s.system(name).get("reading_chunks", chunks):
            variant = f"chunk{chunk}" if chunk and int(chunk) > 0 else "nochunk"
            out = s.out / "reading" / name / variant
            if _is_done(out) and not force:
                s.log(f"[final] skip reading/{name}/{variant} (done)")
                continue
            cfg = s.eval_config(
                experiment_id=f"j1final-reading-{name}-{variant}",
                eval_set=str(t.get("eval_set", "data/eval/hojo_ja_cat_v1_D.json")),
                system=name,
                output_dir=out,
                mode="synth",
                reference_audio=str(t.get("reference_audio") or s.cfg["reference_audio"]),
                extra_system={"chunk_max_chars": int(chunk)},
            )
            run_evaluation(
                cfg,
                asrs={"primary": s.asr("ja")},
                synth=s.synth(name, chunk_max_chars=int(chunk)),
                log=s.log,
            )
            _mark_done(out)


def _zeroshot_pairs(
    report: Mapping[str, Any], eval_set: Any, set_dir: Path
) -> list[tuple[str, str, str]]:
    """runner の行（音声のパス）と評価セット（参照音声）から SIM の組を作る。"""
    refs = {it.id: str(set_dir / it.reference_audio) for it in eval_set.items if it.reference_audio}
    pairs = []
    for row in report.get("rows") or []:
        audio = row.get("audio")
        if row.get("status") != "ok" or not audio or row["id"] not in refs:
            continue
        pairs.append((str(row["id"]), str(audio), refs[row["id"]]))
    return pairs


def task_zeroshot(s: Suite, task: str, systems: Sequence[str], force: bool) -> None:
    from .manifest import load_eval_set
    from .runner import run_evaluation
    from .sets import zeroshot

    t = s.task_cfg(task)
    set_dir = s.out / task / "set"
    set_path = set_dir / "eval_set.json"
    # build は同じ条件の eval_set.json と音声がそろっていればすぐ戻り、足りない音声だけを作る
    build_kw = dict(t.get("select") or {})
    if s.limit is not None:
        build_kw["max_items"] = min(int(build_kw.get("max_items", 300)), s.limit)
    zeroshot.build(
        str(t.get("data_dir") or s.cfg["data_dir"]),
        set_dir,
        source=str(t["source"]),
        vae_package=str(t.get("vae_package") or s.system(systems[0])["package"]),
        device=str(t.get("device", "cuda")),
        force=force,
        **build_kw,
    )
    eval_set = load_eval_set(set_path)
    frontends = sorted({str(it.meta.get("frontend_id")) for it in eval_set.items})
    s.log(f"[final] {task}: {len(eval_set.items)} items, frontends {frontends}")

    runs: list[tuple[str, str | None]] = [(name, name) for name in systems]
    if t.get("gt", True):
        runs.insert(0, (GT_SYSTEM, None))
    for label, name in runs:
        out = s.out / task / label
        if _is_done(out) and not force:
            s.log(f"[final] skip {task}/{label} (done)")
            continue
        chunk = int(t.get("chunk_max_chars", 0) or 0)
        cfg = s.eval_config(
            experiment_id=f"j1final-{task}-{label}",
            eval_set=str(set_path),
            system=name,
            output_dir=out,
            mode="real" if name is None else "synth",
            data_root=str(set_dir),
            frontend=",".join(frontends),
            suite_limit=False,  # 件数は作成時に絞った
            extra_system={"chunk_max_chars": chunk, "reference": "same speaker, other utterance"},
        )
        report = run_evaluation(
            cfg,
            asrs={"primary": s.asr("ja")},
            synth=None if name is None else s.synth(name, chunk_max_chars=chunk),
            log=s.log,
        )
        pairs = _zeroshot_pairs(report, eval_set, set_dir)
        sim_rows, sim_summary = score_sim(pairs, s.embedders(), seed=s.seed)
        _write_jsonl(out / "sim.jsonl", sim_rows)
        _write_json(out / "sim_summary.json", {"task": task, "system": label, "sim": sim_summary})
        del report  # 集計は summarize が report.json から読み直す
        _mark_done(out, n_pairs=len(pairs))


def task_en_zh(s: Suite, systems: Sequence[str], force: bool) -> None:
    from .asr import load_asr
    from .multilingual import DEFAULT_ASR, run_multilingual
    from .sets.en_zh import en_zh_eval_set

    t = s.task_cfg("en_zh")
    langs = tuple(t.get("langs") or ("en", "zh"))
    limit = s.limit if s.limit is not None else t.get("limit_per_lang")
    eval_set = en_zh_eval_set(langs=langs, limit_per_lang=limit)
    asr_specs = {**DEFAULT_ASR, **dict(t.get("asr") or {})}
    asr = {}
    for lang in langs:
        spec = dict(asr_specs[lang])
        spec.setdefault("device", t.get("asr_device", "cuda"))
        key = f"en_zh:{lang}"
        if key not in s._asr:
            s._asr[key] = load_asr(spec)
        asr[lang] = s._asr[key]
    for name in systems:
        out = s.out / "en_zh" / name
        if _is_done(out) and not force:
            s.log(f"[final] skip en_zh/{name} (done)")
            continue
        sys_cfg = s.system(name)
        run_multilingual(
            # 既定は分割なし。en_zh.chunk_max_chars で英中も句の切れ目で分けて合成できる
            s.synth(name, chunk_max_chars=t.get("chunk_max_chars")),
            eval_set,
            asr=asr,
            out_dir=out,
            reference_audio=str(t.get("reference_audio") or s.cfg["reference_audio"]),
            system={"name": name, "package": sys_cfg["package"]},
            seed=s.seed,
            log=s.log,
        )
        _mark_done(out)


def run_suite(
    cfg: Mapping[str, Any],
    out_dir: Path,
    *,
    only: Sequence[str] | None = None,
    systems: Sequence[str] | None = None,
    limit: int | None = None,
    force: bool = False,
    log: Log = print,
) -> dict[str, Any]:
    """設定の項目を ``TASK_ORDER`` の順に回し、最後に :func:`summarize` する。

    1 つの項目が失敗しても残りは回す（失敗は ``errors.jsonl`` と返り値に残す）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    required = {k: v for k, v in cfg.items() if k != "sim"}
    required["sim"] = [x for x in cfg.get("sim") or [] if not x.get("optional")]
    bad = _unexpanded(required)
    if bad:
        raise ValueError("unset environment variables in the config: " + "; ".join(bad))
    from .report import git_info

    meta = {
        "started_at": _now(),
        "config": cfg,
        "git": git_info(),
        "host": {"platform": platform.platform(), "machine": platform.machine()},
        "limit": limit,
        "only": list(only or []),
    }
    _write_json(out_dir / "meta.json", meta)
    suite = Suite(cfg, out_dir, limit=limit, log=log)
    errors: list[dict[str, Any]] = []
    for task in TASK_ORDER:
        if task not in cfg["tasks"] or (only and task not in only):
            continue
        names = suite.systems_for(task, systems)
        if not names:
            continue
        t0 = time.perf_counter()
        log(f"[final] == {task} ({', '.join(names)})")
        try:
            if task == "speed_cuda":
                task_speed_cuda(suite, names, force)
            elif task == "reading":
                task_reading(suite, names, force)
            elif task.startswith(ZEROSHOT_PREFIX):
                task_zeroshot(suite, task, names, force)
            elif task == "en_zh":
                task_en_zh(suite, names, force)
        except Exception as exc:
            err = {"task": task, "error": f"{type(exc).__name__}: {exc}", "at": _now()}
            err["traceback"] = traceback.format_exc()[-4000:]
            errors.append(err)
            log(f"[final] {task} FAILED: {err['error']}")
        log(f"[final] == {task} took {time.perf_counter() - t0:.0f}s")
    if errors:
        with (out_dir / "errors.jsonl").open("a", encoding="utf-8") as fh:
            for e in errors:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    result = summarize(out_dir)
    result["errors"] = errors
    return result


# --------------------------------------------------------------------------- summarize


def _metric(stats: Mapping[str, Any] | None) -> dict[str, Any]:
    stats = stats or {}
    ci = stats.get("ci95") or [None, None]
    return {"mean": _finite(stats.get("mean")), "ci_lo": _finite(ci[0]), "ci_hi": _finite(ci[1])}


def _runner_result(
    task: str, system: str, variant: str, report: Mapping[str, Any]
) -> dict[str, Any]:
    overall = (report.get("summary") or {}).get("overall") or {}
    rows = report.get("rows") or []
    reasons = [r["stop_reason"] for r in rows if r.get("stop_reason") is not None]
    n_chunks = [int(r["n_chunks"]) for r in rows if r.get("n_chunks") is not None]
    res: dict[str, Any] = {
        "task": task,
        "system": system,
        "variant": variant,
        "n": overall.get("n_rows"),
        "n_failed": overall.get("n_failed"),
        "cer_reading": _metric(overall.get("cer_reading")),
        "cer": _metric(overall.get("cer")),
        "stop_fail_rate": (sum(stop_failed(x) for x in reasons) / len(reasons))
        if reasons
        else None,
        "chunk_stop_fail_rate": (
            sum(int(r.get("chunk_stop_fail") or 0) for r in rows) / sum(n_chunks)
            if n_chunks and sum(n_chunks)
            else None
        ),
        "flags": overall.get("flags"),
    }
    by_cat = (report.get("summary") or {}).get("by_category") or {}
    if len(by_cat) > 1:
        res["cer_reading_by_category"] = {
            c: _finite(((v or {}).get("cer_reading") or {}).get("mean")) for c, v in by_cat.items()
        }
    walls = [float(r["synth_wall_s"]) for r in rows if r.get("synth_wall_s") is not None]
    durs = [
        float(r["duration_s"])
        for r in rows
        if r.get("synth_wall_s") is not None and r.get("duration_s")
    ]
    if walls and sum(durs) > 0:
        res["synth_rtf_total"] = sum(walls) / sum(durs)
    return res


def _row_values(report: Mapping[str, Any], key: str) -> dict[str, float]:
    return {
        str(r["id"]): float(r[key])
        for r in report.get("rows") or []
        if r.get("status") == "ok" and r.get(key) is not None
    }


def _paired(
    a: Mapping[str, float], b: Mapping[str, float], *, seed: int = 42
) -> dict[str, Any] | None:
    from .stats import paired_compare

    ids = sorted(set(a) & set(b))
    if len(ids) < 2:
        return None
    cmp = paired_compare([a[i] for i in ids], [b[i] for i in ids], seed=seed).to_dict()
    cmp["n_dropped"] = len(set(a) ^ set(b))
    return cmp


def summarize(out_dir: Path, *, baseline: str = "base_ext", target: str = "j1") -> dict[str, Any]:
    """結果ディレクトリを走査し、``results.jsonl``・``comparisons.jsonl``・``summary.md`` を書く。

    対応ありの比較は ``target - baseline``（英中は ``target - public``）。id で対応づける。
    """
    out_dir = Path(out_dir)
    results: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    reports: dict[tuple[str, str, str], dict[str, Any]] = {}

    for path in sorted((out_dir / "reading").glob("*/*/report.json")):
        system, variant = path.parent.parent.name, path.parent.name
        rep = _read_json(path)
        reports[("reading", system, variant)] = rep
        results.append(_runner_result("reading", system, variant, rep))

    for task_dir in sorted(out_dir.glob(f"{ZEROSHOT_PREFIX}*")):
        for path in sorted(task_dir.glob("*/report.json")):
            system = path.parent.name
            rep = _read_json(path)
            reports[(task_dir.name, system, "")] = rep
            res = _runner_result(task_dir.name, system, "", rep)
            sim_path = path.parent / "sim_summary.json"
            if sim_path.is_file():
                res["sim"] = {
                    k: _metric(v) | {"n": v.get("n")}
                    for k, v in _read_json(sim_path)["sim"].items()
                }
            results.append(res)

    for path in sorted((out_dir / "en_zh").glob("*/summary.json")):
        summ = _read_json(path)
        for lang, v in (summ.get("by_lang") or {}).items():
            results.append(
                {
                    "task": "en_zh",
                    "system": path.parent.name,
                    "variant": lang,
                    "metric": v.get("metric"),
                    "n": v.get("n"),
                    "n_failed": v.get("n_failed"),
                    "err": _metric(v),
                    "micro": _finite(v.get("micro")),
                }
            )

    for path in sorted(out_dir.rglob("summary.json")):
        try:
            summ = _read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        task = summ.get("task") if isinstance(summ, dict) else None
        if task not in ("speed_cuda", "speed_onnx"):
            continue
        sys_info = summ.get("system") or {}
        results.append(
            {
                "task": task,
                "system": sys_info.get("name", path.parent.name),
                "variant": str(path.parent.relative_to(out_dir)),
                "n": summ.get("n"),
                "n_ok": summ.get("n_ok"),
                "rtf_p50": _finite(summ.get("rtf_p50")),
                "rtf_mean": _finite(summ.get("rtf_mean")),
                "rtf_p95": _finite(summ.get("rtf_p95")),
                "first_pcm_ms_p50": _finite(summ.get("first_pcm_ms_p50")),
                "first_pcm_ms_p95": _finite(summ.get("first_pcm_ms_p95")),
                "registration_ms_p50": _finite(summ.get("registration_ms_p50")),
                "n_hit_max": summ.get("n_hit_max"),
                "host": summ.get("host"),
            }
        )

    # 対応ありの比較（J1 - 学習前）
    for (task, system, variant), rep in sorted(reports.items()):
        if system != target:
            continue
        base = reports.get((task, baseline, variant))
        if base is None:
            continue
        for key in ("cer_reading", "cer"):
            cmp = _paired(_row_values(base, key), _row_values(rep, key))
            if cmp:
                comparisons.append(
                    {
                        "task": task,
                        "variant": variant,
                        "metric": key,
                        "a": baseline,
                        "b": target,
                        **cmp,
                    }
                )
        if task.startswith(ZEROSHOT_PREFIX):
            sa = _read_jsonl(out_dir / task / baseline / "sim.jsonl")
            sb = _read_jsonl(out_dir / task / target / "sim.jsonl")
            names = sorted(
                {k for r in sb for k in r if k.startswith("sim_") and not k.endswith("_error")}
            )
            for k in names:
                va = {r["id"]: float(r[k]) for r in sa if r.get(k) is not None}
                vb = {r["id"]: float(r[k]) for r in sb if r.get(k) is not None}
                cmp = _paired(va, vb)
                if cmp:
                    comparisons.append(
                        {
                            "task": task,
                            "variant": "",
                            "metric": k,
                            "a": baseline,
                            "b": target,
                            **cmp,
                        }
                    )
    en_a = _read_jsonl(out_dir / "en_zh" / "public" / "rows.jsonl")
    en_b = _read_jsonl(out_dir / "en_zh" / target / "rows.jsonl")
    if en_a and en_b:
        from .multilingual import paired_lang_compare

        for lang in sorted({str(r.get("lang")) for r in en_b}):
            cmp = paired_lang_compare(en_a, en_b, lang)
            if cmp:
                comparisons.append(
                    {
                        "task": "en_zh",
                        "variant": lang,
                        "metric": "err",
                        "a": "public",
                        "b": target,
                        **cmp,
                    }
                )

    _write_jsonl(out_dir / "results.jsonl", results)
    _write_jsonl(out_dir / "comparisons.jsonl", comparisons)
    md = render_summary(results, comparisons, out_dir)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return {"results": results, "comparisons": comparisons, "summary_md": md}


def _pct(v: Any) -> str:
    f = _finite(v)
    return "-" if f is None else f"{100 * f:.1f}%"


def _num(v: Any, digits: int = 3) -> str:
    f = _finite(v)
    return "-" if f is None else f"{f:.{digits}f}"


def _ci(m: Mapping[str, Any] | None, fmt: Callable[[Any], str] = _pct) -> str:
    m = m or {}
    if m.get("mean") is None:
        return "-"
    return f"{fmt(m['mean'])} [{fmt(m.get('ci_lo'))}, {fmt(m.get('ci_hi'))}]"


def render_summary(
    results: Sequence[Mapping[str, Any]], comparisons: Sequence[Mapping[str, Any]], out_dir: Path
) -> str:
    lines = [f"# J1 最終評価（{out_dir.name}）", ""]
    meta_path = out_dir / "meta.json"
    if meta_path.is_file():
        meta = _read_json(meta_path)
        git = meta.get("git") or {}
        lines.append(
            f"- 開始: {meta.get('started_at')}、commit: `{git.get('commit')}`"
            f"{'（dirty）' if git.get('dirty') else ''}、limit: {meta.get('limit')}"
        )
        for name, sys_cfg in ((meta.get("config") or {}).get("systems") or {}).items():
            lines.append(
                f"- system `{name}`: `{sys_cfg.get('package')}` {sys_cfg.get('description', '')}"
            )
        lines.append("")

    def by_task(prefix: str) -> list[Mapping[str, Any]]:
        return [r for r in results if str(r.get("task", "")).startswith(prefix)]

    reading = by_task("reading")
    if reading:
        cats = sorted({c for r in reading for c in (r.get("cer_reading_by_category") or {})})
        head = [
            "system",
            "分割",
            "読み CER [95% CI]",
            "表記 CER",
            *cats,
            "停止失敗",
            "塊の停止失敗",
            "失敗",
            "n",
        ]
        lines += ["## 読み CER（hojo_ja_cat_v1、D 案入力）", "", _row(head), _sep(len(head))]
        for r in reading:
            lines.append(
                _row(
                    [
                        r["system"],
                        r["variant"],
                        _ci(r.get("cer_reading")),
                        _pct((r.get("cer") or {}).get("mean")),
                        *[_pct((r.get("cer_reading_by_category") or {}).get(c)) for c in cats],
                        _pct(r.get("stop_fail_rate")),
                        _pct(r.get("chunk_stop_fail_rate")),
                        str(r.get("n_failed")),
                        str(r.get("n")),
                    ]
                )
            )
        lines.append("")

    zs = by_task(ZEROSHOT_PREFIX)
    if zs:
        sims = sorted({k for r in zs for k in (r.get("sim") or {})})
        head = [
            "項目",
            "system",
            "読み CER [95% CI]",
            "表記 CER",
            *[f"SIM {k} [95% CI]" for k in sims],
            "停止失敗",
            "失敗",
            "n",
        ]
        lines += [
            "## 未学習話者 zero-shot（参照 = 同じ話者の別発話）",
            "",
            _row(head),
            _sep(len(head)),
        ]
        for r in zs:
            lines.append(
                _row(
                    [
                        str(r["task"]).removeprefix(ZEROSHOT_PREFIX),
                        r["system"],
                        _ci(r.get("cer_reading")),
                        _pct((r.get("cer") or {}).get("mean")),
                        *[_ci((r.get("sim") or {}).get(k), _num) for k in sims],
                        _pct(r.get("stop_fail_rate")),
                        str(r.get("n_failed")),
                        str(r.get("n")),
                    ]
                )
            )
        lines += [
            "",
            f"`{GT_SYSTEM}` は目的発話そのもの（VAE 再構成）: CER は ASR の床、SIM は参照との上限の目安。",
            "",
        ]

    ez = by_task("en_zh")
    if ez:
        head = ["system", "言語", "指標", "平均 [95% CI]", "micro", "失敗", "n"]
        lines += ["## 英語・中国語の維持（EXP-022）", "", _row(head), _sep(len(head))]
        for r in ez:
            lines.append(
                _row(
                    [
                        r["system"],
                        r["variant"],
                        str(r.get("metric")),
                        _ci(r.get("err")),
                        _pct(r.get("micro")),
                        str(r.get("n_failed")),
                        str(r.get("n")),
                    ]
                )
            )
        lines.append("")

    sp = by_task("speed")
    if sp:
        head = [
            "経路",
            "system",
            "文",
            "RTF p50",
            "RTF p95",
            "初回音声 p50 (ms)",
            "初回音声 p95 (ms)",
            "登録 p50 (ms)",
            "上限で停止",
            "n_ok/n",
        ]
        lines += [
            "## 速さ（公式 CLI、1 文 1 プロセス、warm-up 後）",
            "",
            _row(head),
            _sep(len(head)),
        ]
        for r in sp:
            lines.append(
                _row(
                    [
                        "CUDA infer.py" if r["task"] == "speed_cuda" else "CPU onnx/infer.py",
                        str(r["system"]),
                        str(r["variant"]),
                        _num(r.get("rtf_p50")),
                        _num(r.get("rtf_p95")),
                        _num(r.get("first_pcm_ms_p50"), 1),
                        _num(r.get("first_pcm_ms_p95"), 1),
                        _num(r.get("registration_ms_p50"), 1),
                        str(r.get("n_hit_max")),
                        f"{r.get('n_ok')}/{r.get('n')}",
                    ]
                )
            )
        lines.append("")

    if comparisons:
        head = [
            "項目",
            "variant",
            "指標",
            "比較",
            "差の平均 [95% CI]",
            "悪化/改善/同じ",
            "MDE",
            "n（捨てた数）",
        ]
        lines += [
            "## 対応ありの比較（b - a。誤り率は負が改善、SIM は正が改善）",
            "",
            _row(head),
            _sep(len(head)),
        ]
        for c in comparisons:
            is_sim = str(c["metric"]).startswith("sim_")
            fmt = _num if is_sim else _pct
            lines.append(
                _row(
                    [
                        str(c["task"]),
                        str(c.get("variant") or "-"),
                        str(c["metric"]),
                        f"{c['b']} - {c['a']}",
                        f"{fmt(c['difference'])} [{fmt(c['low'])}, {fmt(c['high'])}]"
                        + (" *" if c.get("significant") else ""),
                        f"{c['worse']}/{c['better']}/{c['unchanged']}",
                        fmt(c.get("mde")),
                        f"{c['n']}（{c.get('n_dropped', 0)}）",
                    ]
                )
            )
        lines += ["", "`*` は 95% CI が 0 を含まない。", ""]

    err_path = out_dir / "errors.jsonl"
    if err_path.is_file():
        lines += ["## 失敗した項目", ""]
        lines += [f"- {e['task']}: {e['error']}（{e['at']}）" for e in _read_jsonl(err_path)]
        lines.append("")
    return "\n".join(lines)


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _sep(n: int) -> str:
    return "|" + "---|" * n


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m hojo_jp.eval.final", description=__doc__.split("\n")[0]
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="設定の項目を回してまとめる")
    r.add_argument("--config", default="configs/eval/suites/j1_final.yaml")
    r.add_argument("--out", required=True, help="結果ディレクトリ")
    r.add_argument("--only", nargs="+", choices=TASK_ORDER, help="回す項目を絞る")
    r.add_argument("--systems", nargs="+", help="回す system を絞る")
    r.add_argument("--limit", type=int, help="各項目の件数の上限（動作確認用）")
    r.add_argument("--force", action="store_true", help="終わった項目も回し直す")
    sm = sub.add_parser(
        "summarize", help="結果ディレクトリから results.jsonl と summary.md を作り直す"
    )
    sm.add_argument("out")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "summarize":
        res = summarize(Path(args.out))
        print(res["summary_md"])
        return 0
    cfg = load_suite(args.config)
    res = run_suite(
        cfg,
        Path(args.out),
        only=args.only,
        systems=args.systems,
        limit=args.limit,
        force=args.force,
    )
    print(res["summary_md"])
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
