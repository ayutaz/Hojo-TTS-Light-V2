#!/usr/bin/env bash
# Phase 1 GPU smoke（推論側）: Vast.ai のインスタンス上で実行する。
#   1) CUDA と torch の確認
#   2) 公開重みの取得
#   3) 公式 infer.py で EN/ZH/JA を合成し、初回音声と RTF を記録（diffusion_steps 1/2/4）
#   4) pymecari を Linux でビルドして D 案の表記を出す
# 使い方（リポジトリ直下で）: bash scripts/vast_jobs/p1_smoke_infer.sh <日本語参照wav> [英語参照wav]
# 出力: outputs/p1_smoke/ 以下（音声・ログ・summary）。git には入れない。
set -euo pipefail

JA_REF="${1:?日本語の参照音声を指定してください}"
EN_REF="${2:-$JA_REF}"
OUT="outputs/p1_smoke"
MODEL_DIR="${HOJO_MODEL_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
PY="${PYTHON:-.venv/bin/python}"
mkdir -p "$OUT/wav" "$OUT/log"

echo "== 1. 環境"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/log/gpu.csv"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())" | tee "$OUT/log/torch.txt"

echo "== 2. 公開重み"
if [ ! -f "$MODEL_DIR/config.json" ]; then
  hf download HojoAI/Hojo-TTS-Light-V2 --local-dir "$MODEL_DIR" >/dev/null
fi
du -sh "$MODEL_DIR"

echo "== 3. 公式 infer.py（CUDA）"
"$PY" - "$OUT" "$JA_REF" "$EN_REF" "$MODEL_DIR" "$PY" <<'PYEOF'
import json, subprocess, sys, time, re
from pathlib import Path

out, ja_ref, en_ref, model_dir, py = sys.argv[1:6]
sentences = json.loads(Path("scripts/smoke/sentences.json").read_text(encoding="utf-8"))
rows = []
for steps in (1, 2, 4):
    for s in sentences:
        ref = en_ref if s["lang"] == "en" else ja_ref
        wav = Path(out) / "wav" / f"s{steps}_{s['id']}.wav"
        cmd = [py, "infer.py", "--hf_model", model_dir, "--diffusion_steps", str(steps),
               "--text", s["text"], "--reference_audio", ref, "--output_path", str(wav), "--perf_log"]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        log = proc.stdout + proc.stderr
        (Path(out) / "log" / f"s{steps}_{s['id']}.log").write_text(log, encoding="utf-8")
        # 計測表の数値は infer.py の出力をそのまま保存し、要約は後で手元で取る
        rows.append({"id": s["id"], "lang": s["lang"], "steps": steps, "rc": proc.returncode,
                     "wall_s": round(time.time() - t0, 2), "wav": str(wav)})
        print(rows[-1], flush=True)
Path(out, "runs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
PYEOF

echo "== 4. pymecari の Linux ビルド"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" "pymecari @ git+https://github.com/ayutaz/pymecari@e0b0e55" 2>&1 | tail -5 | tee "$OUT/log/pymecari_build.txt"
  "$PY" - <<'PYEOF' 2>&1 | tee "$OUT/log/pymecari_render.txt"
from hojo_jp.text import analyze, render
for t in ["今日はいい天気ですね。", "次の電車は7時45分に2番線から発車します。"]:
    a = analyze(t)
    print(t, "->", render(a, "D"))
PYEOF
fi

echo "== 完了"; ls -la "$OUT"
