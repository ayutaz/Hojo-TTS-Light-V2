#!/usr/bin/env bash
# Vast.ai（Ubuntu 22.04, x86_64）で pymecari を固定コミットからビルドし、.venv に入れる。
# wheel は /workspace/wheels に残す。tmux の中で走らせ、出力はログへ:
#   tmux new -d -s mecari 'bash scripts/vast_jobs/build_pymecari.sh > logs/vast/mecari.log 2>&1'
#
# 必要なもの（pymecari docs/BUILDING.md）: bazelisk（Bazel 9.x）、clang、submodule third_party/mecari、Python 3.11+。
# clang の版に注意（2026-12-16 に確認）:
#   - Ubuntu 22.04 標準の clang 14: abseil の std::source_location が無くて失敗する。
#   - Ubuntu 22.04 の clang-15 (15.0.7): protobuf の parse_context.h を読む途中でコンパイラが落ちる (exit 139)。
#   - 16 以上が要る（上流 CI は clang 22）。22.04 の公式リポジトリには無いので、
#     LLVM 公式リリースの tarball を /opt に展開して使う（CLANG_DIR で別の場所も指定できる）。
# Bazel の action は PATH が違うので、CC/CXX は絶対パスで渡す（BUILDING.md の Linux の注意）。
set -euo pipefail
REV="${PYMECARI_REV:-e0b0e551ab8611eb9be21fe48e73a51355840b31}"
LLVM_VER="${LLVM_VER:-20.1.8}"
CLANG_DIR="${CLANG_DIR:-/opt/LLVM-${LLVM_VER}-Linux-X64}"
SRC=/workspace/pymecari
WHEELS=/workspace/wheels
PROJECT=/workspace/Hojo-TTS-Light-V2
export PATH=/root/.local/bin:$PATH
export LC_ALL=C.UTF-8 LANG=C.UTF-8 DEBIAN_FRONTEND=noninteractive

echo "== $(date -u +%FT%TZ) pymecari rev=$REV"
apt-get update -qq
apt-get install -y -qq git curl xz-utils python3 >/dev/null

# clang >= 16
if [ ! -x "$CLANG_DIR/bin/clang" ]; then
  tarball="LLVM-${LLVM_VER}-Linux-X64.tar.xz"
  curl -fsSL -o "/opt/$tarball" \
    "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VER}/$tarball"
  tar -xJf "/opt/$tarball" -C /opt
  rm -f "/opt/$tarball"
fi
"$CLANG_DIR/bin/clang" --version | head -1
major=$("$CLANG_DIR/bin/clang" -dumpversion | cut -d. -f1)
[ "$major" -ge 16 ] || { echo "clang $major is too old (need >= 16)"; exit 1; }
export CC="$CLANG_DIR/bin/clang" CXX="$CLANG_DIR/bin/clang++"

# bazelisk
if ! command -v bazelisk >/dev/null; then
  curl -fsSL -o /usr/local/bin/bazelisk \
    https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-amd64
  chmod +x /usr/local/bin/bazelisk
fi

# ソース（固定コミット + submodule）
if [ ! -d "$SRC/.git" ]; then
  git clone -q https://github.com/ayutaz/pymecari "$SRC"
fi
cd "$SRC"
git fetch -q origin
git checkout -q "$REV"
git submodule update --init --recursive -q

# ネイティブライブラリ（src/pymecari/_lib/libmecari_capi.so）。出力は切らずにログへ流す。
rm -f src/pymecari/_lib/libmecari_capi.so
start=$(date +%s)
python3 scripts/build_native.py
echo "native build: $(( $(date +%s) - start ))s"
test -f src/pymecari/_lib/libmecari_capi.so

# wheel（_lib にライブラリがあるので setup.py は再ビルドしない）
mkdir -p "$WHEELS"
rm -f "$WHEELS"/pymecari-*.whl
uv build --wheel -o "$WHEELS"
ls -l "$WHEELS"/pymecari-*.whl

# プロジェクトの .venv へ入れて確かめる（初回はモデル prons_pitch をキャッシュへ取得する）
cd "$PROJECT"
uv pip install --python .venv/bin/python --reinstall "$WHEELS"/pymecari-*.whl
.venv/bin/python - <<'PY'
from hojo_jp.text import analyze, render
for t in ["今日はいい天気ですね。", "次の電車は7時45分に2番線から発車します。"]:
    print(t, "->", render(analyze(t), "D"))
PY
echo "== $(date -u +%FT%TZ) done"
