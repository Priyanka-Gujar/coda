#!/usr/bin/env bash
# Set up the WLK streaming benchmark on a Mac with Apple silicon.
#
# Creates .venv-bench at the repo root from mac/requirements.lock, the same
# locked packages the CODA Mac app installs (as mac/common.sh does), then runs
# the suite's checks without running anything. Safe to run again: it only
# reinstalls when the lock file changed.
#
# Run from anywhere: benchmarks/lang_support/setup_wlk_bench.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
VENV=.venv-bench
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"

fail() { echo "Setup stopped: $*" >&2; exit 1; }

echo "== WLK streaming benchmark setup =="
[ "$(uname -sm)" = "Darwin arm64" ] \
    || fail "this benchmark needs a Mac with Apple silicon."
command -v uv >/dev/null || fail "uv is not installed. Install it with:
    curl -LsSf https://astral.sh/uv/install.sh | sh
then open a new Terminal window and run this again."
for tool in ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || fail "$tool is not installed. Install it with:
    brew install ffmpeg
(Homebrew itself: see https://brew.sh), then run this again."
done
[ -d benchmarks/lang_support/data/pt_br/audio ] || fail "the audio is missing.
Unzip the audio file you were sent into benchmarks/lang_support:
    unzip wlk_bench_audio.zip -d benchmarks/lang_support"

if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating $VENV with Python 3.12..."
    uv venv --managed-python --python 3.12 "$VENV"
fi
if ! cmp -s mac/requirements.lock "$VENV/requirements.lock"; then
    echo "Installing the locked packages (a few minutes the first time)..."
    uv pip sync --python "$VENV/bin/python" mac/requirements.lock
    cp mac/requirements.lock "$VENV/requirements.lock"
fi

echo
echo "Checking this Mac, the packages and the data..."
if "$VENV/bin/python" benchmarks/lang_support/run_wlk_suite.py --dry-run; then
    echo
    echo "Setup complete. Start the benchmark (it runs for several hours) with:"
    echo "    $VENV/bin/python benchmarks/lang_support/run_wlk_suite.py"
else
    echo
    echo "Setup installed the packages, but the checks above found problems."
    echo "Fix them, then run this script again."
    exit 1
fi
