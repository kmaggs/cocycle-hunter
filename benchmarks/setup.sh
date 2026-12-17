#!/usr/bin/env bash
# From the repo root. Install into an isolated benchmark environment.
set -euo pipefail
test -f benchmarks/PROTOCOL.md
envdir="${BENCHMARK_VENV:-$PWD/benchmarks/.venv}"
work="${CHUNTER_WORK:-$PWD/benchmarks/.run}"
src="$work/upstream/scPrisma"
pin=b7bc40b7277654b917f0dae45f65935fdd3328d4
if [[ ! -d "$src/.git" ]]; then
    mkdir -p "$work/upstream"
    git init -q "$src"
    git -C "$src" remote add origin https://github.com/nitzanlab/scPrisma.git
    git -C "$src" fetch --filter=blob:none --no-tags --depth=1 origin "$pin"
    git -C "$src" sparse-checkout init --cone
    git -C "$src" sparse-checkout set scPrisma
    git -C "$src" checkout --detach "$pin"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
git -C "$src" diff --quiet HEAD -- scPrisma setup.py
UV_PROJECT_ENVIRONMENT="$envdir" uv sync --python 3.10.17 --locked --dev
uv pip install --python "$envdir/bin/python" -r benchmarks/extra-requirements.txt
# VeloCycle's wheel includes its complete 2023 notebook environment as exact
# dependencies. The shared analysis uses the repo lock and the additions above.
uv pip install --python "$envdir/bin/python" --no-deps velocycle==0.1.0.5 "$src"
"$envdir/bin/python" -c 'import chunter, velocycle, torch, pyro, scPrisma.algorithms, scPrisma.algorithms_torch'

