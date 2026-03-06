#!/usr/bin/env bash
# Benchmark solve_qp: main vs optimization branch
# Usage: bash run_benchmark.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_DIR/.bench_venv"
RESULTS_MAIN="$REPO_DIR/.bench_main.txt"
RESULTS_OPT="$REPO_DIR/.bench_opt.txt"
CURRENT_BRANCH=$(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD)

echo "=== QP Solver Benchmark: main vs optimization ==="
echo ""

# --- Create venv once if it doesn't exist ---
if [ ! -d "$VENV_DIR" ]; then
    echo "[setup] Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --quiet --upgrade pip
    "$VENV_DIR/bin/pip" install --quiet jax jaxlib numpy
fi

run_on_branch() {
    local branch="$1"
    local outfile="$2"

    echo "[bench] Switching to branch: $branch"
    git -C "$REPO_DIR" stash --quiet || true
    git -C "$REPO_DIR" checkout --quiet "$branch"

    echo "[bench] Installing qpax from $branch..."
    "$VENV_DIR/bin/pip" install --quiet -e "$REPO_DIR"

    echo "[bench] Running benchmark..."
    "$VENV_DIR/bin/python" "$REPO_DIR/benchmark.py" | tee "$outfile"
    echo ""
}

# Run on main
run_on_branch "main" "$RESULTS_MAIN"

# Run on optimization branch
run_on_branch "optimization" "$RESULTS_OPT"

# Restore original branch
echo "[bench] Restoring branch: $CURRENT_BRANCH"
git -C "$REPO_DIR" checkout --quiet "$CURRENT_BRANCH"
git -C "$REPO_DIR" stash pop --quiet 2>/dev/null || true

# --- Side-by-side comparison ---
echo "=== Results Comparison ==="
echo ""
printf "%-35s  %12s  %12s  %10s\n" "Problem" "main (ms)" "opt (ms)" "speedup"
echo "------------------------------------------------------------------------"

# Parse both result files and compare
python3 - "$RESULTS_MAIN" "$RESULTS_OPT" <<'PYEOF'
import sys, re

def parse(path):
    rows = []
    with open(path) as f:
        for line in f:
            # Match lines like: "small  (n=10,  m=2,  p=5 )       0.1234     0.0123      5"
            m = re.match(r'^(.{35})\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if m:
                rows.append((m.group(1).strip(), float(m.group(2)), float(m.group(3)), int(m.group(4))))
    return rows

main_rows = parse(sys.argv[1])
opt_rows  = parse(sys.argv[2])

for (label, m_med, m_std, m_it), (_, o_med, o_std, o_it) in zip(main_rows, opt_rows):
    speedup = m_med / o_med if o_med > 0 else float('inf')
    flag = " <-- faster" if speedup > 1.05 else (" <-- slower" if speedup < 0.95 else "")
    print(f"{label:<35}  {m_med:>12.4f}  {o_med:>12.4f}  {speedup:>9.2f}x{flag}")
PYEOF

echo ""
