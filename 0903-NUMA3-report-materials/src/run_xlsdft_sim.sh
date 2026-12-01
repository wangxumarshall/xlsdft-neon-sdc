#!/usr/bin/env bash
# Full XLSDFT via main.cpp (SCF → density_solver → Xlsdft), armie64 simulator.
# Case: src/run_sim (8³ grid, nb=32, 1 SCF iter). LVTX backend.
#
# Usage:
#   ./run_xlsdft_sim.sh           # ref then opt, compare logs
#   ./run_xlsdft_sim.sh ref       # ref only
#   ./run_xlsdft_sim.sh opt       # opt only (CHEFSI_USE_OPT=1)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RUN="$ROOT/run_sim"
REPO="$(cd "$ROOT/.." && pwd)"
BIN="$ROOT/a.out"
NTHREADS="${OMP_NUM_THREADS:-3}"
MODE="${1:-both}"

exec bash -lic "
set -euo pipefail
cd '$ROOT'
make -f Makefile.xlsdft_sim USE_LVTX_BACKEND=1 SKIP_LVTX_PIN=1 a.out
cd '$RUN'
export OMP_NUM_THREADS=$NTHREADS
export OPENBLAS_NUM_THREADS=$NTHREADS
export GOTO_NUM_THREADS=$NTHREADS
rm -f ref.log opt.log

run_one() {
  local label=\"\$1\"
  echo \"=== \$label ===\"
  armie64 mpirun -np 1 '$BIN' -name chefsi 2>&1 | tee \"\${label}.log\"
}

case '$MODE' in
  ref)
    unset CHEFSI_USE_OPT
    run_one ref
    ;;
  opt)
    export CHEFSI_USE_OPT=1
    run_one opt
    ;;
  both)
    unset CHEFSI_USE_OPT
    run_one ref
    export CHEFSI_USE_OPT=1
    run_one opt
    python3 '$REPO/utils/compare_xlsdft_scf.py' ref.log opt.log --tol 1e-6
    ;;
  *)
    echo 'usage: $0 [ref|opt|both]' >&2
    exit 1
    ;;
esac
"
