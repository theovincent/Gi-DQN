#!/usr/bin/env bash
# Run env_perf.py and agent_perf.py under identical `perf stat` invocations,
# once with N steps and once with 0.
set -euo pipefail

N=${1:-100000}
ALGOS=(dqn qrc idqn gidqn)
OUT=perf_out
mkdir -p "$OUT"

EVENTS="instructions,cycles,\
cpu_core/fp_arith_inst_retired.scalar_double/,\
cpu_core/fp_arith_inst_retired.scalar_single/,\
cpu_core/fp_arith_inst_retired.128b_packed_double/,\
cpu_core/fp_arith_inst_retired.128b_packed_single/,\
cpu_core/fp_arith_inst_retired.256b_packed_double/,\
cpu_core/fp_arith_inst_retired.256b_packed_single/,\
power/energy-pkg/,power/energy-cores/"

run () {
    local label=$1; shift
    taskset -c 0 perf stat -x, -e "$EVENTS" -o "$OUT/${label}.csv" -- "$@"
}

run "env_N${N}"     python env_perf.py "$N"
run "env_baseline"  python env_perf.py 0

for ALGO in "${ALGOS[@]}"; do
    run "agent_${ALGO}_N${N}"    python agent_perf.py "$N" --algo "$ALGO" --mode both
    run "agent_${ALGO}_baseline" python agent_perf.py 0    --algo "$ALGO" --mode both
done

python compare.py --n "$N" --outdir "$OUT"