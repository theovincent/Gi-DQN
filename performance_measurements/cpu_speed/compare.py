"""
Read perf_out/*.csv produced by run_perf.sh and print per-step counts plus
agent-to-env ratios. Subtracts baseline (N=0) from with (N=N) and divides by N.
"""

import argparse
import csv
import math
from pathlib import Path

# perf may report the same logical counter under cpu_core/X/ on hybrid Intel
# or as plain X elsewhere; check both and take whichever is populated.
ALIASES = {
    "instructions": ["instructions", "cpu_core/instructions/"],
    "cycles": ["cycles", "cpu_core/cycles/"],
    "fp_scalar_double": ["cpu_core/fp_arith_inst_retired.scalar_double/"],
    "fp_scalar_single": ["cpu_core/fp_arith_inst_retired.scalar_single/"],
    "fp_128b_double": ["cpu_core/fp_arith_inst_retired.128b_packed_double/"],
    "fp_128b_single": ["cpu_core/fp_arith_inst_retired.128b_packed_single/"],
    "fp_256b_double": ["cpu_core/fp_arith_inst_retired.256b_packed_double/"],
    "fp_256b_single": ["cpu_core/fp_arith_inst_retired.256b_packed_single/"],
    "energy_pkg_J": ["power/energy-pkg/"],
    "energy_cores_J": ["power/energy-cores/"],
}

# (key, lanes-per-instruction) for total FP arithmetic ops weighting.
FP_LANES = [
    ("fp_scalar_double", 1),
    ("fp_scalar_single", 1),
    ("fp_128b_double", 2),
    ("fp_128b_single", 4),
    ("fp_256b_double", 4),
    ("fp_256b_single", 8),
]


def parse_perf_csv(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or len(row) < 3:
                continue
            val_s, _unit, event = row[0], row[1], row[2]
            if val_s in ("<not counted>", "<not supported>"):
                continue
            try:
                out[event] = float(val_s)
            except ValueError:
                pass
    return out


def pick(d: dict[str, float], key: str) -> float:
    for name in ALIASES[key]:
        if name in d:
            return d[name]
    return 0.0


def diff_per_step(with_csv: Path, base_csv: Path, n: int) -> dict[str, float]:
    w = parse_perf_csv(with_csv)
    b = parse_perf_csv(base_csv)
    res: dict[str, float] = {}
    for key in ALIASES:
        res[key] = (pick(w, key) - pick(b, key)) / n
    res["fp_ops_total"] = sum(res[k] * lanes for k, lanes in FP_LANES)
    return res


def fmt(x: float) -> str:
    if math.isnan(x):
        return f"{'n/a':>15}"
    return f"{x:>15,.1f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--outdir", default="perf_out")
    args = p.parse_args()

    d = Path(args.outdir)
    targets = [("env", d / f"env_N{args.n}.csv", d / "env_baseline.csv")]
    for algo in ["dqn", "qrc", "idqn", "gidqn"]:
        targets.append((algo, d / f"agent_{algo}_N{args.n}.csv", d / f"agent_{algo}_baseline.csv"))

    results: dict[str, dict[str, float]] = {}
    for name, w, b in targets:
        if w.exists() and b.exists():
            results[name] = diff_per_step(w, b, args.n)

    if "env" not in results:
        raise SystemExit("env CSVs missing; nothing to compare against.")

    cols = list(results.keys())
    rows = [
        "instructions",
        "cycles",
        "fp_ops_total",
        "fp_scalar_double",
        "fp_scalar_single",
        "fp_128b_double",
        "fp_128b_single",
        "fp_256b_double",
        "fp_256b_single",
        "energy_pkg_J",
        "energy_cores_J",
    ]

    print(f"\nPer-step cost (N = {args.n:,})\n")
    print(f"{'metric':<22}" + "".join(f"{c:>15}" for c in cols))
    print("-" * (22 + 15 * len(cols)))
    for m in rows:
        line = f"{m:<22}" + "".join(fmt(results[c].get(m, math.nan)) for c in cols)
        print(line)

    print("\nAgent / env ratio")
    env = results["env"]
    for c in cols[1:]:
        ag = results[c]
        parts = []
        for m in ("instructions", "cycles", "fp_ops_total", "energy_pkg_J"):
            if env.get(m, 0) > 0:
                parts.append(f"{m}={ag[m] / env[m]:6.2f}x")
        print(f"  {c:<6} " + "  ".join(parts))


if __name__ == "__main__":
    main()
