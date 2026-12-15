"""
Measure per-step CPU cost of the project's AtariEnv wrapper via
diff-of-two-runs under `perf stat`.

Usage:
    python env_perf.py N [--rom Breakout]
                          [--height 16] [--width 16]
                          [--n_stacked 2] [--n_skipped 4]
                          [--warmup 500]

Pair with a baseline run at N=0; subtract counters and divide by N
for per-step cost. Defaults match observation_dim=(16, 16, 2); pass
--height 84 --width 84 --n_stacked 4 for the standard Atari config.
"""

import argparse
import sys

import numpy as np

# Adjust the import path if your AtariEnv lives elsewhere in the project.
from slimdqn.environments.atari import AtariEnv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("n_steps", type=int)
    p.add_argument("--rom", default="Breakout", help="ROM name in gymnasium's ALE/<name>-v5 namespace.")
    p.add_argument("--height", type=int, default=16)
    p.add_argument("--width", type=int, default=16)
    p.add_argument(
        "--n_stacked", type=int, default=2, help="Stacked frames in the observation (matches agent obs_dim[-1])."
    )
    p.add_argument("--n_skipped", type=int, default=4, help="ALE frames per AtariEnv.step (frame skip).")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = AtariEnv(
        name=args.rom,
        state_height_width=(args.height, args.width),
        n_stacked_frames=args.n_stacked,
        n_skipped_frames=args.n_skipped,
    )
    env.reset()

    rng = np.random.default_rng(args.seed)
    n_actions = env.n_actions

    def env_step() -> None:
        a = int(rng.integers(n_actions))
        _, terminal = env.step(a)
        if terminal:
            env.reset()

    for _ in range(args.warmup):
        env_step()
    for _ in range(args.n_steps):
        env_step()


if __name__ == "__main__":
    sys.exit(main())
