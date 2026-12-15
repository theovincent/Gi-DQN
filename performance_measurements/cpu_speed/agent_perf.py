"""
Measure agent per-iter CPU cost via diff-of-two-runs under `perf stat`.

Usage:
    python agent_perf.py N [--algo {dqn,qrc,idqn,gidqn}]
                            [--mode {best,learn,both}] [--warmup 500]

`--mode both` runs one best_action call + one learn_on_batch call per
iteration.
"""

import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_backend_optimization_level=0")

import jax
import jax.numpy as jnp

from tests.utils import Generator
from slimdqn.algorithms.dqn import DQN
from slimdqn.algorithms.dqnrcshared import DQNRCShared
from slimdqn.algorithms.idqnshared import iDQNShared
from slimdqn.algorithms.gidqnshared import GiDQNShared

BATCH = 16
OBS_DIM = (16, 16, 2)
N_ACTIONS = 10
FEATURES = [16, 256]
N_BELLMAN = 5


def build(algo: str):
    key = jax.random.PRNGKey(0)
    if algo == "dqn":
        return DQN(key, OBS_DIM, N_ACTIONS, FEATURES, 6.25e-5, 0.99, 1, 1, 8000), True
    if algo == "qrc":
        return DQNRCShared(key, OBS_DIM, N_ACTIONS, FEATURES, 6.25e-5, 0.99, 1, 0.25, 8000, 1), False
    if algo == "idqn":
        return iDQNShared(key, OBS_DIM, N_ACTIONS, N_BELLMAN, FEATURES, 6.25e-5, 0.99, 1, 0.25, 8000), True
    if algo == "gidqn":
        return GiDQNShared(key, OBS_DIM, N_ACTIONS, N_BELLMAN, FEATURES, 6.25e-5, 0.99, 1, 0.25, 8000, 1), True
    raise ValueError(algo)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("n_steps", type=int)
    p.add_argument("--algo", default="dqn", choices=["dqn", "qrc", "idqn", "gidqn"])
    p.add_argument("--mode", default="both", choices=["best", "learn", "both"])
    p.add_argument("--warmup", type=int, default=500)
    args = p.parse_args()

    gen = Generator(BATCH, OBS_DIM, N_ACTIONS)
    q, has_target = build(args.algo)

    obs = gen.state(jax.random.PRNGKey(0))
    samples = gen.samples(jax.random.PRNGKey(0))
    weights = jnp.ones(BATCH)

    best_jit = jax.jit(q.best_action)
    learn_jit = jax.jit(q.learn_on_batch)

    if has_target:

        def learn_call() -> None:
            out = learn_jit(q.params, q.target_params, q.optimizer_state, samples, weights)
            jax.block_until_ready(out)

    else:

        def learn_call() -> None:
            out = learn_jit(q.params, q.optimizer_state, samples, weights)
            jax.block_until_ready(out)

    def best_call() -> None:
        jax.block_until_ready(best_jit(q.params, obs))

    if args.mode == "best":
        step = best_call
    elif args.mode == "learn":
        step = learn_call
    else:

        def step() -> None:
            best_call()
            learn_call()

    for _ in range(args.warmup):
        step()
    for _ in range(args.n_steps):
        step()


if __name__ == "__main__":
    sys.exit(main())
