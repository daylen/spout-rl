"""Benchmark spout_gym throughput at different env counts / particle subsampling."""

import time

import numpy as np
import spout_gym


def bench(num_envs: int, subsample: int, steps: int = 200) -> float:
    env = spout_gym.SpoutVecEnv(num_envs, seed=1, particle_subsample=subsample)
    env.reset()
    rng = np.random.default_rng(0)
    # Bias toward thrust so plenty of particles are alive (worst case).
    actions = rng.choice([1, 1, 4, 5, 2, 3], size=(steps, num_envs)).astype(np.uint8)
    t0 = time.perf_counter()
    for i in range(steps):
        env.step(actions[i])
    dt = time.perf_counter() - t0
    sps = num_envs * steps / dt
    print(
        f"envs={num_envs:3d} subsample={subsample}  "
        f"{sps:9.0f} env-steps/s  ({sps * 4:10.0f} frames/s)"
    )
    return sps


if __name__ == "__main__":
    for sub in (1, 2, 4):
        for n in (16, 32, 64):
            bench(n, sub)
