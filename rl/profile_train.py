"""Where does training wall time go? Replays the training loop for a few
updates with per-phase timers (env step, H2D transfer, policy forward, PPO
update) using the trained checkpoint so behavior is realistic."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

import spout_gym

sys.path.insert(0, str(Path(__file__).parent))
from model import SpoutPolicy  # noqa: E402


def sync():
    torch.mps.synchronize()


def main():
    device = torch.device("mps")
    N, T = 128, 256
    env = spout_gym.SpoutVecEnv(N, seed=9, frame_skip=4, particle_subsample=1)
    policy = SpoutPolicy(env.num_scalars, env.num_actions, env.obs_size).to(device)
    ckpt = torch.load(
        Path(__file__).parent / "runs/overnight/ckpt_best.pt",
        map_location=device,
        weights_only=False,
    )
    policy.load_state_dict(ckpt["policy"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=2.5e-4)

    img, sca = env.reset()
    t_env = t_h2d = t_fwd = t_train = 0.0

    n_updates = 3
    for _ in range(n_updates):
        imgs = np.zeros((T, N, 2, 84, 84), dtype=np.float32)
        scas = np.zeros((T, N, env.num_scalars), dtype=np.float32)
        acts = np.zeros((T, N), dtype=np.int64)
        # rollout
        for t in range(T):
            t0 = time.perf_counter()
            ti = torch.from_numpy(img).to(device)
            ts = torch.from_numpy(sca).to(device)
            sync()
            t1 = time.perf_counter()
            with torch.no_grad():
                a, lp, _, v = policy.action_value(ti, ts)
            a_np = a.cpu().numpy()
            sync()
            t2 = time.perf_counter()
            imgs[t] = img
            scas[t] = sca
            acts[t] = a_np
            img, sca, r, term, trunc, *_ = env.step(a_np.astype(np.uint8))
            t3 = time.perf_counter()
            t_h2d += t1 - t0
            t_fwd += t2 - t1
            t_env += t3 - t2

        # fake-but-realistic PPO update (4 epochs x 4 minibatches)
        t0 = time.perf_counter()
        b_img = torch.from_numpy(imgs.reshape(T * N, 2, 84, 84)).to(device)
        b_sca = torch.from_numpy(scas.reshape(T * N, env.num_scalars)).to(device)
        b_act = torch.from_numpy(acts.reshape(T * N)).to(device)
        idx = np.arange(T * N)
        mbs = T * N // 4
        for _ in range(4):
            np.random.shuffle(idx)
            for s_ in range(0, T * N, mbs):
                mb = torch.from_numpy(idx[s_ : s_ + mbs]).to(device)
                _, nlp, ent, nv = policy.action_value(b_img[mb], b_sca[mb], action=b_act[mb])
                loss = nlp.mean() + 0.5 * (nv**2).mean() - 0.01 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        sync()
        t_train += time.perf_counter() - t0

    total = t_env + t_h2d + t_fwd + t_train
    steps = n_updates * T * N
    print(f"steps: {steps:,}   overall: {steps/total:.0f} env-steps/s")
    for name, v in [
        ("env.step (CPU sim, 4 frames)", t_env),
        ("obs H2D transfer", t_h2d),
        ("policy forward (rollout)", t_fwd),
        ("PPO update (fwd+bwd)", t_train),
    ]:
        print(f"  {name:32s} {v:7.1f}s  {100*v/total:5.1f}%")


if __name__ == "__main__":
    main()
