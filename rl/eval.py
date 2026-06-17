"""Evaluate a trained Spout policy: greedy rollouts at full particle fidelity.

    python rl/eval.py --ckpt rl/runs/overnight/ckpt_latest.pt --episodes 20
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import spout_gym

sys.path.insert(0, str(Path(__file__).parent))
from model import SpoutPolicy  # noqa: E402


def evaluate(ckpt_path: str, episodes: int, seed: int, greedy: bool, device_str: str):
    device = torch.device(device_str)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    targs = ckpt["args"]

    n = min(episodes, 16)
    env = spout_gym.SpoutVecEnv(
        n,
        seed=seed,
        frame_skip=targs["frame_skip"],
        particle_subsample=1,  # full fidelity for evaluation
        height_reward=targs["height_reward"],
        death_penalty=targs["death_penalty"],
    )
    policy = SpoutPolicy(env.num_scalars, env.num_actions, env.obs_size).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    img, sca = env.reset()
    scores, lengths, levels = [], [], []
    while len(scores) < episodes:
        with torch.no_grad():
            a, _, _, _ = policy.action_value(
                torch.from_numpy(img).to(device),
                torch.from_numpy(sca).to(device),
                greedy=greedy,
            )
        img, sca, _r, term, trunc, _ret, ep_len, ep_sco = env.step(
            a.cpu().numpy().astype(np.uint8)
        )
        done = np.logical_or(term, trunc)
        for i in np.nonzero(done)[0]:
            if len(scores) < episodes:
                scores.append(float(ep_sco[i]))
                lengths.append(float(ep_len[i]) / 60.0)
                levels.append(int(ep_sco[i]) // 480 + 1)

    scores = np.array(scores)
    lengths = np.array(lengths)
    print(f"checkpoint: {ckpt_path} (trained {ckpt['global_step']:,} steps)")
    print(f"episodes:   {episodes}  policy: {'greedy' if greedy else 'sampling'}")
    print(f"score:      mean {scores.mean():.0f}  median {np.median(scores):.0f}  "
          f"min {scores.min():.0f}  max {scores.max():.0f}")
    print(f"levels:     mean {scores.mean()/480 + 1:.2f}  best {max(levels)}")
    print(f"duration:   mean {lengths.mean():.0f}s  max {lengths.max():.0f}s")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--sample", action="store_true", help="sample instead of argmax")
    p.add_argument("--device", type=str, default="mps")
    a = p.parse_args()
    evaluate(a.ckpt, a.episodes, a.seed, not a.sample, a.device)
