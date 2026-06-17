"""Record a video (mp4 or gif) of a trained policy playing Spout.

    python rl/render_video.py --ckpt rl/runs/overnight/ckpt_latest.pt --out spout_agent.mp4
"""

import argparse
import sys
from pathlib import Path

import imageio
import numpy as np
import torch

import spout_gym

sys.path.insert(0, str(Path(__file__).parent))
from model import SpoutPolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, default="spout_agent.mp4")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-seconds", type=float, default=180.0)
    p.add_argument("--scale", type=int, default=3, help="integer upscale factor")
    p.add_argument("--sample", action="store_true")
    p.add_argument("--device", type=str, default="mps")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    targs = ckpt["args"]

    env = spout_gym.SpoutVecEnv(
        1,
        seed=args.seed,
        frame_skip=targs["frame_skip"],
        particle_subsample=1,
        height_reward=targs["height_reward"],
        death_penalty=targs["death_penalty"],
    )
    policy = SpoutPolicy(env.num_scalars, env.num_actions, env.obs_size).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    img, sca = env.reset()
    frames = []
    fps = 60.0 / targs["frame_skip"]
    max_steps = int(args.max_seconds * fps)
    final_score = 0

    for _ in range(max_steps):
        with torch.no_grad():
            a, _, _, _ = policy.action_value(
                torch.from_numpy(img).to(device),
                torch.from_numpy(sca).to(device),
                greedy=not args.sample,
            )
        frame = env.render(0)
        if args.scale > 1:
            frame = np.kron(frame, np.ones((args.scale, args.scale, 1), dtype=np.uint8))
        # x264 requires even dimensions.
        if frame.shape[0] % 2 or frame.shape[1] % 2:
            frame = np.pad(
                frame,
                ((0, frame.shape[0] % 2), (0, frame.shape[1] % 2), (0, 0)),
            )
        frames.append(frame)
        img, sca, _r, term, trunc, _ret, _len, ep_sco = env.step(
            a.cpu().numpy().astype(np.uint8)
        )
        if term[0] or trunc[0]:
            final_score = int(ep_sco[0])
            break
    else:
        final_score = env.state(0)[0]

    out = args.out
    if out.endswith(".gif"):
        imageio.mimsave(out, frames, fps=int(fps), loop=0)
    else:
        imageio.mimsave(out, frames, fps=int(fps), macro_block_size=1)
    print(f"saved {out}: {len(frames)} frames ({len(frames)/fps:.0f}s), "
          f"score {final_score} (level {final_score // 480 + 1})")


if __name__ == "__main__":
    main()
