"""Run the trained policy in the REAL game (spout_harness lockstep binary)
and record the game's own rendered frames to a video.

    python rl/play_real_game.py --ckpt rl/runs/overnight/ckpt_best.pt --out real_game.mp4
"""

import argparse
import subprocess
import sys
from pathlib import Path

import imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import SpoutPolicy  # noqa: E402

ROOT = Path(__file__).parent.parent
W, H = 261, 160
OBS = 84
NSCA = 9
IMG_BYTES = 2 * OBS * OBS * 4
SCA_BYTES = NSCA * 4


def read_exact(pipe, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = pipe.read(n - len(buf))
        if not chunk:
            raise EOFError("harness closed pipe")
        buf.extend(chunk)
    return bytes(buf)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="rl/runs/overnight/ckpt_best.pt")
    p.add_argument("--out", type=str, default="rl/spout_real_game.mp4")
    p.add_argument("--max-seconds", type=float, default=420.0)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--device", type=str, default="mps")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    policy = SpoutPolicy(NSCA, 6, OBS).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    harness = ROOT / "spout_harness/target/release/spout_harness"
    proc = subprocess.Popen(
        [str(harness), "--max-seconds", str(args.max_seconds)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=ROOT / "spout",  # so game_config.toml is found
        bufsize=0,
    )

    writer = imageio.get_writer(args.out, fps=60, macro_block_size=1)
    frames = 0
    score = None
    try:
        while True:
            tag = read_exact(proc.stdout, 1)
            if tag == b"F":
                rgb = np.frombuffer(read_exact(proc.stdout, W * H * 3), np.uint8)
                frame = rgb.reshape(H, W, 3)
                if args.scale > 1:
                    frame = np.kron(
                        frame, np.ones((args.scale, args.scale, 1), dtype=np.uint8)
                    )
                if frame.shape[0] % 2 or frame.shape[1] % 2:
                    frame = np.pad(
                        frame,
                        ((0, frame.shape[0] % 2), (0, frame.shape[1] % 2), (0, 0)),
                    )
                writer.append_data(frame)
                frames += 1
                if frames % 1800 == 0:
                    print(f"  {frames/60:.0f}s of gameplay...", flush=True)
            elif tag == b"O":
                img = np.frombuffer(read_exact(proc.stdout, IMG_BYTES), np.float32)
                sca = np.frombuffer(read_exact(proc.stdout, SCA_BYTES), np.float32)
                with torch.no_grad():
                    a, _, _, _ = policy.action_value(
                        torch.from_numpy(img.reshape(1, 2, OBS, OBS).copy()).to(device),
                        torch.from_numpy(sca.reshape(1, NSCA).copy()).to(device),
                        greedy=not args.sample,
                    )
                proc.stdin.write(bytes([int(a.item())]))
                proc.stdin.flush()
            elif tag == b"E":
                score = int.from_bytes(read_exact(proc.stdout, 4), "little", signed=True)
                end_frames = int.from_bytes(read_exact(proc.stdout, 4), "little")
                cause = read_exact(proc.stdout, 1)[0]
                cause_s = ["collided", "fell off", "time expired", "truncated"][cause]
                print(
                    f"REAL GAME episode: score {score} (level {score // 480 + 1}), "
                    f"{end_frames/60:.0f}s, end: {cause_s}"
                )
                break
    finally:
        writer.close()
        proc.wait(timeout=10)

    print(f"saved {args.out}: {frames} frames ({frames/60:.0f}s at real-time 60fps)")
    return score


if __name__ == "__main__":
    main()
