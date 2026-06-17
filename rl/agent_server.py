"""Policy server for live in-game play. Speaks the binary stdio protocol the
windowed game's agent mode uses: read one observation (2*84*84 f32 image, then
9 f32 scalars), reply with one action byte. Runs forever.

The game spawns this via the SPOUT_AGENT env var, e.g.:
    SPOUT_AGENT=".venv/bin/python rl/agent_server.py --ckpt rl/runs/overnight/ckpt_best.pt"

CPU inference by default — for a single sample it beats MPS (no dispatch
overhead) and is ~0.2 ms, far inside the 66 ms budget.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import SpoutPolicy  # noqa: E402

OBS = 84
NSCA = 9
IMG_FLOATS = 2 * OBS * OBS
IMG_BYTES = IMG_FLOATS * 4
SCA_BYTES = NSCA * 4


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return b""  # pipe closed → game exited
        buf.extend(chunk)
    return bytes(buf)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="rl/runs/overnight/ckpt_best.pt")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--sample", action="store_true", help="sample instead of argmax")
    args = p.parse_args()

    torch.set_num_threads(1)
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    policy = SpoutPolicy(NSCA, 6, OBS).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    # Log to stderr so it doesn't corrupt the stdout action channel.
    print(f"[agent_server] loaded {args.ckpt} on {args.device}", file=sys.stderr, flush=True)

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    greedy = not args.sample

    with torch.no_grad():
        while True:
            raw_img = read_exact(stdin, IMG_BYTES)
            if not raw_img:
                break
            raw_sca = read_exact(stdin, SCA_BYTES)
            if not raw_sca:
                break
            img = np.frombuffer(raw_img, np.float32).reshape(1, 2, OBS, OBS)
            sca = np.frombuffer(raw_sca, np.float32).reshape(1, NSCA)
            a, _, _, _ = policy.action_value(
                torch.from_numpy(img.copy()).to(device),
                torch.from_numpy(sca.copy()).to(device),
                greedy=greedy,
            )
            stdout.write(bytes([int(a.item()) & 0xFF]))
            stdout.flush()

    print("[agent_server] stdin closed, exiting", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
