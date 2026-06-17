"""Microbenchmark: batched particle update (the env's dominant cost) on MPS.

Replicates the op structure of particles.wgsl per substep — Bresenham axis
choice, terrain gather, bounce mask, erosion scatter — across a batch of envs,
and measures game-frames/s to compare against the Rust CPU env (~43k frames/s
at 64 envs, ~340k particle-frame-updates per frame).
"""

import time

import torch

DEV = torch.device("mps")
W, WIN_H = 261, 480
P = 50_000  # particles per env (full fidelity)
SUBSTEPS = 10  # max Bresenham cells per frame
DT = 1.0 / 60.0
GRAV = -40.0
ELAST = 0.3
DMG_RATE = 0.1


def frame(terrain, pos, vel, ttl):
    """One game frame of particle updates for all envs. terrain: (N, WIN_H*W)."""
    n = terrain.shape[0]
    env_base = torch.arange(n, device=DEV).unsqueeze(1) * (WIN_H * W)

    live = ttl > 0
    cell = pos.floor().long()  # (N, P, 2)
    delta = vel * DT
    end = pos + delta
    end_cell = end.floor().long()
    adelta = delta.abs()
    step = torch.where(delta >= 0, 1, -1).long()
    num_cells = (end_cell - cell).abs().sum(-1)  # (N, P)

    start_rem = (0.5 - (pos - cell.float())) * step.float()
    err = adelta[..., 0] * start_rem[..., 1] - adelta[..., 1] * start_rem[..., 0]
    speed = vel.norm(dim=-1)
    dmg = DMG_RATE * speed

    for _ in range(SUBSTEPS):
        active = live & (num_cells > 0)
        horiz = (err + adelta[..., 0]) > -(err - adelta[..., 1])
        err = torch.where(horiz, err - adelta[..., 1], err + adelta[..., 0])
        axis = torch.where(horiz, 0, 1)
        # candidate cell
        cand = cell.clone()
        moved = torch.gather(cand, 2, axis.unsqueeze(-1)) + torch.gather(
            step, 2, axis.unsqueeze(-1)
        )
        cand.scatter_(2, axis.unsqueeze(-1), moved)
        inb = (
            (cand[..., 0] >= 0)
            & (cand[..., 0] < W)
            & (cand[..., 1] >= 0)
            & (cand[..., 1] < WIN_H)
        )
        flat = (env_base + (cand[..., 1].clamp(0, WIN_H - 1) * W + cand[..., 0].clamp(0, W - 1))).reshape(-1)
        health = terrain.reshape(-1).gather(0, flat).reshape(n, P)
        solid = health > 0
        erode_mask = active & inb
        # erosion: subtract damage from every entered cell
        terrain.reshape(-1).scatter_add_(
            0, flat, torch.where(erode_mask, -dmg, 0.0).reshape(-1)
        )
        bounce = active & (~inb | solid)
        # bounce: flip step + velocity on that axis; else commit the move
        adv = active & ~bounce
        cell = torch.where(adv.unsqueeze(-1), cand, cell)
        flip = bounce.unsqueeze(-1) & (axis.unsqueeze(-1) == torch.arange(2, device=DEV))
        step = torch.where(flip, -step, step)
        vel = torch.where(flip, -vel * ELAST, vel)
        num_cells = torch.where(active, num_cells - 1, num_cells)

    vel = vel + torch.tensor([0.0, GRAV * DT], device=DEV)
    pos = cell.float() + 0.5 + delta * 0  # approx position commit (perf-equivalent)
    ttl = ttl - DT
    return terrain, pos, vel, ttl


def bench(n_envs: int, frames: int = 120):
    g = torch.Generator(device="cpu").manual_seed(0)
    terrain = (
        (torch.rand((n_envs, WIN_H * W), generator=g) > 0.5).float() * 500.0
    ).to(DEV)
    pos = torch.rand((n_envs, P, 2), generator=g).to(DEV) * torch.tensor(
        [W - 1.0, WIN_H - 1.0]
    ).to(DEV)
    vel = (torch.rand((n_envs, P, 2), generator=g).to(DEV) - 0.5) * 500.0
    ttl = torch.rand((n_envs, P), generator=g).to(DEV) * 5.0

    # warmup
    for _ in range(10):
        terrain, pos, vel, ttl = frame(terrain, pos, vel, ttl)
    torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(frames):
        terrain, pos, vel, ttl = frame(terrain, pos, vel, ttl)
    torch.mps.synchronize()
    dt = time.perf_counter() - t0
    fps = n_envs * frames / dt
    print(
        f"envs={n_envs:4d}  {fps:9.0f} game-frames/s "
        f"({n_envs*frames*P/dt/1e9:.2f}B particle-updates/s)"
    )
    return fps


if __name__ == "__main__":
    for n in (16, 64, 128, 256):
        bench(n)
    print("\nreference: Rust CPU env = ~43,000 game-frames/s (64 envs, whole game)")
