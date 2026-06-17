# Spout RL

A reinforcement-learning agent that plays [Spout](https://github.com/glalonde/spout)
(glalonde's wgpu remake) via PPO on a faithful headless reimplementation of the
game.

> **Attribution.** The `spout/` directory is **[glalonde/spout](https://github.com/glalonde/spout)**,
> the original game by Geoff Lalonde — vendored here so the project is
> self-contained and buildable. All credit for the game itself goes to him.
> My additions to it are limited to RL agent-mode support (`src/agent_io.rs`,
> `src/bin_agent.rs`, and small hooks in `main.rs`/`lib.rs`/`particles.rs`),
> all inert unless `SPOUT_AGENT` is set. The upstream repo carries no license;
> it is included here with that understanding. Everything outside `spout/`
> (`spout_gym/`, `spout_harness/`, `rl/`) is my own work.

## Layout

| Path | Purpose |
|------|---------|
| `spout/` | Clone of the original game (one 3-line accessor added in particles.rs) |
| `spout_gym/` | Rust crate: headless CPU port of the game + PyO3 vectorized env |
| `spout_harness/` | Runs the REAL game headless in lockstep, driven by the policy over stdio |
| `rl/play_real_game.py` | Plays a checkpoint in the real game and records its rendered frames |
| `rl/agent_server.py` | Policy server for live in-game play (stdio protocol) |
| `rl/train_ppo.py` | PPO training (CleanRL-style, PyTorch on MPS) |
| `rl/eval.py` | Greedy evaluation of a checkpoint (full particle fidelity) |
| `rl/render_video.py` | Record an mp4/gif of a checkpoint playing |
| `rl/bench.py` | Env throughput benchmark |
| `rl/runs/<name>/` | Run artifacts: config, CSV log, stdout, checkpoints |

## The environment

`spout_gym` ports the game logic line-by-line from the original sources:

- **Ship physics** (`ship.rs`): thrust 100 u/s², rotation 7.5 rad/s, gravity −40,
  speed clamp 400, 60 Hz integration.
- **Level generation** (`level_manager.rs`): per-level random rectangle
  vacancies with the same difficulty curve; level 0's bottom half cleared.
- **Particle exhaust** (`emitter.wgsl` / `particles.wgsl`): 10,000 particles/s
  at 250 u/s with 5 s TTL, Bresenham terrain traversal, erosion
  (`damage = 0.1 × speed` per cell), elastic bounce (0.3), active-window
  culling. This is the digging mechanic.
- **Collision** (`collision.wgsl`): 28 swept hull sample points, Bresenham
  walk, earliest-impact resolution.
- **Scoring/timer** (`scoring.rs`, `main.rs`): score = max height; 60 s
  banked time award per level crossed; deaths: terrain hit, off-screen, timer.

Known deviations from the real game (all minor):
- Collision resolves synchronously (the game pipelines it over 1–2 frames of
  GPU readback latency).
- Emitter angle noise is uniform RNG instead of value-noise "tentacles".
- Optional `particle_subsample=k` simulates 1/k particles at k× damage
  (training default is 1 = full fidelity).

**Interface** (per env): action ∈ {noop, thrust, left, right, thrust+left,
thrust+right} at 15 Hz (frame-skip 4); observation = 2×84×84 image (terrain
occupancy + particle density, 2 world units/pixel, window centered on ship,
asymmetric upward) + 9 scalars (velocity, heading, x, viewport-relative y,
timer, level progress, etc.); reward = 0.01/height-unit gained − 3 on death.

## Usage

```bash
# build the env (needs the venv's Python for PyO3)
cd spout_gym && ../.venv/bin/maturin develop --release

# run the Rust test suite (ports of the game's own unit tests)
PYO3_PYTHON=$PWD/../.venv/bin/python cargo test --release

# train
.venv/bin/python rl/train_ppo.py --run-name overnight --num-envs 128 \
    --total-steps 90000000 --max-hours 10

# monitor
tail -f rl/runs/overnight/stdout.log

# evaluate / record video
.venv/bin/python rl/eval.py --ckpt rl/runs/overnight/ckpt_latest.pt --episodes 20
.venv/bin/python rl/render_video.py --ckpt rl/runs/overnight/ckpt_latest.pt --out agent.mp4
```

Training resumes automatically from `ckpt_latest.pt` if the run name already
exists.

## Live play in the actual windowed game

The shipped `cargo run` build can play itself. Set `SPOUT_AGENT` to a command
that launches the policy server; the game spawns it, skips the title, and on
every decision reads its live terrain + particle GPU buffers back to the CPU,
builds the exact training observation (`spout::agent_io`, shared with the
harness), and injects the returned action into `InputState` — the same field
the keyboard writes.

```bash
cd spout
RUST_LOG=spout=info \
SPOUT_AGENT="../.venv/bin/python ../rl/agent_server.py --ckpt ../rl/runs/overnight/ckpt_best.pt" \
  cargo run --release
```

Decisions are paced by *game time* (15 Hz), not frame count, so the policy
keeps its trained cadence even though the window runs uncapped (~115 fps here).
Verified: the agent climbs 2→3→4→5 at ~40 s/level in the real window, matching
the headless harness. Changes to the upstream game are minimal and feature-
gated: a 3-line particle-buffer accessor, the shared `agent_io` module, and an
`Agent` (`bin_agent.rs`) that's inert unless `SPOUT_AGENT` is set.

## CPU vs GPU env (measured)

Wall-time split of the training loop on the M5 Pro (`rl/profile_train.py`):
env step 21%, obs transfer 3%, rollout forward 9%, **PPO update 66%**. The
env is not the bottleneck, so a free env would speed training ≤1.3×.

A batched GPU port of the env's dominant kernel (particle Bresenham +
erosion) in PyTorch/MPS (`rl/bench_gpu_kernel.py`) runs at **~460
game-frames/s flat across batch sizes 16–256** vs **~43,000 frames/s** for
the Rust CPU env — ~90× slower. Eager tensor ops materialize ~20
full-batch intermediates per Bresenham substep (~10 substeps/frame), so the
kernel is memory-bandwidth-bound; batching can't amortize that. A
custom Metal/WGSL kernel with a batch axis (like the game's own shaders)
would beat CPU on raw env throughput, but with the learner owning 2/3 of
wall time it cannot pay for itself on this machine.

## Why PPO (not DQN / EfficientZero)

EfficientZero-style model-based RL buys sample efficiency, which matters when
the environment is slow or expensive. Here the headless env does >40k
frames/s on this machine, so samples are nearly free and the bottleneck is
gradient compute. PPO with many parallel envs is the most robust way to spend
that budget in a single unattended overnight run; DQN would also work but is
slower to stabilize and harder to parallelize cleanly.
