"""PPO training for Spout (CleanRL-style, single file).

Example:
    python rl/train_ppo.py --run-name overnight --total-steps 150000000
"""

import argparse
import csv
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import spout_gym

import sys

sys.path.insert(0, str(Path(__file__).parent))
from model import SpoutPolicy  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, default="ppo")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=150_000_000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--anneal-lr", action="store_true", default=True)
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--particle-subsample", type=int, default=1)
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--height-reward", type=float, default=0.01)
    p.add_argument("--death-penalty", type=float, default=3.0)
    p.add_argument("--erosion-reward", type=float, default=0.0)
    p.add_argument("--ckpt-every-updates", type=int, default=50)
    p.add_argument("--max-hours", type=float, default=0.0, help="stop after N hours (0 = no limit)")
    p.add_argument("--device", type=str, default="mps")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(__file__).parent / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device(args.device if torch.backends.mps.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = spout_gym.SpoutVecEnv(
        args.num_envs,
        seed=args.seed,
        frame_skip=args.frame_skip,
        particle_subsample=args.particle_subsample,
        height_reward=args.height_reward,
        death_penalty=args.death_penalty,
        erosion_reward=args.erosion_reward,
    )
    num_actions = env.num_actions
    num_scalars = env.num_scalars
    obs_size = env.obs_size

    policy = SpoutPolicy(num_scalars, num_actions, obs_size).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    minibatch_size = batch_size // args.minibatches

    # Resume if a checkpoint exists.
    global_step = 0
    update_start = 0
    ckpt_path = run_dir / "ckpt_latest.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        optimizer.load_state_dict(ckpt["optimizer"])
        global_step = ckpt["global_step"]
        update_start = ckpt["update"]
        print(f"resumed from {ckpt_path} at step {global_step:,}")

    # Rollout storage (kept on CPU as numpy, moved per-minibatch).
    imgs = np.zeros((T, N, 2, obs_size, obs_size), dtype=np.float32)
    scas = np.zeros((T, N, num_scalars), dtype=np.float32)
    actions = np.zeros((T, N), dtype=np.int64)
    logprobs = np.zeros((T, N), dtype=np.float32)
    rewards = np.zeros((T, N), dtype=np.float32)
    dones = np.zeros((T, N), dtype=np.float32)
    values = np.zeros((T, N), dtype=np.float32)

    img_t, sca_t = env.reset()
    next_done = np.zeros(N, dtype=np.float32)

    num_updates = args.total_steps // batch_size
    ep_returns = deque(maxlen=200)
    ep_scores = deque(maxlen=200)
    ep_lengths = deque(maxlen=200)
    best_score = -1e9

    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(
            [
                "update", "global_step", "wall_s", "sps",
                "ep_return_mean", "ep_score_mean", "ep_score_max", "ep_len_mean",
                "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "lr",
                "episodes",
            ]
        )

    start_time = time.time()
    total_episodes = 0

    for update in range(update_start, num_updates):
        if args.max_hours > 0 and (time.time() - start_time) > args.max_hours * 3600:
            print("hit max-hours, stopping")
            break

        if args.anneal_lr:
            frac = 1.0 - update / num_updates
            lrnow = args.lr * max(frac, 0.05)
            for g in optimizer.param_groups:
                g["lr"] = lrnow
        else:
            lrnow = args.lr

        # ---- Rollout ----
        for t in range(T):
            imgs[t] = img_t
            scas[t] = sca_t
            dones[t] = next_done

            with torch.no_grad():
                ti = torch.from_numpy(img_t).to(device)
                ts = torch.from_numpy(sca_t).to(device)
                a, lp, _, v = policy.action_value(ti, ts)
            a_np = a.cpu().numpy()
            actions[t] = a_np
            logprobs[t] = lp.cpu().numpy()
            values[t] = v.cpu().numpy()

            img_t, sca_t, r, term, trunc, ep_ret, ep_len, ep_sco = env.step(
                a_np.astype(np.uint8)
            )
            rewards[t] = r
            done = np.logical_or(term, trunc)
            next_done = done.astype(np.float32)
            global_step += N

            if done.any():
                for i in np.nonzero(done)[0]:
                    ep_returns.append(float(ep_ret[i]))
                    ep_lengths.append(float(ep_len[i]))
                    ep_scores.append(float(ep_sco[i]))
                    total_episodes += 1

        # ---- GAE ----
        with torch.no_grad():
            ti = torch.from_numpy(img_t).to(device)
            ts = torch.from_numpy(sca_t).to(device)
            next_value = policy.value(ti, ts).cpu().numpy()

        advantages = np.zeros_like(rewards)
        lastgaelam = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - dones[t + 1]
                nextvalues = values[t + 1]
            delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
            lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            advantages[t] = lastgaelam
        returns = advantages + values

        # ---- Flatten and move to device once ----
        b_img = torch.from_numpy(imgs.reshape(batch_size, 2, obs_size, obs_size)).to(device)
        b_sca = torch.from_numpy(scas.reshape(batch_size, num_scalars)).to(device)
        b_act = torch.from_numpy(actions.reshape(batch_size)).to(device)
        b_logp = torch.from_numpy(logprobs.reshape(batch_size)).to(device)
        b_adv = torch.from_numpy(advantages.reshape(batch_size)).to(device)
        b_ret = torch.from_numpy(returns.reshape(batch_size)).to(device)
        b_val = torch.from_numpy(values.reshape(batch_size)).to(device)

        # ---- PPO epochs ----
        idx = np.arange(batch_size)
        pl_acc = vl_acc = ent_acc = kl_acc = cf_acc = 0.0
        n_mb = 0
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, batch_size, minibatch_size):
                mb = torch.from_numpy(idx[s : s + minibatch_size]).to(device)
                _, newlogp, entropy, newval = policy.action_value(
                    b_img[mb], b_sca[mb], action=b_act[mb]
                )
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_clipped = b_val[mb] + torch.clamp(
                    newval - b_val[mb], -args.clip_coef, args.clip_coef
                )
                v_loss = 0.5 * torch.max(
                    (newval - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2
                ).mean()

                ent = entropy.mean()
                loss = pg_loss - args.ent_coef * ent + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                optimizer.step()

                pl_acc += pg_loss.item()
                vl_acc += v_loss.item()
                ent_acc += ent.item()
                kl_acc += approx_kl.item()
                cf_acc += clip_frac.item()
                n_mb += 1

        # ---- Logging / checkpoints ----
        wall = time.time() - start_time
        sps = global_step / wall if wall > 0 else 0
        rmean = np.mean(ep_returns) if ep_returns else 0.0
        smean = np.mean(ep_scores) if ep_scores else 0.0
        smax = np.max(ep_scores) if ep_scores else 0.0
        lmean = np.mean(ep_lengths) if ep_lengths else 0.0

        log.writerow(
            [
                update, global_step, round(wall, 1), round(sps),
                round(rmean, 3), round(smean, 1), round(smax, 1), round(lmean, 1),
                round(pl_acc / n_mb, 5), round(vl_acc / n_mb, 5),
                round(ent_acc / n_mb, 4), round(kl_acc / n_mb, 5),
                round(cf_acc / n_mb, 4), lrnow, total_episodes,
            ]
        )
        log_f.flush()

        if update % 5 == 0:
            print(
                f"upd {update:5d}  step {global_step/1e6:8.2f}M  sps {sps:6.0f}  "
                f"score {smean:7.1f} (max {smax:6.0f})  ret {rmean:7.2f}  "
                f"len {lmean:6.0f}f  ent {ent_acc/n_mb:.3f}  kl {kl_acc/n_mb:.4f}",
                flush=True,
            )

        if (update + 1) % args.ckpt_every_updates == 0 or update == num_updates - 1:
            state = {
                "policy": policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "global_step": global_step,
                "update": update + 1,
                "args": vars(args),
            }
            torch.save(state, run_dir / "ckpt_latest.pt")
            if smean > best_score and len(ep_scores) >= 50:
                best_score = smean
                torch.save(state, run_dir / "ckpt_best.pt")

    # Final save.
    torch.save(
        {
            "policy": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,
            "update": num_updates,
            "args": vars(args),
        },
        run_dir / "ckpt_latest.pt",
    )
    print("done")


if __name__ == "__main__":
    main()
