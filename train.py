"""Train the landing network with PPO.   py -3.14 train.py --name main --minutes 30

How it learns: many simulated rockets fly at once with slightly random actions. A second
network (the critic) predicts how well each flight should go. Actions that did better than
predicted are made more likely, in small clipped steps. Starts get harder only when most
flights at the current difficulty land.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # we thread over chunks instead, see grads_for
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rocket import sim
from rocket.nn import MLP, Adam, policy_loss_grad
from rocket.sim import FUEL, OM, TH, VX, VY, WIND, X, Y

GAMMA, LAM, CLIP = 0.997, 0.95, 0.2


def potential(s):
    """How promising a state looks, 0 = perfect. Only the change in this is rewarded,
    which guides learning without changing what the best policy is."""
    h = np.maximum(sim.foot_height(s[:, Y], s[:, TH]), 0)
    dist = np.sqrt((s[:, X] / 100) ** 2 + (h / 400) ** 2 + 1e-4)
    speed = np.sqrt((s[:, VX] / 15) ** 2 + (s[:, VY] / 40) ** 2 + 1e-4)
    return -(4 * dist + 2 * speed + 2 * np.abs(s[:, TH]) + np.abs(s[:, OM]))


def outcome_reward(s, st):
    """Paid once, at the end of a flight."""
    vy, vx, th, x = (np.abs(s[:, i]) for i in (VY, VX, TH, X))
    good = 10 + 2 * (1 - vy / 2.5) + 1.0 * (1 - x / 10) + 1.0 * (1 - th / 0.0873) + 2 * s[:, FUEL] / P_FUEL
    # A crash costs less the closer it was to a landing, so there is always a way to improve.
    bad = -(np.minimum(vy / 10, 3) + np.minimum(vx / 5, 2) + np.minimum(th * 4, 2)
            + np.minimum(x / 25, 3))
    return np.where(st == sim.LANDED, good, np.where(st == sim.CRASHED, bad, np.where(st == sim.LOST, -12.0, 0.0)))


P_FUEL = sim.P["max_fuel"]


def sum_parts(parts, j):
    if isinstance(parts[0][j], float):
        return sum(p[j] for p in parts)
    return [sum(g) for g in zip(*(p[j] for p in parts))]


class Fleet:
    """Many rockets in flight; each is replaced by a fresh start when it finishes."""

    def __init__(self, n, rng):
        self.rng, self.difficulty = rng, 0.0
        self.recent = []
        self.sc = self.fresh(n)
        self.s, self.n = sim.initial_state(self.sc), np.zeros(n, int)

    def fresh(self, n):
        # Half at the current difficulty, half spread below it so easy cases are not forgotten.
        d = np.where(self.rng.random(n) < 0.5, 1.0, self.rng.random(n)) * self.difficulty
        return sim.sample_scenarios(self.rng, n, d, wind_scale=WIND)

    def critic_obs(self, obs):
        # The critic exists only in training, so it may see the wind. The policy may not.
        return np.concatenate([obs, self.sc[:, [sim.S["wind"], sim.S["gust"]]] / 10], 1).astype(np.float32)

    def step(self, act):
        before = potential(self.s)
        s = sim.step(self.s, self.sc, self.n, act)
        self.n += 1
        st = sim.status(s, self.n)
        done = st != sim.FLYING
        jerk = 0.003 * (np.clip(act, -1, 1)[:, 1] - self.s[:, sim.GIM] / sim.P["max_gimbal"]) ** 2
        r = GAMMA * np.where(done, 0, potential(s)) - before + outcome_reward(s, st) - jerk
        if done.any():
            i = np.flatnonzero(done)
            self.recent += list(st[i] == sim.LANDED)
            self.sc[i] = self.fresh(len(i))
            s[i], self.n[i] = sim.initial_state(self.sc[i]), 0
        self.s = s
        return r, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    out = Path(__file__).parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a) | dict(gamma=GAMMA, lam=LAM, clip=CLIP, wind=WIND), indent=2))

    rng = np.random.default_rng(a.seed)
    actor = MLP([sim.OBS_DIM, 64, 64, sim.ACT_DIM], rng, out_scale=0.01)
    critic = MLP([sim.CRITIC_DIM, 128, 128, 1], rng)
    log_std = np.full(sim.ACT_DIM, -0.7, np.float32)
    opt_a, opt_c = Adam(actor.params + [log_std]), Adam(critic.params)
    fleet = Fleet(a.envs, rng)
    val = sim.sample_scenarios(np.random.default_rng(555), 1000, wind_scale=WIND)  # for choosing a checkpoint, not for results
    T, N, lr0, kl_scale, best = a.horizon, a.envs, 3e-4, 1.0, -1.0
    pool = ThreadPoolExecutor(a.threads)
    start, it, frames = time.time(), 0, 0
    log = open(out / "log.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["iter", "minutes", "frames", "difficulty", "train_success", "val_success", "reward", "kl", "std", "lr"])

    def save(path):
        np.savez(path, count=len(actor.params), **{f"p{i}": p for i, p in enumerate(actor.params)})

    while (time.time() - start) / 60 < a.minutes:
        left = 1 - (time.time() - start) / 60 / a.minutes
        O = np.empty((T, N, sim.OBS_DIM), np.float32)
        C = np.empty((T + 1, N, sim.CRITIC_DIM), np.float32)
        A, L = np.empty((T, N, sim.ACT_DIM), np.float32), np.empty((T, N), np.float32)
        R, D = np.empty((T, N), np.float32), np.empty((T, N), np.float32)
        for t in range(T):
            obs = sim.observe(fleet.s).astype(np.float32)
            O[t], C[t] = obs, fleet.critic_obs(obs)
            noise = rng.standard_normal((N, sim.ACT_DIM), np.float32)
            A[t] = actor.forward(obs) + noise * np.exp(log_std)
            L[t] = (-0.5 * noise ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(1)
            R[t], D[t] = fleet.step(A[t])
        C[T] = fleet.critic_obs(sim.observe(fleet.s))
        V = critic.forward(C.reshape(-1, sim.CRITIC_DIM)).reshape(T + 1, N) * 5
        adv, g = np.zeros((T, N), np.float32), np.zeros(N, np.float32)
        for t in reversed(range(T)):  # generalised advantage estimation
            g = R[t] + GAMMA * V[t + 1] * (1 - D[t]) - V[t] + GAMMA * LAM * (1 - D[t]) * g
            adv[t] = g
        ret = ((adv + V[:T]) / 5).reshape(-1, 1)
        adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        O_, C_, A_, L_ = O.reshape(-1, sim.OBS_DIM), C[:T].reshape(-1, sim.CRITIC_DIM), A.reshape(-1, sim.ACT_DIM), L.reshape(-1)

        def grads_for(c):
            """Gradients for a cache-sized chunk of the batch, weighted by its share of it."""
            share = len(c) / a.batch
            mean, acts = actor.forward(O_[c], keep=True)
            _, g_mean, g_std, _, ratio = policy_loss_grad(mean, log_std, A_[c], L_[c], adv[c], CLIP, 0.001 * left)
            ga = actor.backward(acts, (g_mean * share).astype(np.float32)) + [(g_std * share).astype(np.float32)]
            v, acts = critic.forward(C_[c], keep=True)
            return ga, critic.backward(acts, (v - ret[c]) / a.batch), float((ratio - 1 - np.log(ratio)).mean()) * share

        lr = lr0 * kl_scale * max(left, 0.05)
        kls = []
        for _ in range(a.epochs):
            perm = rng.permutation(T * N)
            for k in range(0, T * N, a.batch):
                b = perm[k:k + a.batch]
                parts = list(pool.map(grads_for, np.array_split(b, max(1, len(b) // 1024))))
                ga, gc, kl_b = (sum_parts(parts, j) for j in range(3))
                opt_a.step(ga, lr)
                np.clip(log_std, -3, 0, out=log_std)
                opt_c.step(gc, 2 * lr0 * max(left, 0.05))
                kls.append(float(kl_b))
        kl = np.mean(kls[-(T * N // a.batch):])
        kl_scale = float(np.clip(kl_scale * (0.8 if kl > 0.02 else 1.1 if kl < 0.007 else 1), 0.1, 2))  # larger rates made the first run wobble

        it, frames = it + 1, frames + T * N
        fleet.recent = fleet.recent[-1000:]
        rate = float(np.mean(fleet.recent)) if fleet.recent else 0.0
        if len(fleet.recent) >= 500 and rate > 0.8 and fleet.difficulty < 1:
            fleet.difficulty = min(1.0, fleet.difficulty + 0.05)
            fleet.recent = []
        val_rate = ""
        if it % 20 == 0:
            f, st, _ = sim.fly(lambda s: np.clip(actor.forward(sim.observe(s).astype(np.float32)), -1, 1), val)
            val_rate = float((st == sim.LANDED).mean())
            # Success decides; softer, more frugal landings break ties.
            score = val_rate + 0.01 * float((f[:, FUEL] / P_FUEL - np.abs(f[:, VY]) / 5).mean())
            if score > best:
                best = score
                save(out / "best.npz")
            save(out / "last.npz")
        mins = (time.time() - start) / 60
        w.writerow([it, round(mins, 3), frames, round(fleet.difficulty, 2), round(rate, 4), val_rate,
                    round(float(R.sum(0).mean()), 3), round(float(kl), 5), round(float(np.exp(log_std).mean()), 4), f"{lr:.2e}"])
        log.flush()
        if it % 20 == 0:
            print(f"{mins:6.1f} min  {frames / 1e6:6.1f}M steps  difficulty {fleet.difficulty:.2f}  "
                  f"train {rate:.3f}  full-difficulty check {val_rate:.3f}  kl {kl:.4f}  std {np.exp(log_std).round(3)}", flush=True)


if __name__ == "__main__":
    main()
