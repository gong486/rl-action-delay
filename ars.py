"""Linear deterministic policies learned by antithetic return differences."""

import shutil
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np


def simulator(task):
    # MuJoCo on Windows can fail on non-ASCII XML paths. Copy the stock XML unchanged.
    name = {"Hopper": "hopper.xml", "HalfCheetah": "half_cheetah.xml"}[task]
    src = Path(gym.__file__).parent / "envs" / "mujoco" / "assets" / name
    with tempfile.TemporaryDirectory() as folder:
        xml = shutil.copy(src, folder)
        return gym.make(task + "-v5", xml_file=xml)


def episode(env, policy, seed, lag=0, collect=False):
    W, center, scale = policy
    x, _ = env.reset(seed=int(seed))
    stats = np.empty((1000, x.size)) if collect else None
    prev = np.zeros(W.shape[0])
    total = 0.0
    for i in range(1000):
        if collect:
            stats[i] = x
        u = (W @ ((x - center) / scale)).clip(-1, 1)
        x, reward, done, stop, _ = env.step(prev if lag else u)
        prev = u
        total += reward
        if done or stop:
            break
    return total, i + 1, stats[: i + 1] if collect else None


def train(task, seed, variant, folder, epochs):
    env = simulator(task)
    d, m = env.observation_space.shape[0], env.action_space.shape[0]
    rng = np.random.default_rng(seed)
    W = np.zeros((m, d))
    sums, squares, count = np.zeros(d), np.zeros(d), 0
    policy = (W.copy(), np.zeros(d), np.ones(d))
    N, b, lr, noise = (
        (16, 16, 0.02, 0.03) if task == "HalfCheetah" else (16, 8, 0.02, 0.025)
    )
    best = -np.inf
    with env, open(folder / "curve.csv", "w", encoding="utf8") as log:
        print("iteration,steps,validation,train_mean,train_sd", file=log)

        def validate(k, avg, sd):
            nonlocal best
            val = np.mean([episode(env, policy, j)[0] for j in range(60001, 60006)])
            print(k, count, val, avg, sd, sep=",", file=log, flush=True)
            if val > best:
                best = val
                np.savez(
                    folder / "best.npz",
                    W=policy[0],
                    center=policy[1],
                    scale=policy[2],
                    epoch=k,
                )
            print(task, seed, variant, k, count, round(val), flush=True)

        validate(0, 0, 0)
        for k in range(1, epochs + 1):
            perturb = rng.standard_normal((N, m, d))
            # Draw both starts even for paired comparisons to keep directions matched.
            starts = rng.integers(0, 2**30, (N, 2))
            rewards = np.empty((N, 2))
            for j, dr in enumerate(perturb):
                for a, sign in enumerate([1, -1]):
                    sid = starts[j, a if variant == "independent" else 0]
                    r, t, z = episode(
                        env, (W + sign * noise * dr, *policy[1:]), sid, collect=True
                    )
                    rewards[j, a] = r - 0.90 * t if variant == "speed" else r
                    sums += z.sum(0)
                    squares += (z * z).sum(0)
                    count += t
            keep = np.argsort(rewards.max(1))[-b:]
            sd = rewards[keep].std()
            if sd > 1e-10:
                diff = rewards[keep, 0] - rewards[keep, 1]
                W += lr / (b * sd) * np.einsum("i,ijk->jk", diff, perturb[keep])
            mu = sums / count
            scale = np.sqrt(np.maximum(squares / count - mu**2, 1.0e-4))
            policy = (W.copy(), mu, scale)
            if k % 10 == 0 or k == epochs:
                validate(k, rewards.mean(), sd)


def evaluate(task, file, seeds, lag=0):
    env = simulator(task)
    with np.load(file) as data:
        policy = tuple(data[k] for k in ("W", "center", "scale"))
    results = [episode(env, policy, s, lag)[:2] for s in seeds]
    env.close()
    return results
