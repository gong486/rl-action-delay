"""Fit history features and replay matched policies under a shared delay schedule."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from run import ROOT, SEEDS, save_rows
from train_extra import CONFIG, EXTRA

ALL = SEEDS + EXTRA
TEST = range(94001, 94021)
METHODS = ("base", "state", "velocity", "memory")


def step_command(params, x, mu, scale, pending, history, method):
    if method not in METHODS:
        raise ValueError(method)
    m, d = len(pending), len(x)
    z = (x - mu) / scale
    feature = history if method == "velocity" else pending
    u = (params[:, :d] @ z + params[:, d:] @ feature).clip(-1, 1)
    # Last m entries are joint velocities (not root velocities) in both tasks.
    return u, z[-m:].clip(-1, 1) if method == "velocity" else history


def rollout(env, params, mu, scale, method, seed, lag=1, record=False, schedule=None):
    x, _ = env.reset(seed=int(seed))
    pending = np.zeros(len(params))
    history = np.zeros_like(pending)
    total = forward = healthy = ctrl = 0.0
    path = []
    for t in range(1, 1001):
        u, history = step_command(params, x, mu, scale, pending, history, method)
        delayed = lag if schedule is None else schedule[t - 1]
        x, r, end, timeout, info = env.step(pending if delayed else u)
        pending = u
        total += r
        if record:
            forward += info["reward_forward"]
            healthy += info.get("reward_survive", 0.0)
            ctrl += info["reward_ctrl"]
            if t % 25 == 0:
                path.append(total)
        if end or timeout:
            break
    if not record:
        return total, t
    if not np.isclose(total, forward + healthy + ctrl):
        raise ValueError("Return components do not sum to episode reward")
    path.extend([total] * (40 - len(path)))
    return dict(
        score=total,
        length=t,
        forward=forward,
        healthy=healthy,
        control=ctrl,
        **{"t" + str(25 * (i + 1)): v for i, v in enumerate(path)},
    )


def policy(folder, method):
    with np.load(folder / "best.npz") as p:
        W, mu, scale = p["W"], p["center"], p["scale"]
    params = np.column_stack((W, np.zeros((len(W), len(W)))))
    if method not in METHODS:
        raise ValueError(method)
    if method != "base":
        with np.load(folder / (method + ".npz")) as p:
            params = p["params"]
    return params, mu, scale


def fit(env, folder, method, seed):
    P, mu, scale = policy(folder, "base")
    rng = np.random.default_rng(20000 + seed)
    best = -np.inf
    log = []
    count = 0
    for epoch in range(21):
        if epoch % 5 == 0:
            val = np.mean(
                [rollout(env, P, mu, scale, method, s)[0] for s in range(61001, 61006)]
            )
            log.append({"iteration": epoch, "steps": count, "validation": val})
            if val > best:
                best, chosen, saved = val, epoch, P.copy()
        if epoch == 20:
            break
        noise = rng.standard_normal((8, *P.shape))
        if method == "state":
            noise[:, :, len(mu) :] = 0.0
        values = np.empty((8, 2))
        for j, s in enumerate(rng.integers(0, 2**30, 8)):
            for a, sign in enumerate((1, -1)):
                r, n = rollout(env, P + sign * 0.015 * noise[j], mu, scale, method, s)
                values[j, a] = r
                count += n
        sd = values.std()
        if sd > 1.0e-10:
            P += (
                0.012
                / (8 * sd)
                * np.einsum("i,ijk->jk", values[:, 0] - values[:, 1], noise)
            )
    np.savez(folder / (method + ".npz"), params=saved, epoch=chosen)
    save_rows(log, folder / (method + ".csv"))


def study(job):
    root, task, seed, method, train = job
    folder = root / task / CONFIG[task] / str(seed)
    from ars import simulator

    env = simulator(task)
    if train and method != "base":
        if (folder / (method + ".npz")).exists():
            raise FileExistsError("Choose a fresh training directory")
        fit(env, folder, method, seed)
    P, mu, scale = policy(folder, method)
    rows = []
    for lag in [0, 1]:
        for sid in TEST:
            r = rollout(env, P, mu, scale, method, sid, lag, True)
            rows.append(
                dict(
                    task=task,
                    train_seed=seed,
                    method=method,
                    lag=lag,
                    test_seed=sid,
                    **r,
                )
            )
    env.close()
    print(
        task,
        seed,
        method,
        round(np.mean([r["score"] for r in rows if r["lag"]]), 2),
        flush=True,
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "results")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--train",
        action="store_true",
        help="Adapt all 48 policies using the base checkpoints",
    )
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    jobs = [(a.root, t, s, m, a.train) for t in CONFIG for s in ALL for m in METHODS]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for batch in pool.map(study, jobs) for r in batch]
    save_rows(
        rows, a.csv or a.root / ("expanded.csv" if a.train else "expanded_replay.csv")
    )
