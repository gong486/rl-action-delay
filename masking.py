"""Remove only the history input at evaluation, preserving W and actual delay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ars import simulator
from expanded import ALL, CONFIG, TEST, policy, rollout
from run import ROOT, save_rows


def masked(job):
    root, task, seed, method = job
    params, mu, scale = policy(root / task / CONFIG[task] / str(seed), method)
    params[:, len(mu) :] = 0.0
    env = simulator(task)
    rows = []
    for sid in TEST:
        score, n = rollout(env, params, mu, scale, method, sid, lag=1)
        rows.append(
            {
                "task": task,
                "method": method,
                "train_seed": seed,
                "test_seed": sid,
                "score": score,
                "length": n,
            }
        )
    env.close()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/masked.csv")
    args = parser.parse_args()
    jobs = [
        (args.root, t, s, m)
        for t in CONFIG
        for s in ALL
        for m in ("memory", "velocity")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        save_rows([r for batch in pool.map(masked, jobs) for r in batch], args.out)
