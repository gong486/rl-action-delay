"""Training, evaluation and reproduction entry point. See the root README."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = [11, 23, 37]
TEST = list(range(90001, 90011))
BUDGET = {
    "Pong": {"base": 320000, "dense": 320000, "compact": 320000, "center": 120000},
    "Boxing": {"base": 320000, "dense": 320000, "compact": 320000},
    "HalfCheetah": {"independent": 180, "paired": 180},
    "Hopper": {"independent": 220, "paired": 220, "speed": 140},
}
ATARI = ("Pong", "Boxing")


def task_name(name):
    short = name.removeprefix("ALE/").removesuffix("-v5").removesuffix("NoFrameskip")
    if short not in BUDGET:
        raise ValueError(f"Unsupported name {name}. Choose {list(BUDGET)}")
    return short


def train_one(job):
    task, variant, seed, root, budget = job
    if task in ATARI:
        from atari import train
    else:
        from ars import train
    folder = root / task / variant / str(seed)
    folder.mkdir(exist_ok=False, parents=True)
    train(task, seed, variant, folder, budget)


def test_one(job):
    task, variant, seed, root, seeds, lags = job
    folder = root / task / variant / str(seed)
    file = folder / "best.npz"
    with np.load(file) as w:
        epoch = int(w["epoch"])
    with open(folder / "curve.csv", encoding="utf8") as f:
        curve = list(csv.DictReader(f))
    selected = next(x for x in curve if int(x["iteration"]) == epoch)
    if task in ATARI:
        from atari import evaluate
    else:
        from ars import evaluate
    rows = []
    for lag in lags:
        values = evaluate(task, file, seeds, lag)
        for s, (score, n) in zip(seeds, values):
            rows.append(
                {
                    "task": task,
                    "variant": variant,
                    "train_seed": seed,
                    "iteration": epoch,
                    "steps": selected["steps"],
                    "validation": selected["validation"],
                    "test_seed": s,
                    "lag": lag,
                    "score": score,
                    "length": n,
                }
            )
        reward, length = np.mean(values, axis=0)
        print(
            task,
            variant,
            seed,
            "lag",
            lag,
            f"return {reward:.2f}, length {length:.1f}",
            flush=True,
        )
    return rows


def save_rows(rows, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env_name", "--env-name", "--env", default="all")
    p.add_argument("--mode", choices=["eval", "train", "study"], default="eval")
    p.add_argument("--variant", default=None)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--root",
        type=Path,
        help="results by default for eval/study, rerun for training",
    )
    p.add_argument("--episodes", type=int, default=10, choices=range(1, 11))
    p.add_argument(
        "--budget", type=int, help="override single training job for quick checks"
    )
    p.add_argument("--lag", type=int, choices=[0, 1], default=0)
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    root = a.root or ROOT / ("rerun" if a.mode == "train" else "results")
    tasks = list(BUDGET) if a.env_name == "all" else [task_name(a.env_name)]
    jobs = []
    for task in tasks:
        variants = list(BUDGET[task])
        if a.variant:
            if a.variant not in variants:
                p.error(f"{task}: allowed variants {variants}")
            variants = [a.variant]
        elif a.mode == "eval":
            variants = [
                {
                    "Pong": "center",
                    "Boxing": "dense",
                    "HalfCheetah": "paired",
                    "Hopper": "speed",
                }[task]
            ]
        for v in variants:
            for s in [a.seed] if a.seed else SEEDS:
                args = (task, v, s, root)
                if a.mode == "train":
                    jobs.append((*args, a.budget or BUDGET[task][v]))
                else:
                    jobs.append(
                        (
                            *args,
                            TEST[: a.episodes],
                            [0, 1] if a.mode == "study" else [a.lag],
                        )
                    )
    if a.budget is not None and (a.mode != "train" or len(jobs) != 1 or a.budget < 1):
        p.error("--budget requires one training job and a positive budget")
    if a.workers < 1:
        p.error("workers must be positive")
    func = train_one if a.mode == "train" else test_one
    if a.workers == 1:
        results = list(map(func, jobs))
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(func, jobs))
    if a.mode != "train":
        flat = [r for batch in results for r in batch]
        if (
            a.mode == "study"
            and not a.csv
            and (a.variant or a.seed or a.env_name != "all" or a.episodes != 10)
        ):
            a.csv = ROOT / "outputs/subset.csv"
        if a.csv or a.mode == "study":
            save_rows(flat, a.csv or ROOT / "outputs/evaluation.csv")
        for task in tasks:
            if a.mode == "eval":
                scores = [x["score"] for x in flat if x["task"] == task]
                print(
                    task,
                    "episodes",
                    len(scores),
                    "mean",
                    np.mean(scores),
                    "seed SD",
                    np.std(
                        np.mean(np.reshape(scores, (-1, a.episodes)), axis=1), ddof=1
                    )
                    if len(scores) > a.episodes
                    else "n/a",
                )


if __name__ == "__main__":
    main()
