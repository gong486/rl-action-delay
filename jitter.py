"""Compare fixed execution delays with stepwise jitter on the same resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from expanded import ALL, CONFIG, METHODS, TEST, policy, rollout
from run import ROOT, save_rows

RATES = (0, 10, 50, 90, 100)


def schedule(test_seed, percent):
    # The same uniforms are reused across policies, training seeds and rates.
    rng = np.random.default_rng([173, test_seed])
    return rng.random(1000) < percent / 100


def evaluate(job):
    from ars import simulator

    root, task, seed = job
    folder = root / task / CONFIG[task] / str(seed)
    env = simulator(task)
    records = []
    try:
        for method in METHODS:
            weights = policy(folder, method)
            for reset in TEST:
                for percent in RATES:
                    delayed = schedule(reset, percent)
                    score, length = rollout(
                        env, *weights, method, reset, schedule=delayed
                    )
                    records.append(
                        {
                            "task": task,
                            "train_seed": seed,
                            "method": method,
                            "test_seed": reset,
                            "percent": percent,
                            "score": score,
                            "length": length,
                            "delayed_steps": int(delayed[:length].sum()),
                        }
                    )
    finally:
        env.close()
    print(task, seed, len(records), "episodes", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/jitter.csv")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.root, task, seed) for task in CONFIG for seed in ALL]
    with ProcessPoolExecutor(args.workers) as pool:
        save_rows([r for batch in pool.map(evaluate, jobs) for r in batch], args.out)


if __name__ == "__main__":
    main()
