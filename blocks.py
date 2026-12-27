"""Fix the number of delayed decisions and vary only their temporal grouping."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from expanded import ALL, CONFIG, METHODS, TEST, policy, rollout
from run import ROOT, save_rows

SIZES = (1, 10, 50, 100, 500)


def schedule(test_seed, size):
    if size not in SIZES:
        raise ValueError("Block size must divide 500")
    rng = np.random.default_rng([653, test_seed, size])
    # Same number of delayed and immediate blocks, in random order.
    blocks = rng.permutation(1000 // size) < 500 // size
    return np.repeat(blocks, size)


def evaluate(job):
    from ars import simulator

    root, seed = job
    task = "HalfCheetah"
    folder = root / task / CONFIG[task] / str(seed)
    env = simulator(task)
    records = []
    try:
        for method in METHODS:
            weights = policy(folder, method)
            for reset in TEST:
                for size in SIZES:
                    delayed = schedule(reset, size)
                    score, length = rollout(
                        env, *weights, method, reset, schedule=delayed
                    )
                    if length != 1000:
                        raise ValueError("Expected a complete 1000-step episode")
                    changes = np.count_nonzero(delayed[1:] != delayed[:-1])
                    records.append(
                        {
                            "train_seed": seed,
                            "method": method,
                            "test_seed": reset,
                            "block": size,
                            "switches": changes,
                            "score": score,
                        }
                    )
    finally:
        env.close()
    print(task, seed, len(records), "episodes", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/blocks.csv")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.root, seed) for seed in ALL]
        save_rows([r for batch in pool.map(evaluate, jobs) for r in batch], args.out)
