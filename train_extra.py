"""Additional independent base runs for the fixed-delay study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run import BUDGET, ROOT, train_one

EXTRA = [41, 53, 67, 79, 97]
CONFIG = {"HalfCheetah": "paired", "Hopper": "speed"}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "rerun")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    jobs = [
        (task, v, s, a.root, BUDGET[task][v])
        for task, v in CONFIG.items()
        for s in EXTRA
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(train_one, jobs))
