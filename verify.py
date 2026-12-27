"""Cross-check the local checkpoints and the original fixed-delay episodes."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from expanded import ALL, CONFIG, METHODS, TEST, policy
from run import BUDGET, ROOT, SEEDS, save_rows


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def checkpoints(root):
    manifest = []
    for task, variants in BUDGET.items():
        for variant, budget in variants.items():
            extended = CONFIG.get(task) == variant
            for seed, method in product(
                ALL if extended else SEEDS, METHODS if extended else ["base"]
            ):
                folder = root / task / variant / str(seed)
                stem = "curve" if method == "base" else method
                log = read(folder / (stem + ".csv"))
                selected = max(log, key=lambda r: float(r["validation"]))
                name = "best" if method == "base" else method
                with np.load(folder / (name + ".npz"), allow_pickle=False) as p:
                    if int(p["epoch"]) != int(selected["iteration"]):
                        raise ValueError(f"Validation mismatch in {folder}/{name}")
                    if not all(np.isfinite(p[key]).all() for key in p.files):
                        raise ValueError(f"Nonfinite data in {folder}/{name}")
                if extended:
                    params, mu, scale = policy(folder, method)
                    if np.any(scale <= 0) or params.shape[1] != len(mu) + len(params):
                        raise ValueError(f"Bad dimensions or scaling in {folder}")
                    if method in ("base", "state") and np.any(params[:, len(mu) :]):
                        raise ValueError(f"Unexpected history coefficients in {folder}")
                if task in CONFIG:
                    expected = budget if method == "base" else 20
                    if int(log[-1]["iteration"]) != expected:
                        raise ValueError(f"Incomplete training in {folder}")
                elif int(log[-1]["steps"]) < budget:
                    raise ValueError(f"Missing training steps in {folder}")
                manifest.append(
                    {
                        "task": task,
                        "variant": variant,
                        "seed": seed,
                        "method": method,
                        "iteration": selected["iteration"],
                        "validation": selected["validation"],
                        "steps": log[-1]["steps"],
                    }
                )
    return manifest


def check_fixed(archive, replay):
    def key(r):
        return r["task"], int(r["train_seed"]), r["method"], int(r["test_seed"])

    fixed = {(key(r), int(r["lag"]) * 100): r for r in archive}
    pairs = {
        (key(r), int(r["percent"])): r for r in replay if int(r["percent"]) in (0, 100)
    }
    expected = set(product(product(CONFIG, ALL, METHODS, TEST), (0, 100)))
    if (
        len(replay) != 6400
        or set(fixed) != expected
        or set(pairs) != expected
        or len(archive) != len(expected)
    ):
        raise ValueError("Incorrect set of fixed-delay controls")
    for k, r in fixed.items():
        score = float(r["score"])
        parts = sum(float(r[name]) for name in ("forward", "healthy", "control"))
        np.testing.assert_allclose(
            [parts, float(r["t1000"]), float(pairs[k]["score"])],
            score,
            atol=1e-6,
            rtol=0,
        )
        if r["length"] != pairs[k]["length"]:
            raise ValueError(f"Episode length changed at {k}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results")
    p.add_argument("--replay", type=Path, default=ROOT / "data/jitter.csv")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/checkpoints.csv")
    args = p.parse_args()
    rows = checkpoints(args.root)
    check_fixed(read(args.root / "expanded.csv"), read(args.replay))
    save_rows(rows, args.out)
    print(len(rows), "checkpoints and 2560 fixed-delay episodes checked")
