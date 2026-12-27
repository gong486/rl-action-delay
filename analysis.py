"""Recompute seed-level results. Never pool individual resets as fitted policies."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

import blocks
import jitter
from expanded import ALL, CONFIG, METHODS, TEST
from run import BUDGET, ROOT, SEEDS, save_rows
from run import TEST as MAIN
from verify import read


def validate(rows, keys, levels):
    expected = set(product(*levels))
    for r in rows:
        key = tuple(
            r[k] if k in ("task", "method", "variant") else int(r[k]) for k in keys
        )
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate episode {key}")
        expected.remove(key)
        if not np.isfinite(float(r["score"])):
            raise ValueError(f"Nonfinite return at {key}")
    if expected:
        raise ValueError(
            f"Missing {len(expected)} episodes, including {next(iter(expected))}"
        )


def aggregate(rows, keys, value="score"):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(float(r[value]))
    return {k: float(np.mean(x)) for k, x in groups.items()}


def check_schedules(j, b):
    validate(
        j,
        ("task", "method", "train_seed", "test_seed", "percent"),
        (CONFIG, METHODS, ALL, TEST, jitter.RATES),
    )
    validate(
        b,
        ("method", "train_seed", "test_seed", "block"),
        (METHODS, ALL, TEST, blocks.SIZES),
    )
    counts = {
        (s, p): np.cumsum(jitter.schedule(s, p)) for s, p in product(TEST, jitter.RATES)
    }
    for r in j:
        n = int(r["length"])
        if not 1 <= n <= 1000 or (r["task"] == "HalfCheetah" and n != 1000):
            raise ValueError("Invalid episode length")
        if counts[int(r["test_seed"]), int(r["percent"])][n - 1] != int(
            r["delayed_steps"]
        ):
            raise ValueError("Schedule disagrees with replay")
    switches = {}
    for s, size in product(TEST, blocks.SIZES):
        mask = blocks.schedule(s, size)
        if len(mask) != 1000 or mask.sum() != 500:
            raise ValueError("Expected exactly 500 delayed steps")
        switches[s, size] = np.count_nonzero(mask[1:] != mask[:-1])
    for r in b:
        if switches[int(r["test_seed"]), int(r["block"])] != int(r["switches"]):
            raise ValueError("Block transitions disagree with replay")


def summarize(data, out):
    j, b, main, ablation = [
        read(data / (name + ".csv"))
        for name in ("jitter", "blocks", "evaluation", "masked")
    ]
    check_schedules(j, b)
    validate(
        ablation,
        ("task", "method", "train_seed", "test_seed"),
        (CONFIG, ("memory", "velocity"), ALL, TEST),
    )
    if {r["task"] for r in main} != set(BUDGET):
        raise ValueError("Main task set changed")
    manifest = {
        (r["task"], r["variant"], r["seed"]): r
        for r in read(data / "checkpoints.csv")
        if r["method"] == "base"
    }
    for task, variants in BUDGET.items():
        group = [r for r in main if r["task"] == task]
        validate(
            group,
            ("variant", "train_seed", "test_seed", "lag"),
            (variants, SEEDS, MAIN, (0, 1)),
        )
        for r in group:
            cp = manifest[task, r["variant"], r["train_seed"]]
            if cp["iteration"] != r["iteration"] or float(cp["validation"]) != float(
                r["validation"]
            ):
                raise ValueError("Evaluation is not from the selected checkpoint")

    baseline = aggregate(main, ("task", "variant", "train_seed", "lag"))
    by_seed = aggregate(j, ("task", "method", "train_seed", "percent"))
    chunk = aggregate(b, ("method", "train_seed", "block"))
    masked = aggregate(ablation, ("task", "method", "train_seed"))
    means = []
    details = []
    pairs = []

    def add(study, task, method, condition, values, seeds=ALL):
        means.append(
            {
                "study": study,
                "task": task,
                "method": method,
                "condition": condition,
                "mean": np.mean(values),
                "seed_sd": np.std(values, ddof=1),
                "n": len(values),
            }
        )
        for seed, v in zip(seeds, values, strict=True):
            details.append(
                {
                    "study": study,
                    "task": task,
                    "method": method,
                    "condition": condition,
                    "seed": seed,
                    "score": v,
                }
            )

    def contrast(task, comparison, values):
        d = np.asarray(values)
        loo = (d.sum() - d) / (len(d) - 1)
        pairs.append(
            dict(
                task=task,
                comparison=comparison,
                mean=d.mean(),
                median=np.median(d),
                positive=int((d > 0).sum()),
                n=len(d),
                loo_min=loo.min(),
                loo_max=loo.max(),
                **{f"seed_{s}": v for s, v in zip(ALL, d, strict=True)},
            )
        )

    for task, variants in BUDGET.items():
        for v, lag in product(variants, ("0", "1")):
            add(
                "original",
                task,
                v,
                lag,
                [baseline[task, v, str(s), lag] for s in SEEDS],
                SEEDS,
            )
    for task in CONFIG:
        for m, p in product(METHODS, jitter.RATES):
            add("jitter", task, m, p, [by_seed[task, m, str(s), str(p)] for s in ALL])
        for m in ("memory", "velocity"):
            contrast(
                task,
                m + " - masked at 100%",
                [
                    by_seed[task, m, str(s), "100"] - masked[task, m, str(s)]
                    for s in ALL
                ],
            )
        for p in ("50", "100"):
            for left, right in [
                ("state", "base"),
                ("memory", "state"),
                ("memory", "velocity"),
            ]:
                contrast(
                    task,
                    f"{left} - {right} at {p}%",
                    [
                        by_seed[task, left, str(s), p] - by_seed[task, right, str(s), p]
                        for s in ALL
                    ],
                )
    for m in METHODS:
        for size in blocks.SIZES:
            add(
                "blocks",
                "HalfCheetah",
                m,
                size,
                [chunk[m, str(s), str(size)] for s in ALL],
            )
        contrast(
            "HalfCheetah",
            m + " block 500 - 1",
            [chunk[m, str(s), "500"] - chunk[m, str(s), "1"] for s in ALL],
        )
    for name, rows in (("summary", means), ("seeds", details), ("paired", pairs)):
        save_rows(rows, out / (name + ".csv"))
    return means, details, pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = p.parse_args()
    _, _, pairs = summarize(args.data, args.out)
    for r in pairs:
        print(
            r["task"],
            r["comparison"],
            round(r["mean"], 2),
            f"({r['positive']}/{r['n']} positive)",
        )
