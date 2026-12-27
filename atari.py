"""Replacing-trace SARSA on small, observation-derived state spaces."""

import numpy as np

ACTIONS = {"Pong": [0, 2, 3], "Boxing": [0, 2, 3, 5, 6, 8, 1, 10, 11, 13, 14, 16]}


def make(task):
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    return gym.make("ALE/" + task + "-v5", obs_type="ram")


def encode(task, ram, last, compact=False):
    if task == "Pong":
        y, p = int(ram[54]), int(ram[51])
        if y == 0:
            return 0, 0.0
        v = y - int(last[54])
        dp = p - int(last[51])
        d = y - p
        if compact == 2:
            lead = (d - 6) + max(-8, min(8, v)) - 0.50 * dp
            return 7 + max(-6, min(6, round(lead / 4))), min(abs(d - 6), 60) * 0.016
        if compact:
            # Relative vertical error corrected for the last displacement.
            lead = d + max(-8, min(8, v)) * 1.25 - 0.55 * dp
            return 1 + max(-10, min(10, round(lead / 3))) + 10, min(abs(d), 60) * 0.006
        a = max(-7, min(7, (d + 3) // 6)) + 7
        b = (v > 2) - (v < -2) + 1
        c = (dp > 7) - (dp < -7) + 1
        return 1 + (a * 3 + b) * 3 + c, min(abs(d), 60) * 0.006
    dx, dy = int(ram[33]) - int(ram[32]), int(ram[35]) - int(ram[34])
    if compact:
        return (dx > 21) * 17 + max(-8, min(8, (dy + 2) // 4)) + 8, 0.0
    a = max(0, min(7, (dx - 11) // 4))
    b = max(-7, min(7, (dy + 2) // 4)) + 7
    return a * 15 + b, min(max(0, dx - 16) + abs(dy), 40) * 0.006


def episode(
    env, task, Q, seed, rng=None, epsilon=0.0, alpha=0.0, aux=0.0, lam=0.85, lag=0
):
    ram, _ = env.reset(seed=int(seed))
    # Shapes uniquely identify encodings in saved tables. In compact Pong,
    # rows 22..33 are reserved and never visited.
    compact = {14: 2, 34: 1, 120: 0, 136: 0}[len(Q)]
    actions = [11, 14, 16, 3, 6, 8] if compact and task == "Boxing" else ACTIONS[task]

    def select(i):
        if alpha and rng.random() < epsilon:
            return int(rng.integers(len(actions)))
        return int(Q[i].argmax())

    i, _ = encode(task, ram, ram, compact)
    a = select(i)
    score = 0.0
    prev = 0
    trace = {}
    gamma = 0.6 if compact == 2 else 0.90
    for t in range(1, 27001):
        new, r, end, trunc, _ = env.step(prev if lag else actions[a])
        prev = actions[a]
        j, cost = encode(task, new, ram, compact)
        b = select(j)
        score += r
        if alpha:
            delta = r - aux * cost + (0 if end else gamma * Q[j, b]) - Q[i, a]
            # Revisit replaces the previous action trace at this state.
            trace[i] = (a, 1.0)
            for k, (u, w) in list(trace.items()):
                Q[k, u] += alpha * delta * w
                w *= gamma * lam
                if w < 0.01:
                    del trace[k]
                else:
                    trace[k] = (u, w)
        if end or trunc:
            return score, t
        i, a, ram = j, b, new
    raise RuntimeError("ALE did not signal the episode boundary")


def train(task, seed, variant, folder, steps):
    env = make(task)
    rng = np.random.default_rng(seed)
    Q = np.zeros((136 if task == "Pong" else 120, len(ACTIONS[task])))
    if variant == "compact":
        Q = np.zeros((34, 3 if task == "Pong" else 6))
    if variant == "center":
        Q = np.zeros((14, 3))
    with env, open(folder / "curve.csv", "w", encoding="utf8") as log:
        print("iteration,steps,validation,train_mean,train_sd", file=log)
        count = k = next_eval = 0
        best = -np.inf
        hist = []
        while True:
            if count >= next_eval or count >= steps:
                val = np.mean(
                    [episode(env, task, Q, s)[0] for s in range(60001, 60006)]
                )
                if val > best:
                    best = val
                    np.savez(folder / "best.npz", Q=Q, epoch=k)
                print(
                    k,
                    count,
                    val,
                    np.mean(hist or [0]),
                    np.std(hist or [0]),
                    sep=",",
                    file=log,
                    flush=True,
                )
                next_eval += 40000 if variant == "center" else 20000
                hist.clear()
            if count >= steps:
                break
            f = count / steps
            eps = 0.04 + 0.31 * max(0, 1 - f / 0.8)
            lr = (0.08 if task == "Pong" else 0.045) * (1 - 0.8 * f)
            aux = 1.0 if variant in ("dense", "compact", "center") else 0.0
            score, n = episode(env, task, Q, seed * 100000 + k, rng, eps, lr, aux)
            hist.append(score)
            count += n
            k += 1


def evaluate(task, file, seeds, lag=0):
    env = make(task)
    with np.load(file) as data:
        Q = data["Q"]
    results = [episode(env, task, Q, s, lag=lag) for s in seeds]
    env.close()
    return results
