"""Small deterministic checks, including termination versus time-limit truncation."""

import unittest

import numpy as np

from atari import encode, episode
from expanded import rollout
from run import task_name


def ram(y=0):
    r = np.zeros(128, dtype=np.uint8)
    r[54] = y
    return r


class Game:
    def __init__(self, truncate=False):
        self.truncate = truncate

    def reset(self, seed):
        self.moves = []
        return ram(), {}

    def step(self, action):
        self.moves.append(action)
        end = len(self.moves) == 2
        return ram(30), float(end), end and not self.truncate, end and self.truncate, {}


class Queue:
    def reset(self, seed):
        self.actions = []
        return np.array([0.5]), {}

    def step(self, action):
        self.actions.append(action.item())
        return np.array([0.5]), 0.0, len(self.actions) == 3, False, {}


class Project(unittest.TestCase):
    def test_name(self):
        self.assertEqual(task_name("ALE/Pong-v5"), "Pong")
        self.assertEqual(task_name("Hopper-v5"), "Hopper")

    def test_trace(self):
        q = np.zeros((136, 3))
        episode(Game(), "Pong", q, 11, np.random.default_rng(0), alpha=0.5)
        self.assertAlmostEqual(q[0, 0], 0.5 * 0.9 * 0.85)

    def test_end(self):
        i = encode("Pong", ram(30), ram(30))[0]
        for truncate in [False, True]:
            q = np.zeros((136, 3))
            q[i, 0] = 5
            episode(Game(truncate), "Pong", q, 11, np.random.default_rng(0), alpha=1.0)
            self.assertAlmostEqual(
                q[encode("Pong", ram(30), ram())[0], 0], 5.5 if truncate else 1.0
            )

    def test_action_delay(self):
        g = Game()
        q = np.zeros((14, 3))
        q[:, 1] = 1.0
        episode(g, "Pong", q, 11, lag=1)
        self.assertEqual(g.moves, [0, 2])

    def test_pending_command(self):
        g = Queue()
        rollout(g, np.array([[1.0, 0.5]]), np.zeros(1), np.ones(1), "memory", 42, 1)
        self.assertEqual(g.actions, [0.0, 0.5, 0.75])

    def test_signed_difference(self):
        r = ram()
        r[32:36] = [240, 1, 250, 1]
        self.assertEqual(encode("Boxing", r, r)[0], 0)

    def test_history_order(self):
        from expanded import step_command

        x, mu, scale = np.array([4.0, 0.6]), np.zeros(2), np.ones(2)
        P = np.array([[0.0, 0.0, 1.0]])
        prev = np.array([0.25])
        velocity = np.array([-0.75])
        for method, expected in [("velocity", -0.75), ("memory", 0.25)]:
            u, h = step_command(P, x, mu, scale, prev, velocity, method)
            self.assertAlmostEqual(u[0], expected)
            if method == "velocity":
                self.assertAlmostEqual(h[0], 0.6)

    def test_ablation(self):
        from expanded import rollout

        g = Queue()
        P = np.array([[1.0, 0.0]])
        for method in ("memory", "velocity"):
            rollout(g, P, np.zeros(1), np.ones(1), method, 11, lag=1)
            self.assertEqual(g.actions, [0.0, 0.5, 0.5])

    def test_jitter_uses_issued_not_executed_command(self):
        g = Queue()
        rollout(
            g,
            np.array([[1.0, 0.5]]),
            np.zeros(1),
            np.ones(1),
            "memory",
            42,
            schedule=[False, True, True],
        )
        self.assertEqual(g.actions, [0.5, 0.5, 0.75])
