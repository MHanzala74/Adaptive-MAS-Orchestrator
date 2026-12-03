"""Online, non-stationary router: discounted LinUCB with label-sparse feedback and drift reset.

Motivation (docs/DOCUMENTATION.md, 8.6 and limitation 8): which architecture is best flips with the
error model (independent vs correlated errors), and the offline router is never updated after
deployment. This module lets the router keep learning from a *fraction* of deployed tasks that get
feedback (a verifier, a user thumbs-up, a delayed label) and forget stale evidence after a shift.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from mas.router.bandit import LinUCBRouter
from mas.router.features import DIM


class DiscountedLinUCB(LinUCBRouter):
    """LinUCB whose sufficient statistics decay: A <- g*A + (1-g)*reg*I + x x^T, b <- g*b + r x.

    gamma=1.0 recovers plain LinUCB. By default only the updated arm decays; with global_decay=True all
    arms decay at every feedback event (time-based forgetting, the standard fix for stale unplayed arms).
    """

    def __init__(self, arms: list[str], alpha: float = 0.3, reg: float = 1.0, dim: int = DIM,
                 gamma: float = 0.99, global_decay: bool = False):
        super().__init__(arms, alpha=alpha, reg=reg, dim=dim)
        self.gamma, self.reg, self.dim, self.global_decay = gamma, reg, dim, global_decay

    def update(self, arm: str, x: np.ndarray, reward: float, tokens: float) -> None:
        g = self.gamma
        if self.global_decay:
            # time-based forgetting: EVERY arm decays on each feedback event, so neglected arms regain
            # uncertainty and get re-explored after a shift (per-pull decay never revisits them).
            for a in self.arms:
                if a != arm:
                    self.A[a] = g * self.A[a] + (1 - g) * self.reg * np.eye(self.dim)
                    self.b[a] = g * self.b[a]
        self.A[arm] = g * self.A[arm] + (1 - g) * self.reg * np.eye(self.dim) + np.outer(x, x)
        self.b[arm] = g * self.b[arm] + reward * x
        self.cost_sum[arm] = g * self.cost_sum[arm] + tokens
        self.cost_n[arm] = g * self.cost_n[arm] + 1

    def soften(self, keep: float = 0.2) -> None:
        """Shrink all evidence towards the prior (used after a detected drift)."""
        for a in self.arms:
            self.A[a] = keep * self.A[a] + (1 - keep) * self.reg * np.eye(self.dim)
            self.b[a] = keep * self.b[a]
            self.cost_sum[a] *= keep
            self.cost_n[a] *= keep


class DriftDetector:
    """Detects a drop in the reward of the arm currently being served (Page-Hinkley style on a window).

    Compares the mean reward over the last `window` labelled outcomes against the mean over the
    preceding `window`; flags a drift when the recent mean is lower by more than `delta`.
    Uses only feedback the deployment actually receives (no ground truth beyond that feedback).
    """

    def __init__(self, window: int = 40, delta: float = 0.12):
        self.window, self.delta = window, delta
        self.buf: deque[float] = deque(maxlen=2 * window)

    def push(self, reward: float) -> bool:
        self.buf.append(reward)
        if len(self.buf) < 2 * self.window:
            return False
        v = list(self.buf)
        old, new = np.mean(v[: self.window]), np.mean(v[self.window:])
        if old - new > self.delta:
            self.buf.clear()
            return True
        return False


class OnlineRouter:
    """Wraps a router with sparse feedback. `observe` is called only for tasks that received feedback."""

    def __init__(self, router: LinUCBRouter, detector: DriftDetector | None = None, keep: float = 0.2):
        self.router, self.detector, self.keep = router, detector, keep
        self.resets = 0

    def choose(self, x: np.ndarray, budget: int | None = None, explore: bool = True) -> str:
        return self.router.select(x, budget, explore=explore)

    def observe(self, arm: str, x: np.ndarray, reward: float, tokens: float) -> None:
        self.router.update(arm, x, reward, tokens)
        if self.detector is not None and self.detector.push(reward) and hasattr(self.router, "soften"):
            self.router.soften(self.keep)
            self.resets += 1
