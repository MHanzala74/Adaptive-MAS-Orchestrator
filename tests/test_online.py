import numpy as np
from mas.router.online import DiscountedLinUCB, DriftDetector, OnlineRouter
from mas.router.bandit import LinUCBRouter
from mas.router.features import DIM


def test_gamma_one_equals_plain_linucb():
    x = np.ones(DIM) / DIM
    a, b = LinUCBRouter(["a", "b"], alpha=0.0), DiscountedLinUCB(["a", "b"], alpha=0.0, gamma=1.0)
    for r in (0.2, 0.9, 0.5):
        a.update("a", x, r, 10); b.update("a", x, r, 10)
    assert np.allclose(a.A["a"], b.A["a"]) and np.allclose(a.b["a"], b.b["a"])


def test_discounting_forgets_old_reward():
    x = np.ones(DIM) / DIM
    r = DiscountedLinUCB(["a"], alpha=0.0, gamma=0.9)
    for _ in range(50): r.update("a", x, 1.0, 10)
    hi = float(x @ r.theta("a"))
    for _ in range(50): r.update("a", x, 0.0, 10)
    assert float(x @ r.theta("a")) < hi * 0.3


def test_drift_detector_fires_on_drop_only():
    d = DriftDetector(window=20, delta=0.2)
    assert not any(d.push(0.8) for _ in range(60))
    assert any(d.push(0.2) for _ in range(40))


def test_online_router_soften_counts_reset():
    x = np.ones(DIM) / DIM
    o = OnlineRouter(DiscountedLinUCB(["a", "b"]), DriftDetector(window=10, delta=0.2))
    for _ in range(20): o.observe("a", x, 0.9, 10)
    for _ in range(20): o.observe("a", x, 0.1, 10)
    assert o.resets >= 1


def test_global_decay_regrows_uncertainty_of_unplayed_arm():
    x = np.ones(DIM) / DIM
    pl, gl = DiscountedLinUCB(["a", "b"], alpha=1.0, gamma=0.9), DiscountedLinUCB(["a", "b"], alpha=1.0, gamma=0.9, global_decay=True)
    for r in (pl, gl):
        for _ in range(30): r.update("b", x, 0.0, 10)
        for _ in range(60): r.update("a", x, 0.5, 10)
    bonus = lambda r: float(np.sqrt(x @ np.linalg.solve(r.A["b"], x)))
    assert bonus(gl) > bonus(pl) * 1.5
