"""Router transfer under error-correlation shift, with label-sparse online adaptation.

Stream: phase 1 = 'homogeneous, independent errors' (adaptive_sc is best), phase 2 = 'heterogeneous,
correlated errors (0.5)' (debate-family is best). The router is trained offline on phase-1 data only.
We compare, on phase-2 reward, a frozen router with online routers that learn from a fraction of
tasks that receive feedback. All environments are SIMULATED (mock solver); see docs/DOCUMENTATION.md.
Usage: python experiments/shift_adaptation.py [--reps 10]
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *          # noqa: F401,F403
from mas.benchmarks.tasks import generate_synthetic
from mas.router.online import DiscountedLinUCB, DriftDetector, OnlineRouter
from mas.router.train import collect_log, fit_full_info, reward
from mas.stats import bootstrap_ci, paired_diff_ci, fmt

ENV1, ENV2 = "homogeneous, independent errors", "heterogeneous, correlated errors (0.5)"


def offline_router(env, gamma=1.0):
    set_env(env)
    log = collect_log(generate_synthetic(200, seed=1), ALLM, seeds=(0, 1))
    return fit_full_info(DiscountedLinUCB(ALLM, alpha=0.0, gamma=gamma), log, LAM), log


def stream_logs(rep, n1, n2):
    set_env(ENV1); l1 = collect_log(generate_synthetic(n1, seed=500 + rep), ALLM, seeds=(rep,))
    set_env(ENV2); l2 = collect_log(generate_synthetic(n2, seed=900 + rep), ALLM, seeds=(rep,))
    return l1, l2


def run_stream(base, l1, l2, *, label_rate, gamma, drift, rng, alpha=0.3, glob=False):
    r = copy.deepcopy(base); r.gamma, r.alpha, r.global_decay = gamma, alpha, glob
    on = OnlineRouter(r, DriftDetector() if drift else None)
    rew = [[], []]
    for ph, log in enumerate((l1, l2)):
        for rec in log:
            x = np.array(rec["x"]); a = on.choose(x, explore=label_rate > 0)
            o = rec["outcomes"][a]; rw = reward(o["correct"], o["tokens"], LAM)
            rew[ph].append(rw)
            if rng.random() < label_rate:
                on.observe(a, x, rw, o["tokens"])
    return np.mean(rew[1]), on.resets


def main(reps=10, n1=150, n2=300):
    base, _ = offline_router(ENV1)
    oracle2, _ = offline_router(ENV2)         # upper reference: retrained on phase-2 data
    configs = {"frozen (offline, phase 1 only)": dict(label_rate=0.0, gamma=1.0, drift=False)}
    for p in (1.0, 0.2, 0.05):
        configs[f"online LinUCB, labels {int(p*100)}%"] = dict(label_rate=p, gamma=1.0, drift=False)
        configs[f"online discounted (g=0.98), labels {int(p*100)}%"] = dict(label_rate=p, gamma=0.98, drift=False)
        configs[f"online discounted + drift reset, labels {int(p*100)}%"] = dict(label_rate=p, gamma=0.98, drift=True)
        configs[f"online global-decay (g=0.99), labels {int(p*100)}%"] = dict(label_rate=p, gamma=0.99, drift=False, glob=True)
        configs[f"online global-decay (g=0.99) + drift reset, labels {int(p*100)}%"] = dict(label_rate=p, gamma=0.99, drift=True, glob=True)
    KS = (20, 50, 100, 200)
    calib = {f"{m} calibration, k={k}": [] for m in ("warm-start", "fresh") for k in KS}; ctok = {k: [] for k in KS}
    res = {k: [] for k in configs}; fixed = {a: [] for a in ALLM}; ref = []; resets = {k: [] for k in configs}
    for rep in range(reps):
        l1, l2 = stream_logs(rep, n1, n2)
        rng = np.random.default_rng(rep)
        for k, c in configs.items():
            m, nr = run_stream(base, l1, l2, rng=rng, **c); res[k].append(m); resets[k].append(nr)
        set_env(ENV2); cal = collect_log(generate_synthetic(max(KS), seed=1300 + rep), ALLM, seeds=(rep,))
        for k in KS:
            sub = cal[:k]; ctok[k].append(sum(o["tokens"] for r in sub for o in r["outcomes"].values()) / k)
            w = fit_full_info(copy.deepcopy(base), sub, LAM)
            f = fit_full_info(DiscountedLinUCB(ALLM, alpha=0.0, gamma=1.0), sub, LAM)
            for nm, rt in ((f"warm-start calibration, k={k}", w), (f"fresh calibration, k={k}", f)):
                calib[nm].append(np.mean([(lambda a: reward(r["outcomes"][a]["correct"], r["outcomes"][a]["tokens"], LAM))(rt.select(np.array(r["x"]), explore=False)) for r in l2]))
        for a in ALLM:
            fixed[a].append(np.mean([reward(r["outcomes"][a]["correct"], r["outcomes"][a]["tokens"], LAM) for r in l2]))
        ref.append(np.mean([reward(r["outcomes"][oracle2.select(np.array(r["x"]), explore=False)]["correct"],
                                   r["outcomes"][oracle2.select(np.array(r["x"]), explore=False)]["tokens"], LAM) for r in l2]))
    best_fixed = max(ALLM, key=lambda a: np.mean(fixed[a]))
    frozen = np.array(res["frozen (offline, phase 1 only)"])
    out = ["# Router transfer under error-correlation shift (simulated solver)", "",
           f"{reps} independent task sets (n1={n1} stream tasks in phase 1, n2={n2} in phase 2). Reward = correct - {LAM}*tokens/300 measured on phase 2 only. "
           "Router pool: 5 core architectures + 5 baselines. Offline training on phase-1 environment only. "
           "CIs: 95% bootstrap over task sets; differences are paired.", "",
           "| method | phase-2 reward [95% CI] | diff vs frozen [95% CI] | drift resets/run |", "|---|---|---|---|"]
    for k in configs:
        v = np.array(res[k]); d = paired_diff_ci(v, frozen) if k != "frozen (offline, phase 1 only)" else None
        out.append(f"| {k} | {fmt(bootstrap_ci(v))} | {fmt(d) if d else '-'} | {np.mean(resets[k]):.1f} |")
    for nm, v in calib.items():
        k = int(nm.split("k=")[1]); out.append(f"| {nm} (cost ~{np.mean(ctok[k]) * k / 1000:.0f}k tokens) | {fmt(bootstrap_ci(v))} | {fmt(paired_diff_ci(np.array(v), frozen))} | - |")
    out.append(f"| best fixed method in phase 2 (`{best_fixed}`) | {fmt(bootstrap_ci(fixed[best_fixed]))} | {fmt(paired_diff_ci(fixed[best_fixed], frozen))} | - |")
    out.append(f"| reference: router retrained offline on phase-2 data | {fmt(bootstrap_ci(ref))} | {fmt(paired_diff_ci(ref, frozen))} | - |")
    Path("results").mkdir(exist_ok=True); Path("results/shift_adaptation.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=10)
    main(ap.parse_args().reps)
