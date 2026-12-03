"""Analyse real logs: equal-budget comparison, router vs best fixed, and cross-model transfer.

  python experiments/real_analyze.py --logs results/real_log_gpt4omini.json
  python experiments/real_analyze.py --logs results/real_log_A.json results/real_log_B.json   # A->B transfer, both directions
Writes results/real_analysis.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mas.router.bandit import LinUCBRouter
from mas.router.train import fit_full_info, reward
from mas.stats import bootstrap_ci, fmt, paired_diff_ci

LAM = 0.3


def load(p):
    return json.loads(Path(p).read_text())


def per_arch(log, archs):
    return {a: np.array([[r["outcomes"][a]["correct"], r["outcomes"][a]["tokens"],
                          reward(r["outcomes"][a]["correct"], r["outcomes"][a]["tokens"], LAM)] for r in log]) for a in archs}


def router_eval(train, test, archs):
    rt = fit_full_info(LinUCBRouter(archs, alpha=0.0), train, LAM)
    ch = [rt.select(np.array(r["x"]), explore=False) for r in test]
    v = np.array([[r["outcomes"][a]["correct"], r["outcomes"][a]["tokens"], reward(r["outcomes"][a]["correct"], r["outcomes"][a]["tokens"], LAM)]
                  for r, a in zip(test, ch)])
    return v, {a: ch.count(a) for a in set(ch)}


def main(paths):
    logs = {Path(p).stem.replace("real_log_", ""): load(p) for p in paths}
    out = ["# Real-model analysis", ""]
    for tag, log in logs.items():
        archs = list(log[0]["outcomes"]); cl = [r["task_id"] for r in log]
        res = per_arch(log, archs)
        best = max(archs, key=lambda a: res[a][:, 2].mean())
        out += [f"## {tag} (n={len(log)} tasks)", "", f"| method | accuracy [95% CI] | tokens/task | reward (lam={LAM}) |", "|---|---|---|---|"]
        for a in sorted(archs, key=lambda a: res[a][:, 1].mean()):
            out.append(f"| {a} | {fmt(bootstrap_ci(res[a][:, 0], clusters=cl))} | {res[a][:, 1].mean():.0f} | {res[a][:, 2].mean():.3f} |")
        out += ["", "Paired accuracy differences (cluster bootstrap over tasks):"]
        for x, y in (("debate", "sc7"), ("debate_judge", "sc7"), ("solver_critic", "sc3"), ("adaptive_sc", "debate")):
            if x in res and y in res:
                d = paired_diff_ci(res[x][:, 0], res[y][:, 0], clusters=cl)
                out.append(f"- `{x}` - `{y}` = {fmt(d)} ({'significant' if d[1] > 0 or d[2] < 0 else 'n.s.'}); mean tokens {res[x][:, 1].mean():.0f} vs {res[y][:, 1].mean():.0f}")
        half = len(log) // 2
        v, picks = router_eval(log[:half], log[half:], archs)
        base = res[best][half:, 2]
        out += ["", f"Router (trained on first {half}, tested on rest) reward {v[:, 2].mean():.3f}, accuracy {v[:, 0].mean():.3f}, tokens {v[:, 1].mean():.0f}; "
                f"best fixed on all data `{best}` reward {base.mean():.3f} (on same test half). Router picks: {picks}.",
                "NOTE: small n; treat router results as exploratory.", ""]
    if len(logs) >= 2:
        tags = list(logs)
        out += ["## Cross-model transfer (router trained on one model, deployed on another)", ""]
        for s in tags:
            for t in tags:
                if s == t:
                    continue
                archs = list(logs[s][0]["outcomes"])
                v, picks = router_eval(logs[s], logs[t], archs)
                res_t = per_arch(logs[t], archs); bt = max(archs, key=lambda a: res_t[a][:, 2].mean())
                v_self, _ = router_eval(logs[t][: len(logs[t]) // 2], logs[t][len(logs[t]) // 2:], archs)
                out.append(f"- trained on `{s}`, deployed on `{t}`: reward {v[:, 2].mean():.3f}; best fixed on `{t}` (`{bt}`) {res_t[bt][:, 2].mean():.3f}; "
                           f"in-model router (half split) {v_self[:, 2].mean():.3f}; picks {picks}")
    Path("results/real_analysis.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--logs", nargs="+", required=True)
    main(ap.parse_args().logs)
