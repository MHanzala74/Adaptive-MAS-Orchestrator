"""Collect a full-information log with a REAL model: every architecture on every task.

Output: results/real_log_<tag>.json (list of records, same format as mas.router.train.collect_log).
Resumable: finished calls replay from the on-disk cache, so just re-run after a crash or spend-limit stop.

  python experiments/real_collect.py --data data/gsm8k_test.jsonl --n 100 --tag gpt4omini --dry-run
  python experiments/real_collect.py --data data/gsm8k_test.jsonl --n 100 --tag gpt4omini
  python experiments/real_collect.py --synthetic --n 20 --tag mocktest      # offline smoke test
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mas.architectures.impl import BASELINES, REGISTRY
from mas.benchmarks.tasks import generate_synthetic, load_gsm8k_jsonl, load_math_jsonl
from mas.router.features import featurize
from mas.testbed import run_once

ALL = list(REGISTRY) + list(BASELINES)


def one(i, t, archs):
    out = {}
    for a in archs:
        r = run_once(t, a, seed=i)
        out[a] = {"correct": int(r.correct), "tokens": int(r.tokens), "answer": r.answer}
    return {"task_id": t.id, "seed": 0, "question": t.question, "difficulty": t.difficulty,
            "x": featurize(t.question).tolist(), "outcomes": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--format", choices=["gsm8k", "math"], default="gsm8k")
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--tag", required=True); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--archs", nargs="*", default=ALL); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.synthetic:
        tasks = generate_synthetic(a.n, seed=700)
    elif a.format == "math":
        tasks = load_math_jsonl(a.data, limit=a.start + a.n)[a.start:]
    else:
        tasks = load_gsm8k_jsonl(a.data, limit=a.start + a.n)[a.start:]
    backend = os.getenv("LLM_BACKEND", "mock")
    if backend == "mock" and not a.synthetic:
        sys.exit("Set LLM_BACKEND=openai (or anthropic), or use --synthetic.")
    est_calls = len(tasks) * 40
    print(f"{len(tasks)} tasks x {len(a.archs)} architectures, roughly {est_calls} model calls "
          f"(~{est_calls * 550 // 1000}k tokens). Backend={backend} model={os.getenv('MODEL_NAME', 'default')}")
    if a.dry_run:
        sys.exit(0)
    from mas.llm_wrappers import GUARD
    with ThreadPoolExecutor(a.workers) as ex:
        log = list(ex.map(lambda p: one(p[0] + a.start, p[1], a.archs), enumerate(tasks)))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/real_log_{a.tag}.json").write_text(json.dumps(log))
    print(f"saved results/real_log_{a.tag}.json ({len(log)} tasks)")
    if backend != "mock":
        print("API usage:", GUARD.summary())
