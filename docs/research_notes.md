# Research notes: positioning, novelty and next steps

Status: working notes. Related-work entries were read at abstract / snippet level only; **verify each
against the full paper before citing**. All numbers from this repo are from the simulated (mock) solver.

## 1. Closest related work

| Area | Work (arXiv id / venue) | What it does | Overlap with this repo |
|---|---|---|---|
| Bandit routing of agents/workflows | Symphony-Coord (2602.00966); CB-Orchestrator (2610.13064) | LinUCB agent routing with delayed feedback and fault recovery; contextual-bandit workflow selection that cuts training-token cost | Bandit routing, token cost, fault recovery |
| Ensemble selection by error correlation | RL-Focal (ICML 2026, PMLR 306) | RL selects a small LLM ensemble using "focal diversity" (error correlation) | Error correlation drives which ensemble helps |
| Protocol routing (direct / vote / debate) | arXiv 2605.09618 (oracle per-example protocol selection); EMNLP 2026 Findings 1275 (cost-aware protocol routing); ACAR (2602.21231); BiCSRouter (ACL 2026 Findings 947); COMED (AACL 2026) | Choose among single / self-consistency / debate per query; some use self-consistency variance as the routing signal | Same decision this repo's router makes. The field is crowded |
| Debate vs self-consistency at equal budget | Wang et al. (2406.06461); Zhang et al. (2502.08788); 2605.00914; 2605.01566; PACE (2611.17610) | Mixed evidence: SC often ties or beats debate; some find MoA/debate win at larger budgets | Supports this repo's finding that the winner depends on the error model |
| Failure attribution | Who&When (2505.00212); AgenTracer (2509.03312); MP-Bench (2603.25001); TraceElephant (2604.22708); FALAT (2606.00765); AgentLocate (2607.07989) | Offline diagnosis of the responsible agent and step from logs | Attribution is studied as a diagnosis task, not as part of a closed repair loop |

## 2. What is and is not novel here (honest assessment)

- **Not novel on its own:** bandit routing among architectures; debate-vs-SC comparison; offline failure
  attribution. Each has recent, strong prior work.
- **Plausibly distinctive (needs real-LLM confirmation):**
  1. *Closed loop:* detect, attribute, repair and re-route within one shared token budget, evaluated on a
     fault-injection testbed with ground-truth culprits.
  2. *Transfer / shift analysis of architecture routers:* new in this repo, see section 3.
- **Not yet shown:** anything about real models. The Amazon protocol-routing study (2605.09618) already
  reports that oracle routing has large headroom but learned routers recover little; the paper must
  position against it and use real data.

## 3. New result in this repo: router transfer under error-correlation shift (simulated)

`experiments/shift_adaptation.py` -> `results/shift_adaptation.md` (10 task sets, paired bootstrap CIs).
Router trained on independent-error data, deployed where errors are correlated.

- A router retrained on the new environment beats the transferred one by about +0.067 reward
  (the "transfer gap").
- **Negative result:** online adaptation from sparse feedback (plain LinUCB, discounted, global-decay,
  drift reset; 100% / 20% / 5% feedback rate) did **not** significantly beat the frozen router within a
  300-task stream. All variants were reported; none were dropped after seeing results.
- **Positive result:** *fresh* recalibration (discard old evidence, run all architectures on k tasks)
  recovers most of the gap: +0.028 (k=50), +0.049 (k=100), +0.060 (k=200). *Warm-starting* from stale
  evidence barely helps (+0.010 at k=200). Stale evidence causes negative transfer.
- **Hypothesis for the paper:** after an error-model shift, routers should discard stale evidence and
  recalibrate on a small shadow batch, and shift should be detected from label-free signals. Calibration
  cost at k=100 is about 160k tokens in the simulator.
- Caveats: simulator-only; one shift direction; 10-arm pool; hyperparameters (gamma 0.98 / 0.99,
  alpha 0.3, detector window 40) were fixed once, not tuned; task sets differ across reps but the
  environments are fixed.

## 4. Proposed paper (target: workshop or arXiv preprint first)

Working title: *When Does Multi-Agent Structure Pay? Error-Correlation Shift and Self-Healing Routing under Token Budgets.*

1. Run `experiments/real_error_correlation.py` on 2 to 3 real models (GSM8K subset) to measure the real
   shared-wrong rate. This decides the story.
2. Re-run the baselines (SC, adaptive SC, cascade, debate, debate+judge) on real models at equal budget.
3. Real-model shift experiment: train the router on model A, deploy on model B; test detect-then-recalibrate.
4. Evaluate attribution on real traces against hand labels (also on Who&When if feasible).
5. Baselines to implement for comparison: Symphony-style LinUCB, CB-Orchestrator-style workflow bandit,
   ACAR-style SC-variance routing, focal-diversity selection.

## 5. Next engineering steps

- Label-free shift detector built from the calibration statistic (shared-wrong rate needs labels; find
  a proxy such as cross-sample agreement drift) and wire `DriftDetector` to it.
- Wire `OnlineRouter` into `Orchestrator` / the API (`/router/observe`).
- Real-backend smoke test (cannot be run from the sandbox that produced this commit).
