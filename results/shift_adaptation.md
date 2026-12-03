# Router transfer under error-correlation shift (simulated solver)

10 independent task sets (n1=150 stream tasks in phase 1, n2=300 in phase 2). Reward = correct - 0.3*tokens/300 measured on phase 2 only. Router pool: 5 core architectures + 5 baselines. Offline training on phase-1 environment only. CIs: 95% bootstrap over task sets; differences are paired.

| method | phase-2 reward [95% CI] | diff vs frozen [95% CI] | drift resets/run |
|---|---|---|---|
| frozen (offline, phase 1 only) | 0.563 [0.550, 0.577] | - | 0.0 |
| online LinUCB, labels 100% | 0.561 [0.548, 0.574] | -0.002 [-0.007, 0.002] | 0.0 |
| online discounted (g=0.98), labels 100% | 0.530 [0.520, 0.541] | -0.033 [-0.045, -0.022] | 0.0 |
| online discounted + drift reset, labels 100% | 0.557 [0.544, 0.570] | -0.006 [-0.022, 0.013] | 2.8 |
| online global-decay (g=0.99), labels 100% | 0.568 [0.556, 0.579] | 0.005 [-0.002, 0.011] | 0.0 |
| online global-decay (g=0.99) + drift reset, labels 100% | 0.561 [0.549, 0.573] | -0.002 [-0.010, 0.006] | 2.6 |
| online LinUCB, labels 20% | 0.562 [0.549, 0.577] | -0.001 [-0.003, 0.000] | 0.0 |
| online discounted (g=0.98), labels 20% | 0.558 [0.543, 0.573] | -0.005 [-0.010, -0.001] | 0.0 |
| online discounted + drift reset, labels 20% | 0.558 [0.544, 0.572] | -0.005 [-0.009, -0.002] | 0.6 |
| online global-decay (g=0.99), labels 20% | 0.562 [0.548, 0.576] | -0.001 [-0.003, 0.000] | 0.0 |
| online global-decay (g=0.99) + drift reset, labels 20% | 0.560 [0.544, 0.576] | -0.003 [-0.006, -0.001] | 0.7 |
| online LinUCB, labels 5% | 0.563 [0.550, 0.577] | -0.000 [-0.000, 0.000] | 0.0 |
| online discounted (g=0.98), labels 5% | 0.563 [0.550, 0.577] | -0.000 [-0.000, 0.000] | 0.0 |
| online discounted + drift reset, labels 5% | 0.563 [0.550, 0.577] | 0.000 [0.000, 0.000] | 0.0 |
| online global-decay (g=0.99), labels 5% | 0.563 [0.550, 0.577] | -0.000 [-0.000, 0.000] | 0.0 |
| online global-decay (g=0.99) + drift reset, labels 5% | 0.563 [0.550, 0.577] | -0.000 [-0.000, 0.000] | 0.0 |
| warm-start calibration, k=20 (cost ~32k tokens) | 0.563 [0.550, 0.577] | 0.000 [0.000, 0.000] | - |
| warm-start calibration, k=50 (cost ~80k tokens) | 0.563 [0.550, 0.577] | -0.000 [-0.000, 0.000] | - |
| warm-start calibration, k=100 (cost ~161k tokens) | 0.563 [0.550, 0.577] | -0.000 [-0.000, 0.000] | - |
| warm-start calibration, k=200 (cost ~322k tokens) | 0.573 [0.557, 0.588] | 0.010 [0.000, 0.022] | - |
| fresh calibration, k=20 (cost ~32k tokens) | 0.581 [0.566, 0.595] | 0.018 [-0.002, 0.039] | - |
| fresh calibration, k=50 (cost ~80k tokens) | 0.591 [0.575, 0.606] | 0.028 [0.015, 0.044] | - |
| fresh calibration, k=100 (cost ~161k tokens) | 0.612 [0.601, 0.623] | 0.049 [0.031, 0.068] | - |
| fresh calibration, k=200 (cost ~322k tokens) | 0.624 [0.613, 0.633] | 0.060 [0.042, 0.078] | - |
| best fixed method in phase 2 (`solver_critic`) | 0.570 [0.557, 0.583] | 0.007 [-0.005, 0.018] | - |
| reference: router retrained offline on phase-2 data | 0.630 [0.617, 0.642] | 0.067 [0.052, 0.080] | - |
