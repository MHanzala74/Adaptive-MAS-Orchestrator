# Error correlation (openai on gsm8k_test.jsonl)

100 tasks x k=5 samples, temperature 0.8.

| statistic | value |
|---|---|
| accuracy per sample | 0.928 |
| accuracy of k-sample majority vote | 0.930 |
| accuracy if any sample is right (oracle) | 0.950 |
| shared-wrong rate [95% cluster CI] | 0.929 [0.760, 1.000] (56 wrong pairs) |
| calibrated `MOCK_CORR` | **0.95** |

Next step: re-run the simulated comparison at the measured correlation:

```bash
MOCK_CORR=0.95 MOCK_HETERO=1 python experiments/baselines.py
```

Caveat: the mock's wrong answers come from a small synthetic distribution, so the mapping is approximate; real wrong answers also collide by chance on small numbers. Treat the calibrated value as a plausible range, not a precise estimate.

API usage: 59 real calls, 5353 in + 14431 out tokens, ~$0.0095
