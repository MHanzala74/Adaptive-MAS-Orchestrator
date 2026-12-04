# Real-model analysis

## gpt4omini (n=150 tasks)

| method | accuracy [95% CI] | tokens/task | reward (lam=0.3) |
|---|---|---|---|
| single | 0.927 [0.880, 0.967] | 328 | 0.599 |
| planner_worker | 0.920 [0.873, 0.960] | 610 | 0.310 |
| solver_critic | 0.927 [0.887, 0.967] | 699 | 0.228 |
| adaptive_sc | 0.940 [0.900, 0.973] | 712 | 0.228 |
| cascade | 0.953 [0.913, 0.987] | 792 | 0.161 |
| sc3 | 0.940 [0.900, 0.973] | 1002 | -0.062 |
| sc5 | 0.940 [0.900, 0.973] | 1670 | -0.730 |
| debate | 0.933 [0.893, 0.967] | 2077 | -1.144 |
| debate_judge | 0.940 [0.900, 0.973] | 2086 | -1.146 |
| sc7 | 0.940 [0.900, 0.973] | 2344 | -1.404 |

Paired accuracy differences (cluster bootstrap over tasks):
- `debate` - `sc7` = -0.007 [-0.027, 0.013] (n.s.); mean tokens 2077 vs 2344
- `debate_judge` - `sc7` = 0.000 [-0.027, 0.027] (n.s.); mean tokens 2086 vs 2344
- `solver_critic` - `sc3` = -0.013 [-0.040, 0.013] (n.s.); mean tokens 699 vs 1002
- `adaptive_sc` - `debate` = 0.007 [-0.013, 0.027] (n.s.); mean tokens 712 vs 2077

Router (trained on first 75, tested on rest) reward 0.580, accuracy 0.907, tokens 326; best fixed on all data `single` reward 0.580 (on same test half). Router picks: {'single': 75}.
NOTE: small n; treat router results as exploratory.

## modelB (n=150 tasks)

| method | accuracy [95% CI] | tokens/task | reward (lam=0.3) |
|---|---|---|---|
| single | 0.973 [0.947, 0.993] | 204 | 0.769 |
| adaptive_sc | 0.980 [0.953, 1.000] | 411 | 0.569 |
| planner_worker | 0.973 [0.947, 0.993] | 423 | 0.550 |
| solver_critic | 0.973 [0.947, 0.993] | 426 | 0.547 |
| cascade | 0.973 [0.947, 0.993] | 490 | 0.484 |
| sc3 | 0.980 [0.953, 1.000] | 602 | 0.378 |
| sc5 | 0.980 [0.953, 1.000] | 1005 | -0.025 |
| debate | 0.973 [0.947, 0.993] | 1302 | -0.329 |
| debate_judge | 0.973 [0.947, 0.993] | 1302 | -0.329 |
| sc7 | 0.973 [0.947, 0.993] | 1407 | -0.434 |

Paired accuracy differences (cluster bootstrap over tasks):
- `debate` - `sc7` = 0.000 [0.000, 0.000] (n.s.); mean tokens 1302 vs 1407
- `debate_judge` - `sc7` = 0.000 [0.000, 0.000] (n.s.); mean tokens 1302 vs 1407
- `solver_critic` - `sc3` = -0.007 [-0.020, 0.000] (n.s.); mean tokens 426 vs 602
- `adaptive_sc` - `debate` = 0.007 [0.000, 0.020] (n.s.); mean tokens 411 vs 1302

Router (trained on first 75, tested on rest) reward 0.769, accuracy 0.973, tokens 205; best fixed on all data `single` reward 0.769 (on same test half). Router picks: {'single': 75}.
NOTE: small n; treat router results as exploratory.

## Cross-model transfer (router trained on one model, deployed on another)

- trained on `gpt4omini`, deployed on `modelB`: reward 0.769; best fixed on `modelB` (`single`) 0.769; in-model router (half split) 0.769; picks {'single': 150}
- trained on `modelB`, deployed on `gpt4omini`: reward 0.580; best fixed on `gpt4omini` (`single`) 0.599; in-model router (half split) 0.580; picks {'single': 148, 'cascade': 2}
