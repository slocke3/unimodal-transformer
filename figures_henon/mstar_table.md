| N_in | logistic (Fig. 2b, 4 seeds) | A: b = 0.3 | B: joint (r, b) |
|---|---|---|---|
| 16 | no transition (drops 1.5x) | no transition (drops 1.5x) | 285 (drops 2x, 3+ seeds) |
| 64 | 543 (drops 558x) | 215 (drops 145x, 3+ seeds) | 248 (drops 259x, 3+ seeds) |
| 256 | 726 (drops 14350x) | 482 (drops 4773x, 3+ seeds) | 259 (drops 795x, 3+ seeds) |

m*: where the new-task error (median over seeds) first falls to the log midpoint between its m = 100 value and the plateau (mean of the two largest m). No m* if it drops < 2x, or if its last step still falls > 1.5x.
