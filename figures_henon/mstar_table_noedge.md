| N_in | logistic (Fig. 2b, 4 seeds) | A: b = 0.3 | B: joint (r, b) |
|---|---|---|---|
| 16 | no transition (drops 1.4x) | no transition (drops 1.5x) | no transition (drops 1.8x) |
| 64 | 545 (drops 568x) | 215 (drops 144x, 3+ seeds) | 224 (drops 288x, 3+ seeds) |
| 256 | 728 (drops 14772x) | 486 (drops 4948x, 3+ seeds) | 315 (drops 9928x, 3+ seeds) |

m*: where the new-task error (median over seeds) first falls to the log midpoint between its m = 100 value and the plateau (mean of the two largest m). No m* if it drops < 2x, or if its last step still falls > 1.5x.
New-task means leave out the grid points on the upper r edge (B: the last r of every b row; A: r = 3.14; logistic: r = 4).
