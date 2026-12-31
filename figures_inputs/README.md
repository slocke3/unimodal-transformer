# Input type: learned vectors, bin centres, exact x

Figures 2 and 6 again, with the learned vector per input bin replaced by a number through one linear layer: the bin's centre (`--input_mode bin_values`, same bins and same information) or exact x (`--input_mode continuous`). Architecture, training maps and evaluation maps are the same as in the learned-vector runs.

| File | What it shows |
|---|---|
| `swap_threshold` | Learned vectors against bin centres at 64 and 256 bins, seeds 0-2, square loss. With bin centres the threshold at several hundred maps is gone. |
| `fig2_inputs` | Fig. 2 (square loss) for all three inputs, extended down to m = 2, seeds 0-1. With number inputs the curves are nearly flat from m = 100 up; below about 50 maps the error rises for every input. |
| `fig2_inputs_inside_range` | The same, keeping only new maps inside each run's range of training r. Much of the rise at small m is extrapolation in r. |
| `implied_r`, `copying_over_training` | Exact x at small m. In seed 1 the predictions sit partly on the nearest training map at m = 2, 5, 10, and more so with longer training; by m = 25-50 they do not. Seed 0 is weaker, since at m = 5 its largest training r is 3.35. |
| `fig6_inputs` | Fig. 6 (cross-entropy, 53 training windows, seed 0) for all three inputs. |
| `fig6_below_r3` | Models trained on windows starting at r = 3, tested on fixed points below 3. |

Share of right bins from the predicted edge (dashed line in `fig6_below_r3`) up to r = 2.98:

| Trained on r | Learned vectors | Bin centres | Exact x |
|---|---|---|---|
| 3 to 3.125 | 86% | 9% | 8% |
| 3 to 3.25 | 89% | 8% | 87% |
| 3 to 3.5 | 99% | 6% | 9% |
| 3 to 4 | 80% | 5% | 5% |

## Limits

- The window runs have one seed. Exact x at 3 to 3.25 behaves differently from the other widths, so more seeds are needed.
- With cross-entropy the output layer still has a learned vector per output bin. Only the input side is tested here.
- The small-m copying result rests on two random draws of training maps.

## Reproducing

`python scripts/inputs/make_jobs.py` prints the 288 training commands. The trained models are not in the repository. The figures can be redrawn from the `.npz` files here (run from the repository root):

    S=scripts/inputs; O=figures_inputs
    python $S/plot_swap.py $O/results.npz $O/swap_threshold.png
    python $S/plot_fig2.py $O/results.npz $O/fig2_inputs.png 01
    python $S/plot_fig2.py $O/results.npz $O/fig2_inputs_inside_range.png 01 inside
    python $S/plot_implied_r.py $O/implied_r.png $O/probe_exact_x_seed0.npz $O/probe_exact_x_seed1.npz
    python $S/plot_copying.py $O/probe_exact_x_seed0.npz $O/probe_exact_x_seed1.npz $O/copying_over_training.png
    python $S/plot_fig6.py $O/results.npz $O/fig6_inputs.png
    python $S/plot_fig6_box.py $O/probe_windows_r3.npz $O/fig6_below_r3.png

`results.npz` comes from `collect.py`, and the `probe_*.npz` files from `probe.py` and `probe_fig6.py`. Those three need the trained runs (`TOKEN_RUNS` and `NEW_RUNS` say where).
