"""Figure 2b for the Hénon extension, on whatever runs have finished.

Re-run at any time. For each experiment (A: b = 0.3, task r; B: task (r, b)),
new-task (solid) and seen-task (dashed) mean squared error against the number
of training tasks m, one colour per input resolution, median over the seeds
present. Missing runs are skipped; points resting on fewer than three seeds
are drawn hollow and the coverage is printed.

Also written, all under figures_henon/:
  henon_taskdiv_{A,B}.{png,pdf}   the two Figure 2b panels
  henon_taskdiv_{A,B}.npz         the per-seed curves behind them
  henon_results.csv               one row per finished run
  mstar_table.md                  crossover m* per input resolution: logistic
                                  (Figure 2b runs), A and B
  henon_B_heatmap_in64.{png,pdf}  B, 64 bins: new-task error over the (r, b)
                                  grid at the smallest, a middle and the largest m
  run_health.txt                  NaN / divergence / seen-task checks

m* is the Figure 3b definition (scripts/plot_transition_vs_bins.py): the m
where the new-task error, interpolated linearly in log m and log error, first
falls to the logarithmic midpoint between its m = 100 value and the large-m
plateau (the mean of the two largest m). A curve that drops by less than 2x has
no transition to locate. A curve whose last step still falls by more than 1.5x
has not reached a plateau, and no m* is reported for it.

MSE is mean(rms**2) over tasks, never mean(rms)**2. Torch-free; run from the
repo root:  python scripts/plot_henon_taskdiv.py

  --drop_edge   leave the new-task grid points on each region's upper r edge out
                of the means (B: the last r of every b row; A: r = 3.14; the
                logistic m* column: r = 4) and write the figures, curves, csv
                and m* table with a _noedge suffix. Those points sit where
                initial conditions start to escape; at 256 input bins the single
                point (r, b) = (3.14, 0.3) carries most of B's grid-mean error.
"""
import argparse
import csv
import json
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

OUT = "figures_henon"
TOTAL_TRAJ = 32_000
BINS = [16, 64, 256]
SEEDS = [1, 2, 3]
MS = {"A": [100, 250, 500, 1000, 2000, 4000, 8000],
      "B": [100, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000]}
STEPS = {16: 160_000, 64: 320_000, 256: 320_000}
TITLE = {"A": "Hénon, fixed b = 0.3 (task: r)",
         "B": "Hénon, joint (r, b) (task: r and b)"}
# Figure 2b's colours, so 16 / 64 / 256 bins look the same as in the paper
FIG2_BINS = [8, 16, 32, 64, 128, 256]
COLOR = dict(zip(FIG2_BINS, plt.cm.viridis(np.linspace(0.06, 0.92, len(FIG2_BINS)))))
LOGISTIC_MS = [100, 250, 500, 1000, 2000, 4000, 8000]
PLATEAU_TOL = 1.5
DROP_EDGE = False       # set by --drop_edge
SUF = ""                # output-name suffix: "_noedge" with --drop_edge

plt.rcParams.update({"font.size": 15, "axes.titlesize": 15.5, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
                     "axes.linewidth": 1.3})


def run_dir(exp, n, m, seed):
    return f"runs_henon/{exp}/in{n}_mse_m{m}_seed{seed}"


def grid_mse(z, key="rms_per_r"):
    """Mean squared error over the new-task grid; with --drop_edge, without the
    points on the region's upper r edge (every grid runs from low to high r)."""
    g = z[key] ** 2
    if DROP_EDGE:
        keep = np.ones(g.shape, bool)
        if "grid_shape" in z.files:          # B: the last r of every b row
            keep = keep.reshape(tuple(z["grid_shape"]))
            keep[:, -1] = False
            keep = keep.ravel()
        else:                                # A and the logistic runs: the last r
            keep[-1] = False
        g = g[keep]
    return float(np.mean(g))


def load_run(path):
    f = os.path.join(path, "eval_per_r.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    out = {"new": grid_mse(z),
           "seen": float(np.mean(z["rms_at_train_r"] ** 2)),
           "new_bestval": (grid_mse(z, "rms_per_r_bestval")
                           if "rms_per_r_bestval" in z.files else np.nan),
           "seen_bestval": (float(np.mean(z["rms_at_train_r_bestval"] ** 2))
                            if "rms_at_train_r_bestval" in z.files else np.nan),
           "rms_grid": z["rms_per_r"], "r_grid": z["r_grid"],
           "b_grid": z["b_grid"] if "b_grid" in z.files else None,
           "grid_shape": tuple(z["grid_shape"]) if "grid_shape" in z.files else None,
           "train_r": z["train_r"],
           "train_b": z["train_b"] if "train_b" in z.files else None}
    h = os.path.join(path, "history.json")
    if os.path.exists(h):
        hist = json.load(open(h))
        out["val"] = np.array(hist["val_losses"], dtype=float)
        out["train"] = np.array(hist["train_losses"], dtype=float)
    return out


def collect(exp):
    """runs[(n, m, seed)] for every finished run, and per-seed arrays."""
    runs = {}
    for n in BINS:
        for m in MS[exp]:
            for s in SEEDS:
                r = load_run(run_dir(exp, n, m, s))
                if r is not None:
                    runs[(n, m, s)] = r
    shape = (len(SEEDS), len(BINS), len(MS[exp]))
    new, seen = np.full(shape, np.nan), np.full(shape, np.nan)
    for (n, m, s), r in runs.items():
        i, j, k = SEEDS.index(s), BINS.index(n), MS[exp].index(m)
        new[i, j, k], seen[i, j, k] = r["new"], r["seen"]
    return runs, new, seen


def logistic_curves():
    """The Figure 2b runs: 16 bins at 160k steps, 64 and 256 at 320k, seeds 0-3."""
    out = {}
    for n in BINS:
        base = "runs_divbins" if n <= 32 else "runs_divbins_320k"
        new = np.full((4, len(LOGISTIC_MS)), np.nan)
        for s in range(4):
            for k, m in enumerate(LOGISTIC_MS):
                f = f"{base}/in{n}_mse_m{m}_seed{s}/eval_per_r.npz"
                if os.path.exists(f):
                    z = np.load(f)
                    new[s, k] = grid_mse(z)
        seen = np.full((4, len(LOGISTIC_MS)), np.nan)
        for s in range(4):
            for k, m in enumerate(LOGISTIC_MS):
                f = f"{base}/in{n}_mse_m{m}_seed{s}/eval_per_r.npz"
                if os.path.exists(f):
                    seen[s, k] = np.mean(np.load(f)["rms_at_train_r"] ** 2)
        out[n] = (np.nanmedian(new, 0), np.nanmedian(seen, 0))
    return out


def mstar(ms, c, min_drop=2.0):
    """(m*, note). Figure 3b definition, with the plateau check added."""
    c = np.asarray(c, dtype=float)
    if not np.all(np.isfinite(c)):
        return None, f"incomplete ({int(np.isfinite(c).sum())}/{len(c)} task counts)"
    plateau = c[-2:].mean()
    drop = c[0] / plateau
    if drop < min_drop:
        return None, f"no transition (drops {drop:.1f}x)"
    if c[-2] / c[-1] > PLATEAU_TOL:
        return None, (f"no plateau by m = {ms[-1]} (last step still falls "
                      f"{c[-2] / c[-1]:.1f}x)")
    half = np.sqrt(c[0] * plateau)
    lm = np.log10(ms)
    for i in range(len(c) - 1):
        if c[i] >= half >= c[i + 1]:
            f = (np.log(c[i]) - np.log(half)) / (np.log(c[i]) - np.log(c[i + 1]))
            return 10 ** (lm[i] + f * (lm[i + 1] - lm[i])), f"drops {drop:.0f}x"
    return None, "no crossing of the midpoint"


def panel(exp, new, seen):
    ms = np.array(MS[exp])
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    any_part = False
    for j, n in enumerate(BINS):
        have = np.isfinite(new[:, j, :]).sum(0)
        if not have.any():
            continue
        with np.errstate(all="ignore"):
            yn, ys = np.nanmedian(new[:, j, :], 0), np.nanmedian(seen[:, j, :], 0)
        ok = have > 0
        c = COLOR[n]
        ax.plot(ms[ok], yn[ok], "-", lw=2.4, color=c, zorder=3, label=f"{n}")
        full = ok & (have == len(SEEDS))
        part = ok & (have < len(SEEDS))
        any_part |= bool(part.any())
        ax.plot(ms[full], yn[full], "o", ms=6, color=c, zorder=4)
        ax.plot(ms[part], yn[part], "o", ms=6, mfc="white", mec=c, mew=1.6, zorder=4)
        ax.plot(ms[ok], ys[ok], "--", lw=1.7, color=c, alpha=0.65, zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"number of training tasks $m$")
    ax.set_ylabel("mean squared error")
    ax.set_title(TITLE[exp], pad=46)
    ax.grid(alpha=0.18, lw=0.5, which="both")
    sec = ax.secondary_xaxis("top")
    sec.set_xticks(ms)
    sec.set_xticklabels([str(TOTAL_TRAJ // int(m)) for m in ms], fontsize=12)
    sec.set_xlabel("allocated trajectories per task", fontsize=14)
    h, l = ax.get_legend_handles_labels()
    leg = ax.legend(h, l, title="input bins", title_fontsize=13, loc="lower left",
                    framealpha=0.92)
    ax.add_artist(leg)
    style = [plt.Line2D([], [], color="0.25", ls="-", lw=2.4, marker="o", ms=6),
             plt.Line2D([], [], color="0.25", ls="--", lw=1.7),
             plt.Line2D([], [], color="0.25", ls="", marker="o", ms=6, mfc="white", mew=1.6)]
    k = 3 if any_part else 2          # the hollow-marker key only while seeds are missing
    ax.legend(style[:k], ["new tasks", "seen tasks", f"< {len(SEEDS)} seeds"][:k],
              loc="upper right", framealpha=0.92)
    n_done = int(np.isfinite(new).sum())
    note = ("\nNew-task means leave out the grid points on the region's upper r edge."
            if DROP_EDGE else "")
    fig.text(0.5, -0.01, f"Square loss, scalar output; median over finished seeds "
             f"({n_done} of {new.size} runs). Tokens bin [-0.1, 1.1].{note}",
             ha="center", va="top", fontsize=11.5, color="0.3")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/henon_taskdiv_{exp}{SUF}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def heatmap(runs, n=64, ms=(100, 2000, 32000)):
    have = [m for m in ms if any((n, m, s) in runs for s in SEEDS)]
    if not have:
        return None
    grids = {}
    for m in have:
        reps = [runs[(n, m, s)] for s in SEEDS if (n, m, s) in runs]
        g = np.median(np.stack([r["rms_grid"] ** 2 for r in reps]), 0)
        grids[m] = (g, reps[0], len(reps))
    vals = np.concatenate([g for g, _, _ in grids.values()])
    norm = LogNorm(vmin=np.percentile(vals, 1), vmax=np.percentile(vals, 99.5))
    fig, axes = plt.subplots(1, len(ms), figsize=(5.4 * len(ms), 4.8), sharey=True,
                             layout="constrained")
    for ax, m in zip(axes, ms):
        ax.set_title(f"m = {m}" + (f"  ({grids[m][2]} seed{'s' if grids[m][2] > 1 else ''})"
                                   if m in grids else "  (not finished)"))
        ax.set_xlabel("r")
        bb = np.linspace(0, 0.3, 50)
        ax.plot(3.95 - 2.7 * bb, bb, color="k", lw=1.0)
        ax.plot(1 - bb, bb, color="0.4", lw=0.8, ls="--")
        ax.plot(3 * (1 - bb), bb, color="0.4", lw=0.8, ls="--")
        ax.set_xlim(0.45, 4.0); ax.set_ylim(-0.02, 0.32)
        if m not in grids:
            continue
        g, rep, _ = grids[m]
        nb, nr = rep["grid_shape"]
        R, B, G = (rep["r_grid"].reshape(nb, nr), rep["b_grid"].reshape(nb, nr),
                   g.reshape(nb, nr))
        bv = B[:, 0]
        db = (bv[1] - bv[0]) / 2
        for i in range(nb):     # each b row has its own r spacing: one strip per row
            r = R[i]
            edges = np.concatenate([[r[0] - (r[1] - r[0]) / 2], (r[1:] + r[:-1]) / 2,
                                    [r[-1] + (r[-1] - r[-2]) / 2]])
            im = ax.pcolormesh(np.vstack([edges, edges]),
                               np.array([[bv[i] - db] * len(edges), [bv[i] + db] * len(edges)]),
                               G[i][None, :], norm=norm, cmap="magma", shading="flat")
        if m == min(ms) and rep["train_b"] is not None:
            ax.plot(rep["train_r"], rep["train_b"], ".", ms=2.5, color="cyan", alpha=0.8)
    axes[0].set_ylabel("b")
    fig.colorbar(im, ax=axes, label="new-task MSE (median over seeds)", shrink=0.9)
    fig.suptitle(f"Experiment B, {n} input bins: new-task error over the (r, b) grid. "
                 "Black: region edge; dashed: r = 1-b and 3(1-b); "
                 f"cyan: the m = {min(ms)} training tasks (one seed)", fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/henon_B_heatmap_in{n}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return have


def health(all_runs, logi):
    """Flag NaNs, diverging loss, and seen-task error far above the logistic run."""
    lines = []
    for exp, runs in all_runs.items():
        for (n, m, s), r in sorted(runs.items()):
            flags = []
            if "val" in r:
                if not (np.all(np.isfinite(r["val"])) and np.all(np.isfinite(r["train"]))):
                    flags.append("non-finite loss")
                elif r["val"][-1] > 10 * np.min(r["val"]):
                    flags.append(f"val loss ended {r['val'][-1] / np.min(r['val']):.0f}x above its minimum")
            if not np.isfinite(r["new"]) or not np.isfinite(r["seen"]):
                flags.append("non-finite eval")
            if m in LOGISTIC_MS:
                ref = logi[n][1][LOGISTIC_MS.index(m)]
                if np.isfinite(ref) and r["seen"] > 10 * ref:
                    flags.append(f"seen-task MSE {r['seen']:.1e} is {r['seen'] / ref:.0f}x the logistic {ref:.1e}")
            if flags:
                lines.append(f"{exp} in{n} m={m} seed{s}: " + "; ".join(flags))
    return lines


def main():
    global DROP_EDGE, SUF
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop_edge", action="store_true",
                    help="leave the grid points on the region's upper r edge out of the "
                         "new-task means; outputs get a _noedge suffix")
    DROP_EDGE = ap.parse_args().drop_edge
    SUF = "_noedge" if DROP_EDGE else ""
    os.makedirs(OUT, exist_ok=True)
    logi = logistic_curves()
    all_runs, rows, curves = {}, [], {}
    for exp in ("A", "B"):
        runs, new, seen = collect(exp)
        all_runs[exp] = runs
        curves[exp] = (new, seen)
        np.savez(f"{OUT}/henon_taskdiv_{exp}{SUF}.npz", m=np.array(MS[exp]), n_bins_in=np.array(BINS),
                 seeds=np.array(SEEDS), mse_new=new, mse_seen=seen)
        panel(exp, new, seen)
        for (n, m, s), r in sorted(runs.items()):
            rows.append([exp, n, m, s, STEPS[n], r["new"], r["seen"], r["new_bestval"],
                         r["seen_bestval"]])
        cov = {n: int(np.isfinite(new[:, BINS.index(n), :]).sum()) for n in BINS}
        print(f"{exp}: {len(runs)} of {new.size} runs finished  "
              + "  ".join(f"in{n}: {c}/{len(SEEDS) * len(MS[exp])}" for n, c in cov.items()))
    with open(f"{OUT}/henon_results{SUF}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "n_bins_in", "m", "seed", "steps", "mse_new", "mse_seen",
                    "mse_new_bestval", "mse_seen_bestval"])
        w.writerows(rows)

    # crossover table
    head = ("| N_in | logistic (Fig. 2b, 4 seeds) | A: b = 0.3 | B: joint (r, b) |\n"
            "|---|---|---|---|")
    body = []
    for n in BINS:
        cells = []
        ms_, note = mstar(LOGISTIC_MS, logi[n][0])
        cells.append(f"{ms_:.0f} ({note})" if ms_ else note)
        for exp in ("A", "B"):
            new = curves[exp][0][:, BINS.index(n), :]
            with np.errstate(all="ignore"):
                c = np.nanmedian(new, 0)
            k = int(np.isfinite(new).sum(0).min())
            ms_, note = mstar(MS[exp], c)
            seeds_note = f", {k}+ seeds" if np.all(np.isfinite(c)) else ""
            cells.append(f"{ms_:.0f} ({note}{seeds_note})" if ms_ else note)
        body.append(f"| {n} | " + " | ".join(cells) + " |")
    table = (head + "\n" + "\n".join(body) + "\n\n"
             "m*: where the new-task error (median over seeds) first falls to the log "
             "midpoint between its m = 100 value and the plateau (mean of the two "
             f"largest m). No m* if it drops < 2x, or if its last step still falls > {PLATEAU_TOL}x.\n")
    if DROP_EDGE:
        table += ("New-task means leave out the grid points on the upper r edge (B: the last r "
                  "of every b row; A: r = 3.14; logistic: r = 4).\n")
    open(f"{OUT}/mstar_table{SUF}.md", "w").write(table)
    print("\n" + table)
    if DROP_EDGE:           # the heatmap shows every grid point, and the health checks
        return              # don't depend on the edge: the default run writes both

    done = heatmap(all_runs["B"])
    print(f"heatmap: m = {done}" if done else "heatmap: no B in64 runs at m = 100 / 2000 / 32000 yet")
    flags = health(all_runs, logi)
    open(f"{OUT}/run_health.txt", "w").write("\n".join(flags) + ("\n" if flags else "no flags\n"))
    print("health: " + ("\n  ".join([""] + flags) if flags else "no flags"))


if __name__ == "__main__":
    with warnings.catch_warnings():      # nanmedian over seeds not yet finished
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
