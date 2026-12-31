"""Which r do the exact-x model's predictions imply on new maps? Copying would give the grey staircase. plot_implied_r.py <out> <probe npz> [<probe npz> ...], one row each"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16.5, "axes.spines.top": False, "axes.spines.right": False})
F = sys.argv[2:]; f, A = plt.subplots(len(F), 3, figsize=(18, 1.4 + 5.2 * len(F)), sharex=True, sharey=True, layout="constrained", squeeze=False)
for row, z, m in [(i, A[i][j], m) for i in range(len(F)) for j, m in enumerate((5, 10, 25))]:
    P = np.load(F[row]); r = P["r"]; last = P["last"]; g = np.unique(r); g = g[(g > 1.05) & (g < 3.9999)]
    t = P[f"tr{m}"]; p = P[f"p{m}_final"]; ok = last > .02                  # x(1-x) tiny: implied r undefined
    q = np.array([np.median((p / np.maximum(last, 1e-9))[(r == v) & ok]) if ((r == v) & ok).any() else np.nan for v in g])
    c = t[np.abs(g[:, None] - t[None]).argmin(1)]
    z.axvspan(t.min(), t.max(), color="#2a78d6", alpha=.07, lw=0); z.plot(g, c, "-", color="#9a9a9a", lw=2.2); z.plot([1, 4], [1, 4], color="#222", lw=1.2, ls="--")
    z.plot(g, q, "o", color="#2a78d6", ms=4.5, mec="white", mew=.3); tv = t[t > 1]; z.plot(tv, np.full(len(tv), .95), "|", color="#d1495b", ms=15, mew=2, clip_on=False)
    z.set(title=f"{m} training maps, seed {row}", xlabel="true r of the new map" if row == len(F) - 1 else "", xlim=(1, 4.03), ylim=(.9, 4.4)); z.grid(alpha=.2, lw=.6)
    print(m, "r-hat error inside range (median abs): model %.1e copying %.1e" % tuple(np.nanmedian(np.abs(v - g)[(g > t.min()) & (g < t.max())]) for v in (q, c)))
for z in A[:, 0]: z.set_ylabel("r implied by the prediction")
f.legend([plt.Line2D([], [], color="#2a78d6", marker="o", ls="", ms=8), plt.Line2D([], [], color="#222", lw=1.4, ls="--"), plt.Line2D([], [], color="#9a9a9a", lw=2.4), plt.Line2D([], [], color="#d1495b", marker="|", ls="", ms=15, mew=2), plt.Rectangle((0, 0), 1, 1, color="#2a78d6", alpha=.12)],
         ["model (exact x)", "correct", "copying the nearest training map", "training maps", "range of training r"], loc="outside lower center", ncols=5, frameon=False)
f.savefig(sys.argv[1], dpi=200)
