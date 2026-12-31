"""Raventos-style test, exact-x inputs, new maps with r > 3 inside the range of training r
(below r = 3 repeating the last value is already correct, so copying cannot be told apart there).
Left: error against the truth over training. Right: how far predictions sit from the truth (0) toward the best-fitting training map (1):
<p-y, c-y>/<c-y, c-y>. Usage: plot_copying.py <probe s0> <probe s1> <out>"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
Ms = (2, 5, 10, 25, 50); col = dict(zip(Ms, ["#7a1f3d", "#d1495b", "#e8a13a", "#3a9d8f", "#2a78d6"]))
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16.5, "axes.spines.top": False, "axes.spines.right": False})
f, ax = plt.subplots(1, 2, figsize=(16.5, 6.8), layout="constrained"); rg = np.random.default_rng(0)
for si, (path, ls) in enumerate(zip(sys.argv[1:3], ("-", "--"))):
    P = np.load(path); r = P["r"]; y = P["y"]
    for m in Ms:
        t = P[f"tr{m}"]; c = P[f"copy{m}"]; i = (r > 3) & (r <= t.max()) & (r < 3.9999)
        if t.max() < 3.1: continue
        tags = sorted([k.split("_")[1] for k in P.files if k.startswith(f"p{m}_") and "final" not in k], key=int); X = [int(q) for q in tags] + [160000]
        E, A, CI = [], [], []
        for q in tags + ["final"]:
            d = P[f"p{m}_{q}"][i] - y[i]; k = c[i] - y[i]; E.append(np.mean(d**2)); A.append((d * k).sum() / (k * k).sum())
        rr = r[i]; u = np.unique(rr); D2 = np.array([(d[rr == v] * k[rr == v]).sum() for v in u]); K2 = np.array([(k[rr == v]**2).sum() for v in u])   # final model, bootstrap over maps
        b = [D2[j].sum() / K2[j].sum() for j in (rg.integers(0, len(u), len(u)) for _ in range(500))]
        print(f"seed {si} m={m:2d} err min {min(E):.1e} at {X[int(np.argmin(E))]:>6d} final {E[-1]:.1e} | toward copying: " + " ".join(f"{a:+.2f}" for a in A) + f" | final 95% [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]")
        ax[0].plot(X, E, ls, color=col[m], lw=2.3, marker="o", ms=5); ax[1].plot(X, A, ls, color=col[m], lw=2.3, marker="o", ms=5)
ax[0].set(xscale="log", yscale="log", xlabel="training steps", ylabel="mean squared error", title="Error on new maps, r > 3 and inside the training range")
ax[1].set(xscale="log", xlabel="training steps", ylabel="position between truth (0) and copying (1)", title="Do predictions move toward the training maps?")
ax[1].axhline(0, color="#222", lw=1.2, ls=":"); ax[1].axhline(1, color="#222", lw=1.2, ls=":")
for z in ax: z.grid(alpha=.2, lw=.6)
f.legend([plt.Line2D([], [], color=col[m], lw=2.6) for m in Ms] + [plt.Line2D([], [], color=".3", lw=2.3), plt.Line2D([], [], color=".3", lw=2.3, ls="--")], [f"{m} maps" for m in Ms] + ["seed 0", "seed 1"], loc="outside lower center", ncols=7, frameon=False)
f.savefig(sys.argv[3], dpi=200)
