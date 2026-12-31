"""Paper Fig 2 (MSE) with bin-centre and exact-x inputs, x-axis extended to m = 2. Usage: plot_fig2.py <npz> <out.png> <seeds, e.g. 01> [inside]
"inside" keeps only new maps within the range of that run's training r."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = np.load(sys.argv[1]); g = D["grid"].astype(float); keep = g < 4 - 1e-9; S = [int(c) for c in sys.argv[3]]; IN = len(sys.argv) > 4
Ms = [2, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 8000]; Ns = [8, 16, 32, 64, 128, 256]
vir = dict(zip(Ns, plt.cm.viridis(np.linspace(.06, .92, 6))))                    # the paper's colours
# copying: use the nearest training map instead of the true one; error (r-r')^2 x^2(1-x)^2 at the predicted steps
rng = np.random.default_rng(0); R = np.repeat(g, 30); x = rng.uniform(.05, .95, len(R)); w = np.zeros(len(R))
for t in range(1, 150):
    if t >= 50: w += (x * (1 - x))**2 / 100
    x = R * x * (1 - x)
w = w.reshape(len(g), 30).mean(1)
def sel(m, s):
    t = np.random.default_rng(s).uniform(.5, 4, m); return keep & (g >= t.min()) & (g <= t.max()) if IN else keep
copy_r = lambda m, s: (np.abs(g[:, None] - np.sort(np.random.default_rng(s).uniform(.5, 4, m))[None]).min(1)**2 * w)
def curve(arm, what):
    ms, y = [], []
    for m in Ms:
        v = [D[f"{arm}_m{m}_s{s}|{what}"][sel(m, s) if what == "new" else slice(None)].mean() for s in S if f"{arm}_m{m}_s{s}|{what}" in D.files]
        if v: ms.append(m); y.append(v)
    return ms, y
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 17, "axes.spines.top": False, "axes.spines.right": False})
f, ax = plt.subplots(1, 3, figsize=(19, 6.8), sharey=True, layout="constrained")
def draw(z, arm, c):
    ms, y = curve(arm, "new")
    if not ms: return
    med = [np.median(v) for v in y]
    z.fill_between(ms, [min(v) for v in y], [max(v) for v in y], color=c, alpha=.16, lw=0); z.plot(ms, med, "-o", color=c, lw=2.4, ms=7)
    a, b = curve(arm, "seen"); z.plot(a, [np.median(v) for v in b], "--", color=c, lw=1.6, alpha=.8)
    print(f"{arm:7s}", " ".join(f"{m}:{q:.1e}/{np.median(h):.1e}" for m, q, h in zip(ms, med, b)))
for N in Ns: draw(ax[0], f"tok{N}", vir[N]); draw(ax[1], f"val{N}", vir[N])
draw(ax[2], "cont", "#2a78d6")
cp = [np.median([copy_r(m, s)[sel(m, s)].mean() for s in S]) for m in Ms]; print("copy   ", " ".join(f"{m}:{q:.1e}" for m, q in zip(Ms, cp)))
for z in ax[1:]: z.plot(Ms, cp, ":", color="#222", lw=2.6)
for z, t in zip(ax, ("Learned vector per bin (paper)", "Bin centre as a number", "Exact x")):
    z.set(xscale="log", yscale="log", xlabel="number of training maps m", title=t, xlim=(1.6, 1e4)); z.grid(alpha=.2, lw=.6)
ax[0].set_ylabel("mean squared error")
h = [plt.Line2D([], [], color=vir[N], lw=2.6, marker="o", ms=7) for N in Ns] + [plt.Line2D([], [], color="#2a78d6", lw=2.6, marker="o", ms=7), plt.Line2D([], [], color=".3", lw=2.4), plt.Line2D([], [], color=".3", lw=1.6, ls="--"), plt.Line2D([], [], color="#222", lw=2.6, ls=":")]
f.legend(h, [f"{N} bins" for N in Ns] + ["exact x", "new maps inside the training range of r" if IN else "new maps (band: 2 seeds)" if len(S) == 2 else "new maps", "training maps", "copying the nearest training map"], loc="outside lower center", ncols=5, frameon=False)
f.savefig(sys.argv[2], dpi=200)
