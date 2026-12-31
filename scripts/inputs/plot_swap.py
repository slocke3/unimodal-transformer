"""Embedding swap: same bins, fed as a learned vector per bin (tokens) or as the bin's centre (values).
Usage: plot_swap.py <npz> <out.png>. New-map means leave out the grid point r = 4, as in the other curves."""
import sys, re, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = np.load(sys.argv[1]); g = D["grid"].astype(float); keep = g < 4 - 1e-9
runs = collections.defaultdict(dict)                       # arm -> (m, s) -> name
for k in D.files:
    q = re.match(r"(\w+)_m(\d+)_s(\d)\|new$", k)
    if q and int(q[2]) >= 100: runs[q[1]][int(q[2]), int(q[3])] = k[:-4]
def curve(arm, what, seeds):
    ms = sorted({m for m, s in runs[arm]}); out = []
    for m in ms:
        v = [np.mean(D[runs[arm][m, s] + "|" + what][keep if what == "new" else slice(None)].astype(float)) for s in seeds if (m, s) in runs[arm]]
        out.append(v)
    ok = [i for i, v in enumerate(out) if v]
    return [ms[i] for i in ok], [out[i] for i in ok]
def mstar(ms, c):                                          # same rule as the other figures
    pl = np.mean(c[-2:])
    if c[0] / pl < 2 or c[-2] / c[-1] > 1.5: return None
    h = np.sqrt(c[0] * pl)
    for i in range(len(c) - 1):
        if c[i] >= h >= c[i + 1]: return ms[i] * (ms[i + 1] / ms[i]) ** (np.log(c[i] / h) / np.log(c[i] / c[i + 1]))
def cover(name, N):                                        # new fixed-point maps: did a training map settle on their token?
    t = D[name + "|tr"].astype(float); t = t[(t > 1) & (t < 3)]; T = set(((1 - 1 / t) * N).astype(int))
    fp = (g > 1.05) & (g < 2.95); return fp, np.array([int((1 - 1 / r) * N) not in T if r > 1 else False for r in g])
C = {"tok": "#d1495b", "val": "#2a78d6", "cont": "#6b6b6b"}
L = {"tok": "learned vector per bin", "val": "bin's value as a number", "cont": "exact x (no bins)"}
S = (0, 1, 2)
plt.rcParams.update({"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18, "axes.spines.top": False, "axes.spines.right": False})
f, ax = plt.subplots(1, 2, figsize=(16, 6.8), sharey=True, layout="constrained")
for z, N in zip(ax, (64, 256)):
    for arm in ("cont", f"tok{N}", f"val{N}"):
        if not runs[arm]: continue
        c = C[arm.rstrip("0123456789")]; ms, y = curve(arm, "new", S); med = [np.median(v) for v in y]
        z.fill_between(ms, [min(v) for v in y], [max(v) for v in y], color=c, alpha=.18, lw=0)
        z.plot(ms, med, "-o", color=c, lw=2.6, ms=8)
        m2, y2 = curve(arm, "seen", S); z.plot(m2, [np.median(v) for v in y2], "--", color=c, lw=1.7, alpha=.8)
        x = mstar(ms, med) if len(ms) > 3 else None
        print(f"{N} bins {arm:7s} seeds/pt {[len(v) for v in y]} new/seen at each m:", " ".join(f"{m}:{a:.1e}/{np.median(b):.1e}" for m, a, b in zip(ms, med, y2)), "| m*", x and round(x))
    z.set(xscale="log", yscale="log", xlabel="number of training maps m", title=f"{N} input bins"); z.grid(alpha=.2, lw=.6)
ax[0].set_ylabel("mean squared error")
f.legend([plt.Line2D([], [], color=C[k], lw=2.6, marker="o", ms=8) for k in C] + [plt.Line2D([], [], color=".3", lw=2.6), plt.Line2D([], [], color=".3", lw=1.7, ls="--")],
         [L[k] for k in C] + ["new maps (band: seed range)", "training maps"], loc="outside lower center", ncols=3, frameon=False)
f.savefig(sys.argv[2], dpi=200)
print("\nnew fixed-point maps with error > 1e-3, and median error: token missed vs covered in training (seeds 0-2)")
for N in (64, 256):
    for arm in ("tok", "val"):
        for m in (100, 250, 500):
            mi, co = [], []
            for s in S:
                n = runs[f"{arm}{N}"].get((m, s))
                if n: fp, un = cover(n, N); e = D[n + "|new"].astype(float); mi += list(e[fp & un]); co += list(e[fp & ~un])
            if mi: print(f"  {N:3d} {arm} m={m}: missed {sum(np.array(mi) > 1e-3)}/{len(mi)} median {np.median(mi):.1e} | covered {sum(np.array(co) > 1e-3)}/{len(co)} median {np.median(co):.1e}")
