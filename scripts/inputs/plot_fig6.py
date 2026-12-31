"""Paper Fig 6 (cross-entropy, 64 output bins) for three inputs. Usage: plot_fig6.py <npz> <out.png>"""
import re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
D = np.load(sys.argv[1]); g = D["grid"].astype(float); W = (1, .5, .25, .125)
ARMS = (("tok64", "Learned vector per bin\n(paper Fig. 6)"), ("val64", "Bin centre as a number"), ("cont", "Exact x"))
runs = {a: sorted((tuple(np.round(D[k[:-3] + "|win"], 6)), k) for k in D.files if re.match(a + r"_win_.*\|ce$", k)) for a, _ in ARMS}
allw = sorted({w for a in runs for w, _ in runs[a]}); vmax = np.percentile(np.concatenate([np.log10(1 + D[k]) for a in runs for _, k in runs[a]]), 99.5)
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 15}); f, ax = plt.subplots(3, 4, figsize=(19, 11.5), layout="constrained")
cm = plt.get_cmap("magma").copy(); cm.set_bad("#bbbbbb"); e = (g[1] - g[0]) / 2
for i, (a, lab) in enumerate(ARMS):
    have = dict(runs[a])
    for j, w in enumerate(W):
        wins = [q for q in allw if abs(q[1] - q[0] - w) < 1e-3]; M = np.array([np.log10(1 + D[have[q]]) if q in have else np.full(len(g), np.nan) for q in wins]); z = ax[i, j]
        im = z.imshow(M, aspect="auto", extent=[g[0] - e, g[-1] + e, len(wins), 0], cmap=cm, vmin=0, vmax=vmax, interpolation="nearest")
        for n, q in enumerate(wins): z.add_patch(Rectangle((q[0], n), q[1] - q[0], 1, fill=False, ec="white", lw=1.3))
        z.set_yticks([.5, len(wins) - .5], [f"{wins[0][0]:g}", f"{wins[-1][0]:.3g}"]); z.set_xlim(.5, 4)
        if i == 0: z.set_title(f"width {w:g}: {len(wins)} training windows")
        if i == 2: z.set_xlabel("evaluation r")
        if j == 0: z.set_ylabel(lab + "\n\nwindow start")
f.colorbar(im, ax=ax, label="log10(1 + cross-entropy); white boxes are training ranges", shrink=.8, pad=.01)
f.savefig(sys.argv[2], dpi=170)
P = lambda a, q, s: D[dict(runs[a])[q]][s]
print("median CE  arm | inside | outside | outside: share of cells with CE<0.1 | <1"); common = [q for q in allw if all(q in dict(runs[a]) for a, _ in ARMS)]; print(len(common), "windows present in all three")
for a, _ in ARMS:
    I = np.concatenate([P(a, q, (g >= q[0]) & (g <= q[1])) for q in common]); O = np.concatenate([P(a, q, (g < q[0]) | (g > q[1])) for q in common]); print(f"  {a:6s} {np.median(I):.3f} | {np.median(O):.2f} | {np.mean(O < .1):.1%} | {np.mean(O < 1):.1%}")
    for nm, tr in (("windows below 3", lambda q: q[1] <= 3.001), ("windows reaching above 3.57", lambda q: q[1] > 3.57)):
        for tn, tt in (("to fixed-point r 1-3", (g > 1) & (g < 3)), ("to r>3.57", g > 3.57)):
            c = [P(a, q, tt & ((g < q[0]) | (g > q[1]))) for q in common if tr(q)]; c = np.concatenate(c); print(f"         {nm} {tn}: median {np.median(c):.2f}, CE<0.1 {np.mean(c < .1):.1%}")
