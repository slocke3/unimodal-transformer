"""What models trained on windows starting at r=3 predict below r=3. Usage: plot_fig6_box.py <probe npz> <out.png>"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = np.load(sys.argv[1]); r = D["r"]; g = np.unique(r); y = D["y"]; late = np.arange(len(r)) >= 2 * len(r) // 6   # contexts starting at step 20 or later
E = lambda w: 1 / (1 - ((4 + w) - np.sqrt(w * (4 + w))) / (2 * (3 + w)))
A = (("tok64", "Learned vector per bin (paper)", "#eb6834", "o"), ("val64", "Bin centre as a number", "#1baf7a", "s"), ("cont", "Exact x", "#2a78d6", "^"))
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15}); f, ax = plt.subplots(1, 4, figsize=(20, 6.2), sharey=True, layout="constrained")
for z, w in zip(ax, ("0.125", "0.25", "0.5", "1")):
    fw = float(w); q = g[(g > 1.45) & (g < 3.03)]; z.axvspan(3, 3.1, color="#dddddd", lw=0); z.plot(q, 1 - 1 / q, color="k", lw=2.5, label="Truth (fixed point 1 − 1/r)", zorder=5)
    for a, lab, c, mk in A:
        p = (D[f"{a}_{w}"] + .5) / 64; md = np.array([np.median(p[late & (r == v)]) for v in q]); z.plot(q, md, mk, color=c, ms=6, mec="white", mew=.5, label=lab, zorder=6 if a == "tok64" else 4)
        b = late & (r >= E(fw)) & (r < 2.98); print(w, a, f"right bin in [{E(fw):.2f}, 2.98): {np.mean(D[f'{a}_{w}'][b] == D['ybin'][b]):.2f}; median prediction {np.median(p[b]):.3f}, 10-90% {np.percentile(p[b],10):.3f}-{np.percentile(p[b],90):.3f}")
    z.axvline(E(fw), color="#777777", ls="--", lw=1.5); z.set_xlim(1.45, 3.1); z.set_ylim(.25, .9); z.set_title(f"trained on r = 3 to {3+fw:g}"); z.set_xlabel("evaluation r"); z.grid(alpha=.25); z.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("predicted next x (median)"); H, L = ax[0].get_legend_handles_labels(); H += [plt.Line2D([], [], color="#777777", ls="--", lw=1.5), plt.Rectangle((0, 0), 1, 1, color="#dddddd")]; L += ["Paper's predicted reach", "Training range"]
f.legend(H, L, loc="outside upper center", ncol=6, frameon=False); f.savefig(sys.argv[2], dpi=170)
