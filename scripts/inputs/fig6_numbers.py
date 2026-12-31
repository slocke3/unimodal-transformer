"""Numbers behind fig6_repro. Usage: fig6_numbers.py <npz>"""
import re, sys, numpy as np
D = np.load(sys.argv[1]); g = D["grid"].astype(float); ARMS = ("tok64", "val64", "cont")
R = {a: {tuple(np.round(D[k[:-3] + "|win"], 6)): D[k] for k in D.files if re.match(a + r"_win_.*\|ce$", k)} for a in ARMS}
com = sorted(set.intersection(*[set(R[a]) for a in ARMS])); print({a: len(R[a]) for a in ARMS}, "common", len(com))
def edge(w): r = 3 + w; low = (r + 1 - np.sqrt((r - 3) * (r + 1))) / (2 * r); return 1 / (1 - low)
print("\nA. windows starting at 3 (paper's cyan box, r_min to 3): share of grid r with CE<0.1, median CE")
for q in [q for q in com if abs(q[0] - 3) < .001]:
    w = q[1] - q[0]; m = (g >= edge(w)) & (g < 3)
    print(f"  width {w:.3f} box {edge(w):.2f}-3 n={m.sum():3d} ", "  ".join(f"{a} {np.mean(R[a][q][m] < .1):5.0%} ({np.median(R[a][q][m]):.2f})" for a in ARMS))
print("\nB. all windows starting >=3: fixed points r in [1.05,3): share with CE<0.1, by width")
for w in (1, .5, .25, .125):
    qs = [q for q in com if q[0] > 2.999 and abs(q[1] - q[0] - w) < 1e-3]; m = (g >= 1.05) & (g < 3)
    print(f"  width {w:5} ({len(qs)} windows)", "  ".join(f"{a} {np.mean([np.mean(R[a][q][m] < .1) for q in qs]):5.1%}" for a in ARMS))
print("\nC. reach past each window edge: r-distance with CE<0.1 continuously (median over windows)")
def reach(c, q, s):
    i = np.where(g > q[1])[0] if s > 0 else np.where(g < q[0])[0][::-1]; n = 0
    for j in i:
        if c[j] >= .1: break
        n += 1
    return n * (g[1] - g[0])
for nm, f, s in (("up, windows ending in 1.5-3.5", lambda q: 1.5 <= q[1] <= 3.5, 1), ("down, windows starting in 1.5-3", lambda q: 1.5 <= q[0] < 2.999, -1), ("down, starting >=3", lambda q: q[0] > 2.999, -1)):
    print(f"  {nm:34s}", "  ".join(f"{a} {np.median([reach(R[a][q], q, s) for q in com if f(q)]):.3f}" for a in ARMS))
print("\nD. r<1 (all orbits die to 0): share CE<0.1 for windows starting >=1:", {a: f"{np.mean([np.mean(R[a][q][g < .98] < .1) for q in com if q[0] > .999]):.1%}" for a in ARMS})
print("\nE. stripes inside windows (r<3, CE>0.1): r and 64*x* where x*=1-1/r (integer = on a bin edge)")
for a in ARMS:
    s = sorted({(round(r, 3), round(64 * (1 - 1 / r), 2)) for q in com for r, c in zip(g, R[a][q]) if q[0] <= r <= q[1] and 1.05 < r < 2.95 and c > .1}); al = np.array([abs(x - round(x)) for _, x in s]); print(f"  {a}: {len(s)} r values, median distance to edge {np.median(al) if len(al) else np.nan:.3f} bins", s[:14])
al = 64 * (1 - 1 / g[(g > 1.05) & (g < 2.95)]); print("  all grid r: median distance", round(float(np.median(abs(al - np.round(al)))), 3))
print("\nF. CE inside window: median / 95th pct, r<3 and r>3.57:", {a: [f"{np.percentile(np.concatenate([R[a][q][(g >= q[0]) & (g <= q[1]) & t] for q in com]), p):.3f}" for t in (g < 3, g > 3.57) for p in (50, 95)] for a in ARMS})
