"""Pre-launch checks for the Hénon task-diversity sweep (src/henon.py).

  1. b = 0, tokens on [0, 1]: trajectories, tokens, training datasets and
     evaluation RMS are bit-identical to the logistic pipeline for the same seeds.
  2. Dynamics at b = 0.3 (and the first two thresholds at general b).
  3. Conjugacy: the standard Hénon map at (a, b) = (1.4, 0.3), mapped through
     x = (r/a)(z - 1/2), matches the z-form at r = henon_r(1.4, 0.3).
  4. Escape scan: a dense (r, b) grid over both task regions, thousands of
     initial conditions per point, traj_len steps; nothing may diverge or leave
     the tokenizer interval. Upper edges are lowered in 0.01 steps until clean.
  5. Bifurcation diagrams at b = 0, 0.15, 0.3.

Exits non-zero if a check fails. Writes figures_henon/checks_report.txt and
figures_henon/bifurcation.{png,pdf}. Run from the repo root with a GPU if one
is available (the escape scan uses it).
"""
import sys
import numpy as np

from src.maps import iterate_map, tokenize_trajectory
from src.henon import (henon_a, henon_r, r_upper, iterate_henon, draw_initial,
                       tokenize_interval, eval_grid, HenonWindowDataset,
                       evaluate_tasks, TOKEN_LO, TOKEN_HI)

LINES, FAILED = [], []


def log(msg=""):
    print(msg, flush=True)
    LINES.append(msg)


def check(name, ok, detail=""):
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


# ---------------------------------------------------------------------------
# 1. b = 0 reproduces the logistic pipeline exactly
# ---------------------------------------------------------------------------

def identity_checks():
    import torch
    from src.dataset import DiscreteMapDataset
    from src.evaluation import evaluate_per_r
    from src.model import DiscreteTrajectoryTransformer
    log("1. b = 0, tokenizer [0, 1] against the logistic generator")
    for seed in (0, 1, 2, 3):
        rs = np.repeat(np.sort(np.random.default_rng(100 + seed).uniform(0.5, 4.0, 40)), 3)
        # raw trajectories and tokens, drawn the way DiscreteMapDataset draws them
        x0 = np.random.default_rng(seed).uniform(0.05, 0.95, size=len(rs))
        logi = np.stack([iterate_map(x, r, 150) for x, r in zip(x0, rs)])
        z0, z1 = draw_initial(np.random.default_rng(seed), len(rs), "logistic", r=rs, b=0.0)
        hen = iterate_henon(z0, z1, rs, 0.0, 150)
        same_tok = all(np.array_equal(tokenize_trajectory(logi, n),
                                      tokenize_interval(hen, n, 0.0, 1.0))
                       for n in (16, 64, 256))
        check(f"seed {seed}: {len(rs)} trajectories bit-identical, tokens identical at 16/64/256 bins",
              np.array_equal(logi, hen) and same_tok)
        for n in (16, 64, 256):
            a = DiscreteMapDataset(r_values=rs, context_len=50, traj_len=150, n_bins=64,
                                   seed=seed, n_bins_in=n, output_mode="scalar")
            b = HenonWindowDataset(rs, np.zeros_like(rs), context_len=50, traj_len=150,
                                   n_bins_in=n, lo=0.0, hi=1.0, seed=seed, ic_mode="logistic")
            ok = (torch.equal(a.contexts, b.contexts) and torch.equal(a.targets, b.targets)
                  and torch.equal(a.r_labels, b.r_labels))
            if not ok or n == 64:
                check(f"seed {seed}, {n} bins: training dataset identical "
                      f"({len(a)} windows: contexts, targets, labels)", ok)
    # evaluation: same model, same grid, same seed -> same per-r RMS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for n in (16, 64, 256):
        torch.manual_seed(0)
        model = DiscreteTrajectoryTransformer(n_bins=64, context_len=50, n_bins_in=n,
                                              n_bins_out=64, output_mode="scalar").to(device)
        grid = np.linspace(0.5, 4.0, 60)
        _, _, rms_l = evaluate_per_r(model, grid, device, context_len=50, n_bins=64,
                                     n_eval_per_r=30, traj_len=150, seed=7, return_rms=True,
                                     input_mode="bins", n_bins_in=n, n_bins_out=64,
                                     output_mode="scalar")
        rms_h = evaluate_tasks(model, grid, np.zeros_like(grid), device, context_len=50,
                               traj_len=150, n_bins_in=n, lo=0.0, hi=1.0,
                               n_eval_per_task=30, seed=7, ic_mode="logistic")
        check(f"{n} bins: evaluation RMS identical on a 60-point r grid",
              np.array_equal(rms_l, rms_h), f"max |diff| {np.max(np.abs(rms_l - rms_h)):.1e}")


# ---------------------------------------------------------------------------
# 2. Dynamics
# ---------------------------------------------------------------------------

def run(r, b, n, z0=0.37, z1=0.61):
    """Iterate many (r, b) at once from one generic initial pair; return the
    last 128 values of each orbit, shape (len(r), 128)."""
    r = np.asarray(r, dtype=float); b = np.broadcast_to(np.asarray(b, dtype=float), r.shape)
    zp, z = np.full(r.shape, z0), np.full(r.shape, z1)
    tail = np.empty(r.shape + (128,))
    for k in range(n):
        zp, z = z, r * z * (1.0 - z) + b * zp
        if k >= n - 128:
            tail[..., k - (n - 128)] = z
    return tail


def period(tail, tol=1e-7, ps=(1, 2, 4, 8, 16, 32)):
    out = np.zeros(tail.shape[0], dtype=int)
    for i, row in enumerate(tail):
        for p in ps:
            if np.max(np.abs(row[p:] - row[:-p])) < tol:
                out[i] = p
                break
    return out    # 0 = no period up to 32 (chaotic or very long)


def lyapunov(r, b, n=200_000, n_tr=20_000):
    r = np.asarray(r, dtype=float); b = np.broadcast_to(np.asarray(b, dtype=float), r.shape)
    zp, z = np.full(r.shape, 0.37), np.full(r.shape, 0.61)
    for _ in range(n_tr):
        zp, z = z, r * z * (1.0 - z) + b * zp
    v1, v2 = np.ones(r.shape), np.zeros(r.shape)       # tangent vector (dz, dz_prev)
    acc = np.zeros(r.shape)
    for k in range(n):
        j11 = r * (1.0 - 2.0 * z)
        v1, v2 = j11 * v1 + b * v2, v1
        zp, z = z, r * z * (1.0 - z) + b * zp
        if k % 8 == 7:
            nrm = np.hypot(v1, v2); acc += np.log(nrm); v1 /= nrm; v2 /= nrm
    return acc / n


def dynamics_checks():
    log("\n2. Dynamics")
    b = 0.3
    # origin: eigenvalues of [[r, b], [1, 0]] are (r +- sqrt(r^2 + 4b)) / 2
    r = np.array([0.60, 0.65, 0.69, 0.71, 0.75, 0.80])
    lam = (r + np.sqrt(r ** 2 + 4 * b)) / 2
    tail = run(r, b, 100_000)
    zstar = 1 - 0.7 / r
    to0 = np.abs(tail[:, -1]) < 1e-12
    check("b=0.3: origin stable for r < 0.7, unstable above (eigenvalue and simulation)",
          np.array_equal(lam < 1, r < 0.7) and np.array_equal(to0, r < 0.7),
          "final |z| at r=" + ", ".join(f"{ri}: {abs(t):.1e}" for ri, t in zip(r, tail[:, -1])))
    r = np.linspace(0.705, 2.095, 140)
    tail = run(r, b, 100_000)
    err = np.max(np.abs(tail - (1 - 0.7 / r)[:, None]), axis=1)
    check("b=0.3: for 0.7 < r < 2.1 orbits converge to z* = 1 - 0.7/r",
          np.all(err < 1e-9), f"max deviation over 140 r values {err.max():.1e}")
    r = np.array([2.08, 2.09, 2.095, 2.105, 2.11, 2.12])
    pr = period(run(r, b, 200_000))
    check("b=0.3: first period doubling at r = 2.1",
          list(pr) == [1, 1, 1, 2, 2, 2], f"periods at {list(r)}: {list(pr)}")
    r = np.arange(2.700, 2.770, 0.0005)
    pr = period(run(r, b, 400_000))
    first4 = r[np.argmax(pr == 4)] if (pr == 4).any() else np.nan
    check("b=0.3: period 4 begins near r = 2.735",
          abs(first4 - 2.735) < 0.003 and np.all(pr[r < first4] == 2),
          f"last period-2 r {r[pr == 2].max():.4f}, first period-4 r {first4:.4f}")
    r = np.arange(2.840, 2.900, 0.0005)
    lam = lyapunov(r, b)
    pos = r[lam > 1e-3]
    first = pos.min() if len(pos) else np.nan
    check("b=0.3: largest Lyapunov exponent first positive near r = 2.87",
          abs(first - 2.87) < 0.01,
          f"first r with lambda > 1e-3: {first:.4f}; lambda there {lam[r == first][0]:.4f}; "
          f"max lambda for r < 2.86: {lam[r < 2.86].max():.4f}")
    # general b: thresholds 1 - b and 3(1 - b)
    for bb in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
        r1, r2 = 1 - bb, 3 * (1 - bb)
        t = run(np.array([r1 - 0.01, r1 + 0.01]), bb, 100_000)
        ok1 = abs(t[0, -1]) < 1e-12 and abs(t[1, -1] - (1 - (1 - bb) / (r1 + 0.01))) < 1e-9
        p = period(run(np.array([r2 - 0.01, r2 + 0.01]), bb, 200_000))
        check(f"b={bb:.2f}: origin loses stability at r = 1-b = {r1:.2f}; "
              f"period doubling at r = 3(1-b) = {r2:.2f}", ok1 and list(p) == [1, 2],
              f"periods either side of 3(1-b): {list(p)}")


# ---------------------------------------------------------------------------
# 3. Conjugacy to the standard Hénon map
# ---------------------------------------------------------------------------

def conjugacy_check():
    log("\n3. Conjugacy at (a, b) = (1.4, 0.3)")
    a, b = 1.4, 0.3
    r = henon_r(a, b)
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(20):
        z0, z1 = rng.uniform(0.05, 0.95, 2)
        z = iterate_henon(z0, z1, r, b, 20)
        x = np.empty(21); x[0], x[1] = (r / a) * (z0 - 0.5), (r / a) * (z1 - 0.5)
        for k in range(1, 20):
            x[k + 1] = 1 - a * x[k] ** 2 + b * x[k - 1]
        worst = max(worst, np.max(np.abs(x - (r / a) * (z - 0.5))))
    check(f"r = henon_r(1.4, 0.3) = {r:.6f}, a(r) = {henon_a(r, b):.15f}; "
          "z-form matches the standard map over 20 steps",
          worst < 1e-9 and abs(r - 3.168) < 5e-4,
          f"max |x - (r/a)(z - 1/2)| over 20 initial pairs: {worst:.1e}")


# ---------------------------------------------------------------------------
# 4. Escape scan
# ---------------------------------------------------------------------------

def scan(r_pts, b_pts, n_ic, n_steps=150, lo=TOKEN_LO, hi=TOKEN_HI, chunk=8_000_000):
    """Fraction escaping, per (r, b) point, plus the global min / max of z."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r_pts = np.asarray(r_pts, dtype=float); b_pts = np.asarray(b_pts, dtype=float)
    gen = torch.Generator(device=dev).manual_seed(0)
    bad = np.zeros(len(r_pts), dtype=np.int64)
    zmin, zmax = np.inf, -np.inf
    per = max(1, chunk // n_ic)
    for s in range(0, len(r_pts), per):
        r = torch.tensor(r_pts[s:s + per], dtype=torch.float64, device=dev)[:, None]
        b = torch.tensor(b_pts[s:s + per], dtype=torch.float64, device=dev)[:, None]
        shape = (len(r), n_ic)
        zp = torch.rand(shape, generator=gen, dtype=torch.float64, device=dev) * 0.9 + 0.05
        z = torch.rand(shape, generator=gen, dtype=torch.float64, device=dev) * 0.9 + 0.05
        ok = torch.ones(shape, dtype=torch.bool, device=dev)
        lo_t, hi_t = torch.minimum(zp, z).min(), torch.maximum(zp, z).max()
        for _ in range(n_steps - 1):
            zp, z = z, r * z * (1.0 - z) + b * zp
            ok &= torch.isfinite(z) & (z >= lo) & (z <= hi)
            zf = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
            lo_t, hi_t = torch.minimum(lo_t, zf.min()), torch.maximum(hi_t, zf.max())
        bad[s:s + per] = (~ok).sum(1).cpu().numpy()
        zmin, zmax = min(zmin, lo_t.item()), max(zmax, hi_t.item())
    return bad, zmin, zmax


def escape_checks(n_ic=4000):
    log(f"\n4. Escape scan: {n_ic} initial pairs per point, 150 steps, interval "
        f"[{TOKEN_LO}, {TOKEN_HI}]")
    # A: b = 0.3, r from 0.5 to the cap; lower the cap until nothing escapes
    cap = 3.15
    while True:
        r = np.unique(np.concatenate([np.arange(0.5, cap, 0.001), [cap],
                                      eval_grid("A", r_hi=cap)[0]]))
        bad, zmin, zmax = scan(r, np.full(len(r), 0.3), n_ic)
        if not bad.any():
            break
        log(f"  A: {bad.sum()} escapes at cap {cap:.2f}, first at r = {r[bad > 0].min():.4f}; "
            "lowering the cap by 0.01")
        cap = round(cap - 0.01, 2)
    check(f"A (b = 0.3): no escapes on {len(r)} r values in [0.5, {cap:.2f}]", True,
          f"z range seen [{zmin:.4f}, {zmax:.4f}]")
    # B: joint region, sloped upper edge r = intercept - 2.7 b
    icpt = 3.95
    while True:
        rs, bs = [], []
        for bb in np.unique(np.concatenate([np.linspace(0, 0.3, 61), np.linspace(0, 0.3, 10)])):
            top = float(r_upper(bb, icpt))
            rr = np.concatenate([np.arange(0.5, top, 0.001), [top]])
            rs.append(rr); bs.append(np.full(len(rr), bb))
        gr, gb, _ = eval_grid("B", intercept=icpt)
        r, b = np.concatenate(rs + [gr]), np.concatenate(bs + [gb])
        bad, zmin, zmax = scan(r, b, n_ic)
        if not bad.any():
            break
        i = np.argmax(bad > 0)
        log(f"  B: {bad.sum()} escapes at intercept {icpt:.2f}, e.g. (r, b) = "
            f"({r[i]:.4f}, {b[i]:.4f}); lowering the intercept by 0.01")
        icpt = round(icpt - 0.01, 2)
    check(f"B: no escapes on {len(r)} (r, b) points, b in [0, 0.3], "
          f"r up to {icpt:.2f} - 2.7 b", True, f"z range seen [{zmin:.4f}, {zmax:.4f}]")
    return cap, icpt


# ---------------------------------------------------------------------------
# 5. Bifurcation diagrams
# ---------------------------------------------------------------------------

def bifurcation_figure(cap, icpt, out="figures_henon/bifurcation"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for ax, b in zip(axes, (0.0, 0.15, 0.3)):
        top = max(float(r_upper(b, icpt)), cap if b == 0.3 else 0)
        r = np.linspace(0.5, top, 2400)
        rng = np.random.default_rng(1)
        for _ in range(3):
            z0, z1 = rng.uniform(0.05, 0.95, 2)
            tail = run(r, b, 1200, z0, z1)[:, -100:]
            ax.plot(np.repeat(r, tail.shape[1]), tail.ravel(), ",", color="k", alpha=0.35)
        for x, lab in ((1 - b, "1-b"), (3 * (1 - b), "3(1-b)")):
            ax.axvline(x, color="tab:blue", lw=0.8, ls="--")
            ax.text(x, 1.12, lab, color="tab:blue", ha="center", fontsize=10)
        ax.axvline(float(r_upper(b, icpt)), color="tab:red", lw=1.0,
                   label=f"B edge r = {icpt:.2f} - 2.7b")
        if b == 0.3:
            ax.axvline(cap, color="tab:orange", lw=1.0, ls=":", label=f"A cap r = {cap:.2f}")
        for y in (TOKEN_LO, TOKEN_HI):
            ax.axhline(y, color="0.5", lw=0.8, ls=":")
        ax.set_title(f"b = {b:g}")
        ax.set_xlabel("r")
        ax.set_xlim(0.5, top + 0.02)
        ax.legend(loc="lower left", fontsize=9, frameon=False)
    axes[0].set_ylabel("z (last 100 of 1200 steps, 3 initial pairs)")
    axes[0].set_ylim(TOKEN_LO - 0.03, TOKEN_HI + 0.06)
    fig.suptitle(r"$z_{n+1} = r z_n (1 - z_n) + b z_{n-1}$; dotted lines: tokenizer interval "
                 f"[{TOKEN_LO}, {TOKEN_HI}]", y=1.03)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=170, bbox_inches="tight")
    log(f"\n5. Bifurcation diagrams written to {out}.png/.pdf")


if __name__ == "__main__":
    identity_checks()
    dynamics_checks()
    conjugacy_check()
    cap, icpt = escape_checks()
    bifurcation_figure(cap, icpt)
    log(f"\nUpper edges: A cap r = {cap:.2f}; B intercept {icpt:.2f} (edge r = {icpt:.2f} - 2.7 b)")
    log("ALL CHECKS PASSED" if not FAILED else f"FAILED: {FAILED}")
    open("figures_henon/checks_report.txt", "w").write("\n".join(LINES) + "\n")
    sys.exit(1 if FAILED else 0)
