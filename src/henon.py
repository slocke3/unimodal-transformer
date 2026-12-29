"""The Hénon map in logistic coordinates, observed through one scalar.

    z[n+1] = r z[n] (1 - z[n]) + b z[n-1]

At b = 0 this is exactly the logistic map of src/maps.py. It is affinely
conjugate to the standard Hénon map x[n+1] = 1 - a x[n]^2 + b x[n-1] via

    a = r (r - 2(1 - b)) / 4,        x = (r / a) (z - 1/2),

so the classic (a, b) = (1.4, 0.3) is r = (1 - b) + sqrt((1 - b)^2 + 4a) ~ 3.168.
The next observation depends on the two previous ones, so a model has to read
at least two context tokens to predict; the state is hidden behind one
coordinate whenever b > 0.

Everything here is separate from the logistic pipeline, which is left
untouched: the tokenizer interval is a parameter rather than [0, 1], and a
trajectory that leaves it or diverges raises, naming its (r, b), instead of
being clipped into the edge bins.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

TOKEN_LO, TOKEN_HI = -0.1, 1.1      # tokenizer interval for both experiments
IC_LO, IC_HI = 0.05, 0.95           # z[0] and z[1] are drawn from Unif(IC_LO, IC_HI)
# Experiment A's upper r. Specified as 3.15; lowered to 3.14 because at b = 0.3
# a few initial pairs diverge at 3.145-3.15 (3 and 94 per 400,000), none at 3.14.
# Experiment B keeps intercept 3.95, whose edge at b = 0.3 is also 3.14.
A_R_HI = 3.14


# ---------------------------------------------------------------------------
# Map, conjugacy and task regions
# ---------------------------------------------------------------------------

def henon_a(r, b):
    """Standard-Hénon a for logistic-coordinate (r, b)."""
    return r * (r - 2.0 * (1.0 - b)) / 4.0


def henon_r(a, b):
    """Inverse of henon_a on the branch r > 1 - b."""
    return (1.0 - b) + np.sqrt((1.0 - b) ** 2 + 4.0 * a)


def r_upper(b, intercept=3.95, slope=2.7):
    """Upper r edge of the joint region at this b (experiment B)."""
    return intercept - slope * np.asarray(b, dtype=float)


def iterate_henon(z0, z1, r, b, n_steps):
    """Trajectories z[0..n_steps] of the z-form map, vectorised over the leading
    shape of the broadcast inputs. Returns float64 of shape (..., n_steps + 1).

    The update is written r * z * (1 - z) + b * z_prev, so at b = 0 it performs
    the same floating-point operations as src.maps.iterate_map, plus an exact
    + 0.0: with z[1] on the logistic orbit the two agree bit for bit."""
    z0, z1, r, b = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64)
                                         for v in (z0, z1, r, b)))
    Z = np.empty(z0.shape + (n_steps + 1,), dtype=np.float64)
    Z[..., 0] = z0
    if n_steps >= 1:
        Z[..., 1] = z1
    with np.errstate(over="ignore", invalid="ignore"):   # divergence is checked after
        for k in range(1, n_steps):
            Z[..., k + 1] = r * Z[..., k] * (1.0 - Z[..., k]) + b * Z[..., k - 1]
    return Z


def draw_initial(rng, n, ic_mode="pair", r=None, b=None):
    """Initial pairs (z[0], z[1]).

    "pair"      both drawn independently from Unif(IC_LO, IC_HI): the experiments.
    "logistic"  z[0] drawn as the logistic generator draws x[0], and z[1] its
                logistic image. Defined only at b = 0, where it makes the whole
                trajectory a logistic orbit; it exists to check this code path
                against src.dataset / src.evaluation, not to train on."""
    z0 = rng.uniform(IC_LO, IC_HI, size=n)
    if ic_mode == "pair":
        return z0, rng.uniform(IC_LO, IC_HI, size=n)
    if ic_mode == "logistic":
        if b is not None and np.any(np.asarray(b) != 0):
            raise ValueError("ic_mode='logistic' is only defined at b = 0")
        r = np.broadcast_to(np.asarray(r, dtype=np.float64), z0.shape)
        return z0, r * z0 * (1.0 - z0)
    raise ValueError(f"unknown ic_mode {ic_mode!r}")


def check_trajectories(Z, r, b, lo=TOKEN_LO, hi=TOKEN_HI):
    """Raise, naming the offending (r, b), if any trajectory diverges or leaves
    [lo, hi]. Never clips."""
    Z = np.asarray(Z)
    good = np.isfinite(Z) & (Z >= lo) & (Z <= hi)       # NaN fails every test
    bad = ~good.all(axis=-1)
    if not bad.any():
        return
    r = np.broadcast_to(np.asarray(r, dtype=float), bad.shape)
    b = np.broadcast_to(np.asarray(b, dtype=float), bad.shape)
    idx = tuple(np.argwhere(bad)[0])
    row = Z[idx]
    k = int(np.argmin(good[idx]))
    what = ("diverged" if not np.isfinite(row[k]) else
            f"left the tokenizer interval [{lo}, {hi}]")
    pairs = sorted({(round(float(rr), 6), round(float(bb), 6))
                    for rr, bb in zip(r[bad], b[bad])})
    raise ValueError(
        f"Hénon trajectory at (r={float(r[idx]):.6f}, b={float(b[idx]):.6f}) {what} "
        f"at step {k}: z={row[k]!r}, initial (z0, z1)=({row[0]:.6f}, {row[1]:.6f}). "
        f"{int(bad.sum())} trajectories affected, at (r, b) = "
        f"{pairs[:10]}{' ...' if len(pairs) > 10 else ''}")


def tokenize_interval(z, n_bins, lo=TOKEN_LO, hi=TOKEN_HI):
    """Equal-width bins over the closed interval [lo, hi]. Values outside it
    raise rather than being clipped; z == hi falls in the top bin. With
    lo = 0, hi = 1 this computes floor(z * n_bins) exactly as
    src.maps.tokenize_trajectory does."""
    z = np.asarray(z)
    if not (np.isfinite(z).all() and (z >= lo).all() and (z <= hi).all()):
        raise ValueError(f"value outside the tokenizer interval [{lo}, {hi}] "
                         f"(min {np.nanmin(z)!r}, max {np.nanmax(z)!r})")
    tokens = np.floor((z - lo) * (n_bins / (hi - lo))).astype(np.int64)
    return np.minimum(tokens, n_bins - 1)


def task_windows(r, b, z0, z1, context_len, traj_len, n_bins_in,
                 lo=TOKEN_LO, hi=TOKEN_HI):
    """Sliding windows over one trajectory per (r, b, z0, z1) row.

    Mirrors the logistic generator: traj_len + 1 observations z[0..traj_len],
    windows t = 0 .. traj_len - context_len - 1 with context z[t : t+L] and
    target z[t+L], trajectory-major order. Tokenising the trajectory before
    windowing is identical to tokenising each window, since it is elementwise.

    Returns (context tokens int64 (n * W, L), raw float64 targets (n * W,),
    number of windows per trajectory W)."""
    Z = iterate_henon(z0, z1, r, b, traj_len)
    check_trajectories(Z, r, b, lo, hi)
    n_win = traj_len - context_len
    tok = tokenize_interval(Z, n_bins_in, lo, hi)
    win = np.lib.stride_tricks.sliding_window_view(tok, context_len, axis=-1)
    ctx = np.ascontiguousarray(win[:, :n_win]).reshape(-1, context_len)
    tgt = Z[:, context_len:context_len + n_win].reshape(-1)
    return ctx, tgt, n_win


def sample_tasks(experiment, m, rng, r_lo=0.5, r_hi=3.14, b_fixed=0.3,
                 b_lo=0.0, b_hi=0.3, intercept=3.95, slope=2.7):
    """m training tasks, sorted by r.

    A  b = b_fixed; r ~ Unif[r_lo, r_hi].
    B  (r, b) uniform over b in [b_lo, b_hi], r in [r_lo, intercept - slope b],
       by rejection from the bounding rectangle."""
    if experiment == "A":
        r = np.sort(rng.uniform(r_lo, r_hi, size=m))
        return r, np.full(m, float(b_fixed))
    if experiment != "B":
        raise ValueError(f"unknown experiment {experiment!r}")
    r_top = float(r_upper(b_lo, intercept, slope))
    rs, bs, n = [], [], 0
    while n < m:
        r = rng.uniform(r_lo, r_top, size=2 * m)
        b = rng.uniform(b_lo, b_hi, size=2 * m)
        keep = r <= r_upper(b, intercept, slope)
        rs.append(r[keep]); bs.append(b[keep]); n += int(keep.sum())
    r, b = np.concatenate(rs)[:m], np.concatenate(bs)[:m]
    order = np.argsort(r, kind="stable")
    return r[order], b[order]


def eval_grid(experiment, r_lo=0.5, r_hi=3.14, b_fixed=0.3, n_r=300,
              b_lo=0.0, b_hi=0.3, n_b=10, n_r_per_b=30, intercept=3.95, slope=2.7):
    """New-task grid, flattened b-major, and its (n_b, n_r) shape.

    A  n_r evenly spaced r in [r_lo, r_hi] at b = b_fixed.
    B  n_b evenly spaced b in [b_lo, b_hi]; for each, n_r_per_b evenly spaced r
       in [r_lo, intercept - slope b]."""
    if experiment == "A":
        r = np.linspace(r_lo, r_hi, n_r)
        return r, np.full(n_r, float(b_fixed)), (1, n_r)
    b_vals = np.linspace(b_lo, b_hi, n_b)
    r = np.concatenate([np.linspace(r_lo, float(r_upper(bv, intercept, slope)),
                                    n_r_per_b) for bv in b_vals])
    return r, np.repeat(b_vals, n_r_per_b), (n_b, n_r_per_b)


# ---------------------------------------------------------------------------
# Training data and evaluation
# ---------------------------------------------------------------------------

class HenonWindowDataset(Dataset):
    """Tokenized Hénon windows, one trajectory per entry of (r_values, b_values),
    in the (context, target, label) format of src.dataset.DiscreteMapDataset
    with output_mode="scalar": int64 context tokens, raw float32 next value."""

    def __init__(self, r_values, b_values, context_len=50, traj_len=150,
                 n_bins_in=64, lo=TOKEN_LO, hi=TOKEN_HI, seed=0, ic_mode="pair"):
        super().__init__()
        r = np.asarray(r_values, dtype=np.float64)
        b = np.asarray(b_values, dtype=np.float64)
        rng = np.random.default_rng(seed)
        z0, z1 = draw_initial(rng, len(r), ic_mode, r=r, b=b)
        ctx, tgt, n_win = task_windows(r, b, z0, z1, context_len, traj_len,
                                       n_bins_in, lo, hi)
        self.contexts = torch.from_numpy(ctx)
        self.targets = torch.tensor(tgt, dtype=torch.float32)
        self.r_labels = torch.tensor(np.repeat(r, n_win), dtype=torch.float32)
        self.b_labels = torch.tensor(np.repeat(b, n_win), dtype=torch.float32)

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, idx):
        return self.contexts[idx], self.targets[idx], self.r_labels[idx]


def task_eval_data(r, b, rng, n_traj, context_len, traj_len, n_bins_in,
                   lo=TOKEN_LO, hi=TOKEN_HI, ic_mode="pair"):
    """Windows for one evaluation task, drawn as evaluate_per_r draws them."""
    z0, z1 = draw_initial(rng, n_traj, ic_mode, r=r, b=b)
    return task_windows(np.full(n_traj, r), np.full(n_traj, b), z0, z1,
                        context_len, traj_len, n_bins_in, lo, hi)[:2]


def validate_eval_tasks(r, b, seed, n_traj, context_len, traj_len, n_bins_in,
                        lo=TOKEN_LO, hi=TOKEN_HI):
    """Generate (and discard) every evaluation trajectory, so an escape on an
    evaluation grid fails the job before training rather than after."""
    rng = np.random.default_rng(seed)
    for ri, bi in zip(r, b):
        task_eval_data(ri, bi, rng, n_traj, context_len, traj_len, n_bins_in, lo, hi)


@torch.no_grad()
def evaluate_tasks(model, r, b, device, context_len, traj_len, n_bins_in,
                   lo=TOKEN_LO, hi=TOKEN_HI, n_eval_per_task=30, seed=99,
                   ic_mode="pair"):
    """Per-task RMS of the scalar prediction against the exact next value,
    over n_eval_per_task fresh trajectories per task -- the square-loss half of
    src.evaluation.evaluate_per_r, with tasks that are (r, b) pairs."""
    model.eval()
    rng = np.random.default_rng(seed)
    rms = np.full(len(r), np.nan)
    for i, (ri, bi) in enumerate(zip(r, b)):
        ctx, tgt = task_eval_data(ri, bi, rng, n_eval_per_task, context_len,
                                  traj_len, n_bins_in, lo, hi, ic_mode)
        pred = model(torch.tensor(ctx, dtype=torch.long).to(device))
        truth = torch.tensor(tgt, dtype=torch.float32).to(device)
        rms[i] = torch.sqrt(((pred - truth) ** 2).mean()).item()
    return rms
