import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy import stats

from .maps import (
    iterate_map, iterate_family_obs, iterate_general, tokenize_trajectory, detokenize,
    compute_lyapunov, compute_lyapunov_general, FAMILIES,
)


REGIME_COLORS = {
    "periodic":    "#2196F3",
    "bifurcation": "#FF9800",
    "chaotic":     "#F44336",
}


def classify_regime(lyapunov, tol=0.02):
    if lyapunov < -tol:
        return "periodic"
    elif abs(lyapunov) <= tol:
        return "bifurcation"
    return "chaotic"


@torch.no_grad()
def evaluate_per_r(model, r_grid, device, context_len, n_bins,
                   burn_in=0, n_eval_per_r=30, traj_len=150, seed=99,
                   return_histograms=False, input_mode="bins", n_bins_in=None,
                   n_bins_out=None, output_mode="bins", return_rms=False,
                   synonyms=1, input_noise=0.0, attend_last=None,
                   family="logistic"):
    """
    Compute mean cross-entropy and top-1 accuracy per r value.
    When return_histograms=True, also return token-exposure counts with shape
    (len(r_grid), n_bins_in). Context positions are counted each time they occur
    in a sliding input, and targets are counted once per example.

    input_mode / output_mode select the representation, and n_bins_in /
    n_bins_out default to n_bins so the original call sites are unchanged.
    With output_mode="scalar" there is no distribution over tokens, so CE and
    accuracy come back as NaN and the square loss goes in their place via
    return_rms.

    return_rms adds the implied-map RMS: the distance from the model's predicted
    E[x_{n+1}] to the true next state. Because the maps are deterministic that
    target is exact, and because the quantity is in map units rather than nats it
    is the one metric comparable across every input and output resolution --
    cross-entropy is bounded by log(n_bins_out) and so cannot be.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    n_in = n_bins if n_bins_in is None else n_bins_in
    n_out = n_bins if n_bins_out is None else n_bins_out
    criterion = nn.CrossEntropyLoss(reduction="mean")
    window_size = context_len + 1
    ce_per_r  = np.full(len(r_grid), np.nan)
    acc_per_r = np.full(len(r_grid), np.nan)
    rms_per_r = np.full(len(r_grid), np.nan)
    hist_per_r = np.zeros((len(r_grid), n_in), dtype=np.int64)
    centres = torch.tensor((np.arange(n_out) + 0.5) / n_out,
                           dtype=torch.float32, device=device)

    for i, r in enumerate(r_grid):
        raw_ctx, raw_tgt = [], []
        for _ in range(n_eval_per_r):
            x0 = rng.uniform(0.05, 0.95)
            traj = iterate_family_obs(x0, r, burn_in + traj_len, family)[burn_in:]
            for t in range(len(traj) - window_size):
                raw_ctx.append(traj[t : t + context_len])
                raw_tgt.append(traj[t + context_len])

        raw_ctx = np.asarray(raw_ctx, dtype=np.float64)
        raw_tgt = np.asarray(raw_tgt, dtype=np.float64)
        ctx_tok = tokenize_trajectory(raw_ctx, n_in)
        if return_histograms:  # counted on the bins, before any synonym split
            hist_per_r[i] = (
                np.bincount(ctx_tok.reshape(-1), minlength=n_in)[:n_in]
                + np.bincount(tokenize_trajectory(raw_tgt, n_in),
                              minlength=n_in)[:n_in]
            )

        if input_mode == "continuous":
            noisy = raw_ctx
            if input_noise > 0:
                noisy = raw_ctx + rng.uniform(-input_noise, input_noise,
                                              size=raw_ctx.shape)
            ctx = torch.tensor(noisy, dtype=torch.float32).to(device)
        elif input_mode == "bin_values":
            ctx = torch.tensor(detokenize(ctx_tok, n_in),
                               dtype=torch.float32).to(device)
        else:
            tok = ctx_tok
            if synonyms > 1:
                tok = tok * synonyms + rng.integers(0, synonyms, size=tok.shape)
            ctx = torch.tensor(tok, dtype=torch.long).to(device)
        truth = torch.tensor(raw_tgt, dtype=torch.float32).to(device)

        with torch.no_grad():
            out = model(ctx) if attend_last is None else model(ctx, attend_last=attend_last)
            if output_mode == "scalar":
                pred = out
            else:
                tgt = torch.tensor(tokenize_trajectory(raw_tgt, n_out),
                                   dtype=torch.long).to(device)
                ce_per_r[i]  = criterion(out, tgt).item()
                acc_per_r[i] = (out.argmax(dim=-1) == tgt).float().mean().item()
                pred = torch.softmax(out, dim=-1) @ centres
            if return_rms:
                rms_per_r[i] = torch.sqrt(
                    ((pred - truth) ** 2).mean()).item()

        if (i + 1) % 100 == 0:
            print(f"  eval: {i+1}/{len(r_grid)}")

    out = [ce_per_r, acc_per_r]
    if return_histograms:
        out.append(hist_per_r)
    if return_rms:
        out.append(rms_per_r)
    return tuple(out) if len(out) > 2 else (ce_per_r, acc_per_r)


def histogram_overlap(counts_a, counts_b):
    """Intersection coefficient of two count histograms, in [0, 1]."""
    a = np.asarray(counts_a, dtype=float)
    b = np.asarray(counts_b, dtype=float)
    if a.sum() <= 0 or b.sum() <= 0:
        return np.nan
    return float(np.minimum(a / a.sum(), b / b.sum()).sum())


def plot_position_histogram_overlap(train_counts, eval_counts, n_bins,
                                    save_path=None):
    """Overlay normalized training/eval x-bin exposure histograms."""
    train = np.asarray(train_counts, dtype=float)
    evaluation = np.asarray(eval_counts, dtype=float)
    train /= train.sum()
    evaluation /= evaluation.sum()
    overlap = np.minimum(train, evaluation)
    centers = (np.arange(n_bins) + 0.5) / n_bins

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(
        centers, overlap, step="mid", alpha=0.35, color="#7A7A7A",
        label=f"Overlap = {overlap.sum():.1%}",
    )
    ax.step(centers, train, where="mid", lw=1.7, color="#1B2A4A",
            label="Training exposures")
    ax.step(centers, evaluation, where="mid", lw=1.7, color="#D85A30",
            label="Full-range eval exposures")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Position $x$")
    ax.set_ylabel("Fraction of token exposures per bin")
    ax.set_title("Training vs evaluation position occupancy")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


@torch.no_grad()
def evaluate_family(model, family_name, device, context_len, n_bins,
                    burn_in=0, traj_len=150, n_eval=30, seed=99):
    """Evaluate model on a named family from FAMILIES registry."""
    fam = FAMILIES[family_name]
    return evaluate_general(
        model=model, map_fn=fam["map_fn"], params=fam["params"],
        device=device, context_len=context_len, n_bins=n_bins,
        burn_in=burn_in, traj_len=traj_len, n_eval=n_eval, seed=seed,
    )


@torch.no_grad()
def evaluate_general(model, map_fn, params, device, context_len, n_bins,
                     burn_in=0, traj_len=150, n_eval=30, seed=99):
    """Evaluate model on trajectories from an arbitrary map family."""
    model.eval()
    rng = np.random.default_rng(seed)
    criterion = nn.CrossEntropyLoss(reduction="mean")
    window_size = context_len + 1
    ce_per_param  = np.empty(len(params))
    acc_per_param = np.empty(len(params))

    for i, p in enumerate(params):
        contexts, targets = [], []
        for _ in range(n_eval):
            x0 = rng.uniform(0.05, 0.95)
            traj = iterate_general(x0, map_fn, p, burn_in + traj_len)[burn_in:]
            tokens = tokenize_trajectory(traj, n_bins)
            for t in range(len(tokens) - window_size):
                contexts.append(tokens[t : t + context_len])
                targets.append(tokens[t + context_len])

        ctx = torch.tensor(np.array(contexts), dtype=torch.long).to(device)
        tgt = torch.tensor(np.array(targets),  dtype=torch.long).to(device)
        logits = model(ctx)
        ce_per_param[i]  = criterion(logits, tgt).item()
        acc_per_param[i] = (logits.argmax(dim=-1) == tgt).float().mean().item()

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(params)}  p={p:.3f}  ce={ce_per_param[i]:.3f}")

    return ce_per_param, acc_per_param


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_ce_vs_lyapunov(r_grid, lyapunovs, ce_per_r, save_path=None, figsize=(12, 5)):
    regimes = np.array([classify_regime(l) for l in lyapunovs])
    colors  = np.array([REGIME_COLORS[reg] for reg in regimes])

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    ax = axes[0]
    ax.scatter(r_grid, ce_per_r, c=colors, s=6, alpha=0.6, linewidths=0)
    ax2 = ax.twinx()
    ax2.plot(r_grid, lyapunovs, color="black", lw=0.8, alpha=0.4)
    ax2.axhline(0, color="black", lw=0.5, ls="--", alpha=0.3)
    ax2.set_ylabel(r"$\lambda(r)$", fontsize=10)
    ax.set_xlabel(r"Parameter $r$", fontsize=11)
    ax.set_ylabel("Cross-entropy (nats)", fontsize=11)
    ax.set_title("Prediction loss across bifurcation diagram", fontsize=11)
    for regime, color in REGIME_COLORS.items():
        ax.scatter([], [], c=color, s=20, label=regime.capitalize())
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    for regime, color in REGIME_COLORS.items():
        mask = regimes == regime
        if mask.sum() > 0:
            ax.scatter(lyapunovs[mask], ce_per_r[mask],
                       c=color, s=8, alpha=0.5, linewidths=0, label=regime.capitalize())

    chaotic_mask = regimes == "chaotic"
    if chaotic_mask.sum() > 10:
        slope, intercept, r_val, _, _ = stats.linregress(
            lyapunovs[chaotic_mask], ce_per_r[chaotic_mask])
        x_line = np.linspace(lyapunovs[chaotic_mask].min(), lyapunovs[chaotic_mask].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, "k--", lw=1.5,
                label=fr"Fit (chaotic): slope={slope:.2f}, $R^2$={r_val**2:.2f}")

    ax.set_xlabel(r"$\lambda(r)$", fontsize=11)
    ax.set_ylabel("Cross-entropy (nats)", fontsize=11)
    ax.set_title(r"Cross-entropy vs $\lambda(r)$", fontsize=11)
    ax.legend(fontsize=8)
    ax.axvline(0, color="gray", lw=0.8, ls=":", alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_training_curves(history, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(history["train_losses"], label="Train", lw=1.5)
    if history["val_losses"]:
        ax.semilogy(history["val_losses"], label="Val", lw=1.5)
    ax.axvline(history["best_epoch"] - 1, color="gray", ls="--", lw=1,
               label=f"Best epoch ({history['best_epoch']})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy (log scale)")
    ax.set_title("Training curves")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


@torch.no_grad()
def plot_trajectory_comparison(model, r_values, device, context_len, n_bins,
                                rollout_steps=100, burn_in=0, seed=42, save_path=None):
    n = len(r_values)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.5 * n))
    if n == 1:
        axes = [axes]

    rng = np.random.default_rng(seed)
    model.eval()

    for ax, r in zip(axes, r_values):
        x0 = rng.uniform(0.1, 0.9)
        traj = iterate_map(x0, r, burn_in + context_len + rollout_steps)[burn_in:]
        tokens = tokenize_trajectory(traj, n_bins)

        context_tokens = tokens[:context_len]
        future_tokens  = tokens[context_len : context_len + rollout_steps]

        ctx_tensor = torch.tensor(context_tokens, dtype=torch.long).unsqueeze(0).to(device)
        rollout_np = model.predict_rollout_greedy(ctx_tensor, n_steps=rollout_steps).squeeze(0).cpu().numpy()

        context_centers = detokenize(context_tokens, n_bins)
        future_centers  = detokenize(future_tokens, n_bins)
        rollout_centers = detokenize(rollout_np, n_bins)
        match_rate = np.mean(rollout_np == future_tokens)

        t_ctx    = np.arange(context_len)
        t_future = np.arange(context_len, context_len + rollout_steps)

        ax.plot(t_ctx,    context_centers, color="#1B2A4A", lw=1.2, alpha=0.6, label="Context")
        ax.plot(t_future, future_centers,  color="#1B2A4A", lw=1.5, label="True")
        ax.plot(t_future, rollout_centers, color="#378ADD", lw=1.5, alpha=0.8, label="Model")
        ax.axvline(context_len, color="gray", ls="--", lw=0.8, alpha=0.5)

        lya = compute_lyapunov(r)
        ax.set_title(rf"$r={r}$  |  $\lambda={lya:.3f}$  |  token match={match_rate:.1%}", fontsize=11)
        ax.set_ylabel("$x_n$")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right", fontsize=8, ncol=3)

    axes[-1].set_xlabel("Time step $n$")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

def binning_floor(R, p, n_bins, family="asym", n=20000, seed=0):
    """RMS spread of f across one bin: the error bin quantisation alone forces.

    No binned predictor can beat this, so CE and implied-map error are only
    interpretable relative to it. Crucially it is an ABSOLUTE reference: a model
    that clamps to the edge of its training band cannot reach the floor on a
    held-out task, while genuine identification can, so floor-relative error
    separates the two without needing a "what would clamping predict" null.
    """
    from .maps import family_map_vec
    rng = np.random.default_rng(seed)
    xq = rng.uniform(0, 1, n)
    ctr = (np.floor(xq * n_bins) + 0.5) / n_bins
    t = family_map_vec(xq, R, p, family)
    a = family_map_vec(ctr, R, p, family)
    return float(np.sqrt(np.mean((t - a) ** 2)))


def evaluate_asym_grid(model, alpha_grid, R_grid, device, context_len, n_bins,
                       burn_in=0, n_eval_per_point=30, traj_len=150, seed=99,
                       family="asym", return_implied=False):
    """
    Cross-entropy / accuracy over the 2-D (alpha, R) parameter plane of the
    asymmetric family. Returns arrays of shape (len(alpha_grid), len(R_grid)),
    so a row is "loss across peak heights at fixed asymmetry" and a column is
    "loss across asymmetry at fixed R".

    Also returns the dead fraction: the share of evaluation trajectories that
    collapse onto the superattracting origin. Those sequences are trivially
    predictable (a constant token), so a low CE at a point with a high dead
    fraction reflects a degenerate task rather than successful generalization.
    """
    from .maps import iterate_family, family_map_vec, detokenize

    model.eval()
    rng = np.random.default_rng(seed)
    criterion = nn.CrossEntropyLoss(reduction="mean")
    window_size = context_len + 1
    shape = (len(alpha_grid), len(R_grid))
    ce = np.full(shape, np.nan)
    acc = np.full(shape, np.nan)
    dead = np.zeros(shape)
    imp_rms = np.full(shape, np.nan)
    floor = np.full(shape, np.nan)
    centers = (np.arange(n_bins) + 0.5) / n_bins

    for i, alpha in enumerate(alpha_grid):
        for j, R in enumerate(R_grid):
            contexts, targets, n_dead = [], [], 0
            for _ in range(n_eval_per_point):
                x0 = rng.uniform(0.05, 0.95)
                traj = iterate_family(x0, R, alpha, burn_in + traj_len,
                                      family)[burn_in:]
                if np.all(traj[len(traj) // 2:] < 1e-8):
                    n_dead += 1
                tokens = tokenize_trajectory(traj, n_bins)
                for t in range(len(tokens) - window_size):
                    contexts.append(tokens[t : t + context_len])
                    targets.append(tokens[t + context_len])
            dead[i, j] = n_dead / max(1, n_eval_per_point)

            ctx = torch.tensor(np.array(contexts), dtype=torch.long).to(device)
            tgt = torch.tensor(np.array(targets), dtype=torch.long).to(device)
            with torch.no_grad():
                logits = model(ctx)
            ce[i, j] = criterion(logits, tgt).item()
            acc[i, j] = (logits.argmax(dim=-1) == tgt).float().mean().item()
            if return_implied:
                # implied return map, from the SAME forward pass
                pr = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                e_next = pr @ centers
                last_x = detokenize(ctx[:, -1].detach().cpu().numpy(), n_bins)
                truth = family_map_vec(last_x, R, alpha, family)
                imp_rms[i, j] = float(np.sqrt(np.mean((e_next - truth) ** 2)))
                floor[i, j] = binning_floor(R, alpha, n_bins, family)
        print(f"  asym eval: alpha {i+1}/{len(alpha_grid)}", flush=True)

    if return_implied:
        return ce, acc, dead, imp_rms, floor
    return ce, acc, dead
