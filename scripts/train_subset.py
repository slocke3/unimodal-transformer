"""
Train ONE transformer on a chosen subset of r-values and evaluate it across the
whole family. Designed for a SLURM job array: the scheduler invokes this script
once per job with a different (m, a, start, ...) tuple; each job trains one model
and writes checkpoint + per-r eval to disk.

Two experiment modes, both via --placement:

  * sliding window (experiment 1): --placement uniform_r --start A --width W --m M
        trains on M r-values sampled uniformly in [start, start+width];
        eval across the full range shows in-window vs complement (extrapolation).

  * placement strategy (experiment 2): --placement {uniform_r,uniform_lambda,
        chaotic,bifurcation} over the full range, fixed budget M
        -> "can dynamical invariants guide sample-efficient training?"

CONFOUND CONTROL: total training data is held fixed via --n_train_traj (a total
trajectory budget split evenly over the M r-values), so comparisons across M / a
/ placement vary *where* the data is, not *how much*.

Outputs (in --out_dir):
  params.json     the full run spec + resolved training r-values
  best.pt         best-val checkpoint
  history.json    train/val loss curves
  eval_per_r.npz  performance plus train/eval x-position histograms
  position_hist_overlap.png  overlaid aggregate train/eval occupancy

Example (one job):
  python scripts/train_subset.py --placement uniform_r --start 0.5 --width 0.4 \
      --m 8 --context_len 50 --n_bins 64 --n_train_traj 8000 \
      --seed 0 --out_dir runs/w0.4_s0.5_m8
"""
import argparse
import json
import os
import time

import numpy as np


# ---------------------------------------------------------------------------
# Placement strategies: given a budget m, return the training r-values
# ---------------------------------------------------------------------------

def _lambda_grid(r_lo, r_hi, n=1500, n_steps=20000):
    from src.maps import compute_lyapunov
    rg = np.linspace(r_lo, r_hi, n)
    lam = np.array([compute_lyapunov(r, n_steps=n_steps) for r in rg])
    return rg, lam


def place_r(placement, m, start, width, seed=0, full_range=(0.5, 4.0)):
    """Return m training r-values for the given placement strategy."""
    rng = np.random.default_rng(seed)
    lo, hi = start, start + width
    if placement == "uniform_r":
        # evenly spaced in r within the window (edges included)
        return np.linspace(lo, hi, m)
    if placement == "uniform_r_random":
        return np.sort(rng.uniform(lo, hi, size=m))

    # --- full-range invariant-guided strategies (experiment 2) ---
    r_lo, r_hi = full_range
    if placement == "uniform_lambda":
        rg, lam = _lambda_grid(r_lo, r_hi)
        # place m points at equal quantiles of lambda (monotone-ish resample)
        order = np.argsort(lam)
        q = np.linspace(0, 1, m)
        idx = order[np.round(q * (len(order) - 1)).astype(int)]
        return np.sort(rg[idx])
    if placement == "chaotic":
        # all budget in the chaotic band [3.57, 4.0]
        return np.linspace(3.5699, r_hi, m)
    if placement == "bifurcation":
        # density concentrated near the period-doubling accumulation r_inf
        r_inf = 3.5699
        # geometric spacing toward r_inf from both sides, plus chaotic band
        left = r_inf - np.geomspace(1e-3, r_inf - r_lo, m // 2)
        right = np.linspace(r_inf, r_hi, m - m // 2)
        return np.sort(np.concatenate([left, right]))
    raise ValueError(f"unknown placement '{placement}'")


# ---------------------------------------------------------------------------
# Main: build data from the r-set, train, eval across the full range
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    # what to train on
    p.add_argument("--placement", default="uniform_r")
    p.add_argument("--start", type=float, default=0.5)
    p.add_argument("--width", type=float, default=0.4)
    p.add_argument("--m", type=int, default=8, help="number of training r-values")
    p.add_argument("--full_lo", type=float, default=0.5)
    p.add_argument("--full_hi", type=float, default=4.0)
    # data / tokenization (also sweepable axes)
    p.add_argument("--context_len", type=int, default=50)
    p.add_argument("--n_bins", type=int, default=64)
    p.add_argument("--n_bins_in", type=int, default=None,
                   help="input vocabulary; defaults to --n_bins")
    p.add_argument("--n_bins_out", type=int, default=None,
                   help="output vocabulary; defaults to --n_bins. Pinning this "
                        "while sweeping --n_bins_in keeps the target identical "
                        "across the ladder, so the CE curves can be overlaid. "
                        "IGNORED when --output_mode scalar: the head is then a "
                        "single unit and the target is the exact next state, so "
                        "there is no output binning to set")
    p.add_argument("--synonyms", type=int, default=1,
                   help="split each input bin into this many interchangeable "
                        "tokens, inflating the vocabulary without changing the "
                        "information, the sequence length or the output space")
    p.add_argument("--noise_bins", type=int, default=0,
                   help="add uniform input noise of half-width 1/(2*noise_bins), "
                        "i.e. exactly the error distribution of quantising to "
                        "that many bins; continuous input only, 0 disables")
    p.add_argument("--all_positions", action="store_true",
                   help="train on the prediction at every position of each "
                        "window instead of the last one only. Validation and "
                        "every evaluation still read the last position, so "
                        "results stay directly comparable")
    p.add_argument("--family", choices=["logistic", "henon"], default="logistic",
                   help="task family. henon: x' = 1 - a x^2 + y, y' = 0.3 x, observing "
                        "only x rescaled to [0,1] (src/maps.py); --start/--width/"
                        "--full_lo/--full_hi then refer to a, e.g. full range [0, 1.4]")
    p.add_argument("--input_mode", choices=["bins", "continuous", "bin_values"],
                   default="bins",
                   help="bins: a learned vector per bin. continuous: raw x. "
                        "bin_values: the centre of the bin x fell in, passed as a "
                        "number through the same linear input as continuous, so the "
                        "information matches bins but nothing is looked up")
    p.add_argument("--output_mode", choices=["bins", "scalar"], default="bins")
    p.add_argument("--traj_len", type=int, default=150)
    p.add_argument("--burn_in", type=int, default=0)
    p.add_argument("--n_train_traj", type=int, default=8000,
                   help="TOTAL training trajectories, split evenly over the m r-values")
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--max_val_traj", type=int, default=0,
                   help="cap the validation split at this many trajectories (0 = "
                        "no cap). Validation is only used for monitoring and "
                        "checkpoint selection, but its cost scales with the data "
                        "budget: at 32k trajectories an uncapped val pass is "
                        "~1900 batches, which at 100 evals costs more than the "
                        "training run itself. Trajectories freed by the cap go "
                        "to training.")
    # model / training
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--max_steps", type=int, default=None,
                   help="FIXED-STEP mode: train exactly this many gradient steps, "
                        "no early stopping, and evaluate the FINAL model. Equal "
                        "optimization budget across data budgets, so small budgets "
                        "are allowed to overfit. Omit for epoch mode + early stopping.")
    p.add_argument("--log_points", type=int, default=15,
                   help="fixed-step mode: number of train/val samples recorded over "
                        "the run (resolution of the overfitting curve in history.json)")
    p.add_argument("--snapshots", type=int, default=0,
                   help="fixed-step mode: also save the weights at this many "
                        "log-spaced steps from 1,000 up to --max_steps")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device_data", action="store_true",
                   help="keep the training/validation tensors on the GPU and gather "
                        "batches there (src/device_loader.py); same sampling scheme, "
                        "much less per-step overhead")
    # eval
    p.add_argument("--r_eval_points", type=int, default=300)
    p.add_argument("--n_eval_per_r", type=int, default=30)
    p.add_argument("--n_seen_eval", type=int, default=200,
                   help="how many of the training r-values to evaluate on (the "
                        "'seen tasks' row); subsampled when m exceeds this")
    # bookkeeping
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # -- resolve the training r-set (fixed total data, split over m) ---------
    train_r = np.asarray(place_r(args.placement, args.m, args.start, args.width,
                                 seed=args.seed, full_range=(args.full_lo, args.full_hi)),
                         dtype=float)
    n_per_r, n_extra_r = divmod(args.n_train_traj, len(train_r))
    if n_per_r < 1:
        raise ValueError(
            f"n_train_traj ({args.n_train_traj}) must be at least m ({len(train_r)})"
        )
    train_r_lo, train_r_hi = float(train_r.min()), float(train_r.max())

    # torch imports after arg parsing (fast --help on the login node)
    import torch
    from torch.utils.data import DataLoader
    import torch.nn as nn
    from src.dataset import DiscreteMapDataset
    from src.model import (DiscreteTrajectoryTransformer,
                           ContinuousTrajectoryTransformer)
    from src.trainer import Trainer, TrainerConfig
    from src.evaluation import (
        evaluate_per_r, histogram_overlap, plot_position_histogram_overlap,
    )

    n_in = args.n_bins if args.n_bins_in is None else args.n_bins_in
    n_out = args.n_bins if args.n_bins_out is None else args.n_bins_out
    noise = 0.0 if args.noise_bins <= 0 else 0.5 / args.noise_bins
    modes = dict(input_mode=args.input_mode, n_bins_in=n_in,
                 n_bins_out=n_out, output_mode=args.output_mode,
                 synonyms=args.synonyms, input_noise=noise, family=args.family)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Expand to exactly the requested total, distributing remainder trajectories
    # across randomly selected r-values; then split by trajectory.
    rng = np.random.default_rng(args.seed)
    n_per_r_values = np.full(len(train_r), n_per_r, dtype=int)
    if n_extra_r:
        n_per_r_values[rng.permutation(len(train_r))[:n_extra_r]] += 1
    all_r = np.repeat(train_r, n_per_r_values)
    rng.shuffle(all_r)
    n_val = int(args.val_frac * len(all_r))
    if args.max_val_traj > 0:
        n_val = min(n_val, args.max_val_traj)
    val_r, tr_r = all_r[:n_val], all_r[n_val:]

    def loader(rvals, shuffle, seed):
        ds = DiscreteMapDataset(r_values=rvals, context_len=args.context_len,
                                burn_in=args.burn_in, traj_len=args.traj_len,
                                n_bins=args.n_bins, seed=seed,
                                all_positions=args.all_positions, **modes)
        if args.device_data and device == "cuda":
            from src.device_loader import DeviceLoader
            return DeviceLoader(ds, args.batch_size, shuffle, device, seed=seed)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=args.num_workers > 0)

    train_loader = loader(tr_r, True, args.seed)
    val_loader = loader(val_r, False, args.seed + 1)
    train_token_hist = train_loader.dataset.token_counts.copy()

    if args.input_mode in ("continuous", "bin_values"):
        model = ContinuousTrajectoryTransformer(
            n_bins=n_out, context_len=args.context_len, d_model=args.d_model,
            n_heads=args.n_heads, n_layers=args.n_layers, dropout=args.dropout,
            output_mode=args.output_mode)
    else:
        model = DiscreteTrajectoryTransformer(
            n_bins=args.n_bins, context_len=args.context_len,
            d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
            dropout=args.dropout, n_bins_in=n_in * args.synonyms,
            n_bins_out=n_out, output_mode=args.output_mode)

    tcfg = TrainerConfig(lr=args.lr, weight_decay=args.weight_decay,
                         max_epochs=args.max_epochs, patience=args.patience,
                         max_steps=args.max_steps, log_points=args.log_points,
                         snapshots=args.snapshots, save_dir=args.out_dir)
    trainer = Trainer(model, train_loader, val_loader, config=tcfg,
                      run_name="best",
                      criterion=nn.MSELoss() if args.output_mode == "scalar"
                      else None, all_positions=args.all_positions)
    mode = (f"fixed-step({args.max_steps})" if args.max_steps is not None
            else f"early-stop(max_epochs={args.max_epochs},patience={args.patience})")
    print(f"[train_subset] placement={args.placement} m={args.m} "
          f"window=[{train_r_lo:.3f},{train_r_hi:.3f}] n_train={len(all_r)} "
          f"n_per_r={n_per_r}{'+1' if n_extra_r else ''} mode={mode} "
          f"device={device}", flush=True)
    history = trainer.train()
    # Epoch mode: restore the best-val checkpoint. Fixed-step mode: the "best"
    # tag holds the final weights (no early stopping), which is the model whose
    # overfitting we are measuring -- so this is the right load in both modes.
    trainer.load_best()

    # -- eval across the WHOLE family (in-window + complement) ---------------
    r_grid = np.linspace(args.full_lo, args.full_hi, args.r_eval_points)

    # Figure-2 style "seen tasks" row: the r-values the model actually trained
    # on. The full-range r_grid is the "new tasks" row -- the same fixed grid for
    # every run, so it stays comparable across m.
    seen_rng = np.random.default_rng(args.seed + 11)
    if len(train_r) > args.n_seen_eval:
        seen_r = np.sort(seen_rng.choice(train_r, size=args.n_seen_eval,
                                         replace=False))
    else:
        seen_r = np.sort(train_r)

    def eval_grids(tag):
        """Per-r CE/acc on the new-task grid and on the seen (training) r's."""
        ce, acc, hist, rms = evaluate_per_r(
            model=model, r_grid=r_grid, device=device,
            context_len=args.context_len, n_bins=args.n_bins,
            burn_in=args.burn_in, n_eval_per_r=args.n_eval_per_r,
            traj_len=args.traj_len, seed=args.seed + 7,
            return_histograms=True, return_rms=True, **modes)
        ce_seen, acc_seen, rms_seen = evaluate_per_r(
            model=model, r_grid=seen_r, device=device,
            context_len=args.context_len, n_bins=args.n_bins,
            burn_in=args.burn_in, n_eval_per_r=args.n_eval_per_r,
            traj_len=args.traj_len, seed=args.seed + 13,
            return_rms=True, **modes)
        print(f"[train_subset] eval[{tag}] new-grid CE={np.nanmean(ce):.4f} "
              f"RMS={np.nanmean(rms):.5f} | seen-r CE={np.nanmean(ce_seen):.4f} "
              f"RMS={np.nanmean(rms_seen):.5f}", flush=True)
        return ce, acc, hist, ce_seen, acc_seen, rms, rms_seen

    # The model currently holds the weights load_best() restored: the final
    # weights in fixed-step mode, the best-val weights in epoch mode.
    (ce_per_r, acc_per_r, eval_token_hist_per_r, ce_at_train_r, acc_at_train_r,
     rms_per_r, rms_at_train_r) = \
        eval_grids("final" if args.max_steps is not None else "bestval")

    # Fixed-step mode also saved the best-val point along the SAME trajectory,
    # so evaluate that too: one run then reports both protocols, with the
    # optimizer path held identical between them.
    extra = {}
    if args.max_steps is not None:
        bestval_path = os.path.join(args.out_dir, "best_bestval.pt")
        if os.path.exists(bestval_path):
            ckpt = torch.load(bestval_path, map_location=device,
                              weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            (bv_ce, bv_acc, _, bv_ce_seen, bv_acc_seen,
             bv_rms, bv_rms_seen) = eval_grids("bestval")
            extra = {"ce_per_r_bestval": bv_ce, "acc_per_r_bestval": bv_acc,
                     "ce_at_train_r_bestval": bv_ce_seen,
                     "acc_at_train_r_bestval": bv_acc_seen,
                     "rms_per_r_bestval": bv_rms,
                     "rms_at_train_r_bestval": bv_rms_seen}
        else:
            print("[train_subset] WARNING: no best_bestval.pt found", flush=True)

    eval_token_hist = eval_token_hist_per_r.sum(axis=0)
    hist_overlap_per_r = np.array([
        histogram_overlap(train_token_hist, counts)
        for counts in eval_token_hist_per_r
    ])
    aggregate_hist_overlap = histogram_overlap(train_token_hist, eval_token_hist)
    x_bin_edges = np.linspace(0.0, 1.0, n_in + 1)

    # For uniform interval sampling, use the requested interval rather than
    # the extrema of a finite random draw. Invariant-guided placements retain
    # their actual sampled range.
    if args.placement in {"uniform_r", "uniform_r_random"}:
        interval_lo, interval_hi = args.start, args.start + args.width
    else:
        interval_lo, interval_hi = train_r_lo, train_r_hi
    in_window = ((r_grid >= interval_lo - 1e-9)
                 & (r_grid <= interval_hi + 1e-9))

    np.savez(os.path.join(args.out_dir, "eval_per_r.npz"),
             r_grid=r_grid, ce_per_r=ce_per_r, acc_per_r=acc_per_r,
             in_window=in_window, train_r=train_r,
             x_bin_edges=x_bin_edges, train_token_hist=train_token_hist,
             eval_token_hist=eval_token_hist,
             eval_token_hist_per_r=eval_token_hist_per_r,
             hist_overlap_per_r=hist_overlap_per_r,
             aggregate_hist_overlap=aggregate_hist_overlap,
             seen_r=seen_r, ce_at_train_r=ce_at_train_r,
             acc_at_train_r=acc_at_train_r,
             rms_per_r=rms_per_r, rms_at_train_r=rms_at_train_r,
             n_bins_in=n_in, n_bins_out=n_out, input_mode=args.input_mode,
             output_mode=args.output_mode, synonyms=args.synonyms,
             noise_bins=args.noise_bins, input_noise=noise, **extra)
    plot_position_histogram_overlap(
        train_token_hist, eval_token_hist, n_in,
        save_path=os.path.join(args.out_dir, "position_hist_overlap.png"),
    )
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f)
    with open(os.path.join(args.out_dir, "params.json"), "w") as f:
        json.dump({**vars(args), "train_r": train_r.tolist(), "n_per_r": n_per_r,
                   "n_extra_r": n_extra_r, "n_train_traj_actual": len(all_r),
                   "train_r_lo": train_r_lo, "train_r_hi": train_r_hi,
                   "n_params": model.count_parameters(),
                   "wall_sec": round(time.time() - t0, 1)}, f, indent=2)

    oo = ~in_window
    in_window_ce = np.nanmean(ce_per_r[in_window]) if in_window.any() else float("nan")
    complement_ce = np.nanmean(ce_per_r[oo]) if oo.any() else float("nan")
    print(f"[train_subset] DONE in {time.time()-t0:.0f}s | "
          f"mean CE in-window={in_window_ce:.3f} "
          f"complement={complement_ce:.3f} "
          f"seen-r={np.nanmean(ce_at_train_r):.3f} "
          f"RMS new-grid={np.nanmean(rms_per_r):.5f} "
          f"hist-overlap={aggregate_hist_overlap:.1%}", flush=True)


if __name__ == "__main__":
    main()
