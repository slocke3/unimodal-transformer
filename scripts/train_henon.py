"""Train ONE scalar-output transformer on m Hénon tasks and evaluate it on new
and seen tasks: the Figure 2b protocol of scripts/train_subset.py, with the
logistic map replaced by its Hénon extension (src/henon.py).

    A  fixed b (default 0.3); a task is r ~ Unif[r_lo, r_hi].
    B  joint; a task is (r, b) uniform over b in [b_lo, b_hi],
       r in [r_lo, r_intercept - r_slope b].

Held identical to the logistic Figure 2b runs: model and optimizer, context 50,
traj_len 150, 32,000 trajectories split evenly over the m tasks (remainder to
random tasks), validation split by trajectory capped at 600, fixed-step training
with the best-val checkpoint saved along the way, and new/seen-task evaluation
with 30 fresh trajectories per task at seeds seed+7 / seed+13, seen tasks being
up to 200 of the training tasks (seed+11). Both the final and the best-val
weights are evaluated.

What differs: tokens bin [token_lo, token_hi] (default [-0.1, 1.1]) into
n_bins_in equal bins; every training and evaluation trajectory is checked
against that interval and the job fails, naming (r, b), if one leaves it or
diverges. The evaluation trajectories are generated and checked before training
so such a failure costs seconds, not a training run.

Outputs in --out_dir, in the format of the logistic runs: params.json,
history.json, best_*.pt, eval_per_r.npz (rms_per_r / rms_at_train_r per task,
with b_grid / seen_b / train_b and the grid shape added).
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["A", "B"], required=True)
    p.add_argument("--m", type=int, required=True, help="number of training tasks")
    # task regions
    p.add_argument("--r_lo", type=float, default=0.5)
    p.add_argument("--r_hi", type=float, default=3.14,
                   help="A: upper r (3.15 lowered to 3.14 by the escape scan)")
    p.add_argument("--b_fixed", type=float, default=0.3, help="A: the fixed b")
    p.add_argument("--b_lo", type=float, default=0.0, help="B")
    p.add_argument("--b_hi", type=float, default=0.3, help="B")
    p.add_argument("--r_intercept", type=float, default=3.95,
                   help="B: upper edge r = r_intercept - r_slope * b")
    p.add_argument("--r_slope", type=float, default=2.7)
    # representation
    p.add_argument("--n_bins_in", type=int, required=True)
    p.add_argument("--token_lo", type=float, default=-0.1)
    p.add_argument("--token_hi", type=float, default=1.1)
    p.add_argument("--context_len", type=int, default=50)
    p.add_argument("--traj_len", type=int, default=150)
    # data budget
    p.add_argument("--n_train_traj", type=int, default=32000)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--max_val_traj", type=int, default=600)
    # model / optimisation (Figure 2b defaults)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_steps", type=int, required=True)
    p.add_argument("--log_points", type=int, default=160)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    # evaluation
    p.add_argument("--n_eval_r", type=int, default=300, help="A: new-task grid size")
    p.add_argument("--n_eval_b", type=int, default=10, help="B: b values in the grid")
    p.add_argument("--n_eval_r_per_b", type=int, default=30, help="B: r values per b")
    p.add_argument("--n_eval_per_task", type=int, default=30)
    p.add_argument("--n_seen_eval", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    from src.henon import (sample_tasks, eval_grid, validate_eval_tasks,
                           HenonWindowDataset, evaluate_tasks)
    region = dict(r_lo=args.r_lo, r_hi=args.r_hi, b_fixed=args.b_fixed,
                  b_lo=args.b_lo, b_hi=args.b_hi, intercept=args.r_intercept,
                  slope=args.r_slope)
    tok = dict(context_len=args.context_len, traj_len=args.traj_len,
               n_bins_in=args.n_bins_in, lo=args.token_lo, hi=args.token_hi)

    # -- training tasks, then a fixed trajectory budget split over them -------
    train_r, train_b = sample_tasks(args.experiment, args.m,
                                    np.random.default_rng(args.seed), **region)
    m = len(train_r)
    n_per_task, n_extra = divmod(args.n_train_traj, m)
    if n_per_task < 1:
        raise ValueError(f"n_train_traj ({args.n_train_traj}) must be at least m ({m})")
    rng = np.random.default_rng(args.seed)
    counts = np.full(m, n_per_task, dtype=int)
    if n_extra:
        counts[rng.permutation(m)[:n_extra]] += 1
    task_of_traj = np.repeat(np.arange(m), counts)
    rng.shuffle(task_of_traj)
    n_val = int(args.val_frac * len(task_of_traj))
    if args.max_val_traj > 0:
        n_val = min(n_val, args.max_val_traj)
    val_t, tr_t = task_of_traj[:n_val], task_of_traj[n_val:]

    # -- evaluation tasks; check every evaluation trajectory up front ---------
    grid_r, grid_b, grid_shape = eval_grid(
        args.experiment, n_r=args.n_eval_r, n_b=args.n_eval_b,
        n_r_per_b=args.n_eval_r_per_b, **region)
    seen_rng = np.random.default_rng(args.seed + 11)
    seen_idx = (np.sort(seen_rng.choice(m, size=args.n_seen_eval, replace=False))
                if m > args.n_seen_eval else np.arange(m))
    seen_r, seen_b = train_r[seen_idx], train_b[seen_idx]
    ev = dict(n_traj=args.n_eval_per_task, **tok)
    validate_eval_tasks(grid_r, grid_b, args.seed + 7, **ev)
    validate_eval_tasks(seen_r, seen_b, args.seed + 13, **ev)

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.model import DiscreteTrajectoryTransformer
    from src.trainer import Trainer, TrainerConfig

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def loader(idx, shuffle, seed):
        ds = HenonWindowDataset(train_r[idx], train_b[idx], seed=seed, **tok)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=args.num_workers > 0)

    train_loader = loader(tr_t, True, args.seed)
    val_loader = loader(val_t, False, args.seed + 1)

    model = DiscreteTrajectoryTransformer(
        n_bins=64, context_len=args.context_len, d_model=args.d_model,
        n_heads=args.n_heads, n_layers=args.n_layers, dropout=args.dropout,
        n_bins_in=args.n_bins_in, n_bins_out=64, output_mode="scalar")
    # max_epochs / patience are unused in fixed-step mode; passed as
    # train_subset.py passes them so the Trainer is constructed identically
    tcfg = TrainerConfig(lr=args.lr, weight_decay=args.weight_decay,
                         max_epochs=40, patience=8,
                         max_steps=args.max_steps, log_points=args.log_points,
                         save_dir=args.out_dir)
    trainer = Trainer(model, train_loader, val_loader, config=tcfg,
                      run_name="best", criterion=nn.MSELoss())
    print(f"[train_henon] experiment={args.experiment} m={m} n_bins_in={args.n_bins_in} "
          f"tokens=[{args.token_lo}, {args.token_hi}] n_train={len(task_of_traj)} "
          f"n_per_task={n_per_task}{'+1' if n_extra else ''} "
          f"steps={args.max_steps} device={device}", flush=True)
    history = trainer.train()
    trainer.load_best()      # fixed-step mode: the "best" tag holds the final weights

    def eval_both(tag):
        rms_new = evaluate_tasks(model, grid_r, grid_b, device,
                                 n_eval_per_task=args.n_eval_per_task,
                                 seed=args.seed + 7, **tok)
        rms_seen = evaluate_tasks(model, seen_r, seen_b, device,
                                  n_eval_per_task=args.n_eval_per_task,
                                  seed=args.seed + 13, **tok)
        print(f"[train_henon] eval[{tag}] new-task MSE={np.mean(rms_new ** 2):.3e} "
              f"seen-task MSE={np.mean(rms_seen ** 2):.3e}", flush=True)
        return rms_new, rms_seen

    rms_per_r, rms_at_train_r = eval_both("final")
    extra = {}
    bestval_path = os.path.join(args.out_dir, "best_bestval.pt")
    if os.path.exists(bestval_path):
        ckpt = torch.load(bestval_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        bv_new, bv_seen = eval_both("bestval")
        extra = {"rms_per_r_bestval": bv_new, "rms_at_train_r_bestval": bv_seen}
    else:
        print("[train_henon] WARNING: no best_bestval.pt found", flush=True)

    np.savez(os.path.join(args.out_dir, "eval_per_r.npz"),
             experiment=args.experiment,
             r_grid=grid_r, b_grid=grid_b, grid_shape=np.array(grid_shape),
             rms_per_r=rms_per_r, mse_new=np.mean(rms_per_r ** 2),
             seen_r=seen_r, seen_b=seen_b, rms_at_train_r=rms_at_train_r,
             mse_seen=np.mean(rms_at_train_r ** 2),
             train_r=train_r, train_b=train_b,
             n_bins_in=args.n_bins_in, n_bins_out=64, input_mode="bins",
             output_mode="scalar", token_lo=args.token_lo, token_hi=args.token_hi,
             **extra)
    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f)
    with open(os.path.join(args.out_dir, "params.json"), "w") as f:
        json.dump({**vars(args), "train_r": train_r.tolist(),
                   "train_b": train_b.tolist(), "n_per_task": n_per_task,
                   "n_extra": n_extra, "n_train_traj_actual": len(task_of_traj),
                   "n_params": model.count_parameters(),
                   "wall_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"[train_henon] DONE in {time.time() - t0:.0f}s | "
          f"new-task MSE={np.mean(rms_per_r ** 2):.3e} "
          f"seen-task MSE={np.mean(rms_at_train_r ** 2):.3e}", flush=True)


if __name__ == "__main__":
    main()
