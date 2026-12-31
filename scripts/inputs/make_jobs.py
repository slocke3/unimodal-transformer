"""Commands for the input-type runs: bin centres (bin_values) and exact x (continuous) in place of a learned vector per bin.
Prints one train_subset.py command per run: 182 for the task-diversity sweep (MSE), 106 for the training windows (CE)."""
import numpy as np
C = ("--output_mode scalar --placement uniform_r_random --start 0.5 --width 3.5 --n_train_traj 32000 --context_len 50 "
     "--n_bins 64 --n_bins_out 64 --full_lo 0.5 --full_hi 4.0 --max_val_traj 600 --snapshots 8")
cmd = []
for s in (0, 1, 2):
    for m in (2, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 8000):
        if (s < 2 or m >= 100) and not (s == 0 and m >= 100):          # exact x, seed 0, m >= 100 is runs_divbins/cont_mse_*
            cmd.append(f"--m {m} --input_mode continuous {C} --max_steps 160000 --log_points 80 --seed {s} --out_dir runs/cont_mse_m{m}_seed{s}")
        for n in (8, 16, 32, 64, 128, 256):
            if s < 2 or (m >= 100 and n in (64, 256)):
                steps, pts = (160000, 80) if n <= 32 else (320000, 160)
                cmd.append(f"--m {m} --input_mode bin_values --n_bins_in {n} {C} --max_steps {steps} --log_points {pts} --seed {s} --out_dir runs/val{n}_mse_m{m}_seed{s}")
for w, k in ((1, 4), (.5, 7), (.25, 14), (.125, 28)):                  # same windows and training maps as runs_win_fix_ce
    for a in np.linspace(.5, 4 - w, k):
        b = (f"--placement uniform_r_random --start {a:.4f} --width {w:g} --m {round(8000 * w / 3.5)} --seed 0 --n_train_traj 8000 --context_len 50 "
             "--n_bins 64 --full_lo 0.5 --full_hi 4.0 --max_steps 160000 --log_points 80 --max_val_traj 600")
        cmd += [f"{b} {i} --out_dir runs_win/{t}_ce_win_w{w:g}_s{a:.3f}_seed0" for i, t in (("--input_mode bin_values --n_bins_in 64", "val64"), ("--input_mode continuous", "cont"))]
if __name__ == "__main__":
    for c in cmd: print("python scripts/train_subset.py", c)
