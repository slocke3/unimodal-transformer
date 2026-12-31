"""Gather per-map errors of the Fig 2 (runs/) and Fig 6 (runs_win/) reproductions and their learned-token originals into one npz.
Usage: collect.py <out.npz>. TOKEN_RUNS is the folder holding runs_divbins, runs_divbins_320k and runs_win_fix_ce; NEW_RUNS holds runs and runs_win."""
import glob, json, os, re, sys, numpy as np
B = os.environ.get("TOKEN_RUNS", "."); R = os.environ.get("NEW_RUNS", ".")
out, bad, n = {}, [], 0
def add(name, d, win=False):
    z = np.load(d + "/eval_per_r.npz"); p = json.load(open(d + "/params.json")); out["grid"] = z["r_grid"]
    if win: out[name + "|ce"] = z["ce_per_r"]; out[name + "|win"] = np.array([p["start"], p["start"] + p["width"]])
    else:
        for k, v in dict(new=z["rms_per_r"]**2, seen=z["rms_at_train_r"]**2, tr=z["train_r"]).items(): out[f"{name}|{k}"] = v
    return z, p
for N in (8, 16, 32, 64, 128, 256):
    top = "runs_divbins" if N <= 32 else "runs_divbins_320k"
    for d in glob.glob(f"{B}/{top}/in{N}_mse_m*_seed[0-3]"): add("tok%d_m%s_s%s" % ((N,) + re.search(r"_m(\d+)_seed(\d)$", d).groups()), d)
for d in glob.glob(f"{B}/runs_divbins/cont_mse_m*_seed0"): add("cont_m%s_s0" % re.search(r"_m(\d+)_", d)[1], d)
for d in sorted(glob.glob(R + "/runs/*_mse_m*")):
    if not os.path.exists(d + "/params.json"): continue
    k, m, s = re.match(r"(\w+?)_mse_m(\d+)_seed(\d)$", os.path.basename(d)).groups(); z, p = add(f"{k}_m{m}_s{s}", d); n += 1
    tr = np.sort(np.random.default_rng(int(s)).uniform(.5, 4, int(m)))
    steps = 320000 if k in ("val64", "val128", "val256") else 160000
    ok = np.array_equal(tr, z["train_r"]) and p["max_steps"] == steps and p["n_train_traj_actual"] == 32000 and np.isfinite(z["rms_per_r"]).all() and p["output_mode"] == "scalar"
    ok &= (p["input_mode"], p["n_bins_in"]) == (("continuous", None) if k == "cont" else ("bin_values", int(k[3:])))
    if not ok: bad.append(os.path.basename(d))
nw = 0
for d in sorted(glob.glob(B + "/runs_win_fix_ce/win_*")): add("tok64_" + os.path.basename(d), d, True)
for d in sorted(glob.glob(R + "/runs_win/*")):
    if not os.path.exists(d + "/params.json"): continue
    k, w = re.match(r"(val64|cont)_ce_(win_.*)", os.path.basename(d)).groups(); z, p = add(f"{k}_{w}", d, True); nw += 1
    t = np.load(f"{B}/runs_win_fix_ce/{w}/eval_per_r.npz")
    if not (np.array_equal(t["train_r"], z["train_r"]) and np.array_equal(t["r_grid"], z["r_grid"]) and np.isfinite(z["ce_per_r"]).all()): bad.append(os.path.basename(d))
np.savez_compressed(sys.argv[1], **out); print("Fig 2 runs:", n, "| Fig 6 runs:", nw, "| failed checks:", bad)
