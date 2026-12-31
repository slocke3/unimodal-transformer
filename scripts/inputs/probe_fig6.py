"""What do models trained on windows starting at r=3 predict below 3? probe_fig6.py <out.npz>"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from src.model import ContinuousTrajectoryTransformer as Cn, DiscreteTrajectoryTransformer as Ds
A = os.environ.get("TOKEN_RUNS", ".") + "/runs_win_fix_ce/"; R = os.environ.get("NEW_RUNS", ".") + "/runs_win/"
dev = "cuda" if torch.cuda.is_available() else "cpu"; g = np.linspace(.5, 4, 300); K = 12; rng = np.random.default_rng(1)
P0 = json.load(open(A + "win_w0.5_s3.000_seed0/params.json")); B = P0.get("burn_in", 0); print({k: P0.get(k) for k in ("burn_in", "traj_len", "context_len", "n_bins", "n_bins_in", "max_steps")})
r = np.repeat(g, K); x = rng.uniform(.05, .95, len(r))
for _ in range(B): x = r * x * (1 - x)
T = np.empty((len(r), 100)); T[:, 0] = x
for t in range(1, 100): T[:, t] = r * T[:, t-1] * (1 - T[:, t-1])
st = (0, 10, 20, 30, 40, 48); C = np.concatenate([T[:, s:s+50] for s in st]); Y = np.concatenate([T[:, s+50] for s in st]); RR = np.tile(r, len(st))
bn = lambda z: np.clip(np.floor(z * 64), 0, 63).astype(int); out = dict(r=RR, y=Y, ybin=bn(Y), last2=bn(C[:, -2]))
I = {"tok64": torch.tensor(bn(C)), "val64": torch.tensor((bn(C) + .5) / 64, dtype=torch.float32), "cont": torch.tensor(C, dtype=torch.float32)}
for w in ("0.125", "0.25", "0.5", "1"):
    for a in I:
        d = (A if a == "tok64" else R + a + "_ce_") + f"win_w{w}_s3.000_seed0"
        m = Ds(n_bins=64) if a == "tok64" else Cn(n_bins=64, output_mode="bins")
        s = torch.load(d + "/best_final.pt", map_location="cpu", weights_only=True); m.load_state_dict(s.get("model_state_dict", s)); m.to(dev).eval()
        with torch.no_grad(): L = torch.cat([m(q.to(dev)) for q in I[a].split(4096)]).log_softmax(-1).cpu().numpy()
        z = np.load(d + "/eval_per_r.npz")["ce_per_r"]; ce = -L[np.arange(len(Y)), bn(Y)].reshape(len(st), 300, K).mean((0, 2)); p = L.argmax(1); out[f"{a}_{w}"] = p
        bx = (RR > 2.2) & (RR < 2.98); h = (RR > 3) & (RR < 3 + float(w)); e = p - bn(Y); ok = np.isfinite(z) & np.isfinite(ce)
        print(f"w={w:5s} {a:5s} CE vs stored: corr {np.corrcoef(np.log(1+z[ok]), np.log(1+ce[ok]))[0,1]:.3f} | bin right inside {np.mean(e[h]==0):.2f} | r 2.2-2.98: right {np.mean(e[bx]==0):.2f}, off by 1-2 {np.mean((abs(e[bx])>0)&(abs(e[bx])<3)):.2f}, median |off| {np.median(abs(e[bx])):.0f} bins, predicted bins {np.unique(p[bx]).tolist()[:22]}")
np.savez_compressed(sys.argv[1], **out)
