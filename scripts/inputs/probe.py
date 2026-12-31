"""Is a model copying its nearest training map? probe.py <out.npz> <arm> <seed> <snap 0/1>
Per test window: model prediction, truth, and the prediction of the training map that best fits the context (exact x)."""
import sys, glob, re, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from src.model import ContinuousTrajectoryTransformer
R = os.environ.get("NEW_RUNS", ".") + "/runs"; arm, seed, snap = sys.argv[2], sys.argv[3], sys.argv[4] == "1"
dev = "cuda" if torch.cuda.is_available() else "cpu"
g = np.linspace(.5, 4, 300); rng = np.random.default_rng(12345); r = np.repeat(g, 6); x = np.empty((len(r), 150)); x[:, 0] = rng.uniform(.05, .95, len(r))
for t in range(1, 150): x[:, t] = r * x[:, t-1] * (1 - x[:, t-1])
st = np.arange(0, 99, 14); C = np.concatenate([x[:, s:s+50] for s in st]); Y = np.concatenate([x[:, s+50] for s in st]); RR = np.tile(r, len(st))
N = int(arm[3:]) if arm.startswith("val") else None
inp = C if N is None else (np.clip(np.floor(C * N), 0, N - 1) + .5) / N
inp = torch.tensor(inp, dtype=torch.float32, device=dev)
a = C[:, :-1] * (1 - C[:, :-1]); b = C[:, 1:]; last = C[:, -1] * (1 - C[:, -1])
model = ContinuousTrajectoryTransformer(output_mode="scalar").to(dev).eval(); out = dict(r=RR, y=Y, last=last)
for m in (2, 5, 10, 25, 50, 100, 250, 1000):
    d = f"{R}/{arm}_mse_m{m}_seed{seed}"
    if not os.path.exists(d + "/best_final.pt"): print("missing", m); continue
    tr = np.load(d + "/eval_per_r.npz")["train_r"]; out[f"tr{m}"] = tr
    sse = (b**2).sum(1)[:, None] - 2 * tr[None] * (a * b).sum(1)[:, None] + tr[None]**2 * (a * a).sum(1)[:, None]   # fit of each training map to the context
    cp = tr[sse.argmin(1)] * last; out[f"copy{m}"] = cp
    ck = [("final", d + "/best_final.pt")] + ([(re.search(r"snap_(\d+)", f)[1].lstrip("0"), f) for f in sorted(glob.glob(d + "/snap_*.pt"))] if snap else [])
    for tag, f in ck:
        s = torch.load(f, map_location=dev, weights_only=True); model.load_state_dict(s.get("model_state_dict", s))
        with torch.no_grad(): p = torch.cat([model(q) for q in inp.split(4096)]).cpu().numpy()
        out[f"p{m}_{tag}"] = p.astype(np.float32)
    h = (RR >= tr.min()) & (RR <= tr.max()); p = out[f"p{m}_final"]; e = lambda u, v: np.mean((u[h] - v[h])**2)
    print(f"{arm} m={m:5d} inside range: model-truth {e(p, Y):.1e}  model-copy {e(p, cp):.1e}  copy-truth {e(cp, Y):.1e}")
np.savez_compressed(sys.argv[1], **out)
