"""IG baseline sensitivity on one UNPLANTED model run (seed 10000): zero vs per-segment time-mean spectrum."""
import sys, json, yaml, numpy as np, torch
sys.path.insert(0, "src")
from sxa.pilot import Corpus, train_run, key
from sxa.model import Encoder
from sxa.explain import STFTFn, ig, pool_map
from sxa import scores
cfg = yaml.safe_load(open("configs/pilot.yaml")); SZ, SM = cfg["ig_steps_zero"], cfg["ig_steps_mean"]
c = Corpus(cfg); emb = {"clean": np.load(cfg["cache"] + "/emb_clean.npy")}
models, folds = train_run(c, emb, None, 10000, cfg["kfold"]); enc = Encoder(cfg["encoder"]); sel = c.explained(cfg["n_explain"]); out = {"zero_baseline": f"log quadrature, {SZ} steps", "mean_baseline": f"uniform quadrature, {SM} steps"}
idx = sorted(np.concatenate(list(sel.values())).tolist())
for art, dose in [(None, None), ("L1", 0), ("D1", 3400)]:
    x, _ = c.planted(art, dose, only=idx); cos, ez, em, Z, M, S = [], [], [], [], [], []
    for m in models:
        te = np.concatenate([sel[s] for s in c.speakers if folds[s] == m["fold"]]); h = m["head"].cuda()
        for i in range(0, len(te), 8):
            f = STFTFn(enc, m["layer"], h, torch.as_tensor(x[te[i:i + 8]], device="cuda")); z = torch.zeros_like(f.mag)
            b = f.mag.mean(-1, keepdim=True).expand_as(f.mag)
            az, am = ig(f, f.mag, z, SZ, 32, "log"), ig(f, f.mag, b, SM, 32, "uniform")
            with torch.no_grad(): full, fz, fb = f(f.mag), f(z), f(b)
            for a, d, e in ((az, full - fz, ez), (am, full - fb, em)): e += ((a.sum((1, 2)) - d).abs() / d.abs().clamp_min(1e-3)).tolist()
            pz, pm = pool_map(az), pool_map(am); cos += torch.cosine_similarity(pz.flatten(1), pm.flatten(1)).tolist()
            Z.append(pz.cpu().numpy()); M.append(pm.cpu().numpy()); S.append(np.stack([scores.pooled_speech(x[j]) for j in te[i:i + 8]]))
    Z, M, S = map(np.concatenate, (Z, M, S)); sz, sm = scores.summaries(Z, S).mean(0), scores.summaries(M, S).mean(0)
    out[key(art, dose)] = dict(n_segments=len(cos), map_cosine_median=float(np.median(cos)), map_cosine_min=float(np.min(cos)), completeness_err_zero=float(np.median(ez)), completeness_err_mean=float(np.median(em)),
        summaries_zero=dict(zip(scores.SUMMARIES, map(float, sz))), summaries_mean=dict(zip(scores.SUMMARIES, map(float, sm))))
json.dump(out, open("results/pilot/mean_spectrum_baseline.json", "w"), indent=1); print(json.dumps(out, indent=1))
