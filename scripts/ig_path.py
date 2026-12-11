"""Logit along the IG path (unplanted, seed 10000, clean audio): where does f(x)-f(baseline) accrue, and how accurate are
different quadratures? Baselines: zero, mean-spectrum."""
import sys, json, yaml, numpy as np, torch
sys.path.insert(0, "src")
from sxa.pilot import Corpus, train_run
from sxa.model import Encoder
from sxa.explain import STFTFn
cfg = yaml.safe_load(open("configs/pilot.yaml")); c = Corpus(cfg)
models, folds = train_run(c, {"clean": np.load(cfg["cache"] + "/emb_clean.npy")}, None, 10000, 5); enc = Encoder(cfg["encoder"]); sel = c.explained(2)
G = [0, 1e-5, 1e-4, 1e-3, 1e-2, .03, .1, .3, .6, 1.0]; out = {}
for base in ("zero", "mean"):
    curves, quad = [], {}
    for m in models:
        te = np.concatenate([sel[s] for s in c.speakers if folds[s] == m["fold"]])[:3]; h = m["head"].cuda()
        for j in te:
            f = STFTFn(enc, m["layer"], h, torch.as_tensor(c.segs[j:j + 1], device="cuda")); z = torch.zeros_like(f.mag) if base == "zero" else f.mag.mean(-1, keepdim=True).expand_as(f.mag)
            D = f.mag - z
            def logit(a):
                with torch.no_grad(): return np.concatenate([f(z + torch.as_tensor(a[i:i+16], device="cuda", dtype=torch.float32).view(-1,1,1) * D, f.phase.expand(len(a[i:i+16]), -1, -1)).cpu().numpy() for i in range(0, len(a), 16)])
            v = logit(np.array(G)); curves.append((v - v[0]) / (v[-1] - v[0]))
            def dirderiv(a):  # sum of IG integrand = d/dalpha f
                r = []
                for i in range(0, len(a), 16):
                    r.append(f.repeat(0, len(a[i:i+16]), z + torch.as_tensor(a[i:i+16], device="cuda", dtype=torch.float32).view(-1,1,1) * D).mul(D).sum((1, 2)).cpu().numpy())
                return np.concatenate(r)
            full = v[-1] - v[0]
            for name, (a, w) in {"uniform32": ((np.arange(32) + .5) / 32, np.full(32, 1 / 32)), "uniform128": ((np.arange(128) + .5) / 128, np.full(128, 1 / 128)),
                                 "log64": (lambda e: (np.sqrt(e[1:] * e[:-1]), np.diff(e)))(np.geomspace(1e-5, 1, 65)), "log128": (lambda e: (np.sqrt(e[1:] * e[:-1]), np.diff(e)))(np.geomspace(1e-5, 1, 129))}.items():
                quad.setdefault(name, []).append(abs((dirderiv(a) * w).sum() - full) / max(abs(full), 1e-3))
    C = np.array(curves); out[base] = dict(alphas=G, median_fraction_of_logit_change_reached=np.median(C, 0).round(3).tolist(), median_abs_completeness_error={k: float(np.median(v)) for k, v in quad.items()}, n=len(C))
json.dump(out, open("results/pilot/ig_path.json", "w"), indent=1); print(json.dumps(out, indent=1))
