"""Numerical check: IG completeness vs steps, UNPLANTED model only, clean audio. No planted result is read."""
import sys, json, yaml, numpy as np, torch
sys.path.insert(0, "src")
from sxa.pilot import Corpus, train_run
from sxa.model import Encoder
from sxa.explain import STFTFn, ig
cfg = yaml.safe_load(open("configs/pilot.yaml")); c = Corpus(cfg)
emb = {"clean": np.load(cfg["cache"] + "/emb_clean.npy")}
models, folds = train_run(c, emb, None, 10000, cfg["kfold"]); enc = Encoder(cfg["encoder"]); sel = c.explained(2); out = {}
from sxa.explain import pool_map
ref = {}
for steps in (256, 16, 32, 64, 128):
    err, cos = [], []
    for m in models[:3]:
        te = np.concatenate([sel[s] for s in c.speakers if folds[s] == m["fold"]])[:4]
        f = STFTFn(enc, m["layer"], m["head"].cuda(), torch.as_tensor(c.segs[te], device="cuda")); z = torch.zeros_like(f.mag)
        a = ig(f, f.mag, z, steps, 32)
        with torch.no_grad(): d = f(f.mag) - f(z)
        err += (((a.sum((1, 2)) - d).abs()) / d.abs().clamp_min(1e-3)).tolist(); P = pool_map(a).flatten(1)
        if steps == 256: ref[m["fold"]] = P
        cos += torch.cosine_similarity(P, ref[m["fold"]]).tolist()
    out[steps] = dict(median_rel_completeness_error=float(np.median(err)), max=float(np.max(err)), median_map_cosine_to_256=float(np.median(cos)), min_map_cosine_to_256=float(np.min(cos)))
ok = [n for n in (32, 64, 128) if out[n]["median_rel_completeness_error"] <= .05 and out[n]["median_map_cosine_to_256"] >= .99]
res = dict(steps=out, rule="smallest of 32/64/128 with median error <= 0.05 and median cosine >= 0.99, else 128", chosen=ok[0] if ok else 128, rule_met=bool(ok))
json.dump(res, open("results/pilot/ig_completeness.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)
