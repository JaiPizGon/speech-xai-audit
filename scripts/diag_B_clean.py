# Exploratory diagnostic: score B on CLEAN inputs (planted vs eval nulls), same reference/threshold logic.
import sys, json, yaml, numpy as np, pandas as pd
sys.path.insert(0, "src")
from sxa import scores
from sxa.phase2 import jobs
cfg = yaml.safe_load(open("configs/phase2.yaml")); out = cfg["out"]; J = jobs(cfg)
U = [n for n, s, _ in J if s is None]; ref, cal, ev = U[:10], U[10:110], U[110:]
P = [(n, s) for n, s, _ in J if s]
rows = []
for e in cfg["explainers"]:
    M = {n: np.load(f"{out}/runs/{n}.npz")[f"map|clean|{e}"].astype(np.float32) for n in U + [p for p, _ in P]}
    mr = np.mean([M[u] for u in ref], 0)
    cB = [scores.cosine_distance(M[u], mr) for u in cal]; eB = [scores.cosine_distance(M[u], mr) for u in ev]
    t = np.percentile(cB, 95)
    print(e, "null cal B median %.4f p95 %.4f | eval FA %.2f" % (np.median(cB), t, np.mean(np.array(eB) > t)))
    for n, s in P:
        b = scores.cosine_distance(M[n], mr); rows.append(dict(run=n, explainer=e, art=s["art"], rho=s["rho"], B_clean=b, B_clean_detect=b > t))
d = pd.DataFrame(rows); d.to_csv(sys.argv[1], index=False)
print(d.groupby(["explainer", "art"]).B_clean_detect.mean().unstack().round(2))
print(d.groupby(["explainer", "rho"]).B_clean_detect.mean().unstack().round(2))
