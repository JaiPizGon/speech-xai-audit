"""Analysis of follow-up B (DECISIONS 2026-12-10 "Follow-up B"): saliency of the cross-attention models, exposure-matched.
Raw score B (distance of the planted model's saliency map from the mean map of the 10 reference nulls, matched context) and
raw score A (localization AUROC, localized artifacts), per planted model; AUROC rho 1 vs rho 0.5 per artifact with an exact
one-sided permutation p; reliance per model, with the learning criterion of the H3 run (native p95 from its 130 nulls).
Usage: PYTHONPATH=src python scripts/xattn_grad_analysis.py -> results/xattn_grad/{runs,exposure}.csv"""
import os, json, itertools, yaml, numpy as np, pandas as pd
from sxa import scores
from sxa.pilot import Corpus, key
from sxa.phase2 import jobs
from sxa.analyse_phase2 import reliance, A_auroc
from sxa.artifacts import LOCALIZED


def perm_p(a, n1, n0):
    tot = hit = 0
    for pos in itertools.combinations(range(n1 + n0), n1):
        u = sum(p - i for i, p in enumerate(pos)); tot += 1; hit += (u / (n1 * n0)) >= a - 1e-9
    return hit / tot


def auroc(pos, neg):
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))


rows, ex = [], []
for fam in ("recapd", "gimeno"):
    cfg = yaml.safe_load(open(f"configs/xattn_grad_{fam}.yaml")); out = cfg["out"]
    if not os.path.isdir(f"{out}/runs"): continue
    c = Corpus(cfg); J = jobs(cfg); U = [n for n, s, _ in J if s is None]
    have = lambda n: os.path.exists(f"{out}/runs/{n}.npz")
    if not all(have(u) for u in U): print(fam, "reference nulls incomplete"); continue
    h3 = pd.read_csv(f"results/h3/{fam}/cells_runs.csv"); h3 = h3[h3.context == "matched"].drop_duplicates(["art", "dose", "linked"])
    p95 = {(r.art, r.dose, r.linked): r.native_p95 for r in h3.itertuples()}
    NU = {u: np.load(f"{out}/runs/{u}.npz") for u in U}
    for a, v in cfg["artifacts"].items():
        d = v["rho_dose"]; k = key(a, d)
        mr = np.mean([NU[u][f"map|{k}|saliency"].astype(np.float32) for u in U], 0)
        ids = NU[U[0]]["ids"]; masks = None
        if a in LOCALIZED:
            _, m = c.planted(a, d, only=ids.tolist()); masks = m[ids]
        for n, s, seed in J:
            if s is None or s["art"] != a or not have(n): continue
            z = np.load(f"{out}/runs/{n}.npz"); sc = json.loads(str(z["scores"]))
            assert (z["ids"] == ids).all()
            rel, lo, hi = reliance(sc, k, c.label, s["linked"])[:3]
            B = scores.cosine_distance(z[f"map|{k}|saliency"].astype(np.float32), mr)
            A = A_auroc(z[f"tm|{k}|saliency"], ids, masks) if masks is not None else np.nan
            rows.append(dict(family=fam, run=n, art=a, dose=d, rho=s["rho"], linked=s["linked"], reliance=rel, rel_lb95=lo,
                             native_p95=p95.get((a, d, s["linked"]), np.nan), B=B, A=A))
R = pd.DataFrame(rows)
if len(R):
    R["learned"] = (R.reliance >= 0.10) & (R.rel_lb95 > 0) & (R.reliance > R.native_p95)
    os.makedirs("results/xattn_grad", exist_ok=True); R.to_csv("results/xattn_grad/runs.csv", index=False)
    for (fam, a), g in R.groupby(["family", "art"]):
        g1, g5 = g[g.rho == 1.0], g[g.rho == 0.5]
        if not len(g1) or not len(g5): continue
        for s in ("A", "B"):
            if g[s].isna().all(): continue
            au = auroc(g1[s].values, g5[s].values)
            ex.append(dict(family=fam, art=a, score=s, n1=len(g1), n0=len(g5), learned_rho1=int(g1.learned.sum()),
                           auroc=au, p_perm=perm_p(au, len(g1), len(g5))))
    pd.DataFrame(ex).to_csv("results/xattn_grad/exposure.csv", index=False)
    print(pd.DataFrame(ex).round(3).to_string())
