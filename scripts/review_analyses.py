"""Post hoc analyses prompted by the self-review (DECISIONS 2026-12-10, items a, c, e). Same fitting code as sxa.stats_phase2.

(a) H1 kind contrast at fixed reliance: the pre-specified model detect ~ reliance * loc + (1|artifact) refitted with reliance
    centred at 0.10, 0.30 and 0.50, so the loc coefficient is the localized-minus-diffuse contrast (log-odds) at that
    reliance. Matched context, scores B and C, per arm and explainer.
(c) Exact one-sided permutation p for each exposure-matched AUROC (rho 1 vs rho 0.5): share of the C(n1+n0, n1) label
    splits whose AUROC is at least the observed one (no ties assumed; the AUROC is computed from ranks).
(e) Learning-threshold sensitivity: detection rate by kind among models with reliance >= 0.05, 0.10, 0.20 (matched context).

Usage: PYTHONPATH=src python scripts/review_analyses.py  -> results/review/{h1_centred,exposure_perm,threshold_sensitivity}.csv"""
import os, itertools, numpy as np, pandas as pd
from sxa.stats_phase2 import fit, LOC, DIF

ARMS = [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]
os.makedirs("results/review", exist_ok=True)


def load(rdir):
    d = pd.read_csv(f"{rdir}/cells_runs.csv"); d = d[d.context == "matched"].copy()
    d["run_id"] = d["run"].astype("category").cat.codes
    d["kind2"] = np.where(d.art.isin(LOC), "localized", np.where(d.art.isin(DIF), "diffuse", "control"))
    d["loc"] = (d.kind2 == "localized").astype(int)
    return d


rows, sens = [], []
for arm, rdir in ARMS:
    d = load(rdir)
    for e in sorted(d.explainer.unique()):
        x = d[(d.explainer == e) & d.kind2.isin(["localized", "diffuse"])]
        for s in ("B", "C"):
            for c in (0.10, 0.30, 0.50):
                r = fit(x.assign(rc=x.reliance - c), f"{s}_detect ~ rc * loc", ["rc", "loc", "rc:loc"])
                rows.append(dict(arm=arm, explainer=e, score=s, centre=c, **{k: v for k, v in r.items()}))
            for thr in (0.05, 0.10, 0.20):
                y = x[x.reliance >= thr]
                for kd in ("localized", "diffuse"):
                    z = y[y.kind2 == kd][f"{s}_detect"].dropna()
                    sens.append(dict(arm=arm, explainer=e, score=s, threshold=thr, kind=kd, n=len(z), rate=z.mean() if len(z) else np.nan))
        ya = d[(d.explainer == e) & (d.kind2 == "localized")]
        for thr in (0.05, 0.10, 0.20):
            z = ya[ya.reliance >= thr].A_detect.dropna()
            sens.append(dict(arm=arm, explainer=e, score="A", threshold=thr, kind="localized", n=len(z), rate=z.mean() if len(z) else np.nan))
pd.DataFrame(rows).to_csv("results/review/h1_centred.csv", index=False)
pd.DataFrame(sens).to_csv("results/review/threshold_sensitivity.csv", index=False)


def perm_p(a, n1, n0):
    """P(AUROC >= a) over all equally likely splits of n1 + n0 distinct ranks."""
    N = n1 + n0; tot = 0; hit = 0
    for pos in itertools.combinations(range(N), n1):
        u = sum(p - i for i, p in enumerate(pos))          # Mann-Whitney U of the positives (ranks 0..N-1)
        tot += 1; hit += (u / (n1 * n0)) >= a - 1e-9
    return hit / tot


perm = []
for arm, rdir in ARMS + [("pass2", "results/pass2")]:
    p = f"{rdir}/stats/exploratory_exposure.csv"
    if not os.path.exists(p):
        continue
    e_ = pd.read_csv(p); e_ = e_[(e_.context == "matched") & ~e_.group.isin(["localized", "diffuse"])]
    cache = {}
    for r in e_.itertuples():
        k = (round(r.auroc_rho1_vs_rho05, 6), int(r.n_rho1), int(r.n_rho05))
        if k not in cache:
            cache[k] = perm_p(*k)
        perm.append(dict(arm=arm, explainer=r.explainer, score=r.score, art=r.group, auroc=r.auroc_rho1_vs_rho05,
                         n1=int(r.n_rho1), n0=int(r.n_rho05), p_perm_one_sided=cache[k]))
h3 = pd.read_csv("results/h3/stats/h3_exposure.csv"); h3 = h3[h3.context == "matched"]
for r in h3.itertuples():
    k = (round(r.auroc_rho1_vs_rho05, 6), int(r.n_rho1), int(r.n_rho05))
    perm.append(dict(arm="h3", explainer=r.type, score=r.score, art=r.art, auroc=r.auroc_rho1_vs_rho05, n1=k[1], n0=k[2],
                     p_perm_one_sided=perm_p(*k)))
pd.DataFrame(perm).to_csv("results/review/exposure_perm.csv", index=False)
print("done", len(rows), len(sens), len(perm))
