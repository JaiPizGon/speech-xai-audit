"""Logit-shift reliance (post hoc sensitivity analysis, DECISIONS 2026-12-10 self-review (b)).

For each planted model: mean over all test speakers of (stored score with the model's own artifact - clean score), signed so
that positive = towards the class the artifact was paired with in training (PD-linked: towards PD). Scores are the stored
fold-standardised speaker scores, so the shift is in units of the fold's score SD. Bootstrap CI over speakers (2000).
Native reference: the same signed shift for every null model on the same artifact input; p95 over null models.
Unlike the AUROC-based reliance, this measure does not saturate when the clean classes are already separable.

Usage: PYTHONPATH=src python scripts/logit_shift.py configs/phase2.yaml [configs/rep_hubert.yaml ...]
Writes <cfg out>/logit_shift.csv."""
import sys, json, os, yaml, numpy as np, pandas as pd
from sxa.analyse_phase2 import job_list
from sxa.pilot import key


def load_scores(p):
    d = np.load(p)
    return json.loads(str(d["meta"])), json.loads(str(d["scores"]))


def shift(sc, k, sign, spk, rng=None, B=2000):
    v = np.array([sign * (sc[k][s] - sc["clean"][s]) for s in spk])
    if rng is None:
        return float(v.mean())
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def run(cfg_path):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]
    J = job_list(cfg); U = [n for n, s, _ in J if s is None]
    P = [(n, s, seed) for n, s, seed in J if s is not None and os.path.exists(f"{out}/runs/{n}.npz")]
    NU = {u: load_scores(f"{out}/runs/{u}.npz")[1] for u in U if os.path.exists(f"{out}/runs/{u}.npz")}
    rng = np.random.default_rng(0); rows = []; native = {}
    for n, s, seed in P:
        meta, sc = load_scores(f"{out}/runs/{n}.npz")
        k = key(s["art"], s["dose"]); sign = 1. if s["linked"] == "PD" else -1.
        spk = sorted(sc["clean"])
        if (k, sign) not in native:
            native[(k, sign)] = float(np.percentile([shift(NU[u], k, sign, sorted(NU[u]["clean"])) for u in NU], 95))
        m, lo, hi = shift(sc, k, sign, spk, rng)
        rows.append(dict(run=n, art=s["art"], dose=s["dose"], rho=s["rho"], linked=s["linked"], seed=seed,
                         logit_shift=m, ls_lo=lo, ls_hi=hi, ls_native_p95=native[(k, sign)], n_spk=len(spk)))
    d = pd.DataFrame(rows)
    d.to_csv(f"{out}/logit_shift.csv", index=False)
    pats = sorted({tuple(load_scores(f"{out}/runs/{n}.npz")[0]["layers"]) for n, _, _ in P})   # encoder layer per outer fold
    json.dump(dict(layer_patterns=[list(p) for p in pats], n_runs=len(P)), open(f"{out}/layers.json", "w"))
    print(cfg_path, len(d), "planted models;", len(NU), "nulls")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
