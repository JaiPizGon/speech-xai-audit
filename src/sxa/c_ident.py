"""EXPLORATORY score-C identification (DECISIONS.md 2026-12-08 ~23:00 (b)). Matched context only.
For each planted model and explainer: signed z of each of the 6 C summaries vs the 100 calibration nulls on the same inputs
(same mean/SD as score C in sxa.analyse_phase2); top summary = argmax |z|; identified = top summary in the expected set.
Usage: python -m sxa.c_ident CONFIG [N_PROCS]   -> OUT/c_ident_runs.csv, OUT/c_ident_nulls.csv, OUT/c_ident_summary.csv"""
import sys, os, json, yaml, numpy as np, pandas as pd
from multiprocessing import Pool
from . import scores
from .pilot import Corpus, key
from .phase2 import jobs, conditions
from .analyse_phase2 import job_list

NAMES = ["outside_speech", "time_entropy", "freq_entropy", "freq_centroid", "high_band", "low_band"]
EXPECTED = {"L1": {"outside_speech", "time_entropy", "high_band"}, "L1f": {"outside_speech", "time_entropy", "high_band"},
            "L2": {"outside_speech", "time_entropy"}, "L2c": {"outside_speech", "time_entropy"},
            "D1": {"freq_centroid", "high_band"}, "D2": {"outside_speech", "freq_entropy", "freq_centroid", "high_band"}, "D3": None}
CFG = None; C = None

def _init(p):
    global CFG, C
    CFG = yaml.safe_load(open(p)); C = Corpus(CFG)

def do_condition(cond):
    art, dose = cond; cfg, c = CFG, C; out = cfg["out"]; k = key(art, dose)
    J = job_list(cfg); U = [n for n, s, _ in J if s is None]; nr, nc, ne = cfg.get("null_split", [10, 100, 20])
    cal, ev = U[nr:nr + nc], U[nr + nc:nr + nc + ne]                    # same split as sxa.analyse_phase2
    cells = [n for n, s, _ in J if s and s["art"] == art and s["dose"] == dose and os.path.exists(f"{out}/runs/{n}.npz")]
    ids = np.load(f"{out}/runs/{U[0]}.npz")["ids"]
    S = np.stack([scores.pooled_speech(x) for x in c.segs[ids]])
    Cs = lambda P: scores.summaries(P, S).mean(0)
    rows, nrows = [], []
    for e in cfg["explainers"]:
        V = {u: Cs(np.load(f"{out}/runs/{u}.npz")[f"map|{k}|{e}"].astype(np.float32)) for u in cal + ev}
        cC = np.array([V[u] for u in cal]); mu, sd = cC.mean(0), cC.std(0, ddof=1) + 1e-12
        exp = EXPECTED[art]
        def rec(z):
            t = NAMES[int(np.argmax(np.abs(z)))]
            return dict(top=t, top_z=float(z[NAMES.index(t)]), max_abs_z=float(np.abs(z).max()),
                        identified=(t in exp) if exp else np.nan, chance=len(exp) / 6 if exp else np.nan,
                        **{f"z_{n}": float(v) for n, v in zip(NAMES, z)})
        for u in ev:
            nrows.append(dict(run=u, art=art, dose=dose, explainer=e, **rec((V[u] - mu) / sd)))
        for n in cells:
            d = np.load(f"{out}/runs/{n}.npz"); s = json.loads(str(d["meta"]))["spec"]
            z = (Cs(d[f"map|{k}|{e}"].astype(np.float32)) - mu) / sd
            rows.append(dict(run=n, art=art, dose=dose, rho=s["rho"], linked=s["linked"], explainer=e, **rec(z)))
    print("done", k, flush=True)
    return rows, nrows

def main(cfg_path, nproc=4):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]
    with Pool(nproc, initializer=_init, initargs=(cfg_path,)) as p:
        res = p.map(do_condition, conditions(cfg), chunksize=1)
    d = pd.DataFrame([r for a, _ in res for r in a]); nu = pd.DataFrame([r for _, b in res for r in b])
    cr = pd.read_csv(f"{out}/cells_runs.csv")
    cr = cr[cr.context == "matched"][["run", "explainer", "reliance", "learned", "C_detect"]]
    d = d.merge(cr, on=["run", "explainer"], how="left")
    d.to_csv(f"{out}/c_ident_runs.csv", index=False); nu.to_csv(f"{out}/c_ident_nulls.csv", index=False)
    g = d[d.learned == True].groupby(["art", "explainer"]).agg(n_learned=("run", "size"), C_detect=("C_detect", "mean"),
                                                               identified=("identified", "mean"), chance=("chance", "first"),
                                                               top_mode=("top", lambda s: s.value_counts().index[0]),
                                                               top_mode_share=("top", lambda s: s.value_counts(normalize=True).iloc[0]))
    zs = d[d.learned == True].groupby(["art", "explainer"])[[f"z_{n}" for n in NAMES]].mean().add_prefix("mean_")
    g = g.join(zs); g.to_csv(f"{out}/c_ident_summary.csv"); print(g.round(2).to_string())

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
