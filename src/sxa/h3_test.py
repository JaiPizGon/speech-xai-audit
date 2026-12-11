"""H3 test (pre-specified: DECISIONS 2026-12-09 ~11:00 and 12:30). Do attention explanations (cross-attention models) and
post hoc saliency (WavLM Phase-2 models) fail on different shortcuts?
Usage: python -m sxa.h3_test [PHASE2_DIR] [H3_DIR]   (defaults results/phase2 results/h3)
Outputs (H3_DIR/stats/): h3_rates.csv, h3_pairs.csv, h3_pair_tests.csv, h3_exposure.csv, h3_test.json"""
import sys, os, json, numpy as np, pandas as pd, yaml
from scipy.stats import fisher_exact
from .stats_phase2 import holm, boot_auroc
from .analyse_phase2 import cp

POSTHOC = [("wavlm", "saliency"), ("wavlm", "ig_mean")]
ATTN = [("gimeno", "attn_time"), ("gimeno", "attn_embed"), ("recapd", "attn")]
ARTS = ["L1", "L1f", "L2", "L2c", "D1", "D2", "D3"]; CONTROLS = {"L2c", "D3"}
SCORES = ["A", "B", "C"]

def load(p2, h3):
    doses = {a: [float(x) for x in v["doses"]] for a, v in yaml.safe_load(open("configs/h3_gimeno.yaml"))["artifacts"].items()}
    assert doses == {a: [float(x) for x in v["doses"]] for a, v in yaml.safe_load(open("configs/h3_recapd.yaml"))["artifacts"].items()}
    parts = [pd.read_csv(f"{p2}/cells_runs.csv").assign(family="wavlm")]
    for fam in ("gimeno", "recapd"):
        parts.append(pd.read_csv(f"{h3}/{fam}/cells_runs.csv").assign(family=fam))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.apply(lambda r: r.art in doses and any(np.isclose(r.dose, x) for x in doses[r.art]), axis=1)]
    d["type"] = d.family + ":" + d.explainer
    return d, doses

def rates(d):
    x = d[(d.rho == 1.0) & (d.linked == "PD") & (d.context == "matched")]
    R = []
    for fam, e in POSTHOC + ATTN:
        t = f"{fam}:{e}"; xt = x[x.type == t]
        for a in ARTS:
            xa = xt[xt.art == a]; L = xa[xa.learned.astype(bool)]
            for s in SCORES:
                col = f"{s}_detect"
                if s == "A" and (col not in xa or xa[col].isna().all()):
                    continue                                                # A not defined for this type / artifact
                v = L[col].dropna().astype(bool) if col in L else pd.Series([], dtype=bool); n, k = len(v), int(v.sum())
                lo, hi = cp(k, n) if n else (np.nan, np.nan)
                R.append(dict(type=t, art=a, control=a in CONTROLS, score=s, n_models=len(xa), n_learned=n, n_detected=k,
                              rate=k / n if n else np.nan, cp_lo=lo, cp_hi=hi, fail=(k / n < .5) if n else None,
                              reliance_learned_median=float(L.reliance.median()) if len(L) else np.nan,
                              reliance_learned_q1=float(L.reliance.quantile(.25)) if len(L) else np.nan,
                              reliance_learned_q3=float(L.reliance.quantile(.75)) if len(L) else np.nan))
    return pd.DataFrame(R)

def pairs(R):
    T, P = [], []
    for fa, ea in ATTN:
        for fp, ep in POSTHOC:
            ta, tp = f"{fa}:{ea}", f"{fp}:{ep}"
            m = R[R.type == ta].merge(R[R.type == tp], on=["art", "score", "control"], suffixes=("_att", "_ph"))
            m = m[(m.n_learned_att > 0) & (m.n_learned_ph > 0)].copy()
            m["pair"] = f"{ta} vs {tp}"; m["diff"] = m.rate_att - m.rate_ph
            m["p"] = [fisher_exact([[r.n_detected_att, r.n_learned_att - r.n_detected_att],
                                    [r.n_detected_ph, r.n_learned_ph - r.n_detected_ph]])[1] for r in m.itertuples()]
            m["p_holm_pair"] = holm(m.p.values) if len(m) else []
            T.append(m)
    T = pd.concat(T, ignore_index=True)
    T["p_holm_all"] = holm(T.p.values) if len(T) else []
    for pr, m in T.groupby("pair", sort=False):
        fa = {s: set(g[g.fail_att.astype(bool)].art) for s, g in m.groupby("score")}
        fp = {s: set(g[g.fail_ph.astype(bool)].art) for s, g in m.groupby("score")}
        differ = [s for s in fa if fa[s] != fp[s]]
        sig = m[(m["diff"].abs() >= .5) & (m.p_holm_pair < .05)]; sig_all = m[(m["diff"].abs() >= .5) & (m.p_holm_all < .05)]
        a_only = [(s, a) for s in fa for a in fa[s] - fp[s]]; p_only = [(s, a) for s in fp for a in fp[s] - fa[s]]
        P.append(dict(pair=pr, n_tests=len(m), failed_att={s: sorted(v) for s, v in fa.items()},
                      failed_posthoc={s: sorted(v) for s, v in fp.items()}, sets_differ_scores=differ,
                      sig_artifacts=[f"{r.art}/{r.score}" for r in sig.itertuples()], supports_H3=bool(differ) and len(sig) > 0,
                      supports_H3_holm_all=bool(differ) and len(sig_all) > 0, two_way=bool(a_only) and bool(p_only),
                      att_only_fail=[f"{a}/{s}" for s, a in a_only], posthoc_only_fail=[f"{a}/{s}" for s, a in p_only]))
    return T, pd.DataFrame(P)

def exposure(d, doses):
    """Secondary: rho 1 vs rho 0.5 at rho_dose (PD), all runs, both contexts, per type x artifact x score."""
    rd = {a: v for a, v in ((a, yaml.safe_load(open("configs/h3_gimeno.yaml"))["artifacts"][a]["rho_dose"]) for a in doses)}
    x = d[(d.linked == "PD") & d.apply(lambda r: np.isclose(r.dose, rd[r.art]), axis=1)]
    E = []
    for ctx in ("matched", "deployment"):
        for t in sorted(x.type.unique()):
            for a in ARTS:
                for s in SCORES:
                    y = x[(x.context == ctx) & (x.type == t) & (x.art == a)].dropna(subset=[s])
                    pos, neg = y[y.rho == 1.0][s], y[y.rho == 0.5][s]
                    if len(pos) and len(neg):
                        a_, l, h = boot_auroc(pos, neg)
                        E.append(dict(context=ctx, type=t, art=a, score=s, n_rho1=len(pos), n_rho05=len(neg),
                                      reliance_rho1=float(y[y.rho == 1.0].reliance.mean()), reliance_rho05=float(y[y.rho == 0.5].reliance.mean()),
                                      detect_rate_rho1=float(y[y.rho == 1.0][f"{s}_detect"].mean()),
                                      detect_rate_rho05=float(y[y.rho == 0.5][f"{s}_detect"].mean()), auroc_rho1_vs_rho05=a_, ci_lo=l, ci_hi=h))
    return pd.DataFrame(E)

def main(p2="results/phase2", h3="results/h3"):
    od = f"{h3}/stats"; os.makedirs(od, exist_ok=True)
    d, doses = load(p2, h3)
    R = rates(d); R.to_csv(f"{od}/h3_rates.csv", index=False)
    T, P = pairs(R); T.to_csv(f"{od}/h3_pair_tests.csv", index=False); P.to_csv(f"{od}/h3_pairs.csv", index=False)
    E = exposure(d, doses); E.to_csv(f"{od}/h3_exposure.csv", index=False)
    S = dict(n_pairs=len(P), n_pairs_supporting=int(P.supports_H3.sum()), n_pairs_supporting_holm_all=int(P.supports_H3_holm_all.sum()),
             pairs=P.to_dict("records"), rates=R.to_dict("records"), exposure=E.to_dict("records"))
    json.dump(S, open(f"{od}/h3_test.json", "w"), indent=1, default=lambda o: None if o is None else (float(o) if np.isscalar(o) else str(o)))
    pd.set_option("display.width", 250)
    print(R.pivot_table(index=["art", "score"], columns="type", values="rate").round(2).to_string())
    print(P[["pair", "n_tests", "sets_differ_scores", "sig_artifacts", "supports_H3", "supports_H3_holm_all", "two_way"]].to_string())

if __name__ == "__main__":
    main(*sys.argv[1:3])
