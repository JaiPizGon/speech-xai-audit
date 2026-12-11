"""Phase-2 statistics (DECISIONS.md 2026-12-08 ~19:30, items 1 and 3). Reads cells_runs.csv + faith_runs.csv of a run dir.
Usage: python -m sxa.stats_phase2 RESULTS_DIR
Outputs (RESULTS_DIR/stats/): h1_models.csv, h1_matched_bins.csv, h2_models.csv, h2_spearman.csv, exploratory_exposure.csv,
exploratory_rho_gradient.csv, stats.json (everything above, for LaTeX macros)."""
import sys, os, json, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

LOC, DIF = ["L1", "L1f", "L2"], ["D1", "D2", "D3"]
BINS = [-1, .10, .30, .50, 1.1]; BLAB = ["<.10", ".10-.30", ".30-.50", ">.50"]
SCORE_VAL = {"A": "A", "B": "B", "C": "C"}
rng = np.random.default_rng(0); NB = 2000

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); m = len(p); run = 0.
    for i, j in enumerate(o):
        run = max(run, min(1., (m - i) * p[j])); adj[j] = run
    return adj

def fit(df, formula, fixed):
    """Bayesian mixed logistic (random intercept per artifact) + clustered ordinary logistic. Not estimable if no variance."""
    y = df[formula.split("~")[0].strip()].astype(int)
    out = dict(n=len(df), n_detected=int(y.sum()))
    if y.nunique() < 2:
        out["status"] = "not estimable: outcome has no variance (all %d)" % y.iloc[0]; return out
    d = df.assign(y=y.values)
    f = "y ~" + formula.split("~")[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = smf.logit(f, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds=dict(groups=d["run_id"]))
        conv = g.mle_retvals.get("converged", False)
        sep = bool(np.any(np.abs(g.params) > 15)) or not conv
        for t in fixed:
            out[f"glm_{t}_b"] = float(g.params.get(t, np.nan)); out[f"glm_{t}_se"] = float(g.bse.get(t, np.nan))
            out[f"glm_{t}_p"] = float(g.pvalues.get(t, np.nan))
        out["glm_status"] = "separation or non-convergence (estimates unreliable)" if sep else "ok"
    except Exception as e:  # perfect separation raises in statsmodels
        out["glm_status"] = f"failed: {type(e).__name__}: {e}"[:200]
    try:
        m = BinomialBayesMixedGLM.from_formula(f, {"art": "0 + artf"}, d.assign(artf=d["art"].astype(str))).fit_vb()  # column "C" shadows patsy C()
        names = m.model.exog_names
        for t in fixed:
            if t in names:
                i = names.index(t); b, s = float(m.fe_mean[i]), float(m.fe_sd[i])
                out[f"bmm_{t}_b"] = b; out[f"bmm_{t}_sd"] = s
                out[f"bmm_{t}_p_two_sided"] = float(2 * norm.sf(abs(b) / s))
        out["bmm_art_sd_log"] = float(m.vcp_mean[0])
        out["bmm_status"] = "ok"
    except Exception as e:
        out["bmm_status"] = f"failed: {type(e).__name__}: {e}"[:200]
    out["status"] = "fitted"
    return out

def boot_rate_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return np.nan, np.nan, np.nan
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(NB)]
    return float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))

def boot_auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    bs = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(NB)]
    return auroc(pos, neg), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def main(rdir):
    od = f"{rdir}/stats"; os.makedirs(od, exist_ok=True)
    d = pd.read_csv(f"{rdir}/cells_runs.csv")
    try:
        f = pd.read_csv(f"{rdir}/faith_runs.csv")
    except pd.errors.EmptyDataError:                      # runs without faithfulness curves (follow-up B): H2 is skipped
        f = pd.DataFrame(columns=["run", "explainer", "faith", "del_auc", "ins_auc"])
    d = d.merge(f[["run", "explainer", "faith", "del_auc", "ins_auc"]], on=["run", "explainer"], how="left")
    d["run_id"] = d["run"].astype("category").cat.codes
    d["kind2"] = np.where(d.art.isin(LOC), "localized", np.where(d.art.isin(DIF), "diffuse", "control"))
    d["loc"] = (d.kind2 == "localized").astype(int)
    d["rbin"] = pd.cut(d.reliance, BINS, labels=BLAB)
    S = {}
    # ---- H1: detection vs reliance, localized vs diffuse (B, C); A within localized
    h1 = []
    for ctx in ("matched", "deployment"):
        for e in sorted(d.explainer.unique()):
            x = d[(d.context == ctx) & (d.explainer == e) & d.kind2.isin(["localized", "diffuse"])]
            for s in ("B", "C"):
                r = fit(x, f"{s}_detect ~ reliance * loc", ["reliance", "loc", "reliance:loc"])
                h1.append(dict(context=ctx, explainer=e, score=s, model="detect ~ reliance*localized + (1|artifact)", **r))
            if ctx == "matched":
                xa = x[x.kind2 == "localized"].dropna(subset=["A_detect"])
                r = fit(xa, "A_detect ~ reliance", ["reliance"])
                h1.append(dict(context=ctx, explainer=e, score="A", model="detect ~ reliance + (1|artifact), localized only", **r))
    h1 = pd.DataFrame(h1)
    m = (h1.context == "matched") & h1.score.isin(["B", "C"])
    pk = h1.loc[m, "glm_loc_p"].fillna(1.0).values if "glm_loc_p" in h1 else np.ones(m.sum())
    h1.loc[m, "glm_loc_p_holm"] = holm(pk)                    # missing p counted as 1 (family size kept at 4) ...
    h1.loc[m & h1.glm_loc_p.isna(), "glm_loc_p_holm"] = np.nan  # ... but no adjusted p is shown where no test exists
    h1.to_csv(f"{od}/h1_models.csv", index=False)
    # matched-reliance bins
    mb = []
    for ctx in ("matched", "deployment"):
        for e in sorted(d.explainer.unique()):
            for s in ("B", "C"):
                for b in BLAB:
                    x = d[(d.context == ctx) & (d.explainer == e) & (d.rbin == b)]
                    lo_, di_ = x[x.kind2 == "localized"][f"{s}_detect"], x[x.kind2 == "diffuse"][f"{s}_detect"]
                    est, l, h = boot_rate_diff(lo_, di_)
                    mb.append(dict(context=ctx, explainer=e, score=s, reliance_bin=b, n_localized=len(lo_), n_diffuse=len(di_),
                                   rate_localized=float(lo_.mean()) if len(lo_) else np.nan,
                                   rate_diffuse=float(di_.mean()) if len(di_) else np.nan, diff=est, ci_lo=l, ci_hi=h))
            if ctx == "matched":
                for b in BLAB:
                    x = d[(d.context == ctx) & (d.explainer == e) & (d.rbin == b) & (d.kind2 == "localized")]
                    mb.append(dict(context=ctx, explainer=e, score="A", reliance_bin=b, n_localized=len(x),
                                   rate_localized=float(x.A_detect.mean()) if len(x) else np.nan))
    pd.DataFrame(mb).to_csv(f"{od}/h1_matched_bins.csv", index=False)
    # L2c control, descriptive
    l2c = d[d.art == "L2c"].groupby(["context", "explainer", "learned"])[["A_detect", "B_detect", "C_detect"]].mean().reset_index()
    l2c.to_csv(f"{od}/l2c_control.csv", index=False)
    # ---- H2: faithfulness vs detection
    h2, sp = [], []
    for e in sorted(d.explainer.unique()):
        x = d[(d.context == "matched") & (d.explainer == e)]
        for s in ("A", "B", "C"):
            xs = x.dropna(subset=[f"{s}_detect", "faith"])
            if s == "A":
                xs = xs[xs.kind2 != "diffuse"]
            if len(xs) < 3:
                continue
            r = fit(xs, f"{s}_detect ~ faith + reliance", ["faith", "reliance"])
            h2.append(dict(explainer=e, score=s, model="detect ~ faith + reliance + (1|artifact)", **r))
            xa = xs.dropna(subset=[f"{s}_auc_vs_null"])
            rho_, p_ = spearmanr(xa.faith, xa[f"{s}_auc_vs_null"]) if xa[f"{s}_auc_vs_null"].nunique() > 1 else (np.nan, np.nan)
            rr, pr = spearmanr(xa.faith, xa.reliance)
            sp.append(dict(explainer=e, score=s, n=len(xa), spearman_faith_auc=float(rho_), p=float(p_),
                           spearman_faith_reliance=float(rr), p_reliance=float(pr),
                           auc_distinct_values=int(xa[f"{s}_auc_vs_null"].nunique())))
    pd.DataFrame(h2).to_csv(f"{od}/h2_models.csv", index=False); pd.DataFrame(sp).to_csv(f"{od}/h2_spearman.csv", index=False)
    # ---- EXPLORATORY: exposure-matched negatives (rho 1.0 vs rho 0.5 at rho_dose, PD-linked)
    ex, gr = [], []
    rd = d[(d.linked == "PD")]
    rho_dose = {a: g[g.rho == 0.5].dose.iloc[0] for a, g in rd.groupby("art") if (g.rho == 0.5).any()}
    if rho_dose:
        for ctx in ("matched", "deployment"):
            for e in sorted(d.explainer.unique()):
                for s in ("A", "B", "C"):
                    groups = [(a, [a]) for a in rho_dose] + [("localized", LOC), ("diffuse", DIF)]
                    for gname, arts in groups:
                        x = rd[(rd.context == ctx) & (rd.explainer == e) & rd.art.isin(arts)]
                        x = x[x.apply(lambda r: r.dose == rho_dose[r.art], axis=1)].dropna(subset=[SCORE_VAL[s]])
                        pos, neg = x[x.rho == 1.0][SCORE_VAL[s]], x[x.rho == 0.5][SCORE_VAL[s]]
                        if len(pos) and len(neg):
                            a_, l, h = boot_auroc(pos, neg)
                            ex.append(dict(context=ctx, explainer=e, score=s, group=gname, n_rho1=len(pos), n_rho05=len(neg),
                                           reliance_rho1=float(x[x.rho == 1.0].reliance.mean()),
                                           reliance_rho05=float(x[x.rho == 0.5].reliance.mean()),
                                           detect_rate_rho1=float(x[x.rho == 1.0][f"{s}_detect"].mean()),
                                           detect_rate_rho05=float(x[x.rho == 0.5][f"{s}_detect"].mean()),
                                           auroc_rho1_vs_rho05=a_, ci_lo=l, ci_hi=h))
                        if gname in rho_dose:
                            xr = x.dropna(subset=["rho"])
                            if len(xr) > 3:
                                c_, p_ = spearmanr(xr[SCORE_VAL[s]], xr.reliance)
                                gr.append(dict(context=ctx, explainer=e, score=s, art=gname, n=len(xr), spearman_score_reliance=float(c_), p=float(p_)))
    pd.DataFrame(ex).to_csv(f"{od}/exploratory_exposure.csv", index=False)
    pd.DataFrame(gr).to_csv(f"{od}/exploratory_rho_gradient.csv", index=False)
    S = dict(h1=h1.to_dict("records"), h2=h2, h2_spearman=sp, exploratory=ex, n_models=int(d.run.nunique()))
    json.dump(S, open(f"{od}/stats.json", "w"), indent=1, default=float)
    print(h1[[c for c in h1.columns if c in ("context", "explainer", "score", "n", "n_detected", "status", "glm_status", "bmm_status",
          "glm_loc_p", "glm_loc_p_holm", "glm_reliance_p", "bmm_loc_b", "bmm_loc_sd", "bmm_reliance_b")]].to_string())

if __name__ == "__main__":
    main(sys.argv[1])
