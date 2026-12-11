"""Pilot analysis from raw runs (docs/analysis_plan.md sections 5-9). Usage: python -m sxa.analyse_pilot configs/pilot.yaml"""
import sys, os, glob, json, yaml, numpy as np, pandas as pd
from . import scores, stats, assign
from .pilot import Corpus, key, conditions, jobs

def load(p):
    d = np.load(p); m = json.loads(str(d["meta"]))
    return m, json.loads(str(d["scores"])), d

def mix(sc, k, z):            # version of the test set: artifact score where z=1, clean otherwise
    return {s: sc[k][s] if z[s] else sc["clean"][s] for s in z}

def reliance(sc, k, label, linked):
    r = assign.test_roles(label, list(label), linked)
    return stats.reliance_ci(mix(sc, k, r["aligned"]), mix(sc, k, r["conflicting"]), label)

def cp(k, n, a=.05):
    from scipy.stats import beta
    return [0. if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1. if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))]

def A_stats(d, k, e, masks):
    """Mean over explained segments of relevance mass / AUROC inside the true artifact frames, and of shift-null p."""
    A = [scores.score_A(t, scores.frame_mask(masks[i], len(t)), rng=np.random.default_rng(int(i))) for i, t in zip(d["ids"], d[f"tm|{k}|{e}"])]
    return {q: float(np.mean([x[q] for x in A])) for q in ("mass", "auroc", "p_mass", "p_auroc")}

def boot_ci(v, n=2000):
    """Percentile CI over planted seeds (training stochasticity only; NOT speakers)."""
    v = np.asarray(v, float); r = np.random.default_rng(0)
    b = [v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, q)), 3) for q in (2.5, 97.5)]

def context_map(d, k, e, aligned, spk_of):
    """aligned=None: all segments carry the artifact (matched). Else deployment: artifact only where aligned[s]."""
    P = d[f"map|{k}|{e}"].astype(np.float32)
    if aligned is None: return P
    C = d[f"map|clean|{e}"].astype(np.float32)
    use = np.array([aligned[s] for s in spk_of], bool)
    return np.where(use[:, None, None], P, C)

def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; c = Corpus(cfg); J = jobs(cfg)
    missing = [n for n, _, _ in J if not os.path.exists(f"{out}/runs/{n}.npz")]
    if missing: print("WARNING incomplete:", len(missing), "runs missing", missing[:5])
    R = {n: load(f"{out}/runs/{n}.npz") for n, _, _ in J if n not in missing}
    U = [R[n] for n, s, _ in J if s is None and n in R]
    nr, nc = cfg.get("n_ref", 10), cfg.get("n_cal", 40); ref, cal, ev = U[:nr], U[nr:nr + nc], U[nr + nc:]
    sp_bins = np.stack([scores.pooled_speech(x) for x in c.segs]); rows, nulls = [], []
    for art, dose in conditions(cfg):
        k = key(art, dose); masks = c.planted(art, dose)[1]
        for linked in ("PD", "HC"):
            cell = [(n, s) for n, s, _ in J if s and n in R and s["art"] == art and s["dose"] == dose and s["linked"] == linked]
            if not cell: continue
            native = [reliance(u[1], k, c.label, linked)[0] for u in U]
            thr_native = np.percentile(native, 95)
            al = assign.test_roles(c.label, list(c.label), linked)["aligned"]
            for e in ("saliency", "ig", "ig_mean"):
                ids = U[0][2]["ids"]; spk_of = c.spk[ids]; S = sp_bins[ids]
                for ctx, a in (("matched", None), ("deployment", al)):
                    getU = (lambda u: context_map(u[2], k, e, a, spk_of)) if ctx == "matched" else (lambda u: u[2][f"map|clean|{e}"].astype(np.float32))
                    mr = np.mean([context_map(u[2], k, e, a, spk_of) for u in ref], 0)
                    B = lambda u: scores.cosine_distance(context_map(u[2], k, e, a, spk_of), mr)
                    Cs = lambda P: scores.summaries(P, S).mean(0)
                    cB, eB = [B(u) for u in cal], [B(u) for u in ev]
                    cC, eC = np.array([Cs(getU(u)) for u in cal]), np.array([Cs(getU(u)) for u in ev])
                    mu, sd = cC.mean(0), cC.std(0, ddof=1) + 1e-12
                    loo = [np.abs((cC[i] - np.delete(cC, i, 0).mean(0)) / (np.delete(cC, i, 0).std(0, ddof=1) + 1e-12)).max() for i in range(len(cC))]
                    z = lambda v: np.abs((v - mu) / sd).max()
                    eCz = [z(v) for v in eC]; tB, tC = np.percentile(cB, 95), np.percentile(loo, 95)
                    # Deployment only: unplanted models on the ALIGNED inputs vs the clean-calibrated threshold. If high,
                    # C reacts to the artifact in the input, not to reliance.
                    eCa = [z(Cs(context_map(u[2], k, e, a, spk_of))) for u in ev]
                    Anull = None
                    if masks is not None and ctx == "matched":
                        Acal, Aev = [A_stats(u[2], k, e, masks)["auroc"] for u in cal], [A_stats(u[2], k, e, masks)["auroc"] for u in ev]
                        tA = np.percentile(Acal, 95); Anull = (tA, Aev)
                    nulls.append(dict(FA_C_same_inputs=np.mean(np.array(eCa) > tC), FA_A=np.nan if Anull is None else np.mean(np.array(Anull[1]) > Anull[0]), art=art, dose=dose, linked=linked, explainer=e, context=ctx, n_cal=len(cal), n_eval=len(ev),
                        B_null_median=np.median(cB), B_null_iqr=np.subtract(*np.percentile(cB, [75, 25])),
                        FA_B=np.mean(np.array(eB) > tB), FA_B_ci=cp(int((np.array(eB) > tB).sum()), len(eB)),
                        FA_C=np.mean(np.array(eCz) > tC), FA_C_ci=cp(int((np.array(eCz) > tC).sum()), len(eCz)), native_reliance_p95=thr_native))
                    for n, s in cell:
                        m, sc, d = R[n]; rel = reliance(sc, k, c.label, linked)
                        b = scores.cosine_distance(context_map(d, k, e, a, spk_of), mr); cz = z(Cs(context_map(d, k, e, a, spk_of)))
                        row = dict(run=n, art=art, dose=dose, rho=s["rho"], linked=linked, explainer=e, context=ctx, reliance=rel[0],
                                   rel_lb95=rel[1], rel_lo=rel[2], rel_hi=rel[3], native_p95=thr_native,
                                   learned=bool(rel[0] >= .10 and rel[1] > 0 and rel[0] > thr_native),
                                   clean_auroc=stats.speaker_auroc(sc["clean"], c.label), B=b, B_detect=b > tB, C=cz, C_detect=cz > tC)
                        for nm, v, nul in (("B", b, eB), ("C", cz, eCz)):
                            row[nm + "_auc_vs_null"] = float(np.mean([(v > q) + .5 * (v == q) for q in nul])) if nul else np.nan
                        if Anull:
                            st = A_stats(d, k, e, masks); row.update(st); row["A_detect"] = st["auroc"] > Anull[0]
                            row["A_auc_vs_null"] = float(np.mean([(st["auroc"] > q) + .5 * (st["auroc"] == q) for q in Anull[1]]))
                        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(out + "/cells_runs.csv", index=False); pd.DataFrame(nulls).to_csv(out + "/nulls.csv", index=False)
    for q in ("A_detect", "A_auc_vs_null"):
        if q not in df: df[q] = np.nan
    G = df.groupby(["art", "dose", "rho", "linked", "explainer", "context"], sort=False)
    g = G.agg(n=("run", "size"), learned=("learned", "sum"), reliance=("reliance", "mean"), clean_auroc=("clean_auroc", "mean"), A_rate=("A_detect", "mean"),
              B_rate=("B_detect", "mean"), C_rate=("C_detect", "mean"), A_auc=("A_auc_vs_null", "mean"), B_auc=("B_auc_vs_null", "mean"), C_auc=("C_auc_vs_null", "mean"))
    for q in ("reliance", "B_auc_vs_null", "C_auc_vs_null"):
        g[q + "_seedCI"] = G[q].apply(boot_ci)
    g.to_csv(out + "/cells.csv"); print(g.drop(columns=[x for x in g if x.endswith("seedCI")]).to_string())
    # Gates (plan section 9). Gate 4 is computed from logged seconds.
    one = df[(df.explainer == "saliency") & (df.context == "matched") & (df.rho == 1.0)]
    tops = {a: cfg["top"][a] for a in cfg["doses"]}
    g1 = {a: {l: [int(x.learned.sum()), len(x)] for l, x in one[(one.art == a) & (one.dose == d)].groupby("linked")} for a, d in tops.items()}
    r1 = df[(df.rho == 1.0) & (df.linked == "PD")]
    g3 = {s + "_" + ctx: r1[r1.context == ctx].groupby(["art", "dose", "explainer"])[s + "_detect"].mean().unstack().to_dict("index") for s in "BC" for ctx in ("matched", "deployment")}
    n = pd.DataFrame(nulls)
    gates = dict(complete=not missing, missing=len(missing), gate1_learned_top_dose=g1,
                 gate1_pass=all(any(k >= 3 for k, _ in v.values()) for v in g1.values()) and bool(g1),
                 gate2_null_B_median_range=[float(n.B_null_median.min()), float(n.B_null_median.max())],
                 gate2_null_B_iqr_range=[float(n.B_null_iqr.min()), float(n.B_null_iqr.max())], gate2_pass=bool((n.B_null_iqr > 0).all() and np.isfinite(n.B_null_iqr).all()),
                 gate3_detection_rates={k: {str(i): r for i, r in v.items()} for k, v in g3.items()},
                 gate3_pass=bool(any(x < 1 for v in g3.values() for r in v.values() for x in r.values())),
                 gate4_seconds_total=float(sum(r[0]["seconds"] for r in R.values())), gate4_mean_seconds_unplanted=float(np.mean([u[0]["seconds"] for u in U])),
                 gate4_mean_seconds_planted=float(np.mean([R[q][0]["seconds"] for q, sp, _ in J if sp and q in R])))
    json.dump(gates, open(out + "/gates.json", "w"), indent=1, default=str); print(json.dumps(gates, indent=1, default=str))

if __name__ == "__main__":
    main(sys.argv[1])
