"""Phase-2 analysis from raw runs (analysis_plan sections 5-9 with Amendments 2-3). Same scores, thresholds and contexts as
the pilot (sxa.analyse_pilot); maps are loaded once per condition and conditions run in parallel.
Usage: python -m sxa.analyse_phase2 configs/phase2.yaml [N_PROCS]
Outputs (cfg out dir): cells_runs.csv (one row per planted run x explainer x context), nulls.csv, cells.csv, faith_runs.csv."""
import sys, os, json, yaml, numpy as np, pandas as pd
from multiprocessing import Pool
from . import scores, stats, assign
from .pilot import Corpus, key
from .phase2 import jobs, conditions, FRACS
from .artifacts import LOCALIZED

CFG = None; C = None; SP = None

def _init(cfg_path):
    global CFG, C, SP
    CFG = yaml.safe_load(open(cfg_path)); C = Corpus(CFG); SP = None

def meta_scores(p):
    d = np.load(p); return json.loads(str(d["meta"])), json.loads(str(d["scores"]))

def reliance(sc, k, label, linked):
    r = assign.test_roles(label, list(label), linked)
    mix = lambda z: {s: sc[k][s] if z[s] else sc["clean"][s] for s in z}
    return stats.reliance_ci(mix(r["aligned"]), mix(r["conflicting"]), label)

def cp(k, n, a=.05):
    from scipy.stats import beta
    return [0. if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1. if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))]

def A_auroc(tm, ids, masks, hop=None):
    hop = hop or scores.HOP                                    # H3 attention frames: cfg frame_hop = 320 (20 ms)
    return float(np.mean([scores.score_A(t, scores.frame_mask(masks[j], len(t), hop), rng=np.random.default_rng(int(i)))["auroc"]
                          for j, (i, t) in enumerate(zip(ids, tm))]))

def job_list(cfg):
    """jobs(cfg), restricted to the nulls listed in cfg "null_ids" (indices) when given (second pass; DECISIONS 2026-12-09 ~23:30)."""
    J = jobs(cfg)
    if "null_ids" in cfg:
        keep = {f"unplanted_s{i}" for i in cfg["null_ids"]}
        J = [j for j in J if j[1] is not None or j[0] in keep]
    return J

def do_condition(cond):
    art, dose = cond; cfg, c = CFG, C; out = cfg["out"]; k = key(art, dose)
    J = job_list(cfg); U = [n for n, s, _ in J if s is None]
    nr, nc, ne = cfg.get("null_split", [10, 100, 20])
    ref, cal, ev = U[:nr], U[nr:nr + nc], U[nr + nc:nr + nc + ne]
    cells = [(n, s) for n, s, _ in J if s and s["art"] == art and s["dose"] == dose and os.path.exists(f"{out}/runs/{n}.npz")]
    if not cells or not all(os.path.exists(f"{out}/runs/{u}.npz") for u in U):
        return [], []
    exps = cfg["explainers"]; L = {}; hop = cfg.get("frame_hop")
    csum = lambda e: (__import__("sxa.h3", fromlist=["attn_summaries"]).attn_summaries
                      if cfg.get("c_summaries", {}).get(e) == "attention" else scores.summaries)
    for u in U:
        d = np.load(f"{out}/runs/{u}.npz")
        L[u] = dict(sc=json.loads(str(d["scores"])), ids=d["ids"],
                    **{f"{q}|{e}": d[f"map|{q}|{e}"].astype(np.float32) for q in ("clean", k) for e in exps},
                    **({f"tm|{e}": d[f"tm|{k}|{e}"] for e in exps if f"tm|{k}|{e}" in d} if art in LOCALIZED else {}))
    ids = L[U[0]]["ids"]; spk_of = c.spk[ids]
    S = np.stack([scores.pooled_speech(x) for x in c.segs[ids]])
    masks = None
    if art in LOCALIZED:
        _, m = c.planted(art, dose, only=ids.tolist()); masks = m[ids]
    rows, nulls = [], []
    for linked in sorted(set(s["linked"] for _, s in cells)):
        native = [reliance(L[u]["sc"], k, c.label, linked)[0] for u in U]; thr_native = float(np.percentile(native, 95))
        al = assign.test_roles(c.label, list(c.label), linked)["aligned"]
        use_al = np.array([al[s] for s in spk_of], bool)
        for e in exps:
            for ctx in ("matched", "deployment"):
                cmap = (lambda P, Cl: P) if ctx == "matched" else (lambda P, Cl: np.where(use_al[:, None, None], P, Cl))
                um = {u: cmap(L[u][f"{k}|{e}"], L[u][f"clean|{e}"]) for u in U}
                mr = np.mean([um[u] for u in ref], 0)
                Cs = lambda P, _f=csum(e): _f(P, S).mean(0)
                getU = (lambda u: um[u]) if ctx == "matched" else (lambda u: L[u][f"clean|{e}"])
                cB, eB = [scores.cosine_distance(um[u], mr) for u in cal], [scores.cosine_distance(um[u], mr) for u in ev]
                cC, eC = np.array([Cs(getU(u)) for u in cal]), np.array([Cs(getU(u)) for u in ev])
                mu, sd = cC.mean(0), cC.std(0, ddof=1) + 1e-12
                loo = [np.abs((cC[i] - np.delete(cC, i, 0).mean(0)) / (np.delete(cC, i, 0).std(0, ddof=1) + 1e-12)).max() for i in range(len(cC))]
                z = lambda v: float(np.abs((v - mu) / sd).max())
                eCz = [z(v) for v in eC]; tB, tC = np.percentile(cB, 95), np.percentile(loo, 95)
                eCa = [z(Cs(um[u])) for u in ev]
                Anull = None
                if masks is not None and ctx == "matched" and f"tm|{e}" in L[U[0]]:
                    Acal = [A_auroc(L[u][f"tm|{e}"], ids, masks, hop) for u in cal]; Aev = [A_auroc(L[u][f"tm|{e}"], ids, masks, hop) for u in ev]
                    Anull = (np.percentile(Acal, 95), Aev)
                nB, nC = int((np.array(eB) > tB).sum()), int((np.array(eCz) > tC).sum())
                nulls.append(dict(art=art, dose=dose, linked=linked, explainer=e, context=ctx, n_cal=len(cal), n_eval=len(ev),
                                  FA_A=np.nan if Anull is None else float(np.mean(np.array(Anull[1]) > Anull[0])),
                                  FA_B=nB / len(ev), FA_B_ci=cp(nB, len(ev)), FA_C=nC / len(ev), FA_C_ci=cp(nC, len(ev)),
                                  FA_C_same_inputs=float(np.mean(np.array(eCa) > tC)), B_null_median=float(np.median(cB)),
                                  B_null_iqr=float(np.subtract(*np.percentile(cB, [75, 25]))), native_reliance_p95=thr_native))
                for n, s in cells:
                    if s["linked"] != linked:
                        continue
                    d = np.load(f"{out}/runs/{n}.npz"); sc = json.loads(str(d["scores"])); rel = reliance(sc, k, c.label, linked)
                    P = cmap(d[f"map|{k}|{e}"].astype(np.float32), d[f"map|clean|{e}"].astype(np.float32))
                    b = scores.cosine_distance(P, mr); cz = z(Cs(P))
                    row = dict(run=n, art=art, dose=dose, rho=s["rho"], linked=linked, explainer=e, context=ctx,
                               kind="localized" if art in LOCALIZED else "diffuse", reliance=rel[0], rel_lb95=rel[1], rel_lo=rel[2],
                               rel_hi=rel[3], native_p95=thr_native, learned=bool(rel[0] >= .10 and rel[1] > 0 and rel[0] > thr_native),
                               clean_auroc=stats.speaker_auroc(sc["clean"], c.label), B=b, B_detect=bool(b > tB), C=cz, C_detect=bool(cz > tC))
                    for nm, v, nul in (("B", b, eB), ("C", cz, eCz)):
                        row[nm + "_auc_vs_null"] = float(np.mean([(v > q) + .5 * (v == q) for q in nul]))
                    if Anull:
                        a_ = A_auroc(d[f"tm|{k}|{e}"], ids, masks, hop); row.update(A=a_, A_detect=bool(a_ > Anull[0]),
                                                                              A_auc_vs_null=float(np.mean([(a_ > q) + .5 * (a_ == q) for q in Anull[1]])))
                    rows.append(row)
    print("done", k, len(rows), flush=True)
    return rows, nulls

def faith_summary(fdel, fins):
    """Run-level normalised areas (trapezoid over FRACS). Each segment's curve is oriented by the sign of its own range
    (PD and HC logits have opposite signs) and the run is normalised by the MEAN absolute range over segments, so
    near-degenerate segments cannot dominate. deletion: oriented (f(q) - f(1)), lower = more faithful; insertion:
    oriented (f(q) - f(0)), higher = more faithful. Both are ~0..1 for monotone curves."""
    x = np.array(FRACS); out = {}
    for nm, F, lo, hi in (("del_auc", fdel, -1, 0), ("ins_auc", fins, 0, -1)):
        rng = F[:, hi] - F[:, lo]; G = (F - F[:, [lo]]) * np.sign(rng)[:, None]
        out[nm] = float(np.mean(np.trapezoid(G, x, axis=1)) / max(np.mean(np.abs(rng)), 1e-9))
        out[nm + "_mean_abs_range"] = float(np.mean(np.abs(rng)))
    out["faith"] = out["ins_auc"] - out["del_auc"]
    return out

def main(cfg_path, nproc=4):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]
    J = job_list(cfg); missing = [n for n, _, _ in J if not os.path.exists(f"{out}/runs/{n}.npz")]
    print(f"runs present {len(J) - len(missing)}/{len(J)}", flush=True)
    with Pool(nproc, initializer=_init, initargs=(cfg_path,)) as p:
        res = p.map(do_condition, conditions(cfg), chunksize=1)
    rows = [r for a, _ in res for r in a]; nulls = [r for _, b in res for r in b]
    df = pd.DataFrame(rows); df.to_csv(f"{out}/cells_runs.csv", index=False); pd.DataFrame(nulls).to_csv(f"{out}/nulls.csv", index=False)
    F = []
    for n, s, _ in J:
        if s is None or n in missing:
            continue
        d = np.load(f"{out}/runs/{n}.npz"); k = key(s["art"], s["dose"])
        for e in cfg["explainers"]:
            if f"fdel|{k}|{e}" not in d: continue            # H3 runs have no faithfulness curves
            F.append(dict(run=n, explainer=e, **faith_summary(d[f"fdel|{k}|{e}"], d[f"fins|{k}|{e}"])))
    pd.DataFrame(F).to_csv(f"{out}/faith_runs.csv", index=False)
    if len(df):
        for q in ("A_detect", "A_auc_vs_null"):
            if q not in df: df[q] = np.nan
        g = df.groupby(["art", "dose", "rho", "linked", "explainer", "context"], sort=False).agg(
            n=("run", "size"), learned=("learned", "sum"), reliance=("reliance", "mean"), clean_auroc=("clean_auroc", "mean"),
            A_rate=("A_detect", "mean"), B_rate=("B_detect", "mean"), C_rate=("C_detect", "mean"),
            A_auc=("A_auc_vs_null", "mean"), B_auc=("B_auc_vs_null", "mean"), C_auc=("C_auc_vs_null", "mean"))
        g.to_csv(f"{out}/cells.csv"); print(g.to_string())
    json.dump(dict(runs_present=len(J) - len(missing), runs_total=len(J), missing=missing[:20]), open(f"{out}/analysis_status.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
