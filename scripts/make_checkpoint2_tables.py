"""CHECKPOINT 2 tables, generated from results files only (no typed numbers). -> results/CHECKPOINT2_tables.md
Usage: PYTHONPATH=src python scripts/make_checkpoint2_tables.py"""
import json, pandas as pd

ARMS = [("WavLM Phase 2", "results/phase2"), ("HuBERT replication", "results/rep_hubert"),
        ("Gimeno CrossFull (H3)", "results/h3/gimeno"), ("RECA-PD M4 (H3)", "results/h3/recapd")]
out = []
def md(df):
    """Markdown table without optional dependencies; floats to 2 decimals."""
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "".join("\n| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))
f2 = lambda x: "" if pd.isna(x) else f"{x:.2f}"

# T1 arms
rows = []
for name, d in ARMS:
    c = pd.read_csv(f"{d}/cells_runs.csv"); c = c[(c.context == "matched") & (c.explainer == c.explainer.iloc[0])]
    for (rho, lk), g in c.groupby(["rho", "linked"]):
        rows.append({"arm": name, "rho": rho, "linked": lk, "models": len(g), "learned": int(g.learned.sum()),
                     "clean AUROC mean [min, max]": f"{g.clean_auroc.mean():.3f} [{g.clean_auroc.min():.3f}, {g.clean_auroc.max():.3f}]"})
    x = c[(c.rho == 1) & (c.linked == "PD")].groupby("art").agg(learned=("learned", "sum"), n=("run", "size"), rel=("reliance", "median"))
    rows.append({"arm": name, "rho": "per artifact, rho 1 PD", "linked": "", "models": "",
                 "learned": "; ".join(f"{a} {int(r.learned)}/{int(r.n)} (median rel {r.rel:.2f})" for a, r in x.iterrows()), "clean AUROC mean [min, max]": ""})
out += ["## T1. Study arms: learned models and clean speaker AUROC (matched-context rows; one row per model)", md(pd.DataFrame(rows))]
L_ = open("results/h3/bench_summary.txt").read().strip().splitlines()
out += ["H3 benchmark gate (results/h3/bench_summary.txt):\n```\n" + "\n".join(L_[-2:]) + "\n```"]

# T2 H1 models
rows = []
for name, d in ARMS[:2]:
    h = pd.read_csv(f"{d}/stats/h1_models.csv")
    for r in h.itertuples():
        rows.append({"arm": name, "context": r.context, "explainer": r.explainer, "score": r.score, "n": r.n, "detected": r.n_detected,
                     "status": r.status, "VB loc b (sd)": "" if pd.isna(r.bmm_loc_b) else f"{r.bmm_loc_b:.2f} ({r.bmm_loc_sd:.2f})",
                     "VB reliance b (sd)": "" if pd.isna(r.bmm_reliance_b) else f"{r.bmm_reliance_b:.2f} ({r.bmm_reliance_sd:.2f})",
                     "GLM loc p (Holm)": "" if pd.isna(r.glm_loc_p) else f"{r.glm_loc_p:.3g} ({f2(r.glm_loc_p_holm)})", "GLM status": r.glm_status})
out += ["## T2. H1 models: detect ~ reliance * kind + (1|artifact); loc = localized (L1, L1f, L2) vs diffuse (D1, D2, D3)", md(pd.DataFrame(rows))]

# T3 matched bins
rows = []
for name, d in ARMS[:2]:
    bn = pd.read_csv(f"{d}/stats/h1_matched_bins.csv"); bn = bn[(bn.context == "matched") & bn.score.isin(["B", "C"])]
    for r in bn.itertuples():
        rows.append({"arm": name, "explainer": r.explainer, "score": r.score, "reliance bin": r.reliance_bin,
                     "n loc / dif": f"{r.n_localized}/{int(r.n_diffuse)}", "rate loc": r.rate_localized, "rate dif": r.rate_diffuse,
                     "diff [95% CI]": f"{r.diff:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"})
out += ["## T3. H1 matched-reliance bins (matched context): detection rate localized - diffuse, bootstrap over models", md(pd.DataFrame(rows))]

# T4 H2
rows = []
for name, d in ARMS[:2]:
    h = pd.read_csv(f"{d}/stats/h2_models.csv"); s = pd.read_csv(f"{d}/stats/h2_spearman.csv")
    for r in h.itertuples():
        sp = s[(s.explainer == r.explainer) & (s.score == r.score)].iloc[0]
        rows.append({"arm": name, "explainer": r.explainer, "score": r.score, "n": r.n, "detected": r.n_detected, "status": r.status,
                     "VB faith b (sd)": "" if pd.isna(r.bmm_faith_b) else f"{r.bmm_faith_b:.2f} ({r.bmm_faith_sd:.2f})",
                     "VB faith p": f2(r.bmm_faith_p_two_sided), "GLM faith p": f2(r.glm_faith_p), "GLM status": r.glm_status,
                     "Spearman faith vs score AUC (p)": "" if pd.isna(sp.spearman_faith_auc) else f"{sp.spearman_faith_auc:.2f} ({sp.p:.3g})",
                     "Spearman faith vs reliance": f"{sp.spearman_faith_reliance:.2f}"})
out += ["## T4. H2: detect ~ faith + reliance + (1|artifact); faith = insertion - deletion area", md(pd.DataFrame(rows))]

# T5 H3 rates and pairs
R = pd.read_csv("results/h3/stats/h3_rates.csv")
R["cell"] = R.apply(lambda r: f"{r.n_detected}/{r.n_learned}", axis=1)
T = R.pivot_table(index=["art", "score"], columns="type", values="cell", aggfunc="first").reset_index()
out += ["## T5a. H3 detection among learned rho-1 PD models, matched context, two H3 doses (detected/learned)", md(T.fillna("n/a"))]
P = pd.read_csv("results/h3/stats/h3_pairs.csv")
out += ["## T5b. H3 pair verdicts (pre-specified rule; Holm within pair; sensitivity Holm over all pairs)",
        md(P[["pair", "n_tests", "sets_differ_scores", "supports_H3", "supports_H3_holm_all", "two_way", "att_only_fail", "posthoc_only_fail"]])]
S = json.load(open("results/h3/stats/h3_test.json"))
out += [f"Pairs supporting H3: {S['n_pairs_supporting']}/{S['n_pairs']} (Holm over all pairs: {S['n_pairs_supporting_holm_all']}/{S['n_pairs']})."]

# T6 exposure-matched
E = pd.read_csv("results/h3/stats/h3_exposure.csv"); E = E[E.context == "matched"]
E["v"] = E.apply(lambda x: f"{x.auroc_rho1_vs_rho05:.2f} ({x.detect_rate_rho1:.1f}/{x.detect_rate_rho05:.1f})", axis=1)
out += ["## T6a. Exposure-matched AUROC, rho 1 vs rho 0.5 at rho_dose, PD, matched context: AUROC (detect rate rho 1 / rho 0.5); 5 vs 5 models",
        md(E.pivot_table(index=["art", "score"], columns="type", values="v", aggfunc="first").reset_index().fillna("n/a"))]
rows = []
for name, d in ARMS[:2]:
    e = pd.read_csv(f"{d}/stats/exploratory_exposure.csv"); e = e[(e.context == "matched") & e.group.isin(["localized", "diffuse"])]
    for r in e.itertuples():
        rows.append({"arm": name, "explainer": r.explainer, "score": r.score, "group": r.group, "n rho1/rho0.5": f"{r.n_rho1}/{r.n_rho05}",
                     "AUROC [95% CI]": f"{r.auroc_rho1_vs_rho05:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]",
                     "detect rate rho1 / rho0.5": f"{r.detect_rate_rho1:.2f} / {r.detect_rate_rho05:.2f}"})
out += ["## T6b. Exposure-matched AUROC pooled within kind (WavLM: exploratory; HuBERT: pre-specified 2026-12-08 ~23:00)", md(pd.DataFrame(rows))]

e = pd.read_csv("results/rep_hubert/stats/exploratory_exposure.csv"); e = e[(e.context == "matched") & ~e.group.isin(["localized", "diffuse"])]
e["v"] = e.apply(lambda x: f"{x.auroc_rho1_vs_rho05:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}] ({x.detect_rate_rho1:.1f}/{x.detect_rate_rho05:.1f})", axis=1)
out += ["## T6c. HuBERT exposure-matched AUROC per artifact (pre-specified), matched context: AUROC [95% CI] (detect rate rho 1 / rho 0.5)",
        md(e.pivot_table(index=["group", "score"], columns="explainer", values="v", aggfunc="first").reset_index().fillna("n/a"))]

# T7 B on clean inputs + null false alarms
dB = pd.read_csv("results/phase2/diag_B_clean.csv")
out += ["## T7. Score B on CLEAN inputs (WavLM Phase 2 planted models; diagnostic, exploratory)",
        md(dB.groupby(["explainer", "rho"]).agg(models=("run", "size"), B_clean_detect_rate=("B_clean_detect", "mean")).reset_index())]
rows = []
for name, d in ARMS:
    n = pd.read_csv(f"{d}/nulls.csv"); n = n[n.context == "matched"]
    for e, g in n.groupby("explainer"):
        rows.append({"arm": name, "explainer": e, "conditions": len(g), "eval nulls each": int(g.n_eval.iloc[0]),
                     "FA_A mean": f2(g.FA_A.mean()), "FA_B mean": f2(g.FA_B.mean()), "FA_C mean": f2(g.FA_C.mean())})
out += ["## T8. False-alarm rates on held-out null models (matched context), mean over conditions", md(pd.DataFrame(rows))]

# T9 C identification
rows = []
for name, d in ARMS[:2]:
    s = pd.read_csv(f"{d}/c_ident_summary.csv")
    for r in s.itertuples():
        rows.append({"arm": name, "art": r.art, "explainer": r.explainer, "learned": r.n_learned, "C detect": r.C_detect,
                     "identified": f2(r.identified), "chance": f2(r.chance), "top summary (share)": f"{r.top_mode} ({r.top_mode_share:.2f})"})
out += ["## T9. Score C identification (exploratory): does the summary that fires match the artifact's expected signature?", md(pd.DataFrame(rows))]

open("results/CHECKPOINT2_tables.md", "w").write("# CHECKPOINT 2 tables (generated by scripts/make_checkpoint2_tables.py; do not edit)\n\n" + "\n\n".join(out) + "\n")
print("written results/CHECKPOINT2_tables.md")
