"""Markdown tables for PILOT_REPORT.md, generated from results/pilot/{cells,nulls}.csv (no hand-typed numbers)."""
import pandas as pd
c = pd.read_csv("results/pilot/cells.csv"); n = pd.read_csv("results/pilot/nulls.csv")
f = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
out = ["### Table 1. Learnability (saliency rows; reliance does not depend on the explainer)", "",
       "| artifact | dose | rho | linked | learned / 5 | reliance mean [seed 95% CI] | clean AUROC |", "|---|---|---|---|---|---|---|"]
for _, r in c[(c.explainer == "saliency") & (c.context == "matched")].iterrows():
    out.append(f"| {r.art} | {r.dose} | {r.rho} | {r.linked} | {r.learned} | {r.reliance:.3f} {r.reliance_seedCI} | {r.clean_auroc:.3f} |")
out += ["", "### Table 2. Detection rate (A / B / C, 5 models each) and mean AUC vs 20 evaluation nulls, matched context", "",
        "| artifact | dose | rho | linked | explainer | A rate | B rate | C rate | A AUC | B AUC | C AUC |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in c[c.context == "matched"].iterrows():
    out.append(f"| {r.art} | {r.dose} | {r.rho} | {r.linked} | {r.explainer} | {f(r.A_rate)} | {f(r.B_rate)} | {f(r.C_rate)} | {f(r.A_auc)} | {f(r.B_auc)} | {f(r.C_auc)} |")
out += ["", "### Table 3. Deployment context (reference-free C only meaningful if FA_C_same_inputs is low)", "",
        "| artifact | dose | explainer | C rate (rho 1, PD) | FA_C (clean inputs) | FA_C_same_inputs |", "|---|---|---|---|---|---|"]
dep = c[(c.context == "deployment") & (c.rho == 1.0) & (c.linked == "PD")]
nn = n[(n.context == "deployment") & (n.linked == "PD")]
for _, r in dep.iterrows():
    q = nn[(nn.art == r.art) & (nn.dose == r.dose) & (nn.explainer == r.explainer)].iloc[0]
    out.append(f"| {r.art} | {r.dose} | {r.explainer} | {f(r.C_rate)} | {q.FA_C:.2f} | {q.FA_C_same_inputs:.2f} |")
m = n[(n.context == "matched") & (n.linked == "PD")]
out += ["", "### Table 4. False alarms of the 20 evaluation nulls, matched context (thresholds from 100 calibration nulls)", "",
        f"FA_A range {m.FA_A.min():.2f}–{m.FA_A.max():.2f}; FA_B range {m.FA_B.min():.2f}–{m.FA_B.max():.2f}; FA_C range {m.FA_C.min():.2f}–{m.FA_C.max():.2f} "
        f"(over {len(m)} artifact×dose×explainer rows; one false alarm = 0.05). Null B distance median range "
        f"{n.B_null_median.min():.3f}–{n.B_null_median.max():.3f}, IQR range {n.B_null_iqr.min():.3f}–{n.B_null_iqr.max():.3f}."]
open("results/pilot/report_tables.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
