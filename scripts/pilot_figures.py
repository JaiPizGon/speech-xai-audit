"""Pilot figures from results/pilot/{cells_runs,nulls}.csv -> results/pilot/figures/*.pdf (+ .png previews).
Palette: reference categorical slots 1-3 (documented to pass all-pairs CVD checks); text in neutral inks."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = "results/pilot/figures"; os.makedirs(OUT, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
EXC = {"saliency": ("Saliency", C1, "o"), "ig": ("IG (zero baseline)", C2, "s"), "ig_mean": ("IG (mean-spectrum baseline)", C3, "^")}
ART = {"L1": ("L1 noise burst (localized)", C1), "D1": ("D1 low-pass (diffuse)", C2)}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 2, "pdf.fonttype": 42})
d = pd.read_csv("results/pilot/cells_runs.csv")
one = d[(d.explainer == "saliency") & (d.context == "matched")]
DOSES = {"L1": [-30, -15, 0], "D1": [7000, 5000, 3400]}
XL = {"L1": "burst level (dB re active-speech RMS)", "D1": "low-pass cutoff (Hz; stronger to the right)"}

def save(fig, n):
    fig.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{n}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Fig 1: reliance per run vs dose (rho=1, PD-linked), learned threshold and native 95th percentile
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
for a, (art, (lab, col)) in zip(ax, ART.items()):
    x = one[(one.art == art) & (one.rho == 1.0) & (one.linked == "PD")]
    for i, dose in enumerate(DOSES[art]):
        r = x[x.dose == dose]; j = np.linspace(-.12, .12, len(r))
        a.scatter(i + j, r.reliance, s=22, color=col, edgecolor="white", linewidth=.8, zorder=3, label="model (seed)" if i == 0 else None)
        a.plot([i - .2, i + .2], [r.reliance.mean()] * 2, color=INK, lw=2, label="mean" if i == 0 else None)
        a.plot([i - .2, i + .2], [r.native_p95.iloc[0]] * 2, color=INK2, lw=1.2, ls=":", label="unplanted models, 95th pct" if i == 0 else None)
    a.axhline(.10, color=INK2, lw=1, ls="--", label="learned threshold 0.10")
    a.set_xticks(range(3)); a.set_xticklabels(DOSES[art]); a.set_xlabel(XL[art]); a.set_title(lab, loc="left", fontsize=9)
ax[0].set_ylabel("reliance (AUROC aligned − conflicting)"); ax[0].legend(loc="upper left", fontsize=7)
save(fig, "fig1_reliance")

# Fig 2: detection rate by score and explainer (matched context, rho=1, PD-linked)
x = d[(d.context == "matched") & (d.rho == 1.0) & (d.linked == "PD")]
panels = [("L1", "A"), ("L1", "B"), ("L1", "C"), ("D1", "B"), ("D1", "C")]
fig, ax = plt.subplots(1, 5, figsize=(9, 2.4), sharey=True)
for a, (art, s) in zip(ax, panels):
    for e, (lab, col, mk) in EXC.items():
        r = x[(x.art == art) & (x.explainer == e)].groupby("dose")[s + "_detect"].mean().reindex(DOSES[art])
        a.plot(range(3), r.values + {"saliency": -.015, "ig": 0, "ig_mean": .015}[e], color=col, marker=mk, ms=5, label=lab)
    a.set_xticks(range(3)); a.set_xticklabels(DOSES[art]); a.set_ylim(-.05, 1.05)
    a.set_title(f"{art} · score {s}", loc="left", fontsize=9); a.set_xlabel("dB" if art == "L1" else "cutoff Hz")
ax[0].set_ylabel("detection rate (5 models)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0), fontsize=7.5)
save(fig, "fig2_detection")

# Fig 3: detection AUC vs evaluation nulls against reliance, per run (matched, all explainers)
x = d[d.context == "matched"]
fig, ax = plt.subplots(1, 3, figsize=(8, 2.6), sharey=True)
for a, s in zip(ax, "ABC"):
    for art, (lab, col) in ART.items():
        r = x[(x.art == art)].dropna(subset=[s + "_auc_vs_null"])
        if len(r): a.scatter(r.reliance, r[s + "_auc_vs_null"], s=14, color=col, edgecolor="white", linewidth=.6, alpha=.9, label=lab)
    a.axvline(.10, color=INK2, lw=1, ls="--"); a.axhline(.5, color=INK2, lw=.8, ls=":")
    a.set_xlabel("reliance"); a.set_title(f"score {s}" + (" (localized only)" if s == "A" else ""), loc="left", fontsize=9)
ax[0].set_ylabel("AUC vs 20 evaluation nulls"); ax[1].legend(loc="lower right", fontsize=7)
save(fig, "fig3_auc_vs_reliance")
print(sorted(os.listdir(OUT)))
