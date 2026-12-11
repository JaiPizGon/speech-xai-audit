"""Phase-2 figures from results/phase2/{cells_runs,nulls,faith_runs}.csv and results/phase2/stats/*.csv
-> results/phase2/figures/*.pdf (+ .png previews). Static print figures (no hover layer).
Palette: reference categorical slots 1-2 (documented to pass all-pairs CVD checks; Node unavailable, validator not run);
ordinal rho levels: one blue ramp, steps 250/400/550/700 (ordinal floor = step 250). Text in neutral inks."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "results/phase2"; OUT = f"{R}/figures"; os.makedirs(OUT, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RHO = {0.5: "#84b9f3", 0.75: "#338ced", 0.9: "#1b64be", 1.0: "#0e3d7e"}
EXN = {"saliency": "Saliency", "ig_mean": "IG (mean-spectrum baseline)"}
KIND = {"localized": ("localized (L1, L1f, L2)", C1, "o"), "diffuse": ("diffuse (D1, D2, D3)", C2, "s")}
ARTS = ["L1", "L1f", "L2", "L2c", "D1", "D2", "D3"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 2, "pdf.fonttype": 42})

def save(fig, n):
    fig.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{n}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Fig 4: detection rate by reliance bin, localized vs diffuse (matched context)
b = pd.read_csv(f"{R}/stats/h1_matched_bins.csv"); b = b[b.context == "matched"]
BL = ["<.10", ".10-.30", ".30-.50", ">.50"]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey=True, sharex=True)
for i, e in enumerate(["saliency", "ig_mean"]):
    for j, s in enumerate("ABC"):
        a = ax[i, j]; x = b[(b.explainer == e) & (b.score == s)].set_index("reliance_bin").reindex(BL)
        for k, (lab, col, mk) in KIND.items():
            if s == "A" and k == "diffuse":
                continue
            y = x[f"rate_{k}"].values
            a.plot(range(4), y + (0 if k == "localized" else .012), color=col, marker=mk, ms=5, label=lab)
        a.set_ylim(-.05, 1.08); a.set_xticks(range(4)); a.set_xticklabels(BL)
        if i == 0: a.set_title(f"score {s}" + (" (localized only)" if s == "A" else ""), loc="left", fontsize=8)
        if i == 1: a.set_xlabel("reliance bin")
    ax[i, 0].set_ylabel(f"{EXN[e]}\ndetection rate")
h, l = ax[0, 1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, 1.0), fontsize=7.5)
fig.tight_layout(); save(fig, "fig4_detection_by_reliance")

# Fig 5 (EXPLORATORY): score B distance by training association rho at rho_dose (PD-linked), vs unplanted median
d = pd.read_csv(f"{R}/cells_runs.csv"); nu = pd.read_csv(f"{R}/nulls.csv")
x = d[(d.context == "matched") & (d.linked == "PD")]
rd = {a: g[g.rho == 0.5].dose.iloc[0] for a, g in x.groupby("art")}
fig, ax = plt.subplots(2, 7, figsize=(9.5, 3.8), sharex=True)
for i, e in enumerate(["saliency", "ig_mean"]):
    for j, art in enumerate(ARTS):
        a = ax[i, j]; g = x[(x.art == art) & (x.dose == rd[art]) & (x.explainer == e)]
        for k, (rho, col) in enumerate(RHO.items()):
            r = g[g.rho == rho]; jit = np.linspace(-.12, .12, len(r))
            a.scatter(k + jit, r.B, s=16, color=col, edgecolor="white", linewidth=.6, zorder=3)
        nm = nu[(nu.art == art) & (nu.dose == rd[art]) & (nu.explainer == e) & (nu.context == "matched") & (nu.linked == "PD")]
        a.axhline(nm.B_null_median.iloc[0], color=INK2, lw=1, ls="--", label="unplanted models, median" if (i, j) == (0, 0) else None)
        a.set_yscale("log"); a.set_xticks(range(4)); a.set_xticklabels(["0.5", ".75", ".9", "1"], fontsize=7)
        if i == 0: a.set_title(f"{art} ({rd[art]:g})", loc="left", fontsize=8)
        if i == 1: a.set_xlabel("ρ")
    ax[i, 0].set_ylabel(f"B distance\n{EXN[e]}")
fig.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=7.5)
fig.tight_layout(); save(fig, "fig5_B_by_rho_exploratory")

# Fig 6: faithfulness vs reliance per planted model (matched; faithfulness is per model x explainer)
f = pd.read_csv(f"{R}/faith_runs.csv"); m = x.drop_duplicates(["run", "explainer"]).merge(f, on=["run", "explainer"])
m2 = d[(d.context == "matched")].drop_duplicates(["run", "explainer"]).merge(f, on=["run", "explainer"])
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for a, e in zip(ax, ["saliency", "ig_mean"]):
    for k, (lab, col, mk) in KIND.items():
        r = m2[(m2.explainer == e) & (m2.kind == k) & (m2.art != "L2c")]
        a.scatter(r.reliance, r.faith, s=12, color=col, marker=mk, edgecolor="white", linewidth=.5, alpha=.9, label=lab)
    r = m2[(m2.explainer == e) & (m2.art == "L2c")]
    a.scatter(r.reliance, r.faith, s=12, color=C3, marker="^", edgecolor="white", linewidth=.5, alpha=.9, label="L2c (duration control)")
    a.axvline(.10, color=INK2, lw=1, ls="--"); a.set_xlabel("reliance"); a.set_title(EXN[e], loc="left", fontsize=8)
ax[0].set_ylabel("faithfulness (insertion − deletion area)"); ax[1].legend(loc="best", fontsize=7)
fig.tight_layout(); save(fig, "fig6_faithfulness")
print(sorted(os.listdir(OUT)))
