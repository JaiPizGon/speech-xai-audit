"""Paper figures (vector PDF) from results files only -> paper/figures/*.pdf (+ PNG previews in results/paper_previews).
Static print figures: no hover layer; identity is never colour-only (legends, markers, line styles; numbers in heat cells).
Palette: reference categorical slots in fixed order (#257de0, #f47230, #00b894, #f2a600, #ee7fac); diverging blue<->red with a
grey midpoint (#efefef) for AUROC around chance; validator not run here (Node unavailable), slots used in documented order.
Figure 1 uses a SYNTHETIC harmonic signal (no participant audio). Usage: PYTHONPATH=src .venv/bin/python scripts/paper_figures.py"""
import os, numpy as np, pandas as pd, yaml, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import beta

OUT = "paper/figures"; PRE = "results/paper_previews"; os.makedirs(OUT, exist_ok=True); os.makedirs(PRE, exist_ok=True)
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": BASE, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2, "pdf.fonttype": 42,
                     "axes.titlesize": 7.5, "axes.titlelocation": "left"})
ART = ["L1", "L1f", "L2", "L2c", "D1", "D2", "D3"]; LOC = ["L1", "L1f", "L2", "L2c"]
EXN = {"saliency": "Saliency", "ig_mean": "IG (mean baseline)", "ig": "IG (zero baseline)", "occlusion": "Occlusion"}

def save(fig, n):
    fig.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight"); fig.savefig(f"{PRE}/{n}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------- Figure 1: artifacts on a synthetic signal ----------
from sxa import artifacts, audio, explain
import torch
cfg = yaml.safe_load(open("configs/phase2.yaml")); sr = audio.SR; n = int(audio.SEG_S * sr); t = np.arange(n) / sr
rng = np.random.default_rng(0)
f0 = 120 + 25 * np.sin(2 * np.pi * .4 * t); ph = 2 * np.pi * np.cumsum(f0) / sr
env = (.15 + .85 * np.clip(np.sin(2 * np.pi * 1.6 * t), 0, None) ** .6) * np.clip((t - .3) / .05, 0, 1) * np.clip((4.99 - t) / .01, 0, 1)
x = sum(np.sin(k * ph) / k * np.exp(-((k * f0 - 700) / 1800) ** 2 / 2) for k in range(1, 40)) * env
x = x + .02 * rng.standard_normal(n) * env                                                 # broadband (aspiration-like) part up to 8 kHz
x = x + 1e-4 * rng.standard_normal(n); x = (x / audio.speech_rms(x) * 10 ** (-26 / 20)).astype(np.float32)
Xc = explain.stft(torch.as_tensor(x)[None]).abs()[0].numpy(); top = 20 * np.log10(Xc + 1e-6).max()   # one dB scale for all panels
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.2), sharex=True, sharey=True)
panels = [("clean", None, None)] + [(a, a, cfg["artifacts"][a]["rho_dose"]) for a in ART]
for a_, (lab, art, dose) in zip(ax.flat, panels):
    y, m = artifacts.plant(x, art, dose, "synthetic", 0) if art else (x, None)
    X = explain.stft(torch.as_tensor(y)[None]).abs()[0].numpy(); db = 20 * np.log10(X + 1e-6)
    im = a_.imshow(db - top, origin="lower", aspect="auto", cmap="Greys", vmin=-80, vmax=0, extent=[0, audio.SEG_S, 0, sr / 2000])
    a_.grid(False); a_.set_title(lab if not art else f"{lab} ({dose:g})")
    if m is not None and m.any():                                    # artifact interval (localized artifacts) as a bar above the panel
        on = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for s0, s1 in zip(on[::2], on[1::2]):
            a_.plot([s0 / sr, s1 / sr], [8.35, 8.35], color=S[1], lw=3, solid_capstyle="butt", clip_on=False)
for a_ in ax[1]: a_.set_xlabel("time (s)")
for a_ in ax[:, 0]: a_.set_ylabel("frequency (kHz)")
fig.tight_layout(rect=(0, .04, .93, 1))
cax = fig.add_axes([.945, .2, .012, .65]); cb = fig.colorbar(im, cax=cax); cb.set_label("dB re maximum", fontsize=6.5); cb.outline.set_visible(False)
fig.text(.01, .0, "Synthetic harmonic signal, not participant audio. Doses are the ρ-doses. Orange bars: artifact interval (localized artifacts).",
         fontsize=6, color=INK2)
save(fig, "fig_artifacts")

# ---------- Figure 2: detection by reliance bin ----------
BL = ["<.10", ".10-.30", ".30-.50", ">.50"]
rows = [(r, e) for r in ("phase2", "rep_hubert") for e in ("saliency", "ig_mean")]
fig, ax = plt.subplots(4, 3, figsize=(7.0, 6.6), sharex=True, sharey=True)
for i, (r, e) in enumerate(rows):
    b = pd.read_csv(f"results/{r}/stats/h1_matched_bins.csv"); b = b[b.context == "matched"]
    for j, s in enumerate("ABC"):
        a_ = ax[i, j]; x_ = b[(b.explainer == e) & (b.score == s)].set_index("reliance_bin").reindex(BL)
        def series(xs, r_, n_, col, mk, ls, lab):
            """Clopper-Pearson 95% bars; lines only between neighbouring bins with >= 3 models; hollow markers for n < 3."""
            r_, n_ = np.asarray(r_, float), np.asarray(n_, float)
            for k in range(4):
                if np.isnan(r_[k]) or np.isnan(n_[k]) or n_[k] == 0: continue
                kk, nn = int(round(r_[k] * n_[k])), int(n_[k])
                lo = 0. if kk == 0 else beta.ppf(.025, kk, nn - kk + 1); hi = 1. if kk == nn else beta.ppf(.975, kk + 1, nn - kk)
                a_.plot([xs[k]] * 2, [lo, hi], color=col, lw=1, alpha=.6)
                a_.plot(xs[k], r_[k], marker=mk, ms=5, color=col, mfc=col if n_[k] >= 3 else "white", ls="none")
            for k in range(3):
                if all(not np.isnan(n_[q]) and n_[q] >= 3 and not np.isnan(r_[q]) for q in (k, k + 1)):
                    a_.plot(xs[k:k + 2], r_[k:k + 2], color=col, ls=ls, lw=2)
            a_.plot([], [], color=col, marker=mk, ms=5, ls=ls, label=lab)
        series(np.arange(4), x_.rate_localized.values, x_.n_localized.values, S[0], "o", "-", "localized (L1, L1f, L2)")
        if s != "A":
            series(np.arange(4) + .08, x_.rate_diffuse.values, x_.n_diffuse.values, S[1], "s", "--", "diffuse (D1, D2, D3)")
        for k in range(4):
            nl = x_.n_localized.iloc[k]
            if not np.isnan(nl): a_.annotate(f"{int(nl)}" + ("" if s == "A" or np.isnan(x_.n_diffuse.iloc[k]) else f"/{int(x_.n_diffuse.iloc[k])}"),
                                             (k, -0.02), ha="center", va="top", fontsize=5.5, color=INK2)
        a_.set_ylim(-.14, 1.08); a_.set_xticks(range(4)); a_.set_xticklabels(BL)
        if i == 0: a_.set_title(f"score {s}" + (" (localized only)" if s == "A" else ""))
        if i == 3: a_.set_xlabel("reliance bin")
    ax[i, 0].set_ylabel(f"{'WavLM' if r == 'phase2' else 'HuBERT'}, {EXN[e]}\ndetection rate", fontsize=7)
h, l = ax[0, 1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, 1.0)); fig.text(.01, -.01, "Numbers under points: models per bin (localized/diffuse). Bars: 95% Clopper-Pearson intervals over models. Hollow markers: fewer than 3 models (not connected).", fontsize=6, color=INK2)
fig.tight_layout(); save(fig, "fig_detection")

# ---------- Figure 3: exposure-matched AUROC heat table ----------
cols = []
EXS = {"saliency": "saliency", "ig_mean": "IG (mean)", "ig": "IG (zero)", "occlusion": "occlusion"}   # short labels for this figure
def per_art(path, exps, tag):
    if not os.path.exists(path): return
    e_ = pd.read_csv(path); e_ = e_[(e_.context == "matched") & ~e_.group.isin(["localized", "diffuse"])]
    for e in exps:
        g = e_[e_.explainer == e]
        if len(g): cols.append((tag + "\n" + EXS.get(e, e), {(r.group, r.score): r.auroc_rho1_vs_rho05 for r in g.itertuples()}))
per_art("results/phase2/stats/exploratory_exposure.csv", ["saliency", "ig_mean"], "WavLM")
per_art("results/rep_hubert/stats/exploratory_exposure.csv", ["saliency", "ig_mean"], "HuBERT")
per_art("results/italian/stats/exploratory_exposure.csv", ["saliency", "ig_mean"], "Italian PVS")
per_art("results/neurovoz/stats/exploratory_exposure.csv", ["saliency", "ig_mean"], "NeuroVoz")
per_art("results/pass2/stats/exploratory_exposure.csv", ["ig", "occlusion"], "2nd pass")
he = pd.read_csv("results/h3/stats/h3_exposure.csv"); he = he[he.context == "matched"]
for t_, lab in [("gimeno:attn_time", "Gimeno\ntime attn."), ("gimeno:attn_embed", "Gimeno\nfeature attn."), ("recapd:attn", "RECA-PD\nattn.")]:
    g = he[he.type == t_]; cols.append((lab, {(r.art, r.score): r.auroc_rho1_vs_rho05 for r in g.itertuples()}))
rk = [(a, s) for a in ART for s in ("A", "B", "C") if not (s == "A" and a not in LOC)]
M = np.array([[c.get(k, np.nan) for _, c in cols] for k in rk])
cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"]); cmap.set_bad("white")
fig, a_ = plt.subplots(figsize=(1.0 + .62 * len(cols), .21 * len(rk) + .9))
a_.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto"); a_.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        a_.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                color=INK2 if np.isnan(v) else ("#ffffff" if abs(v - .5) > .38 else INK))
a_.set_xticks(range(len(cols))); a_.set_xticklabels([c for c, _ in cols], fontsize=6); a_.xaxis.tick_top()
a_.set_yticks(range(len(rk))); a_.set_yticklabels([f"{a} {s}" for a, s in rk], fontsize=6)
for y_ in np.cumsum([3 if a in LOC else 2 for a in ART])[:-1] - .5: a_.axhline(y_, color="#ffffff", lw=2)
for sp in a_.spines.values(): sp.set_visible(False)
a_.tick_params(length=0)
fig.text(.01, .0, "AUROC of the raw score, ρ = 1 versus ρ = 0.5 at the ρ-dose (1 = ρ = 1 models always score higher; 0.5 = chance; 0 = reversed).", fontsize=6, color=INK2)
fig.tight_layout(); save(fig, "fig_exposure")

# ---------- Figure 4: H3 rates with Clopper-Pearson intervals ----------
R3 = pd.read_csv("results/h3/stats/h3_rates.csv")
TY = [("wavlm:saliency", "WavLM saliency", "o"), ("wavlm:ig_mean", "WavLM IG", "s"), ("gimeno:attn_time", "Gimeno time attention", "^"),
      ("gimeno:attn_embed", "Gimeno feature attention", "D"), ("recapd:attn", "RECA-PD attention", "v")]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for a_, s in zip(ax, "ABC"):
    arts = LOC if s == "A" else ART
    for k, (t_, lab, mk) in enumerate(TY):
        g = R3[(R3.type == t_) & (R3.score == s)].set_index("art").reindex(arts)
        xs = np.arange(len(arts)) + (k - 2) * .13; ok = g.n_learned.fillna(0).values > 0
        if not ok.any(): continue
        lo = [beta.ppf(.025, r.n_detected, r.n_learned - r.n_detected + 1) if r.n_detected > 0 else 0 for r in g[ok].itertuples()]
        hi = [beta.ppf(.975, r.n_detected + 1, r.n_learned - r.n_detected) if r.n_detected < r.n_learned else 1 for r in g[ok].itertuples()]
        rt = g[ok].rate.values
        a_.errorbar(xs[ok], rt, yerr=[rt - np.array(lo), np.array(hi) - rt], fmt=mk, color=S[k], ms=4, lw=1, capsize=0, label=lab)
    a_.axhline(.5, color=INK2, lw=.8, ls=":"); a_.set_xticks(range(len(arts))); a_.set_xticklabels(arts); a_.set_ylim(-.05, 1.05)
    a_.set_title(f"score {s}" + (" (localized only)" if s == "A" else ""))
ax[0].set_ylabel("detection rate among learned models")
h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(.5, 1.0), fontsize=6.5)
fig.tight_layout(); save(fig, "fig_h3")

# ---------- Figure 5: faithfulness vs reliance ----------
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey="row")
for i, (r, name) in enumerate([("phase2", "WavLM"), ("rep_hubert", "HuBERT")]):
    d = pd.read_csv(f"results/{r}/cells_runs.csv"); f = pd.read_csv(f"results/{r}/faith_runs.csv")
    m = d[d.context == "matched"].drop_duplicates(["run", "explainer"]).merge(f, on=["run", "explainer"])
    for j, e in enumerate(["saliency", "ig_mean"]):
        a_ = ax[i, j]
        for k, (lab, arts, mk) in enumerate([("localized (L1, L1f, L2)", ["L1", "L1f", "L2"], "o"), ("diffuse (D1, D2, D3)", ["D1", "D2", "D3"], "s"), ("L2c (tail silence)", ["L2c"], "^")]):
            q = m[(m.explainer == e) & m.art.isin(arts)]
            a_.scatter(q.reliance, q.faith, s=10, color=S[k], marker=mk, edgecolor="white", linewidth=.4, label=lab)
        a_.axvline(.10, color=INK2, lw=.8, ls="--"); a_.set_title(f"{name}, {EXN[e]}")
        if i == 1: a_.set_xlabel("reliance")
    ax[i, 0].set_ylabel("faithfulness\n(insertion − deletion)")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0))
fig.tight_layout(); save(fig, "fig_faith")
print(sorted(os.listdir(OUT)))
