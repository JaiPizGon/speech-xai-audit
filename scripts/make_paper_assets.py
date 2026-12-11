"""Paper numbers and tables, generated ONLY from results files and configs (PROTOCOL hard rule).
-> paper/macros.tex (\\R{key} lookups; a key that is not generated prints as a red TODO in the PDF) and paper/tables/*.tex
(tabular bodies; captions live in main.tex). Parts whose results do not exist yet (Italian PVS, second pass) are skipped,
so their keys stay TODO. Usage: PYTHONPATH=src .venv/bin/python scripts/make_paper_assets.py"""
import os, json, math, re, numpy as np, pandas as pd, yaml
from scipy.stats import beta, fisher_exact, norm

K = {}; T = {}
os.makedirs("paper/tables", exist_ok=True)
ex = os.path.exists
f2 = lambda x: "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"
f3 = lambda x: "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
pct = lambda x: f"{100 * x:.0f}"
def pv(p):
    if p is None or (isinstance(p, float) and math.isnan(p)): return "--"
    return "<0.001" if p < .001 else f"{p:.3f}"
def cp(k, n, a=.05):
    return (0. if k == 0 else beta.ppf(a / 2, k, n - k + 1), 1. if k == n else beta.ppf(1 - a / 2, k + 1, n - k))
def put(k, v): K[k] = str(v)
ART = ["L1", "L1f", "L2", "L2c", "D1", "D2", "D3"]
ARTN = {"L1": "L1 burst", "L1f": "L1f burst (fixed)", "L2": "L2 silence", "L2c": "L2c tail silence", "D1": "D1 low-pass",
        "D2": "D2 noise floor", "D3": "D3 gain"}
EXP = {"saliency": "Saliency", "ig_mean": "IG (mean)", "ig": "IG (zero)", "occlusion": "Occlusion", "attn_time": "Gimeno time attn.",
       "attn_embed": "Gimeno feature attn.", "attn": "RECA-PD attn."}

# ---------------- design constants (configs + code) ----------------
cfg = yaml.safe_load(open("configs/phase2.yaml"))
from sxa import audio, artifacts, explain, scores
from sxa.pilot import LAYERS
put("sr-khz", audio.SR // 1000); put("seg-s", audio.SEG_S); put("max-seg", cfg["max_seg"]); put("kfold", cfg["kfold"])
put("n-seeds", cfg["n_seeds"]); put("n-null", cfg["n_unplanted"]); put("n-explain", cfg["n_explain"])
put("ig-steps-mean", cfg["ig_steps_mean"]); put("ig-steps-zero", cfg["ig_steps_zero"]); put("burst-ms", int(artifacts.BURST_S * 1000))
put("nfft", explain.NFFT); put("hop", explain.HOP); put("win", explain.WIN); put("hop-ms", explain.HOP * 1000 // audio.SR)
put("win-ms", explain.WIN * 1000 // audio.SR); put("pool-f", 32); put("pool-t", 50)
put("layers", ", ".join(map(str, LAYERS))); put("null-ref", 10); put("null-cal", 100); put("null-eval", 20)
put("learn-thr", "0.10"); put("target-dbfs", -26); put("perm", 200)
fl = json.load(open("results/calib/fold_layers.json")); put("fold-layers", ", ".join(str(fl["layers"][str(f)]) for f in range(5)))
ds = json.load(open("results/calib/dose_selection.json"))["selection"]
put("targets", ", ".join(sorted(ds["L1"]["assignment"].keys(), key=float)))
UNIT = {"L1": "dB re speech RMS", "L1f": "dB re speech RMS", "L2": "s inserted", "L2c": "s at end", "D1": "Hz cut-off", "D2": "dB re speech RMS", "D3": "dB gain"}
rows = []
for a in ART:
    s = ds[a]; v = cfg["artifacts"][a]
    rows.append(f"{ARTN[a]} & {UNIT[a]} & {', '.join(f'{d:g}' for d in v['doses'])} & {v['rho_dose']:g} & "
                f"{', '.join(f2(s['mean_reliance'][str(d) if str(d) in s['mean_reliance'] else f'{d:g}']) for d in v['doses'])} \\\\")
T["artifacts"] = "\n".join(rows)

# ---------------- corpora ----------------
ms = json.load(open("results/mdvr_segments_summary.json"))  # written by scripts/mdvr_segments_summary.py from the segment cache
put("mdvr-spk", ms["speakers"]); put("mdvr-pd", ms["PD_speakers"]); put("mdvr-hc", ms["HC_speakers"]); put("mdvr-seg", ms["segments"])
nb = json.load(open("results/pilot/native_baselines.json"))
for g, k in [("bandwidth", "bw"), ("silence_only", "sil"), ("duration", "dur"), ("level", "lev"), ("duration+level+bandwidth", "all")]:
    put(f"mdvr-native-{k}", f2(nb[g]["auroc_mean_over_partitions"]))
    put(f"mdvr-native-{k}-ci", f"{f2(nb[g]['speaker_bootstrap_ci'][0])}--{f2(nb[g]['speaker_bootstrap_ci'][1])}")
if ex("results/italian/native/native_baselines.json"):
    it = json.load(open("results/italian/native/native_baselines.json")); ss = json.load(open("results/italian/segments_summary.json"))
    put("it-spk", ss["speakers"]); put("it-pd", ss["PD_speakers"]); put("it-hc", ss["HC_speakers"]); put("it-seg", ss["segments"])
    put("it-files", it["n"]["files"]); put("it-pd-44k", it["sample_rates_by_class"]["PD"].get("44100", 0))
    put("it-pd-16k", it["sample_rates_by_class"]["PD"].get("16000", 0)); put("it-hc-16k", it["sample_rates_by_class"]["HC"].get("16000", 0))
    put("it-bw-rule-hz", f"{it['bandwidth_decision']['decision']:.0f}"); put("it-top-min-khz", f"{it['bandwidth_decision']['min_top_occupied_hz'] / 1000:.1f}")
    for g, k in [("bandwidth", "bw"), ("silence_only", "sil"), ("duration", "dur"), ("level", "lev"), ("duration+level+bandwidth", "all")]:
        put(f"it-native-{k}", f2(it[g]["auroc_mean_over_partitions"]))
        put(f"it-native-{k}-ci", f"{f2(it[g]['speaker_bootstrap_ci'][0])}--{f2(it[g]['speaker_bootstrap_ci'][1])}")

if ex("results/neurovoz/native/native_baselines.json"):   # NeuroVoz replication (DECISIONS 2026-12-10 16:10)
    nv = json.load(open("results/neurovoz/native/native_baselines.json")); sn = json.load(open("results/neurovoz/segments_summary.json"))
    put("nv-spk", sn["speakers"]); put("nv-pd", sn["PD_speakers"]); put("nv-hc", sn["HC_speakers"]); put("nv-seg", sn["segments"])
    put("nv-dropped", sn["dropped_no_segments"]); put("nv-files", nv["n"]["files"]); put("nv-nometa", nv["n"]["speakers_without_metadata"])
    _srs = {r for g in nv["sample_rates_by_class"].values() for r in g}; assert len(_srs) == 1; put("nv-sr-khz", f"{int(next(iter(_srs))) / 1000:g}")
    for g in ("PD", "HC"):
        put(f"nv-age-{g.lower()}", f"{nv['age_by_class'][g]['mean']:.1f}"); put(f"nv-age-{g.lower()}-sd", f"{nv['age_by_class'][g]['sd']:.1f}")
        put(f"nv-age-{g.lower()}-n", nv["age_by_class"][g]["n"])
        put(f"nv-top-min-{g.lower()}-khz", f"{nv['bandwidth_decision']['top_occupied_by_class_min'][g] / 1000:.1f}")
    put("nv-bw-rule-hz", f"{nv['bandwidth_decision']['rule_value']:.0f}")
    for g, k in [("bandwidth", "bw"), ("silence_only", "sil"), ("duration", "dur"), ("level", "lev"), ("duration+level+bandwidth", "all"),
                 ("demographics_only(age, sex)", "demo")]:
        put(f"nv-native-{k}", f2(nv[g]["auroc_mean_over_partitions"]))
        put(f"nv-native-{k}-ci", f"{f2(nv[g]['speaker_bootstrap_ci'][0])}--{f2(nv[g]['speaker_bootstrap_ci'][1])}")
    _tc = yaml.safe_load(open("configs/neurovoz.yaml")); put("nv-null-n", _tc["n_unplanted"])

# ---------------- arms: learned models, reliance, clean AUROC ----------------
ARMS = [("wavlm", "results/phase2", "WavLM (MDVR)"), ("hubert", "results/rep_hubert", "HuBERT (MDVR)"),
        ("italian", "results/italian", "WavLM (Italian PVS)"), ("neurovoz", "results/neurovoz", "WavLM (NeuroVoz)"), ("gimeno", "results/h3/gimeno", "Gimeno-G\\'omez et al."),
        ("recapd", "results/h3/recapd", "RECA-PD")]
D = {}
for k, d, _ in ARMS:
    if ex(f"{d}/cells_runs.csv"):
        D[k] = pd.read_csv(f"{d}/cells_runs.csv")
rows = []
for k, d, name in ARMS:
    if k not in D: continue
    c = D[k]; c = c[(c.context == "matched") & (c.explainer == c.explainer.iloc[0])]
    r1 = c[(c.rho == 1) & (c.linked == "PD")]; r05 = c[(c.rho == 0.5) & (c.linked == "PD")]
    put(f"{k}-planted", c.run.nunique()); put(f"{k}-rho1", len(r1)); put(f"{k}-rho1-learned", int(r1.learned.sum()))
    put(f"{k}-rho05", len(r05)); put(f"{k}-rho05-learned", int(r05.learned.sum()))
    put(f"{k}-clean-auroc-min", f2(c.clean_auroc.min())); put(f"{k}-clean-auroc-max", f2(c.clean_auroc.max()))
    put(f"{k}-clean-auroc-mean", f2(c.clean_auroc.mean()))
    put(f"{k}-rho05-rel-max", f2(r05.reliance.max()) if len(r05) else "--")
    cells = []
    for a in ART:
        g = r1[r1.art == a]
        if len(g):
            cells.append(f"{int(g.learned.sum())}/{len(g)} ({f2(g.reliance.median())})")
            put(f"{k}-{a}-learned", f"{int(g.learned.sum())}/{len(g)}"); put(f"{k}-{a}-rel", f2(g.reliance.median()))
        else:
            cells.append("--")
    rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
T["learned"] = "\n".join(rows)
w = D["wavlm"]; wm = w[(w.context == "matched") & (w.explainer == "saliency")]
put("wavlm-rho075-learned", int(wm[(wm.rho == .75)].learned.sum())); put("wavlm-rho075", int((wm.rho == .75).sum()))
put("wavlm-rho09-learned", int(wm[(wm.rho == .9)].learned.sum())); put("wavlm-hc-learned", int(wm[(wm.linked == "HC")].learned.sum()))
put("wavlm-hc", int((wm.linked == "HC").sum()))

# ---------------- non-specificity of B/C ----------------
for k, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert")]:
    b = pd.read_csv(f"{d}/stats/h1_matched_bins.csv"); b = b[b.context == "matched"]
    for e in ("saliency", "ig_mean"):
        for s in "ABC":
            r = b[(b.explainer == e) & (b.score == s) & (b.reliance_bin == "<.10")]
            if len(r):
                put(f"{k}-{e}-{s}-low-loc", f2(r.rate_localized.iloc[0]))
                if not math.isnan(r.rate_diffuse.iloc[0]): put(f"{k}-{e}-{s}-low-dif", f2(r.rate_diffuse.iloc[0]))
            r = b[(b.explainer == e) & (b.score == s) & (b.reliance_bin == ">.50")]
            if len(r): put(f"{k}-{e}-{s}-high-loc", f2(r.rate_localized.iloc[0]))
dB = pd.read_csv("results/phase2/diag_B_clean.csv")
put("wavlm-Bclean-rate", f2(dB.B_clean_detect.mean())); put("wavlm-Bclean-n", dB.run.nunique())
NU = {}
for k, d, _ in ARMS:
    if ex(f"{d}/nulls.csv"):
        n = pd.read_csv(f"{d}/nulls.csv"); n = n[n.context == "matched"]; NU[k] = n
        for e, g in n.groupby("explainer"):
            for s in "ABC":
                v = g[f"FA_{s}"].dropna()
                if len(v): put(f"{k}-{e}-FA{s}", f2(v.mean()))
fa = pd.concat([n for k_, n in NU.items() if k_ != "neurovoz"]); put("FA-B-min", f2(fa.groupby("explainer").FA_B.mean().min())); put("FA-B-max", f2(fa.groupby("explainer").FA_B.mean().max()))
put("FA-C-min", f2(fa.groupby("explainer").FA_C.mean().min())); put("FA-C-max", f2(fa.groupby("explainer").FA_C.mean().max()))
put("n-eval", int(fa.n_eval.iloc[0]))
# all-detected among learned rho-1 models (WavLM)
for e in ("saliency", "ig_mean"):
    x = wm if e == "saliency" else w[(w.context == "matched") & (w.explainer == e)]
    L = x[(x.rho == 1) & (x.linked == "PD") & x.learned]
    for s in "BC":
        put(f"wavlm-{e}-{s}-learned-rate", f2(L[f"{s}_detect"].mean()))
    put(f"wavlm-{e}-A-learned-rate", f2(L[L.art.isin(["L1", "L1f", "L2"])].A_detect.mean()))   # localized = L1, L1f, L2 (L2c separate)
    put(f"wavlm-{e}-A-L2c-learned-rate", f2(L[L.art == "L2c"].A_detect.mean()))

# ---------------- H1 ----------------
HC1 = {}
if ex("results/review/h1_centred.csv"):   # post hoc refit with reliance centred (DECISIONS 2026-12-10 self-review (a))
    for r_ in pd.read_csv("results/review/h1_centred.csv").itertuples():
        if not pd.isna(r_.bmm_loc_b): HC1.setdefault((r_.arm, r_.explainer, r_.score), {})[round(r_.centre, 2)] = f"{f2(r_.bmm_loc_b)} ({f2(r_.bmm_loc_sd)})"
rows = []
for k, d, name in [("wavlm", "results/phase2", "WavLM"), ("hubert", "results/rep_hubert", "HuBERT"), ("italian", "results/italian", "WavLM, Italian PVS"),
                   ("neurovoz", "results/neurovoz", "WavLM, NeuroVoz")]:
    if not ex(f"{d}/stats/h1_models.csv"): continue
    h = pd.read_csv(f"{d}/stats/h1_models.csv"); h = h[h.context == "matched"]
    for _, r in h.iterrows():
        key = f"h1-{k}-{r.explainer}-{r.score}"
        put(key + "-n", r.n); put(key + "-det", r.n_detected)
        if not pd.isna(r.get("bmm_loc_b", np.nan)): put(key + "-locb", f2(r.bmm_loc_b)); put(key + "-locsd", f2(r.bmm_loc_sd))
        if not pd.isna(r.get("bmm_reliance_b", np.nan)): put(key + "-relb", f2(r.bmm_reliance_b)); put(key + "-relsd", f2(r.bmm_reliance_sd))
        if not pd.isna(r.get("glm_loc_p_holm", np.nan)): put(key + "-holm", pv(r.glm_loc_p_holm))
        sep_ = str(r.get("glm_status", "")).startswith("separation")
        put(key + "-sep", "yes" if sep_ else "no")
        if r.score == "A": continue                                   # A (localized only) has no kind contrast; in text
        if str(r.status).startswith("not estimable"):
            rows.append(f"{name} & {EXP[r.explainer]} & {r.score} & {r.n_detected}/{r.n} & \\multicolumn{{5}}{{c}}{{not estimable (all detected)}} \\\\")
            continue
        hc_ = HC1.get((k, r.explainer, r.score), {})
        ib, isd = r.get("bmm_reliance:loc_b", np.nan), r.get("bmm_reliance:loc_sd", np.nan)
        dag = "$^\\dagger$" if sep_ else ""; hp = "--" if pd.isna(r.glm_loc_p_holm) else pv(r.glm_loc_p_holm)
        rows.append(f"{name} & {EXP[r.explainer]} & {r.score} & {r.n_detected}/{r.n} & {f2(r.bmm_loc_b)} ({f2(r.bmm_loc_sd)}) & "
                    f"{hc_.get(0.1, '--')} & {hc_.get(0.5, '--')} & {f2(ib)} ({f2(isd)}) & "
                    f"{hp}{dag} \\\\")
T["h1"] = "\n".join(rows)
rows = []
for k, d, name in [("wavlm", "results/phase2", "WavLM"), ("hubert", "results/rep_hubert", "HuBERT"), ("neurovoz", "results/neurovoz", "WavLM, NeuroVoz")]:
    b = pd.read_csv(f"{d}/stats/h1_matched_bins.csv"); b = b[(b.context == "matched") & b.score.isin(["B", "C"])]
    for r in b.itertuples():
        put(f"bin-{k}-{r.explainer}-{r.score}-{r.reliance_bin}", f"{f2(r.diff)} [{f2(r.ci_lo)}, {f2(r.ci_hi)}]")
        rows.append(f"{name} & {EXP[r.explainer]} & {r.score} & {r.reliance_bin.replace('<', '$<$').replace('>', '$>$')} & {r.n_localized}/{int(r.n_diffuse)} & "
                    f"{f2(r.rate_localized)} & {f2(r.rate_diffuse)} & {f2(r.diff)} [{f2(r.ci_lo)}, {f2(r.ci_hi)}] \\\\")
T["h1bins"] = "\n".join(rows)

# ---------------- H2 ----------------
rows = []
for k, d, name in [("wavlm", "results/phase2", "WavLM"), ("hubert", "results/rep_hubert", "HuBERT"), ("italian", "results/italian", "WavLM, Italian PVS"),
                   ("neurovoz", "results/neurovoz", "WavLM, NeuroVoz")]:
    if not ex(f"{d}/stats/h2_models.csv"): continue
    h = pd.read_csv(f"{d}/stats/h2_models.csv"); s = pd.read_csv(f"{d}/stats/h2_spearman.csv")
    for r in h.itertuples():
        sp = s[(s.explainer == r.explainer) & (s.score == r.score)].iloc[0]; key = f"h2-{k}-{r.explainer}-{r.score}"
        if not pd.isna(r.bmm_faith_b):
            put(key + "-b", f2(r.bmm_faith_b)); put(key + "-sd", f2(r.bmm_faith_sd)); put(key + "-p", pv(r.bmm_faith_p_two_sided))
        put(key + "-rho-rel", f2(sp.spearman_faith_reliance))
        if not pd.isna(sp.spearman_faith_auc): put(key + "-rho-auc", f2(sp.spearman_faith_auc))
        est = "not estimable" if str(r.status).startswith("not estimable") else f"{f2(r.bmm_faith_b)} ({f2(r.bmm_faith_sd)})"
        sep = "$^\\dagger$" if str(getattr(r, "glm_status", "")).startswith("separation") and not pd.isna(r.bmm_faith_b) else ""
        rows.append(f"{name} & {EXP[r.explainer]} & {r.score} & {r.n_detected}/{r.n} & {est}{sep} & "
                    f"{pv(r.bmm_faith_p_two_sided) if not pd.isna(r.bmm_faith_b) else '--'} & "
                    f"{'--' if pd.isna(sp.spearman_faith_auc) else f2(sp.spearman_faith_auc)} & {f2(sp.spearman_faith_reliance)} \\\\")
    put(f"h2-{k}-faithrel-min", f2(s.spearman_faith_reliance.min())); put(f"h2-{k}-faithrel-max", f2(s.spearman_faith_reliance.max()))
    hh = h.dropna(subset=["bmm_faith_p_two_sided"]); put(f"h2-{k}-n-est", len(hh)); put(f"h2-{k}-n-sig", int((hh.bmm_faith_p_two_sided < .05).sum()))
    put(f"h2-{k}-pmin", pv(hh.bmm_faith_p_two_sided.min())); put(f"h2-{k}-pmax", f2(hh.bmm_faith_p_two_sided.max()))
T["h2"] = "\n".join(rows)

# ---------------- exposure-matched (pooled within kind) ----------------
rows = []
for k, d, name in [("wavlm", "results/phase2", "WavLM"), ("hubert", "results/rep_hubert", "HuBERT"), ("italian", "results/italian", "WavLM, Italian PVS"),
                   ("neurovoz", "results/neurovoz", "WavLM, NeuroVoz"), ("pass2", "results/pass2", "WavLM, second pass")]:
    p = f"{d}/stats/exploratory_exposure.csv"
    if not ex(p): continue
    e_ = pd.read_csv(p); e_ = e_[e_.context == "matched"]
    for r in e_.itertuples():
        put(f"exp-{k}-{r.explainer}-{r.score}-{r.group}", f"{f2(r.auroc_rho1_vs_rho05)} [{f2(r.ci_lo)}, {f2(r.ci_hi)}]")
        put(f"exp-{k}-{r.explainer}-{r.score}-{r.group}-rates", f"{f2(r.detect_rate_rho1)}/{f2(r.detect_rate_rho05)}")
    pe = e_[~e_.group.isin(["localized", "diffuse"])]
    for e, g in pe.groupby("explainer"):
        for s, gs in g.groupby("score"):
            put(f"exp-{k}-{e}-{s}-n1", int((gs.auroc_rho1_vs_rho05 >= .999).sum())); put(f"exp-{k}-{e}-{s}-nart", len(gs))
H3E = pd.read_csv("results/h3/stats/h3_exposure.csv"); H3E = H3E[H3E.context == "matched"]
for r in H3E.itertuples():
    t = r.type.replace(":", "-"); put(f"h3exp-{t}-{r.art}-{r.score}", f2(r.auroc_rho1_vs_rho05))
    put(f"h3exp-{t}-{r.art}-{r.score}-rates", f"{f2(r.detect_rate_rho1)}/{f2(r.detect_rate_rho05)}")
for t, g in H3E.groupby("type"):
    t2 = t.replace(":", "-")
    for s, gs in g.groupby("score"):
        put(f"h3exp-{t2}-{s}-min", f2(gs.auroc_rho1_vs_rho05.min())); put(f"h3exp-{t2}-{s}-max", f2(gs.auroc_rho1_vs_rho05.max()))
        put(f"h3exp-{t2}-{s}-rho05rate-min", f2(gs.detect_rate_rho05.min())); put(f"h3exp-{t2}-{s}-rho05rate-max", f2(gs.detect_rate_rho05.max()))
        put(f"h3exp-{t2}-{s}-n1", int((gs.auroc_rho1_vs_rho05 >= .999).sum())); put(f"h3exp-{t2}-{s}-nart", len(gs))

# ---------------- H3 ----------------
R3 = pd.read_csv("results/h3/stats/h3_rates.csv"); P3 = pd.read_csv("results/h3/stats/h3_pairs.csv"); S3 = json.load(open("results/h3/stats/h3_test.json"))
put("h3-pairs", S3["n_pairs"]); put("h3-pairs-support", S3["n_pairs_supporting"]); put("h3-pairs-support-all", S3["n_pairs_supporting_holm_all"])
put("h3-pairs-twoway", int(P3.two_way.sum()))
TY = ["wavlm:saliency", "wavlm:ig_mean", "gimeno:attn_time", "gimeno:attn_embed", "recapd:attn"]
rows = []
for a in ART:
    for s in "ABC":
        g = R3[(R3.art == a) & (R3.score == s)].set_index("type")
        if not len(g): continue
        cells = [f"{int(g.loc[t, 'n_detected'])}/{int(g.loc[t, 'n_learned'])}" if t in g.index else "--" for t in TY]
        rows.append(f"{ARTN[a]} & {s} & " + " & ".join(cells) + " \\\\")
        for t in TY:
            if t in g.index: put(f"h3-{t.replace(':', '-')}-{a}-{s}", f"{int(g.loc[t, 'n_detected'])}/{int(g.loc[t, 'n_learned'])}")
T["h3"] = "\n".join(rows)
for t in TY:
    g = R3[(R3.type == t) & (R3.n_learned > 0)]
    put(f"h3-{t.replace(':', '-')}-nfail", int((g.rate < .5).sum())); put(f"h3-{t.replace(':', '-')}-ncells", len(g))
    gb = g[g.score == "B"]; put(f"h3-{t.replace(':', '-')}-B-nfail", int((gb.rate < .5).sum())); put(f"h3-{t.replace(':', '-')}-B-ncells", len(gb))

# ---------------- C identification (exploratory) ----------------
for k, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]:
    p = f"{d}/c_ident_summary.csv"
    if not ex(p): continue
    ci = pd.read_csv(p)
    for r in ci.itertuples():
        if not pd.isna(r.identified): put(f"cid-{k}-{r.art}-{r.explainer}", f2(r.identified))
        put(f"cid-{k}-{r.art}-{r.explainer}-top", r.top_mode.replace("_", " ").replace("freq ", "frequency "))

# ---------------- precision analysis (exact computations, no data) ----------------
for k, n in [(10, 10), (5, 5), (0, 10)]:
    lo, hi = cp(k, n); put(f"cp-{k}-{n}", f"{f2(lo)}--{f2(hi)}")
def fisher_power(p1, p0, n, a=.05):
    from scipy.stats import binom
    pw = 0.
    for x1 in range(n + 1):
        for x0 in range(n + 1):
            if fisher_exact([[x1, n - x1], [x0, n - x0]])[1] < a: pw += binom.pmf(x1, n, p1) * binom.pmf(x0, n, p0)
    return pw
md = next(d for d in np.arange(.05, 1.0001, .05) if fisher_power(min(1, .5 + d / 2), max(0, .5 - d / 2), 10) >= .8)
put("mdd-fisher-10", f2(md))
def hm_se(A, n1, n0):
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return math.sqrt((A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n1 * n0))
for A in (.90, .70):
    put(f"hm-ci-{int(A * 100)}", f"{f2(A - 1.96 * hm_se(A, int(K['mdvr-pd']), int(K['mdvr-hc'])))}--{f2(min(1, A + 1.96 * hm_se(A, int(K['mdvr-pd']), int(K['mdvr-hc']))))}")

# ---------------- second pass / Italian specific (only if analysed) ----------------
for k, d in [("pass2", "results/pass2"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]:
    if k not in D and ex(f"{d}/cells_runs.csv"): D[k] = pd.read_csv(f"{d}/cells_runs.csv")
    if k not in D: continue
    x = D[k]; x = x[x.context == "matched"]
    for e, g in x.groupby("explainer"):
        L = g[(g.rho == 1) & g.learned]; N = g[g.rho == 0.5]
        for s in "ABC":
            L_, N_ = (L[L.art.isin(["L1", "L1f", "L2"])], N[N.art.isin(["L1", "L1f", "L2"])]) if s == "A" else (L, N)  # localized only
            v = L_[f"{s}_detect"].dropna() if f"{s}_detect" in L_ else []
            if len(v): put(f"{k}-{e}-{s}-learned-rate", f2(v.mean())); put(f"{k}-{e}-{s}-learned-n", len(v))
            v = N_[f"{s}_detect"].dropna() if f"{s}_detect" in N_ else []
            if len(v): put(f"{k}-{e}-{s}-rho05-rate", f2(v.mean()))
    if k in NU:
        for e, g in NU[k].groupby("explainer"):
            for s in "ABC":
                v = g[f"FA_{s}"].dropna()
                if len(v): put(f"{k}-{e}-FA{s}", f2(v.mean()))


# ---------------- Italian PVS and NeuroVoz: rho-1 models below the learning threshold ----------------
for k in ("italian", "neurovoz"):
    if k not in D: continue
    x = D[k]; x = x[(x.context == "matched") & (x.rho == 1) & (x.linked == "PD")]
    u = x[(x.explainer == "saliency") & ~x.learned.astype(bool)]
    put(f"{k}-unl-n", len(u)); put(f"{k}-unl-rel-min", f3(u.reliance.min())); put(f"{k}-unl-rel-max", f3(u.reliance.max()))
    put(f"{k}-unl-gtp95", int((u.reliance > u.native_p95).sum())); put(f"{k}-unl-lbpos", int((u.rel_lb95 > 0).sum()))
    put(f"{k}-unl-lbpos-arts", ", ".join(sorted(u[u.rel_lb95 > 0].art.unique()))); put(f"{k}-unl-arts", ", ".join(sorted(u.art.unique())))
    for e, g in x[~x.learned.astype(bool)].groupby("explainer"):
        for s_ in "ABC":
            g_ = g[g.art.isin(["L1", "L1f", "L2"])] if s_ == "A" else g          # localized = L1, L1f, L2
            v = g_[f"{s_}_detect"].dropna()
            if len(v): put(f"{k}-{e}-{s_}-unl-rate", f2(v.mean())); put(f"{k}-{e}-{s_}-unl-n", len(v))

# ---------------- owed-experiment design, H3 benchmark ----------------
ic = yaml.safe_load(open("configs/italian.yaml")); pc = yaml.safe_load(open("configs/pass2.yaml"))
put("owed-null-n", ic["n_unplanted"]); put("owed-null-ref", ic["null_split"][0]); put("owed-null-cal", ic["null_split"][1]); put("owed-null-eval", ic["null_split"][2])
assert len(pc["null_ids"]) == ic["n_unplanted"] and pc["null_split"] == ic["null_split"]
put("occl-bands", pc["occl_bands"]); put("occl-bins", pc["occl_bins"])
from sxa.h3 import GROUPS, FEATS
put("dv-nfeat", int(GROUPS[-1])); put("dv-groups", ", ".join(f"{n} {d}" for n, d in FEATS)); put("dv-ngroups", len(FEATS))
bs = pd.read_csv("results/h3/bench_summary.csv")
for fam in ("gimeno", "recapd"):
    put(f"bench-{fam}", f3(bs[(bs.family == fam) & bs.run.str.contains("null")].clean_auroc.mean()))
gate = re.search(r"gate >= ([0-9.]+)", open("results/h3/bench_summary.txt").read()).group(1); put("bench-gate", f"{float(gate):.2f}")
put("bench-nnull", int(bs[(bs.family == "gimeno") & bs.run.str.contains("null")].shape[0]))
he = pd.read_csv("results/h3/stats/h3_exposure.csv"); put("exp-n1", int(he.n_rho1.max())); put("exp-n05", int(he.n_rho05.max()))


# ---------------- self-review additions (DECISIONS 2026-12-10, post hoc unless stated) ----------------
import inspect as _insp
from sxa.model import Head as _Head, train_head as _th
from sxa.pilot import choose_layer as _cl
from sxa.phase2 import FRACS as _FR
from sxa.stats_phase2 import NB as _NB
_hd = _insp.signature(_Head.__init__).parameters; _tp = _insp.signature(_th).parameters
put("head-hid", _hd["hid"].default); put("head-drop", _hd["p"].default); put("head-lr", f"{_tp['lr'].default:g}")
put("head-wd", f"{_tp['wd'].default:g}"); put("head-epochs", _tp["epochs"].default); put("inner-folds", _insp.signature(_cl).parameters["nin"].default)
put("faith-fracs", ", ".join(f"{q:g}" for q in _FR)); put("nboot", _NB)
cc = yaml.safe_load(open("configs/calib.yaml")); put("calib-seeds", cc["n_seeds"]); put("calib-nulls", cc["n_null"])
_h3 = open("src/sxa/h3.py").read()
put("h3-epochs", re.search(r"epochs=(\d+)", _h3).group(1)); put("h3-maxlr", re.search(r"max_lr=([0-9.e-]+)", _h3).group(1))
put("h3-batch", re.search(r"perm\[b0:b0 \+ (\d+)\]", _h3).group(1))
for arm, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]:
    if not ex(f"{d}/layers.json"): continue                      # written by scripts/logit_shift.py from the run files
    pats = json.load(open(f"{d}/layers.json"))["layer_patterns"]
    if len(pats) == 1:
        lay = pats[0]; put(f"layers-{arm}", ", ".join(map(str, lay))); put(f"layer0-{arm}", lay.count(0))
# Italian sex as coded in file names
if ex("results/italian/native/native_baselines.json"):
    sx = it["sex_by_class"]
    for g in ("HC", "PD"):
        for s_ in ("M", "F"): put(f"it-{g.lower()}-{s_.lower()}", sx[g].get(s_, 0))
# logit shift
LS = {}
for arm, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]:
    if not ex(f"{d}/logit_shift.csv"): continue
    ls = pd.read_csv(f"{d}/logit_shift.csv"); c_ = pd.read_csv(f"{d}/cells_runs.csv")
    c_ = c_[(c_.context == "matched") & (c_.explainer == "saliency")][["run", "reliance", "learned", "rel_lb95", "native_p95"]]
    x = ls.merge(c_, on="run"); x["use"] = (x.ls_lo > 0) & (x.logit_shift > x.ls_native_p95); LS[arm] = x
    r1 = x[(x.rho == 1) & (x.linked == "PD")]; put(f"ls-{arm}-rho1-use", int(r1.use.sum())); put(f"ls-{arm}-rho1-n", len(r1))
    r5 = x[x.rho == 0.5]
    if len(r5):
        put(f"ls-{arm}-rho05-min", f2(r5.logit_shift.min())); put(f"ls-{arm}-rho05-max", f2(r5.logit_shift.max()))
        put(f"ls-{arm}-rho05-use", int(r5.use.sum())); put(f"ls-{arm}-rho05-n", len(r5))
    for a in ART:
        g = x[(x.art == a) & (x.rho == 1) & (x.linked == "PD")]
        if len(g): put(f"ls-{arm}-{a}", f2(g.logit_shift.median()))
        g = x[(x.art == a) & (x.rho == 0.5)]
        if len(g): put(f"ls-{arm}-{a}-rho05", f2(g.logit_shift.median()))
for k in ("italian", "neurovoz"):
    if k not in LS: continue
    u = LS[k]; u = u[(u.rho == 1) & ~u.learned.astype(bool)]
    put(f"ls-{k}-unl-min", f2(u.logit_shift.min())); put(f"ls-{k}-unl-max", f2(u.logit_shift.max())); put(f"ls-{k}-unl-use", int(u.use.sum()))
    put(f"ls-{k}-unl-n", len(u))
    u2 = u[u.art != "D1"]
    if len(u2): put(f"ls-{k}-unl-nod1-min", f2(u2.logit_shift.min())); put(f"ls-{k}-unl-nod1-max", f2(u2.logit_shift.max()))
    L_ = LS[k]; L_ = L_[(L_.rho == 1) & L_.learned.astype(bool)]
    if len(L_): put(f"ls-{k}-learned-min", f2(L_.logit_shift.min())); put(f"ls-{k}-learned-max", f2(L_.logit_shift.max()))
if "italian" in LS:
    put("italian-D1-rel3", f3(D["italian"][(D["italian"].art == "D1") & (D["italian"].rho == 1)
                                                                    & (D["italian"].context == "matched") & (D["italian"].explainer == "saliency")].reliance.median()))
if "wavlm" in LS:
    w_ = LS["wavlm"]; g = w_[(w_.rho == 0.75) & w_.learned.astype(bool)]
    put("ls-wavlm-rho075-min", f2(g.logit_shift.min())); put("ls-wavlm-rho075-max", f2(g.logit_shift.max()))
    lb = w_[(w_.reliance < 0.10) & (w_.rho != 0.5)]
    put("wavlm-low-nonhalf-n", len(lb)); put("wavlm-low-nonhalf-relmin", f3(lb.reliance.min())); put("wavlm-low-nonhalf-relmax", f3(lb.reliance.max()))
    put("wavlm-low-nonhalf-lbpos", int((lb.rel_lb95 > 0).sum())); put("wavlm-low-n", int((w_.reliance < 0.10).sum()))
    r5 = w_[w_.rho == 0.5]; put("wavlm-rho05-gtp95", int((r5.reliance > r5.native_p95).sum())); put("wavlm-rho05-lbpos", int((r5.rel_lb95 > 0).sum()))
if "hubert" in LS:
    g = LS["hubert"]; g = g[g.art == "D3"]; put("ls-hubert-D3-maxabs", f3(g.logit_shift.abs().max()))
# H1: interaction (pre-specified fit) and kind contrast at fixed reliance (post hoc refit)
for arm, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]:
    h = pd.read_csv(f"{d}/stats/h1_models.csv"); h = h[(h.context == "matched") & h.score.isin(["B", "C"])]
    for _, r in h.iterrows():
        if not pd.isna(r.get("bmm_reliance:loc_b", np.nan)):
            put(f"h1-{arm}-{r.explainer}-{r.score}-intb", f2(r["bmm_reliance:loc_b"])); put(f"h1-{arm}-{r.explainer}-{r.score}-intsd", f2(r["bmm_reliance:loc_sd"]))
        if not pd.isna(r.get("glm_reliance:loc_b", np.nan)):
            put(f"h1-{arm}-{r.explainer}-{r.score}-glmint", f"{r['glm_reliance:loc_b']:.1f}")
if ex("results/review/h1_centred.csv"):
    hc = pd.read_csv("results/review/h1_centred.csv")
    for r in hc.itertuples():
        kk = f"h1c-{r.arm}-{r.explainer}-{r.score}-{int(round(r.centre * 100)):02d}"
        put(kk, "not estimable" if str(r.status).startswith("not estimable") else f"{f2(r.bmm_loc_b)} ({f2(r.bmm_loc_sd)})")
    ts = pd.read_csv("results/review/threshold_sensitivity.csv")
    for r in ts.itertuples():
        put(f"ts-{r.arm}-{r.explainer}-{r.score}-{int(round(r.threshold * 100)):02d}-{r.kind}", f2(r.rate) if r.n else "--")
        put(f"ts-{r.arm}-{r.explainer}-{r.score}-{int(round(r.threshold * 100)):02d}-{r.kind}-n", r.n)
    ep = pd.read_csv("results/review/exposure_perm.csv")
    put("perm-min", f3(ep[(ep.n1 == 5) & (ep.n0 == 5)].p_perm_one_sided.min())); put("perm-n1", 5); put("perm-n0", 5)
    put("perm-ncomb", math.comb(10, 5))
    for r in ep.itertuples():
        put(f"permp-{r.arm}-{str(r.explainer).replace(':', '-')}-{r.score}-{r.art}", f3(r.p_perm_one_sided))
# null false alarms per arm and explainer (mean and max over conditions)
for arm, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert"), ("italian", "results/italian"), ("neurovoz", "results/neurovoz")]:
    nu = pd.read_csv(f"{d}/nulls.csv"); nu = nu[nu.context == "matched"]
    for e, g in nu.groupby("explainer"):
        for s_ in "ABC":
            v = g[f"FA_{s_}"].dropna()
            if len(v): put(f"fa-{arm}-{e}-{s_}-mean", f2(v.mean())); put(f"fa-{arm}-{e}-{s_}-max", f2(v.max()))
# rho 0.5 detection rates (all arms) and deployment context (WavLM)
for arm, d in [("wavlm", "results/phase2"), ("hubert", "results/rep_hubert")]:
    x = pd.read_csv(f"{d}/cells_runs.csv")
    for ctx in ("matched", "deployment"):
        y = x[x.context == ctx]
        for e, g in y.groupby("explainer"):
            for s_ in "ABC":
                g_ = g[g.art.isin(["L1", "L1f", "L2"])] if s_ == "A" else g     # localized = L1, L1f, L2
                v5 = g_[g_.rho == 0.5][f"{s_}_detect"].dropna(); vl = g_[(g_.rho == 1) & (g_.linked == "PD") & g_.learned.astype(bool)][f"{s_}_detect"].dropna()
                tag = "" if ctx == "matched" else "dep-"
                if len(v5): put(f"{tag}{arm}-{e}-{s_}-rho05-rate", f2(v5.mean()))
                if len(vl) and ctx == "deployment": put(f"dep-{arm}-{e}-{s_}-learned-rate", f2(vl.mean()))
# rho gradient (exploratory, pre-logged 2026-12-08): Spearman of raw B with reliance across rho
rg = pd.read_csv("results/phase2/stats/exploratory_rho_gradient.csv"); rg = rg[(rg.context == "matched") & (rg.score == "B")]
put("rhograd-B-min", f2(rg.spearman_score_reliance.min())); put("rhograd-B-max", f2(rg.spearman_score_reliance.max()))
# supplementary table: WavLM rho series and link direction
w_all = pd.read_csv("results/phase2/cells_runs.csv"); w_all = w_all[w_all.context == "matched"]
rows = []
for a in ART:
    for rho, lk in [(0.5, "PD"), (0.75, "PD"), (0.9, "PD"), (1.0, "PD"), (1.0, "HC")]:
        g = w_all[(w_all.art == a) & (w_all.rho == rho) & (w_all.linked == lk)]
        if rho == 1.0 and lk == "PD":
            dose = cfg["artifacts"][a]["rho_dose"]; g = g[g.dose == dose]
        if not len(g): continue
        gs = g[g.explainer == "saliency"]; nl = int(gs.learned.sum()); n = len(gs)
        cells = []
        for e in ("saliency", "ig_mean"):
            ge = g[(g.explainer == e) & g.learned.astype(bool)]
            for s_ in "ABC":
                v = ge[f"{s_}_detect"].dropna()
                cells.append(f"{int(v.sum())}/{len(v)}" if len(v) else "--")
        rows.append(f"{a} & {rho:g} & {'PD' if lk == 'PD' else 'HC'} & {nl}/{n} & {f2(gs.reliance.median())} & " + " & ".join(cells) + " \\\\")
T["rhoseries"] = "\n".join(rows)
for e, s_, a, rho in [("ig_mean", "A", "L1", 0.75), ("ig_mean", "A", "L1f", 0.75), ("ig_mean", "A", "L1", 0.9), ("saliency", "A", "L2c", "HC"), ("ig_mean", "A", "L2c", "HC")]:
    g = w_all[(w_all.explainer == e) & (w_all.art == a) & w_all.learned.astype(bool)]
    g = g[(g.linked == "HC")] if rho == "HC" else g[(g.rho == rho) & (g.linked == "PD")]
    put(f"rs-{e}-{s_}-{a}-{rho}", f"{int(g[f'{s_}_detect'].sum())}/{len(g)}")
put("linked-clean-pd", f2(w_all[(w_all.explainer == "saliency") & (w_all.linked == "PD")].clean_auroc.mean()))
put("linked-clean-hc", f2(w_all[(w_all.explainer == "saliency") & (w_all.linked == "HC")].clean_auroc.mean()))
# supplementary table: C identification with chance levels
rows = []
for arm, d, nm in [("wavlm", "results/phase2", "WavLM"), ("hubert", "results/rep_hubert", "HuBERT"), ("italian", "results/italian", "WavLM, Italian"),
                   ("neurovoz", "results/neurovoz", "WavLM, NeuroVoz")]:
    p = f"{d}/c_ident_summary.csv"
    if not ex(p): continue
    ci = pd.read_csv(p)
    for r in ci.itertuples():
        rows.append(f"{nm} & {r.art} & {EXP[r.explainer]} & {r.n_learned} & {f2(r.identified)} & {f2(r.chance)} & "
                    f"{r.top_mode.replace('_', ' ').replace('freq ', 'frequency ')} ({f2(r.top_mode_share)}) \\\\")
        put(f"cid-{arm}-{r.art}-{r.explainer}-chance", f2(r.chance)); put(f"cid-{arm}-{r.art}-{r.explainer}-topshare", f2(r.top_mode_share))
T["cident"] = "\n".join(rows)
# C summary band edges (scores.summaries: high band = upper half of the pooled frequency bins, low band = lowest 1/16)
put("c-hf-khz", f"{audio.SR / 2 / 2 / 1000:g}"); put("c-lf-hz", f"{audio.SR / 2 / 16:g}")
# variational-Bayes priors (statsmodels BinomialBayesMixedGLM defaults, as used)
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM as _BB
_bp = _insp.signature(_BB.from_formula).parameters; put("vb-fe-sd", _bp["fe_p"].default); put("vb-vc-sd", _bp["vcp_p"].default)
if ex("results/italian/native/native_baselines.json"):
    ft = it["n"]["files_by_task_class"]; put("it-b1-pd", ft["B1_PD"]); put("it-b2-pd", ft["B2_PD"]); put("it-b1-hc", ft["B1_HC"]); put("it-b2-hc", ft["B2_HC"])
    put("it-native-demo", f2(it["filename_fields_only(2-digit field, sex letter)"]["auroc_mean_over_partitions"]))
# exposure shares (class-weighted exposure is matched; speaker share differs)
put("exp-share-rho1", f2(int(K["mdvr-pd"]) / int(K["mdvr-spk"])))

# ---------------- follow-ups of 2026-12-10 (post hoc; DECISIONS 2026-12-10 "Follow-up A/B") ----------------
RD = {a: cfg["artifacts"][a]["rho_dose"] for a in ART}
def at_rd(d):  # matched context, PD-linked, rho-dose cells only
    d = d[(d.context == "matched") & (d.linked == "PD")]
    return d[[dose == RD[a] for a, dose in zip(d.art, d.dose)]]
def rates(d, e, s, rho, learned_only):
    g = at_rd(d); g = g[(g.explainer == e) & (g.rho == rho)]
    if learned_only: g = g[g.learned.astype(bool)]
    if s == "A": g = g[g.art.isin(["L1", "L1f", "L2"])]
    v = g[f"{s}_detect"].dropna(); return (v.mean() if len(v) else np.nan), len(v)
_ns = yaml.safe_load(open("configs/resampled_nulls_analysis.yaml"))["null_split"]; put("fua-nref", _ns[0]); put("fua-ncal", _ns[1]); put("fua-neval", _ns[2])
fy = yaml.safe_load(open("configs/resampled_nulls.yaml")); put("fua-subsample", f"{100 * fy['subsample']:.0f}"); put("fua-nnull", fy["n_resampled"])
_xb = yaml.safe_load(open("configs/xattn_grad_recapd.yaml")); put("fub-nnull", _xb["n_unplanted"]); put("fub-nref", _xb["null_split"][0]); put("fub-ncal", _xb["null_split"][1]); put("fub-neval", _xb["null_split"][2])
_p2 = yaml.safe_load(open("configs/pass2_partial.yaml"))["null_split"]; put("p2-neval-partial", _p2[2]); put("p2-neval-planned", yaml.safe_load(open("configs/pass2.yaml"))["null_split"][2])
if ex("results/pass2/nulls.csv"):    # second pass: false alarms on its evaluation nulls (complete run, 2026-12-11)
    _n2 = pd.read_csv("results/pass2/nulls.csv"); _n2 = _n2[_n2.context == "matched"]
    assert _n2.n_eval.nunique() == 1; put("p2-neval", int(_n2.n_eval.iloc[0]))
    for e, g in _n2.groupby("explainer"):
        for s_ in "ABC":
            v = g[f"FA_{s_}"].dropna()
            if len(v): put(f"pass2-{e}-FA{s_}-mean", f2(v.mean())); put(f"pass2-{e}-FA{s_}-max", f2(v.max()))
# A: resampled-speaker nulls, same rho-dose models as Phase 2
if ex("results/resampled_nulls/combined/cells_runs.csv"):
    fa_ = pd.read_csv("results/resampled_nulls/combined/cells_runs.csv"); ph_ = pd.read_csv("results/phase2/cells_runs.csv")
    for e in ("saliency", "ig_mean"):
        for s in "ABC":
            for rho, lo, tag in [(1.0, True, "rho1"), (0.5, False, "rho05")]:
                r1, n1 = rates(fa_, e, s, rho, lo); r0, n0 = rates(ph_, e, s, rho, lo)
                put(f"fua-{e}-{s}-{tag}", f2(r1)); put(f"fua-{e}-{s}-{tag}-n", n1); put(f"fus-{e}-{s}-{tag}", f2(r0))
    _r1 = at_rd(fa_); _r1 = _r1[(_r1.rho == 1) & (_r1.explainer == "saliency")]
    put("fua-rho1-rel-min", f2(_r1.reliance.min())); put("fua-rho1-rel-max", f2(_r1.reliance.max()))
    nr_, np_ = pd.read_csv("results/resampled_nulls/combined/nulls.csv"), pd.read_csv("results/phase2/nulls.csv")
    nr_, np_ = nr_[nr_.context == "matched"], at_rd(np_.assign(rho=1.0))
    for e in ("saliency", "ig_mean"):
        a_, b_ = nr_[nr_.explainer == e], np_[np_.explainer == e]
        put(f"fua-{e}-FAB", f2(a_.FA_B.mean())); put(f"fua-{e}-FAC", f2(a_.FA_C.mean())); put(f"fua-{e}-FAA", f2(a_.FA_A.dropna().mean()))
        put(f"fua-{e}-Bnull-ratio", f"{(a_.B_null_median.values / b_.set_index(['art', 'dose']).loc[list(zip(a_.art, a_.dose))].B_null_median.values).mean():.1f}")
    if ex("results/resampled_nulls/combined/stats/exploratory_exposure.csv"):
        xe = pd.read_csv("results/resampled_nulls/combined/stats/exploratory_exposure.csv"); xe = xe[(xe.context == "matched") & ~xe.group.isin(["localized", "diffuse"])]
        for (e, s), g in xe.groupby(["explainer", "score"]): put(f"fua-exp-{e}-{s}-n1", int((g.auroc_rho1_vs_rho05 >= .999).sum())); put(f"fua-exp-{e}-{s}-nart", len(g))
# B: saliency of the cross-attention models, beside their attention (H3) and WavLM saliency, rho-dose only
FB = {fam: pd.read_csv(f"results/xattn_grad/{fam}/cells_runs.csv") for fam in ("recapd", "gimeno") if ex(f"results/xattn_grad/{fam}/cells_runs.csv")}
if FB:
    def tab(d, e):
        g = at_rd(d); g = g[(g.explainer == e) & (g.rho == 1) & g.learned.astype(bool)]; o = {}
        for a in ART:
            for s in "ABC":
                v = g[g.art == a][f"{s}_detect"].dropna(); o[(a, s)] = f"{int(v.sum())}/{len(v)}" if len(v) else "--"
        return o
    cols = [("WavLM saliency", pd.read_csv("results/phase2/cells_runs.csv"), "saliency", "wavlm-sal")]
    for fam, nm, atts in [("recapd", "RECA-PD", [("attention", "attn")]), ("gimeno", "Gimeno-G\\'omez", [("time attn.", "attn_time"), ("feature attn.", "attn_embed")])]:
        h3d = pd.read_csv(f"results/h3/{fam}/cells_runs.csv")
        cols += [(f"{nm} {lab}", h3d, att, f"{fam}-{att}") for lab, att in atts]
        if fam in FB: cols.append((f"{nm} saliency", FB[fam], "saliency", f"{fam}-sal"))
    tb = [(n, tab(d, e)) for n, d, e, _ in cols]
    for (n, t), (_, _, _, cid) in zip(tb, cols):
        for (a_, s_), v_ in t.items(): put(f"fbt-{cid}-{a_}-{s_}", v_)
    body = ["\\begin{tabularx}{\\fulllength}{Xc" + "c" * len(tb) + "}", "\\toprule",
            "\\textbf{Artifact} & \\textbf{Score} & " + " & ".join(f"\\textbf{{{n}}}" for n, _ in tb) + "\\\\", "\\midrule"]
    for a in ART:
        for s in "ABC":
            if s == "A" and a not in ("L1", "L1f", "L2", "L2c"): continue
            body.append(f"{a} & {s} & " + " & ".join(t[(a, s)] for _, t in tb) + " \\\\")
    T["followb"] = "\n".join(body + ["\\bottomrule", "\\end{tabularx}"])
    for fam, d in FB.items():
        g = at_rd(d); g = g[g.explainer == "saliency"]
        put(f"fub-{fam}-rho1-learned", int(g[g.rho == 1].learned.sum())); put(f"fub-{fam}-rho1-n", int((g.rho == 1).sum()))
        put(f"fub-{fam}-rho05-learned", int(g[g.rho == 0.5].learned.sum())); put(f"fub-{fam}-rho05-n", int((g.rho == 0.5).sum()))
        for s in "ABC":
            r1, n1 = rates(d, "saliency", s, 1.0, True); r0, n0 = rates(d, "saliency", s, 0.5, False)
            put(f"fub-{fam}-{s}-learned-rate", f2(r1)); put(f"fub-{fam}-{s}-rho05-rate", f2(r0))
        nu_ = pd.read_csv(f"results/xattn_grad/{fam}/nulls.csv"); nu_ = nu_[nu_.context == "matched"]
        put(f"fub-{fam}-FAB", f2(nu_.FA_B.mean())); put(f"fub-{fam}-FAC", f2(nu_.FA_C.mean()))
        pe = f"results/xattn_grad/{fam}/stats/exploratory_exposure.csv"
        if ex(pe):
            xe = pd.read_csv(pe); xe = xe[(xe.context == "matched") & ~xe.group.isin(["localized", "diffuse"])]
            for s, g2 in xe.groupby("score"):
                put(f"fub-{fam}-exp-{s}-n1", int((g2.auroc_rho1_vs_rho05 >= .999).sum())); put(f"fub-{fam}-exp-{s}-nart", len(g2))
                put(f"fub-{fam}-exp-{s}-min", f2(g2.auroc_rho1_vs_rho05.min())); put(f"fub-{fam}-exp-{s}-max", f2(g2.auroc_rho1_vs_rho05.max()))
            for r in xe.itertuples(): put(f"fub-{fam}-exp-{r.score}-{r.group}", f2(r.auroc_rho1_vs_rho05))

# ---------------- environment and compute (environment files, installed metadata, run logs) ----------------
import importlib.metadata as im, sys as _sys, glob as _glob, subprocess as _sp
env = json.load(open("results/phase2/environment_shard0.json"))
put("env-gpu", env["gpu"].replace("NVIDIA ", "")); put("env-torch", env["torch"].split("+")[0]); put("env-python", _sys.version.split()[0])
for pk, kk in [("transformers", "env-transformers"), ("statsmodels", "env-statsmodels"), ("numpy", "env-numpy"), ("scikit-learn", "env-sklearn")]:
    put(kk, im.version(pk))
put("env-parselmouth", re.search(r"^praat-parselmouth==(\S+)$", open("env/disvoice_freeze.txt").read(), re.M).group(1))
for f_, kk, d in [("src/sxa_disvoice/__init__.py", "commit-disvoice", "third_party/DisVoice"),
                  ("src/sxa/xattn/gimeno/__init__.py", "commit-gimeno", "third_party/interpreting-ssl-parkinson-speech"),
                  ("src/sxa/xattn/recapd/__init__.py", "commit-recapd", "third_party/RECA-PD")]:
    c_ = re.search(r"@ ?([0-9a-f]{7})", open(f_).readline()).group(1); put(kk, c_)   # pin recorded in the vendored/wrapper header
    if ex(d):  # local clone present: it must be at the recorded pin
        assert _sp.run(["git", "-C", d, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip() == c_, d
from sxa.model import PINS
put("rev-wavlm", PINS["microsoft/wavlm-base"][0][:7]); put("rev-hubert", PINS["facebook/hubert-base-ls960"][0][:7])
def logsec(pattern):
    tot = 0.
    for f in _glob.glob(pattern):
        for line in open(f, errors="ignore"):
            m_ = re.match(r"^(unplanted_s\d+|[A-Za-z0-9]+_[-0-9.]+_rho[0-9.]+_(PD|HC)_s\d+|bench_\S+) ([0-9.]+)$", line.strip())
            if m_: tot += float(m_.group(3))
    return tot / 3600
for kk, pat in [("gpuh-wavlm", "results/phase2/run[01].log"), ("gpuh-hubert", "results/rep_hubert/run*.log"), ("gpuh-h3", "results/h3/run_*_*.log"),
                ("gpuh-italian", "results/italian/run[01].log"), ("gpuh-neurovoz", "results/neurovoz/run[012].log"), ("gpuh-pass2", "results/pass2/run[01].log")]:
    h = logsec(pat)
    if h > 0: put(kk, f"{h:.0f}")

# ---------------- write ----------------
def esc(v): return v.replace("%", "\\%")
with open("paper/macros.tex", "w") as fh:
    fh.write("% Generated by scripts/make_paper_assets.py from results files and configs. Do not edit.\n")
    for k, v in sorted(K.items()):
        fh.write(f"\\expandafter\\def\\csname r@{k}\\endcsname{{{esc(v)}}}\n")
for n, body in T.items():
    open(f"paper/tables/{n}.tex", "w").write("% Generated by scripts/make_paper_assets.py. Do not edit.\n" + body + "\n")
print(len(K), "macros;", sorted(T))
