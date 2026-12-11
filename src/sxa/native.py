"""Native (unplanted) audit on RAW files. Usage: python -m sxa.native configs/pilot.yaml"""
import sys, os, json, yaml, numpy as np, pandas as pd, soundfile as sf
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import audio, mdvr, assign, stats
from .scores import auroc

def features(path):
    x, sr = audio.load_raw(path); info = sf.info(path)
    f, p = welch(x, sr, nperseg=4096); db = 10 * np.log10(p + 1e-20)
    floor = np.percentile(db, 5); c = np.cumsum(p) / p.sum()
    act = audio.vad(x, sr); n = int(.025 * sr); h = int(.010 * sr)
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::h]; lv = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    m = min(len(act), len(lv)); act, lv = act[:m], lv[:m]
    sil = ~act if (~act).sum() > 10 else lv <= np.percentile(lv, 5)
    xs = np.concatenate([fr[i] for i in np.flatnonzero(sil)[::3]])
    fs, ps = welch(xs, sr, nperseg=1024)
    band = lambda a, b: 10 * np.log10(ps[(fs >= a) & (fs < b)].mean() + 1e-20)
    d = dict(sr=sr, subtype=info.subtype, channels=info.channels, duration=len(x) / sr, level_db=10 * np.log10((x ** 2).mean()),
             peak=np.abs(x).max(), active_frac=act.mean(), bw99=f[np.searchsorted(c, .99)], bw999=f[np.searchsorted(c, .999)],
             top_occupied=f[db > floor + 10].max() if (db > floor + 10).any() else np.nan, noise_db=lv[sil].mean())
    d.update({f"sil_{a}_{b}": band(a, b) for a, b in [(50, 300), (300, 1000), (1000, 3000), (3000, 6000), (6000, 8000)]})
    return d

GROUPS = {"duration": ["duration"], "level": ["level_db", "peak"], "bandwidth": ["bw99", "bw999", "top_occupied"],
          "duration+level+bandwidth": ["duration", "level_db", "peak", "bw99", "bw999", "top_occupied"],
          "silence_only": ["noise_db"] + [f"sil_{a}_{b}" for a, b in [(50, 300), (300, 1000), (1000, 3000), (3000, 6000), (6000, 8000)]]}

def baseline(df, cols, reps=20, k=5):
    y = dict(zip(df.speaker, df.y)); X = df.set_index("speaker")[cols].fillna(df[cols].median()); aucs, pool = [], {s: 0. for s in y}
    for r in range(reps):
        fo = assign.speaker_folds(y, k, r); sc = {}
        for f in range(k):
            tr = [s for s in y if fo[s] != f]; te = [s for s in y if fo[s] == f]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced")).fit(X.loc[tr], [y[s] for s in tr])
            for s, v in zip(te, m.decision_function(X.loc[te])): sc[s] = v
        aucs.append(stats.speaker_auroc(sc, y))
        for s in y: pool[s] += sc[s] / reps
    rng = np.random.default_rng(0); P = [s for s in y if y[s]]; N = [s for s in y if not y[s]]
    b = [auroc(np.array([pool[s] for s in rng.choice(P, len(P))]), np.array([pool[s] for s in rng.choice(N, len(N))])) for _ in range(2000)]
    return dict(auroc_mean_over_partitions=float(np.mean(aucs)), sd_over_partitions=float(np.std(aucs)),
                speaker_bootstrap_ci=[float(np.percentile(b, q)) for q in (2.5, 97.5)])

def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out, exist_ok=True)
    df = pd.DataFrame([dict(speaker=r["speaker"], y=r["y"], **features(r["path"])) for r in mdvr.index(cfg["root"], cfg["task"])])
    res = {g: baseline(df, c) for g, c in GROUPS.items()}
    res["demographics_only"] = "NOT RUN: needs age/sex metadata (not in filenames)"
    res["n"] = {"speakers": int(df.speaker.nunique()), "PD": int(df.y.sum()), "HC": int((1 - df.y).sum()), "files": len(df)}
    df.drop(columns=["speaker"]).groupby("y").describe(include="number").T.to_csv(out + "/native_by_class.csv")
    df.groupby("y")[["sr", "subtype", "channels"]].value_counts().to_csv(out + "/native_formats.csv")
    json.dump(res, open(out + "/native_baselines.json", "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
