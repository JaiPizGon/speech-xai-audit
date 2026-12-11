"""Pilot runner. Config-driven, resumable (skips existing outputs). Raw per-model-run outputs go to
results/<name>/runs/*.npz. Usage: python -m sxa.pilot configs/pilot.yaml [prep|embed|run|all]"""
import os, sys, json, time, itertools, hashlib, numpy as np, torch, yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import audio, artifacts, assign, scores, stats, mdvr
from .model import Encoder, Head, train_head
from .explain import STFTFn, saliency, ig, pool_map, NFFT, HOP

LAYERS = [0, 3, 6, 9, 12]

def key(art, dose):
    return "clean" if art is None or dose is None else f"{art}_{dose}"

# ---------- data ----------
def prep(cfg):
    out = cfg["seg_file"]
    if os.path.exists(out):
        return np.load(out, allow_pickle=False)
    rows = mdvr.index(cfg["root"], cfg["task"])
    segs, meta = [], []
    for r in rows:
        x, sr = audio.load_raw(r["path"])
        s = audio.segment(audio.preprocess(x, sr, cfg.get("bandwidth")), max_seg=cfg["max_seg"])
        segs.append(s); meta.append((r["speaker"], r["y"], sr, len(s)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, segs=np.concatenate(segs), spk=np.concatenate([[m[0]] * m[3] for m in meta]),
             y=np.concatenate([[m[1]] * m[3] for m in meta]), native_sr=np.array([m[2] for m in meta]))
    return np.load(out)

class Corpus:
    def __init__(self, cfg):
        d = prep(cfg)
        self.segs, self.spk, yy = d["segs"], d["spk"].astype(str), d["y"].astype(int)
        self.speakers = sorted(set(self.spk))
        self.label = {s: int(yy[self.spk == s][0]) for s in self.speakers}
        self.idx = {s: np.flatnonzero(self.spk == s) for s in self.speakers}
    def planted(self, art, dose, real=0, only=None):
        """All segments carrying the artifact, order as self.segs; masks for localized."""
        if art is None or dose is None:
            return self.segs, None
        idx = range(len(self.segs)) if only is None else only
        out = {i: artifacts.plant(self.segs[i], art, dose, self.spk[i], int(np.where(self.idx[self.spk[i]] == i)[0][0]), real) for i in idx}
        x = self.segs.copy()                       # rows not in `only` stay clean and must not be read
        for i, o in out.items(): x[i] = o[0]
        m = None
        if art in artifacts.LOCALIZED:
            m = np.zeros((len(self.segs), self.segs.shape[1]), bool)
            for i, o in out.items(): m[i] = o[1]
        return x, m
    def explained(self, n=2):
        return {s: self.idx[s][np.linspace(0, len(self.idx[s]) - 1, n).round().astype(int)] if len(self.idx[s]) > 1
                else self.idx[s] for s in self.speakers}

def conditions(cfg):
    return [(a, d) for a, ds in cfg["doses"].items() for d in ds]

def embed(cfg, c, enc, device="cuda"):
    emb = {}
    for a, d in [(None, None)] + conditions(cfg):
        p = os.path.join(cfg["cache"], f"emb_{key(a, d)}.npy")
        if os.path.exists(p):
            emb[key(a, d)] = np.load(p); continue
        x, _ = c.planted(a, d)
        E = []
        with torch.no_grad():
            for i in range(0, len(x), 16):
                E.append(enc(torch.as_tensor(x[i:i + 16], device=device)).cpu().numpy())
        E = np.concatenate(E); os.makedirs(cfg["cache"], exist_ok=True); np.save(p, E); emb[key(a, d)] = E
    return emb

# ---------- model runs ----------
def build_training(c, emb, train_spk, spec, seed, folds_of):
    """Embeddings (all layers) for training speakers under the planted assignment. Assignment is balanced within each
    CV fold by assigning per (fold) group of speakers."""
    cl = emb["clean"]
    z = {}
    if spec:
        for f in sorted(set(folds_of[s] for s in train_spk)):
            grp = [s for s in train_spk if folds_of[s] == f]
            z.update(assign.assign_artifact(c.label, grp, spec["rho"], spec["linked"], seed * 1000 + f))
    E, y, sp = [], [], []
    for s in train_spk:
        src = emb[key(spec["art"], spec["dose"])] if spec and z[s] else cl
        E.append(src[c.idx[s]]); y += [c.label[s]] * len(c.idx[s]); sp += [s] * len(c.idx[s])
    return np.concatenate(E), np.array(y), np.array(sp), z

def choose_layer(E, y, sp, label, seed, nin=3):
    best, pick = -1, LAYERS[0]
    spk = sorted(set(sp)); inner = assign.speaker_folds({s: label[s] for s in spk}, nin, seed)
    for L in LAYERS:
        sc = {}
        for f in range(nin):
            tr = np.array([inner[s] != f for s in sp])
            m = StandardScaler().fit(E[tr, L]); lr = LogisticRegression(max_iter=500, C=0.01).fit(m.transform(E[tr, L]), y[tr])
            p = lr.decision_function(m.transform(E[~tr, L]))
            for s in set(sp[~tr]):
                sc[s] = p[sp[~tr] == s].mean()
        a = stats.speaker_auroc(sc, {s: label[s] for s in sc})
        if a > best + 1e-9:
            best, pick = a, L
    return pick, best

def train_run(c, emb, spec, seed, kfold):
    """Returns per-fold trained models and the fold mapping; everything seeded by `seed`."""
    folds = assign.speaker_folds(c.label, kfold, seed)
    models = []
    for f in range(kfold):
        tr = [s for s in c.speakers if folds[s] != f]
        E, y, sp, z = build_training(c, emb, tr, spec, seed, folds)
        layer, inner = choose_layer(E, y, sp, c.label, seed * 10 + f)
        h = train_head(E[:, layer], y, sp, seed * 100 + f)
        with torch.no_grad():
            lt = h(torch.as_tensor(E[:, layer], dtype=torch.float32)).numpy()
        models.append(dict(fold=f, layer=layer, inner=inner, head=h, mu=lt.mean(), sd=lt.std() + 1e-9))
    return models, folds

def scores_run(c, emb, models, folds, keys):
    """Speaker logits (fold-standardised) for every planted version and clean. {key: {speaker: score}}"""
    out = {k: {} for k in keys}
    for m in models:
        te = [s for s in c.speakers if folds[s] == m["fold"]]
        for k in keys:
            for s in te:
                with torch.no_grad():
                    l = m["head"](torch.as_tensor(emb[k][c.idx[s], m["layer"]], dtype=torch.float32)).numpy()
                out[k][s] = float(((l - m["mu"]) / m["sd"]).mean())
    return out

def explain_run(c, cfg, enc, models, folds, inputs, ex=("saliency", "ig", "ig_mean")):
    """inputs: list of (art, dose) or (None, None). Pooled maps and full time marginals for explained segments."""
    sel = c.explained(cfg["n_explain"]); res = {}
    for art, dose in inputs:
        x, mk = c.planted(art, dose, only=sorted(set(np.concatenate(list(sel.values())).tolist())))
        for e in ex:
            M, T, ids = [], [], []
            for m in models:
                h = m["head"].to("cuda")
                te = np.concatenate([sel[s] for s in c.speakers if folds[s] == m["fold"]])
                for i in range(0, len(te), 8):
                    b = torch.as_tensor(x[te[i:i + 8]], device="cuda")
                    f = STFTFn(enc, m["layer"], h, b)
                    if e == "saliency":
                        r = saliency(f, f.mag)
                    elif e == "ig":            # zero baseline, log quadrature
                        r = ig(f, f.mag, torch.zeros_like(f.mag), cfg["ig_steps_zero"], 32, "log")
                    else:                      # ig_mean: per-segment time-mean spectrum, uniform quadrature
                        r = ig(f, f.mag, f.mag.mean(-1, keepdim=True).expand_as(f.mag), cfg["ig_steps_mean"], 32, "uniform")
                    M.append(pool_map(r).cpu().numpy()); T.append(r.abs().sum(1).cpu().numpy()); ids.append(te[i:i + 8])
                m["head"].cpu()
            ids = np.concatenate(ids); o = np.argsort(ids)
            res[(key(art, dose), e)] = (np.concatenate(M)[o].astype(np.float16), np.concatenate(T)[o].astype(np.float32), ids[o])
    return res

def save_run(path, meta, sc, ex):
    d = {"meta": json.dumps(meta), "scores": json.dumps(sc)}
    for (k, e), (M, T, ids) in (ex or {}).items():
        d[f"map|{k}|{e}"] = M; d[f"tm|{k}|{e}"] = T; d["ids"] = ids
    tmp = path + ".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, path)

def jobs(cfg):
    J = []
    for s in range(cfg["n_unplanted"]):
        J.append((f"unplanted_s{s}", None, 10000 + s))
    for a, ds in cfg["doses"].items():
        for d in ds:
            for r in range(cfg["n_seeds"]):
                J.append((f"{a}_{d}_rho1.0_PD_s{r}", dict(art=a, dose=d, rho=1.0, linked="PD"), 20000 + r))
        top = cfg["top"][a]
        for rho, linked in [(0.5, "PD"), (1.0, "HC")]:
            for r in range(cfg["n_seeds"]):
                J.append((f"{a}_{top}_rho{rho}_{linked}_s{r}", dict(art=a, dose=top, rho=rho, linked=linked), 20000 + r))
    return J

def main(cfg_path, stage="all"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out + "/runs", exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = dict(time=time.strftime("%F %T"), torch=torch.__version__, gpu=torch.cuda.get_device_name(),
               cfg_sha=hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()[:12])
    json.dump(env, open(out + "/environment.json", "w"))
    c = Corpus(cfg)
    if stage == "prep":
        return
    enc = Encoder(cfg["encoder"]); emb = embed(cfg, c, enc)
    if stage == "embed":
        return
    for name, spec, seed in jobs(cfg):
        p = f"{out}/runs/{name}.npz"
        if os.path.exists(p):
            continue
        t = time.time()
        keys = ["clean"] + [key(a, d) for a, d in conditions(cfg)]
        models, folds = train_run(c, emb, spec, seed, cfg["kfold"])
        sc = scores_run(c, emb, models, folds, keys)
        inputs = [(None, None)] + ([(a, d) for a, d in conditions(cfg)] if spec is None else [(spec["art"], spec["dose"])])
        ex = explain_run(c, cfg, enc, models, folds, inputs)
        meta = dict(name=name, spec=spec, seed=seed, layers=[m["layer"] for m in models], inner=[m["inner"] for m in models],
                    folds=folds, label=c.label, seconds=time.time() - t)
        save_run(p, meta, sc, ex)
        print(name, round(time.time() - t, 1), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "all")
