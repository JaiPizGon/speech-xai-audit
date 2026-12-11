"""H3 runner: cross-attention models (Gimeno-Gomez CrossFullModel, RECA-PD M4; vendored verbatim in sxa/xattn) retrained
per condition on frozen WavLM-base frames + 35 DisVoice features (DECISIONS 2026-12-09). Same fixed outer split, per-fold
layer, artifact assignment, scoring and reliance as the saliency models; run files in the Phase-2 npz format so the same
analysis code applies. Training follows the authors' configs/framework.yaml and pipeline: AdamW (lr/10 start), OneCycle cos
to 4e-4, 5 epochs, batch 8, dropout 0.1, last epoch kept; features standardised by training-HC median/SD.
Usage: python -m sxa.h3 CONFIG [run|bench] [--shard i/n]"""
import os, sys, json, time, math, types, io, contextlib, hashlib, numpy as np, pandas as pd, torch, yaml
from . import assign, scores
from .pilot import Corpus, key
from .phase2 import jobs, conditions
from .calibrate import SPLIT_SEED

FEATS = [("articulation", 4), ("glottal", 14), ("phonation", 7), ("prosody", 10)]
GROUPS = np.cumsum([0] + [d for _, d in FEATS])                      # 0, 4, 18, 25, 35
META = "third_party/interpreting-ssl-parkinson-speech/metadata/target_disvoice"
HOP_FRAMES = 320                                                     # WavLM frame rate: 20 ms at 16 kHz
TB = 50                                                              # pooled time bins (as the saliency maps)

def informed(dv_root, k, n):
    """(n, 35) raw selected DisVoice features for condition k; NaN -> 0 (authors' curation); failed modules -> 0, counted."""
    idx = {f: pd.read_csv(f"{META}/{f}.csv")["index_pos"].tolist() for f, _ in FEATS}
    X = np.zeros((n, GROUPS[-1])); bad = 0
    for i in range(n):
        d = np.load(f"{dv_root}/{k}/{k}__{i:04d}.npz")
        for j, (f, _) in enumerate(FEATS):
            v = d[f]
            if len(v) <= max(idx[f]):
                bad += 1; continue
            X[i, GROUPS[j]:GROUPS[j + 1]] = v[idx[f]]
    return np.nan_to_num(X, nan=0.0), bad

class Data:
    def __init__(self, cfg, c):
        self.cfg, self.c = cfg, c; self._X = {}; self.failed = {}
    def X(self, k):
        if k not in self._X:
            self._X[k], self.failed[k] = informed(self.cfg["dv_root"], k, len(self.c.segs))
        return self._X[k]
    def F(self, k, L):
        return np.load(f"{self.cfg['frames_root']}/{k}_L{L}.npy", mmap_mode="r")

def make_model(family, seed):
    torch.manual_seed(seed)
    cfg = types.SimpleNamespace(model="cross_full" if family == "gimeno" else "RECAPD",
                                features=[dict(name=n, input_dim=d) for n, d in FEATS], ssl_features="ssl",
                                ssl_features_conf=dict(input_dim=768), model_conf=dict(num_heads=1, dropout=0.1),
                                training_settings=dict(loss_criterion="cross_entropy"), num_classes=2)
    if family == "gimeno":
        from .xattn.gimeno.cross_attention_models import CrossFullModel as M
    else:
        from .xattn.recapd.cross_attention_models_new import RECAPD_Model as M
    with contextlib.redirect_stdout(io.StringIO()):                  # RECAPD_Model prints its sub-networks
        return M(cfg).cuda()

def batch(Fr, Xn, y):
    B, T = Fr.shape[:2]
    b = {n: torch.as_tensor(Xn[:, None, GROUPS[j]:GROUPS[j + 1]], dtype=torch.float32, device="cuda") for j, (n, _) in enumerate(FEATS)}
    b.update(ssl=torch.as_tensor(Fr, dtype=torch.float32, device="cuda"), mask_ssl=torch.ones(B, 1, T, dtype=torch.bool, device="cuda"),
             subject_id=[0] * B, sample_id=list(range(B)), label=torch.as_tensor(y, dtype=torch.long, device="cuda"))
    return b

def attn(family, m, out):
    """Explanation maps from the model's own attention (authors' tensors). Returns dict name -> (B, F, T_frames)."""
    if family == "gimeno":
        return {"attn_time": m.time_mha.attn_scores[:, 0].transpose(1, 2),            # (B, 35, 249): softmax over 35 per frame
                "attn_embed": m.embed_mha.attn_scores[:, 0].mean(1)[:, :, None]}       # (B, 35, 1): mean over D of softmax over 35
    return {"attn": m.cross_attn.attn_scores[:, 0].transpose(1, 2)}                    # (B, 4, 249): softmax over 4 tokens per frame

def deviation(P):
    """Per-frame total-variation distance of the frame's attention distribution from the segment's mean (A time profile)."""
    return 0.5 * np.abs(P - P.mean(-1, keepdims=True)).sum(1)

def pool_t(P, tb=TB):
    return np.stack([c.mean(-1) for c in np.array_split(P, tb, axis=-1)], -1) if P.shape[-1] > 1 else P

def train_fold(family, data, c, spec, seed, folds, f, L, fam_seed):
    tr = [s for s in c.speakers if folds[s] != f]; z = {}
    if spec:
        for g in sorted(set(folds[s] for s in tr)):
            grp = [s for s in tr if folds[s] == g]
            z.update(assign.assign_artifact(c.label, grp, spec["rho"], spec["linked"], seed * 1000 + g))
    kp = key(spec["art"], spec["dose"]) if spec else None
    rows = [(i, kp if (spec and z[s]) else "clean") for s in tr for i in c.idx[s]]
    y = np.array([c.label[c.spk[i]] for i, _ in rows])
    Fc, Fp = data.F("clean", L), (data.F(kp, L) if kp else None)
    Xr = np.stack([data.X(k)[i] for i, k in rows])
    # training-HC median/SD (authors: datasets/parkinson_dataset.py __compute_feature_norm_stats__)
    hc = y == 0
    Xmed, Xsd = np.median(Xr[hc], 0), Xr[hc].std(0)
    hcF = np.concatenate([(Fp if k != "clean" else Fc)[i].astype(np.float32) for (i, k), h in zip(rows, hc) if h])
    Fmed, Fsd = np.median(hcF, 0), hcF.std(0); del hcF
    nz = lambda a, med, sd: np.divide(a - med, sd, out=np.zeros(a.shape, np.float32), where=sd != 0)
    m = make_model(family, fam_seed)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 4e-4 / 10)
    nb = math.ceil(len(rows) / 8)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, epochs=5, steps_per_epoch=nb, anneal_strategy="cos")
    g = np.random.default_rng(fam_seed)
    get = lambda sel: (nz(np.stack([(Fp if rows[j][1] != "clean" else Fc)[rows[j][0]].astype(np.float32) for j in sel]), Fmed, Fsd),
                       nz(Xr[sel], Xmed, Xsd), y[sel])
    m.train()
    for ep in range(5):
        perm = g.permutation(len(rows))
        for b0 in range(0, len(rows), 8):
            out = m(batch(*get(perm[b0:b0 + 8]))); opt.zero_grad(); out["loss"].backward(); opt.step(); sch.step()
    m.eval(); lt = []
    with torch.no_grad():
        for b0 in range(0, len(rows), 32):
            o = m(batch(*get(np.arange(b0, min(b0 + 32, len(rows))))))["logits"]; lt.append((o[:, 1] - o[:, 0]).cpu().numpy())
    lt = np.concatenate(lt)
    return dict(fold=f, layer=L, model=m, norm=(Fmed, Fsd, Xmed, Xsd), mu=float(lt.mean()), sd=float(lt.std() + 1e-9), nz=nz)

@torch.no_grad()
def forward(family, data, md, k, idx, want_maps=False):
    Fmed, Fsd, Xmed, Xsd = md["norm"]; nz = md["nz"]; Fk = data.F(k, md["layer"]); L, M = [], {}
    for b0 in range(0, len(idx), 32):
        sel = idx[b0:b0 + 32]
        b = batch(nz(Fk[sel].astype(np.float32), Fmed, Fsd), nz(data.X(k)[sel], Xmed, Xsd), np.zeros(len(sel)))
        o = md["model"](b)["logits"]; L.append(((o[:, 1] - o[:, 0]).cpu().numpy() - md["mu"]) / md["sd"])
        if want_maps:
            for n, a in attn(family, md["model"], o).items(): M.setdefault(n, []).append(a.float().cpu().numpy())
    return np.concatenate(L), {n: np.concatenate(v) for n, v in M.items()}

def run_one(family, cfg, c, data, folds, layers, spec, seed, keys):
    models = [train_fold(family, data, c, spec, seed, folds, f, layers[f], seed * 100 + f) for f in sorted(layers)]
    sc = {k: {} for k in keys}
    for md in models:
        te = [s for s in c.speakers if folds[s] == md["fold"]]
        for k in keys:
            for s in te:
                sc[k][s] = float(forward(family, data, md, k, c.idx[s])[0].mean())
    sel = c.explained(cfg["n_explain"]); inputs = ["clean"] + ([key(spec["art"], spec["dose"])] if spec else keys[1:])
    ex = {}
    for k in inputs:
        R = {}
        for md in models:
            te = np.concatenate([sel[s] for s in c.speakers if folds[s] == md["fold"]])
            _, M = forward(family, data, md, k, te, want_maps=True)
            for n, a in M.items(): R.setdefault(n, []).append((te, a))
        for n, parts in R.items():
            ids = np.concatenate([p[0] for p in parts]); A = np.concatenate([p[1] for p in parts]); o = np.argsort(ids)
            ex[(k, n)] = dict(map=pool_t(A[o]).astype(np.float16), ids=ids[o],
                              **({"tm": deviation(A[o]).astype(np.float32)} if A.shape[-1] > 1 else {}))
    return models, sc, ex

def main(cfg_path, stage="run", shard="0/1"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out + "/runs", exist_ok=True)
    family = cfg["family"]; i_sh, n_sh = map(int, shard.split("/"))
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg_sha = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()[:12]
    c = Corpus(cfg); data = Data(cfg, c)
    fl = json.load(open("results/calib/fold_layers.json"))
    folds = assign.speaker_folds(c.label, cfg["kfold"], SPLIT_SEED); layers = {int(f): L for f, L in fl["layers"].items()}
    assert all(folds[s] == fl["folds"][s] for s in c.speakers)
    keys = ["clean"] + [key(a, d) for a, d in conditions(cfg)]
    J = jobs(cfg) if stage == "run" else cfg["bench_jobs"]
    for n, (name, spec, seed) in enumerate(J):
        if n % n_sh != i_sh: continue
        p = f"{out}/runs/{name}.npz"
        if os.path.exists(p): continue
        t = time.time()
        models, sc, ex = run_one(family, cfg, c, data, folds, layers, spec, seed, keys)
        d = {"meta": json.dumps(dict(name=name, spec=spec, seed=seed, family=family, layers=[m["layer"] for m in models], cfg_sha=cfg_sha,
                                     folds=folds, label=c.label, seconds=time.time() - t, shard=shard,
                                     disvoice_failed={k: int(v) for k, v in data.failed.items()})),
             "scores": json.dumps(sc)}
        for (k, e), v in ex.items():
            for q, a in v.items(): d["ids" if q == "ids" else f"{q}|{k}|{e}"] = a
        tmp = p + ".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, p)
        print(name, round(time.time() - t, 1), flush=True)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--shard")]
    sh = next((x.split("=", 1)[1] if "=" in x else sys.argv[sys.argv.index(x) + 1] for x in sys.argv[1:] if x.startswith("--shard")), "0/1")
    a = [x for x in a if x != sh]
    main(a[0], *(a[1:2] or ["run"]), shard=sh)

ATTN_SUMMARIES = ["share_articulation", "share_glottal", "share_phonation", "share_prosody", "dev_outside_speech", "dev_time_entropy"]

def attn_summaries(P, speech):
    """Score C for attention maps (DECISIONS 2026-12-09, H3 design). P (N, F, T) pooled attention (each time bin a
    distribution over F = 35 features or 4 tokens); speech (N, T) speech fraction per bin. Returns (N, 6), or (N, 4) when
    T == 1 (embedding attention: group shares only)."""
    g = GROUPS if P.shape[1] == GROUPS[-1] else np.arange(P.shape[1] + 1)
    share = np.stack([P[:, g[j]:g[j + 1]].sum(1).mean(-1) for j in range(4)], 1)
    if P.shape[-1] == 1:
        return share
    d = deviation(P); d = d / np.maximum(d.sum(1, keepdims=True), 1e-20)
    ent = -(d * np.log(d + 1e-12)).sum(1) / np.log(d.shape[1])
    return np.concatenate([share, (1 - (d * speech).sum(1))[:, None], ent[:, None]], 1)
