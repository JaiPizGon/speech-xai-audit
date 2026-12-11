"""Phase-2 runner (docs/analysis_plan.md Amendments 2-3). Config-driven, resumable, shardable.
Fixed outer split + per-fold clean-data layer (A2.1); heads saved so further explainers can be added without retraining;
faithfulness (deletion/insertion) for planted models.
Usage: python -m sxa.phase2 configs/phase2.yaml [run|embed] [--shard i/n]"""
import os, sys, json, time, hashlib, numpy as np, torch, yaml
from . import stats
from .model import Encoder, Head
from .pilot import Corpus, embed, key, scores_run
from .calibrate import fold_layers, train_fixed
from .explain import STFTFn, saliency, ig, pool_map

FRACS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

def conditions(cfg):
    return [(a, d) for a, v in cfg["artifacts"].items() for d in v["doses"]]

def jobs(cfg):
    J = [(f"unplanted_s{s}", None, cfg["seed_null"] + s) for s in range(cfg["n_unplanted"])]
    for a, v in cfg["artifacts"].items():
        cells = [(d, 1.0, "PD") for d in v["doses"]]
        rc = cfg.get("rho_cells", True)                        # True: frozen Phase-2 cells; False: rho 1 PD only (replication);
        if rc is True:                                         # list: those PD-linked rho values at rho_dose (DECISIONS 2026-12-08 ~23:00)
            cells += [(v["rho_dose"], r, "PD") for r in (0.5, 0.75, 0.9)] + [(v["rho_dose"], 1.0, "HC")]
        elif rc:
            cells += [(v["rho_dose"], float(r), "PD") for r in rc]
        for d, rho, linked in cells:
            for r in range(cfg["n_seeds"]):
                J.append((f"{a}_{d}_rho{rho}_{linked}_s{r}", dict(art=a, dose=d, rho=rho, linked=linked), cfg["seed_planted"] + r))
    return J

@torch.no_grad()
def faithfulness(f, R, base):
    """Deletion / insertion curves: replace the top-q fraction of STFT bins (ranked by |R|, per row) by the time-mean
    spectrum baseline (deletion), or start from the baseline and insert them (insertion). Returns logits (B, len(FRACS))."""
    B = R.shape[0]; flat = R.abs().reshape(B, -1); n = flat.shape[1]
    order = flat.argsort(1, descending=True); rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(n, device=R.device).expand(B, -1))
    rank = rank.reshape(R.shape); dele, ins = [], []
    for q in FRACS:
        top = rank < int(round(q * n))
        dele.append(f(torch.where(top, base, f.mag))); ins.append(f(torch.where(top, f.mag, base)))
    return torch.stack(dele, 1), torch.stack(ins, 1)

def explain_models(c, cfg, enc, models, folds, inputs, faith):
    sel = c.explained(cfg["n_explain"]); res = {}
    only = sorted(set(np.concatenate(list(sel.values())).tolist()))
    for art, dose in inputs:
        x, _ = c.planted(art, dose, only=only)
        for e in cfg["explainers"]:
            M, T, ids, FD, FI = [], [], [], [], []
            for m in models:
                h = m["head"].to("cuda")
                te = np.concatenate([sel[s] for s in c.speakers if folds[s] == m["fold"]])
                for i in range(0, len(te), 8):
                    f = STFTFn(enc, m["layer"], h, torch.as_tensor(x[te[i:i + 8]], device="cuda"))
                    base = f.mag.mean(-1, keepdim=True).expand_as(f.mag)
                    if e == "saliency":
                        r = saliency(f, f.mag)
                    elif e == "ig_mean":
                        r = ig(f, f.mag, base, cfg["ig_steps_mean"], 32, "uniform")
                    elif e == "ig":
                        r = ig(f, f.mag, torch.zeros_like(f.mag), cfg["ig_steps_zero"], 32, "log")
                    else:
                        raise ValueError(e)
                    M.append(pool_map(r).cpu().numpy()); T.append(r.abs().sum(1).cpu().numpy()); ids.append(te[i:i + 8])
                    if faith:
                        d_, i_ = faithfulness(f, r, base); FD.append(d_.cpu().numpy()); FI.append(i_.cpu().numpy())
                m["head"].cpu()
            ids = np.concatenate(ids); o = np.argsort(ids)
            res[(key(art, dose), e)] = dict(map=np.concatenate(M)[o].astype(np.float16), tm=np.concatenate(T)[o].astype(np.float32), ids=ids[o])
            if faith:
                res[(key(art, dose), e)].update(fdel=np.concatenate(FD)[o].astype(np.float32), fins=np.concatenate(FI)[o].astype(np.float32))
    return res

def save_run(path, meta, sc, ex, models):
    d = {"meta": json.dumps(meta), "scores": json.dumps(sc)}
    for (k, e), v in ex.items():
        for q, a in v.items():
            d["ids" if q == "ids" else f"{q}|{k}|{e}"] = a
    for m in models:
        for n, t in m["head"].state_dict().items():
            d[f"head{m['fold']}|{n}"] = t.cpu().numpy()
        d[f"norm{m['fold']}"] = np.array([m["mu"], m["sd"]], np.float64)
    tmp = path + ".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, path)

def main(cfg_path, stage="run", shard="0/1"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out + "/runs", exist_ok=True)
    i_sh, n_sh = map(int, shard.split("/"))
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg_sha = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()[:12]
    json.dump(dict(time=time.strftime("%F %T"), torch=torch.__version__, gpu=torch.cuda.get_device_name(), cfg_sha=cfg_sha,
                   shard=shard), open(f"{out}/environment_shard{i_sh}.json", "w"))
    c = Corpus(cfg); enc = Encoder(cfg["encoder"])
    ecfg = dict(cfg, doses={a: v["doses"] for a, v in cfg["artifacts"].items()})
    emb = embed(ecfg, c, enc)
    if stage == "embed":
        return
    folds, L = fold_layers(c, emb, cfg["kfold"])
    keys = ["clean"] + [key(a, d) for a, d in conditions(cfg)]
    for n, (name, spec, seed) in enumerate(jobs(cfg)):
        if n % n_sh != i_sh:
            continue
        p = f"{out}/runs/{name}.npz"
        if os.path.exists(p):
            continue
        t = time.time()
        models = train_fixed(c, emb, spec, seed, folds, L)
        sc = scores_run(c, emb, models, folds, keys)
        inputs = [(None, None)] + (conditions(cfg) if spec is None else [(spec["art"], spec["dose"])])
        ex = explain_models(c, cfg, enc, models, folds, inputs, faith=spec is not None)
        meta = dict(name=name, spec=spec, seed=seed, layers=[m["layer"] for m in models], cfg_sha=cfg_sha,
                    folds=folds, label=c.label, seconds=time.time() - t, shard=shard)
        save_run(p, meta, sc, ex, models)
        print(name, round(time.time() - t, 1), flush=True)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--shard")]
    sh = next((x.split("=", 1)[1] if "=" in x else sys.argv[sys.argv.index(x) + 1] for x in sys.argv[1:] if x.startswith("--shard")), "0/1")
    a = [x for x in a if x != sh]
    main(a[0], *(a[1:2] or ["run"]), shard=sh)
