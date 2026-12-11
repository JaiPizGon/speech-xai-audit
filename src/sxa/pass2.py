"""Second explainer pass (analysis_plan Amendment 3; scope and settings in DECISIONS 2026-12-09 ~23:30): IG with a zero
baseline and occlusion, computed with the SAVED heads of Phase-2 runs (no retraining). Writes run files in the Phase-2
format (maps, time profiles, faithfulness curves; scores copied from the source run) so sxa.analyse_phase2 applies.
Usage: python -m sxa.pass2 configs/pass2.yaml [--shard i/n]"""
import os, sys, json, time, hashlib, numpy as np, torch, yaml
from .model import Encoder, Head
from .pilot import Corpus, key
from .phase2 import conditions, faithfulness
from .analyse_phase2 import job_list
from .explain import STFTFn, ig, pool_map

def load_models(path):
    d = np.load(path); meta = json.loads(str(d["meta"])); models = []
    for f, L in enumerate(meta["layers"]):
        h = Head(); h.load_state_dict({k.split("|", 1)[1]: torch.as_tensor(d[k]) for k in d.files if k.startswith(f"head{f}|")})
        mu, sd = d[f"norm{f}"]; models.append(dict(fold=f, layer=L, head=h.eval(), mu=float(mu), sd=float(sd)))
    return models, meta, json.loads(str(d["scores"]))

@torch.no_grad()
def occlusion(f, base, nb, nt, bs=50):
    """Relevance of every STFT bin = logit(input) - logit(input with its patch replaced by base); nb x nt equal patches."""
    B, Fq, T = f.mag.shape
    fe = np.linspace(0, Fq, nb + 1).round().astype(int); te = np.linspace(0, T, nt + 1).round().astype(int)
    patches = [(fe[i], fe[i + 1], te[j], te[j + 1]) for i in range(nb) for j in range(nt)]
    y0 = f(f.mag).reshape(-1); R = torch.zeros_like(f.mag)
    for b in range(B):
        for k in range(0, len(patches), bs):
            P = patches[k:k + bs]; mm = f.mag[b:b + 1].repeat(len(P), 1, 1)
            for r, (a0, a1, b0, b1) in enumerate(P):
                mm[r, a0:a1, b0:b1] = base[b, a0:a1, b0:b1]
            out = f(mm, f.phase[b:b + 1].expand(len(P), -1, -1)).reshape(-1)
            for r, (a0, a1, b0, b1) in enumerate(P):
                R[b, a0:a1, b0:b1] = y0[b] - out[r]
    return R

def explain(c, cfg, enc, models, folds, inputs, faith):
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
                    if e == "ig":
                        r = ig(f, f.mag, torch.zeros_like(f.mag), cfg["ig_steps_zero"], 32, "log")
                    elif e == "occlusion":
                        r = occlusion(f, base, cfg["occl_bands"], cfg["occl_bins"])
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

def main(cfg_path, shard="0/1"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out + "/runs", exist_ok=True)
    i_sh, n_sh = map(int, shard.split("/"))
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg_sha = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()[:12]
    json.dump(dict(time=time.strftime("%F %T"), torch=torch.__version__, gpu=torch.cuda.get_device_name(), cfg_sha=cfg_sha,
                   shard=shard), open(f"{out}/environment_shard{i_sh}.json", "w"))
    c = Corpus(cfg); enc = Encoder(cfg["encoder"])
    # Run order only (outputs do not depend on it; the analysis takes the null split from job_list): reference nulls,
    # then planted models, then calibration and evaluation nulls, so the exposure-matched comparison completes first.
    J = job_list(cfg); nr = cfg.get("null_split", [10])[0]
    U = [j for j in J if j[1] is None]; P = [j for j in J if j[1] is not None]
    for n, (name, spec, seed) in enumerate(U[:nr] + P + U[nr:]):
        if n % n_sh != i_sh:
            continue
        p = f"{out}/runs/{name}.npz"
        if os.path.exists(p):
            continue
        t = time.time()
        models, meta, sc = load_models(f"{cfg['src_runs']}/{name}.npz")
        assert meta["spec"] == spec and meta["seed"] == seed, name
        inputs = [(None, None)] + (conditions(cfg) if spec is None else [(spec["art"], spec["dose"])])
        ex = explain(c, cfg, enc, models, meta["folds"], inputs, faith=spec is not None)
        meta.update(pass2=dict(cfg_sha=cfg_sha, explainers=cfg["explainers"], seconds=time.time() - t, shard=shard))
        d = {"meta": json.dumps(meta), "scores": json.dumps(sc)}
        for (k, e), v in ex.items():
            for q, a in v.items():
                d["ids" if q == "ids" else f"{q}|{k}|{e}"] = a
        tmp = p + ".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, p)
        print(name, round(time.time() - t, 1), flush=True)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--shard")]
    sh = next((x.split("=", 1)[1] if "=" in x else sys.argv[sys.argv.index(x) + 1] for x in sys.argv[1:] if x.startswith("--shard")), "0/1")
    main(a[0], shard=sh)
