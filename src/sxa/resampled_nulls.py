"""Follow-up experiment A (self-review M5; user request 2026-12-10; DECISIONS 2026-12-10 "Follow-up A"): null models whose
training speakers are resampled, so the null range includes training-data variability and not only head initialisation.

Each null model: same split, same per-fold layers and same head training as Phase 2 (calibrate.train_fixed), but in every
outer fold the head is trained on a random subset of the training speakers (a fraction `subsample` of each class, without
replacement; drawing with replacement would have no effect because the head weights every speaker equally). It explains
the clean input and the seven rho-dose inputs with the Phase-2 explainers (saliency, IG mean baseline), exactly as a
Phase-2 null. Output files have the Phase-2 run format, so sxa.analyse_phase2 can use them as calibration/evaluation nulls.
Usage: python -m sxa.resampled_nulls configs/resampled_nulls.yaml [--shard i/n]"""
import os, sys, json, time, hashlib, numpy as np, torch, yaml
from .model import Encoder, train_head
from .pilot import Corpus, embed, key, build_training, scores_run
from .calibrate import fold_layers
from .phase2 import explain_models, save_run


def train_resampled(c, emb, seed, folds, L, frac):
    rng = np.random.default_rng(seed); models, kept = [], {}
    for f, (layer, inner) in L.items():
        tr = [s for s in c.speakers if folds[s] != f]
        sub = []
        for y in (0, 1):
            g = sorted(s for s in tr if c.label[s] == y)
            sub += sorted(rng.choice(g, int(round(frac * len(g))), replace=False).tolist())
        kept[f] = sub
        E, y_, sp, _ = build_training(c, emb, sub, None, seed, folds)
        h = train_head(E[:, layer], y_, sp, seed * 100 + f)
        with torch.no_grad():
            lt = h(torch.as_tensor(E[:, layer], dtype=torch.float32)).numpy()
        models.append(dict(fold=f, layer=layer, inner=inner, head=h, mu=lt.mean(), sd=lt.std() + 1e-9))
    return models, kept


def main(cfg_path, shard="0/1"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out + "/runs", exist_ok=True)
    i_sh, n_sh = map(int, shard.split("/"))
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg_sha = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()[:12]
    json.dump(dict(time=time.strftime("%F %T"), torch=torch.__version__, gpu=torch.cuda.get_device_name(), cfg_sha=cfg_sha,
                   shard=shard), open(f"{out}/environment_shard{i_sh}.json", "w"))
    c = Corpus(cfg); enc = Encoder(cfg["encoder"])
    conds = [(a, v["rho_dose"]) for a, v in cfg["artifacts"].items()]
    emb = embed(dict(cfg, doses={a: [d] for a, d in conds}), c, enc)
    folds, L = fold_layers(c, emb, cfg["kfold"])
    keys = ["clean"] + [key(a, d) for a, d in conds]
    for i in range(cfg["n_resampled"]):
        if i % n_sh != i_sh:
            continue
        name = f"resampled_s{i}"; p = f"{out}/runs/{name}.npz"
        if os.path.exists(p):
            continue
        t = time.time(); seed = cfg["seed_resampled"] + i
        models, kept = train_resampled(c, emb, seed, folds, L, cfg["subsample"])
        sc = scores_run(c, emb, models, folds, keys)
        ex = explain_models(c, cfg, enc, models, folds, [(None, None)] + conds, faith=False)
        meta = dict(name=name, spec=None, seed=seed, layers=[m["layer"] for m in models], cfg_sha=cfg_sha, folds=folds,
                    label=c.label, subsample=cfg["subsample"], kept={str(k): v for k, v in kept.items()},
                    seconds=time.time() - t, shard=shard)
        save_run(p, meta, sc, ex, models)
        print(name, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--shard")]
    sh = next((x.split("=", 1)[1] if "=" in x else sys.argv[sys.argv.index(x) + 1] for x in sys.argv[1:] if x.startswith("--shard")), "0/1")
    a = [x for x in a if x != sh]
    main(a[0], shard=sh)
