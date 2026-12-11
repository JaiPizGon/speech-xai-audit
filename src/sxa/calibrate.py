"""Reliance-only dose calibration (docs/analysis_plan.md Amendment 2, A2.1-A2.2). No explanation or detection score.
Fixed outer split (seed 0) for all models; per-fold layer chosen once on CLEAN training data.
Usage: python -m sxa.calibrate configs/calib.yaml [embed|run|select|all]"""
import os, sys, json, time, numpy as np, torch, yaml
from . import assign, stats
from .model import Encoder, train_head
from .pilot import Corpus, embed, conditions, key, build_training, choose_layer, scores_run

SPLIT_SEED = 0
TARGETS = [0.10, 0.25, 0.45, 0.70]

def fold_layers(c, emb, kfold):
    """Layer per outer fold from clean training speakers only (A2.1). Deterministic."""
    folds = assign.speaker_folds(c.label, kfold, SPLIT_SEED); L = {}
    for f in range(kfold):
        tr = [s for s in c.speakers if folds[s] != f]
        E, y, sp, _ = build_training(c, emb, tr, None, 0, folds)
        L[f] = choose_layer(E, y, sp, c.label, SPLIT_SEED * 10 + f)
    return folds, L

def train_fixed(c, emb, spec, seed, folds, L):
    models = []
    for f, (layer, inner) in L.items():
        tr = [s for s in c.speakers if folds[s] != f]
        E, y, sp, _ = build_training(c, emb, tr, spec, seed, folds)
        h = train_head(E[:, layer], y, sp, seed * 100 + f)
        with torch.no_grad():
            lt = h(torch.as_tensor(E[:, layer], dtype=torch.float32)).numpy()
        models.append(dict(fold=f, layer=layer, inner=inner, head=h, mu=lt.mean(), sd=lt.std() + 1e-9))
    return models

def reliance(sc, k, label, linked):
    r = assign.test_roles(label, list(label), linked)
    mix = lambda z: {s: sc[k][s] if z[s] else sc["clean"][s] for s in z}
    return stats.reliance_ci(mix(r["aligned"]), mix(r["conflicting"]), label)

def select(rows, grids):
    """A2.2 rule as revised 2026-12-04 (DECISIONS.md): choose the 4 grid doses minimising the summed |mean reliance - target|
    over the targets (optimal assignment, exhaustive), each target matched to a distinct dose; ties -> weaker doses.
    rho_dose = the dose matched to target 0.70."""
    import itertools
    out = {}
    for art, ds in grids.items():
        m = {d: float(np.mean([r["reliance"] for r in rows if r["art"] == art and r["dose"] == d and not r["null"]])) for d in ds}
        order = list(ds)                                       # grid order = weak -> strong
        if max(m.values()) < 0.10:
            out[art] = dict(doses=order[-4:], learnable=False, mean_reliance=m); continue
        best = None
        for sub in itertools.combinations(order, 4):
            for perm in itertools.permutations(sub):
                cost = sum(abs(m[d] - t) for d, t in zip(perm, TARGETS))
                k = (round(cost, 9), sum(order.index(d) for d in perm))
                if best is None or k < best[0]:
                    best = (k, perm)
        perm = best[1]
        out[art] = dict(doses=sorted(perm, key=order.index), learnable=True, rho_dose=perm[TARGETS.index(0.70)],
                        assignment={str(t): d for t, d in zip(TARGETS, perm)}, mean_reliance=m)
    return out

def main(cfg_path, stage="all"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    c = Corpus(cfg); t0 = time.time()
    enc = Encoder(cfg["encoder"]); emb = embed(cfg, c, enc)
    print("embedded", len(emb), "conditions", round(time.time() - t0, 1), "s", flush=True)
    if stage == "embed":
        return
    del enc; torch.cuda.empty_cache()
    folds, L = fold_layers(c, emb, cfg["kfold"])
    json.dump(dict(split_seed=SPLIT_SEED, folds=folds, layers={f: v[0] for f, v in L.items()},
                   inner_auroc={f: v[1] for f, v in L.items()}), open(f"{out}/fold_layers.json", "w"), indent=1)
    print("fold layers", {f: v[0] for f, v in L.items()}, flush=True)
    keys = ["clean"] + [key(a, d) for a, d in conditions(cfg)]
    p = f"{out}/calibration_runs.jsonl"
    done = set()
    if os.path.exists(p):
        done = {(r["art"], r["dose"], r["seed"], r["null"]) for r in map(json.loads, open(p))}
    jobs = [(a, d, 30000 + r, False) for a, d in conditions(cfg) for r in range(cfg["n_seeds"])]
    nulls = [(None, None, 31000 + r, True) for r in range(cfg["n_null"])]
    with open(p, "a") as fh:
        for a, d, seed, null in nulls + jobs:
            targets = [cd for cd in conditions(cfg) if (cd[0], cd[1], seed, True) not in done] if null else [(a, d)]
            if not targets or (not null and (a, d, seed, null) in done):
                continue
            t = time.time()
            spec = None if null else dict(art=a, dose=d, rho=1.0, linked="PD")
            models = train_fixed(c, emb, spec, seed, folds, L)
            sc = scores_run(c, emb, models, folds, keys)
            for ta, td in targets:
                r = reliance(sc, key(ta, td), c.label, "PD")
                fh.write(json.dumps(dict(art=ta, dose=td, seed=seed, null=null, reliance=r[0], lb95=r[1], lo=r[2], hi=r[3],
                                         clean_auroc=stats.speaker_auroc(sc["clean"], c.label), seconds=time.time() - t)) + "\n")
            fh.flush()
            print("null" if null else f"{a}_{d}", seed, round(time.time() - t, 1), flush=True)
    rows = [json.loads(l) for l in open(p)]
    sel = select(rows, cfg["doses"])
    nat = {}
    for a, ds in cfg["doses"].items():
        nat[a] = {str(d): float(np.percentile([r["reliance"] for r in rows if r["null"] and r["art"] == a and r["dose"] == d], 95)) for d in ds}
    json.dump(dict(selection=sel, native_p95=nat, targets=TARGETS, n_seeds=cfg["n_seeds"], n_null=cfg["n_null"]),
              open(f"{out}/dose_selection.json", "w"), indent=1, default=str)
    print(json.dumps(sel, indent=1, default=str))

if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3] or ["all"]))
