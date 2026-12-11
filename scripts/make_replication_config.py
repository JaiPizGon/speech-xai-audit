"""Replication config (Amendment 3: encoder swap at the 0.25-target dose and rho_dose, rho 1 PD-linked) from
results/calib/dose_selection.json and configs/phase2.yaml (no hand-typed doses).
Usage: python scripts/make_replication_config.py OUT.yaml ENCODER CACHE_DIR OUT_DIR"""
import sys, json, yaml
out, encoder, cache, odir = sys.argv[1:5]
sel = json.load(open("results/calib/dose_selection.json"))["selection"]
base = yaml.safe_load(open("configs/phase2.yaml"))
num = lambda d: float(d) if "." in str(d) else int(d)
arts = {}
for a, v in sel.items():
    lo, hi = num(v["assignment"]["0.25"]), num(v["rho_dose"])
    assert hi == base["artifacts"][a]["rho_dose"]
    arts[a] = dict(doses=[d for d in base["artifacts"][a]["doses"] if d in (lo, hi)], rho_dose=hi)
cfg = dict(base, encoder=encoder, cache=cache, out=odir, rho_cells=False, artifacts=arts)
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False); print(open(out).read())
