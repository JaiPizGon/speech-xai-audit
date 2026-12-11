"""Write configs/phase2.yaml from results/calib/dose_selection.json (no hand-typed doses).
Usage: python scripts/make_phase2_config.py OUT.yaml N_UNPLANTED N_SEEDS [OUT_DIR] [ARTS]"""
import sys, json, yaml
out, n_unpl, n_seeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
odir = sys.argv[4] if len(sys.argv) > 4 else "results/phase2"
arts = sys.argv[5].split(",") if len(sys.argv) > 5 else None
sel = json.load(open("results/calib/dose_selection.json"))["selection"]
num = lambda d: float(d) if "." in str(d) else int(d)
cfg = dict(root="data/mdvr", task="ReadText", bandwidth=None, seg_file="data/cache/mdvr_segments.npz", cache="data/cache/pilot",
           out=odir, encoder="microsoft/wavlm-base", max_seg=20, kfold=5, n_unplanted=n_unpl, n_seeds=n_seeds,
           seed_null=50000, seed_planted=60000, n_explain=2, explainers=["saliency", "ig_mean"], ig_steps_mean=32, ig_steps_zero=64,
           artifacts={a: dict(doses=[num(d) for d in v["doses"]], rho_dose=num(v["rho_dose"]))
                      for a, v in sel.items() if arts is None or a in arts})
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False); print(open(out).read())
