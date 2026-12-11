"""Cut-off analysis (DECISIONS 2026-12-10 "Operational cut-offs"): analyse a run set with the null models that exist.
Usage: PYTHONPATH=src python scripts/cutoff_analysis.py CONFIG MIN_CAL  -> writes CONFIG with suffix _cutoff.yaml and runs
sxa.analyse_phase2 + sxa.stats_phase2 into the config's out dir. Reference nulls must be complete; calibration nulls must
number at least MIN_CAL, otherwise only the exposure-matched comparison is meaningful (stats still run)."""
import sys, os, yaml, subprocess
from sxa.phase2 import jobs
cfg_path, min_cal = sys.argv[1], int(sys.argv[2])
c = yaml.safe_load(open(cfg_path)); out = c["out"]; nr, nc, ne = c["null_split"]
U = [n for n, s, _ in jobs(c) if s is None]
ok = lambda n: os.path.exists(f"{out}/runs/{n}.npz")
ref, cal, ev = U[:nr], [u for u in U[nr:nr + nc] if ok(u)], [u for u in U[nr + nc:nr + nc + ne] if ok(u)]
assert all(ok(u) for u in ref), "reference nulls incomplete"
idx = lambda L: [int(u.split("_s")[1]) for u in L]
c2 = dict(c, null_ids=idx(ref) + idx(cal) + idx(ev), null_split=[nr, len(cal), len(ev)])
p2 = cfg_path.replace(".yaml", "_cutoff.yaml"); yaml.safe_dump(c2, open(p2, "w"), sort_keys=False)
print(f"{cfg_path}: reference {len(ref)}, calibration {len(cal)}/{nc}, evaluation {len(ev)}/{ne}; enough calibration: {len(cal) >= min_cal}", flush=True)
env = dict(os.environ, PYTHONPATH="src")
subprocess.run([".venv/bin/python", "-m", "sxa.analyse_phase2", p2, "3"], stdout=open(f"{out}/analysis.log", "w"), stderr=subprocess.STDOUT, env=env, check=True)
subprocess.run([".venv/bin/python", "-m", "sxa.stats_phase2", out], stdout=open(f"{out}/stats.log", "w"), stderr=subprocess.STDOUT, env=env, check=True)
print("done", flush=True)
