"""DisVoice static features per WAV (DECISIONS 2026-12-09 ~10:00). Runs in .venv-disvoice. Resumable: one npz per WAV.
Usage: python -m sxa_disvoice.extract WAV_ROOT OUT_ROOT N_PROCS [LIMIT]
Each npz: articulation (488), glottal (36), phonation (28), prosody (103) raw static vectors (NaN kept; selection and
NaN -> 0 at load time), seconds per module, and an `errors` string (empty if none)."""
import os, sys, glob, time, json, numpy as np
from multiprocessing import Pool
MODS = None

def _init():
    global MODS
    import sxa_disvoice as S
    MODS = dict(articulation=S.Articulation(), glottal=S.Glottal(), phonation=S.Phonation(), prosody=S.Prosody())

def one(a):
    wav, out = a
    if os.path.exists(out):
        return None
    d, err, sec = {}, [], {}
    for name, m in MODS.items():
        t = time.time()
        try:
            v = np.atleast_2d(np.asarray(m.extract_features_file(wav, static=True, plots=False, fmt="npy"), dtype=np.float64))[0]
        except Exception as e:
            v = np.array([np.nan]); err.append(f"{name}: {type(e).__name__}: {str(e)[:150]}")
        d[name] = v; sec[name] = time.time() - t
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, **d, seconds=json.dumps(sec), errors=" | ".join(err)); os.replace(tmp, out)
    return os.path.basename(wav), sec, err

def main(wav_root, out_root, nproc, limit=None):
    order = os.environ.get("DV_ORDER", "").split(",")            # condition dirs to do first (benchmark needs them early)
    wavs = sorted(glob.glob(f"{wav_root}/*/*.wav"), key=lambda w: (order.index(os.path.basename(os.path.dirname(w)))
                  if os.path.basename(os.path.dirname(w)) in order else len(order), w))
    jobs = [(w, os.path.join(out_root, os.path.basename(os.path.dirname(w)), os.path.basename(w)[:-4] + ".npz")) for w in wavs]
    for _, o in jobs: os.makedirs(os.path.dirname(o), exist_ok=True)
    jobs = [j for j in jobs if not os.path.exists(j[1])]
    if limit: jobs = jobs[::max(1, len(jobs) // int(limit))][: int(limit)]
    print(f"{len(jobs)} files to do", flush=True); t0 = time.time(); n = 0
    with Pool(int(nproc), initializer=_init) as p:
        for r in p.imap_unordered(one, jobs, chunksize=1):
            if r is None: continue
            n += 1
            if r[2]: print("ERROR", r[0], r[2], flush=True)
            if n % 50 == 0 or limit: print(n, r[0], {k: round(v, 1) for k, v in r[1].items()}, round(time.time() - t0), "s", flush=True)
    print("finished", n, round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    main(*sys.argv[1:])
