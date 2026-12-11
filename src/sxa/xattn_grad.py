"""Follow-up experiment B (self-review M9; user request 2026-12-10; DECISIONS 2026-12-10 "Follow-up B"): saliency of the
cross-attention models themselves, so that explanation type (attention vs gradient) is no longer confounded with model type.

The cross-attention models were not saved in the H3 run, so each is retrained exactly as in sxa.h3 (same split, layers,
assignment, seeds, training). Saliency is then computed as for the WavLM models (sxa.phase2): in the STFT magnitude domain,
phase fixed, gradient through the inverse STFT and frozen WavLM (frames of the fold's layer, normalised with the model's
training statistics) into the cross-attention model, to the logit difference. The DisVoice features of each segment are held
fixed at their extracted values (Praat features are not differentiable), so the map shows the WavLM-frame pathway only.
Run files use the Phase-2 format (map|k|saliency, tm|k|saliency, ids, scores), so sxa.analyse_phase2 / stats_phase2 apply.
Design: rho 1 and rho 0.5 PD-linked at the rho-dose (5 seeds each) and 50 null models (10 reference, 30 calibration,
10 evaluation; clean + the 7 rho-dose inputs).
Usage: python -m sxa.xattn_grad CONFIG [--shard i/n]"""
import os, sys, json, time, hashlib, numpy as np, torch, yaml
from . import assign
from .pilot import Corpus, key
from .phase2 import jobs
from .calibrate import SPLIT_SEED
from .model import Encoder
from .explain import stft, istft, saliency, pool_map
from .h3 import Data, train_fold, forward, batch


class XattnFn:
    """f(mag) -> logit difference of a cross-attention model; per-row phase and DisVoice features fixed."""
    def __init__(self, enc, md, x, Xn):
        self.X = stft(x); self.n = x.shape[-1]; self.enc, self.md = enc, md
        self.phase = self.X.angle(); self.mag = self.X.abs(); self.Xn = Xn
        Fmed, Fsd = md["norm"][0], md["norm"][1]
        self.med = torch.as_tensor(Fmed, dtype=torch.float32, device="cuda")
        sd = torch.as_tensor(Fsd, dtype=torch.float32, device="cuda")
        self.inv = torch.where(sd != 0, 1 / torch.where(sd != 0, sd, torch.ones_like(sd)), torch.zeros_like(sd))

    def frames(self, wav):
        blocks = self.enc.m.encoder.layers; self.enc.m.encoder.layers = blocks[:self.md["layer"]]
        try:
            h = self.enc.m(self.enc.wav(wav)).last_hidden_state          # = hidden_states[layer] (scripts/check_truncation.py)
        finally:
            self.enc.m.encoder.layers = blocks
        return (h - self.med) * self.inv

    def __call__(self, mag, phase=None):
        ph = self.phase if phase is None else phase
        Fr = self.frames(istft(torch.polar(mag, ph), self.n))
        b = batch(np.zeros((Fr.shape[0], 1, 768), np.float32), self.Xn, np.zeros(Fr.shape[0]))
        b["ssl"] = Fr; b["mask_ssl"] = torch.ones(Fr.shape[0], 1, Fr.shape[1], dtype=torch.bool, device="cuda")
        o = self.md["model"](b)["logits"]
        return o[:, 1] - o[:, 0]


def explain(c, cfg, enc, data, models, folds, inputs):
    sel = c.explained(cfg["n_explain"]); res = {}
    only = sorted(set(np.concatenate(list(sel.values())).tolist()))
    for art, dose in inputs:
        k = key(art, dose); x, _ = c.planted(art, dose, only=only); M, T, ids = [], [], []
        for md in models:
            md["model"].requires_grad_(False)
            Xmed, Xsd = md["norm"][2], md["norm"][3]
            te = np.concatenate([sel[s] for s in c.speakers if folds[s] == md["fold"]])
            for i in range(0, len(te), 8):
                idx = te[i:i + 8]
                Xn = md["nz"](data.X(k)[idx], Xmed, Xsd)
                f = XattnFn(enc, md, torch.as_tensor(x[idx], device="cuda"), Xn)
                r = saliency(f, f.mag)
                M.append(pool_map(r).cpu().numpy()); T.append(r.abs().sum(1).cpu().numpy()); ids.append(idx)
        ids = np.concatenate(ids); o = np.argsort(ids)
        res[(k, "saliency")] = dict(map=np.concatenate(M)[o].astype(np.float16), tm=np.concatenate(T)[o].astype(np.float32), ids=ids[o])
    return res


def main(cfg_path, shard="0/1"):
    cfg = yaml.safe_load(open(cfg_path)); out = cfg["out"]; os.makedirs(out + "/runs", exist_ok=True)
    family = cfg["family"]; i_sh, n_sh = map(int, shard.split("/"))
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg_sha = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()[:12]
    c = Corpus(cfg); data = Data(cfg, c); enc = Encoder("microsoft/wavlm-base")
    fl = json.load(open("results/calib/fold_layers.json"))
    folds = assign.speaker_folds(c.label, cfg["kfold"], SPLIT_SEED); layers = {int(f): L for f, L in fl["layers"].items()}
    assert all(folds[s] == fl["folds"][s] for s in c.speakers)
    conds = [(a, v["rho_dose"]) for a, v in cfg["artifacts"].items()]
    keys = ["clean"] + [key(a, d) for a, d in conds]
    J = jobs(cfg); U = [j for j in J if j[1] is None]; P = [j for j in J if j[1] is not None]; nr = cfg["null_split"][0]
    for n, (name, spec, seed) in enumerate(U[:nr] + P + U[nr:]):       # reference nulls, planted models, then other nulls
        if n % n_sh != i_sh: continue
        p = f"{out}/runs/{name}.npz"
        if os.path.exists(p): continue
        t = time.time()
        models = [train_fold(family, data, c, spec, seed, folds, f, layers[f], seed * 100 + f) for f in sorted(layers)]
        sc = {k: {} for k in keys}
        for md in models:
            for s in [s for s in c.speakers if folds[s] == md["fold"]]:
                for k in keys:
                    sc[k][s] = float(forward(family, data, md, k, c.idx[s])[0].mean())
        ex = explain(c, cfg, enc, data, models, folds, [(None, None)] + (conds if spec is None else [(spec["art"], spec["dose"])]))
        d = {"meta": json.dumps(dict(name=name, spec=spec, seed=seed, family=family, layers=[m["layer"] for m in models],
                                     cfg_sha=cfg_sha, folds=folds, label=c.label, seconds=time.time() - t, shard=shard)),
             "scores": json.dumps(sc)}
        for (k, e), v in ex.items():
            for q, a in v.items(): d["ids" if q == "ids" else f"{q}|{k}|{e}"] = a
        tmp = p + ".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, p)
        del models; torch.cuda.empty_cache()
        print(name, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--shard")]
    sh = next((x.split("=", 1)[1] if "=" in x else sys.argv[sys.argv.index(x) + 1] for x in sys.argv[1:] if x.startswith("--shard")), "0/1")
    a = [x for x in a if x != sh]
    main(a[0], shard=sh)
