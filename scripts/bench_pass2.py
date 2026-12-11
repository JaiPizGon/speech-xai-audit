"""Timing benchmark for the second explainer pass (IG zero baseline, occlusion) on one saved Phase-2 null head.
Usage: HF_HOME=data/hf HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/bench_pass2.py"""
import time, numpy as np, torch, yaml
from sxa.model import Encoder, Head
from sxa.pilot import Corpus
from sxa.explain import STFTFn, saliency, ig
cfg = yaml.safe_load(open("configs/phase2.yaml")); c = Corpus(cfg); enc = Encoder(cfg["encoder"])
d = np.load("results/phase2/runs/unplanted_s0.npz")
for layer, fold in [(3, 1), (6, 2), (0, 0)]:
    sd = {k.split("|", 1)[1]: torch.as_tensor(d[k]) for k in d.files if k.startswith(f"head{fold}|")}
    h = Head(); h.load_state_dict(sd); h = h.cuda().eval()
    x = torch.as_tensor(c.segs[:8], device="cuda")
    f = STFTFn(enc, layer, h, x); torch.cuda.synchronize()
    t = time.time(); saliency(f, f.mag); torch.cuda.synchronize(); ts = time.time() - t
    t = time.time(); ig(f, f.mag, torch.zeros_like(f.mag), 64, 32, "log"); torch.cuda.synchronize(); ti = time.time() - t
    base = f.mag.mean(-1, keepdim=True).expand_as(f.mag); Fq, T = f.mag.shape[1:]
    def occ(nf, nt, bs=64):
        fe = np.linspace(0, Fq, nf + 1).astype(int); te = np.linspace(0, T, nt + 1).astype(int); n = 0
        with torch.no_grad():
            for b in range(1):                          # one segment
                masks = [(fe[i], fe[i + 1], te[j], te[j + 1]) for i in range(nf) for j in range(nt)]
                for k in range(0, len(masks), bs):
                    mm = f.mag[b:b + 1].repeat(len(masks[k:k + bs]), 1, 1).clone()
                    for r, (a0, a1, b0, b1) in enumerate(masks[k:k + bs]): mm[r, a0:a1, b0:b1] = base[b, a0:a1, b0:b1]
                    f(mm, f.phase[b:b + 1].expand(len(mm), -1, -1)); n += len(mm)
        return n
    t = time.time(); n1 = occ(8, 50); torch.cuda.synchronize(); to1 = time.time() - t
    t = time.time(); n2 = occ(32, 1) + occ(1, 50); torch.cuda.synchronize(); to2 = time.time() - t
    print(f"layer {layer}: per segment saliency {ts/8:.3f}s, IG-zero64 {ti/8:.3f}s, occlusion 8x50 {to1:.3f}s ({n1} fwd), occlusion 32+50 marginal {to2:.3f}s ({n2} fwd)", flush=True)
