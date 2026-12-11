"""Cost benchmark on SYNTHETIC audio (no result, timing only)."""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "src")
from sxa.model import Encoder, train_head
from sxa.explain import explain
enc = Encoder("microsoft/wavlm-base")
x = torch.randn(8, 80000, device="cuda") * .05
out = {}
with torch.no_grad():
    enc(x); torch.cuda.synchronize(); t = time.time()
    for _ in range(10): enc(x)
    torch.cuda.synchronize(); out["embed_s_per_segment"] = (time.time() - t) / 80
E = enc(x).detach()[:, 6].repeat(60, 1).cpu().numpy()
t = time.time(); h = train_head(E, np.arange(480) % 2, np.arange(480) // 16, 0); out["head_train_s"] = time.time() - t
h = h.cuda()
torch.cuda.reset_peak_memory_stats()
for m, kw in (("saliency", {}), ("ig", dict(steps=32, bs=8))):
    explain(enc, 6, h, x[:2], m, **kw); torch.cuda.synchronize(); t = time.time()
    explain(enc, 6, h, x[:4], m, **kw); torch.cuda.synchronize(); out[m + "_s_per_segment"] = (time.time() - t) / 4
out["peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
out["device"] = torch.cuda.get_device_name()
print(json.dumps(out, indent=1)); json.dump(out, open("results/benchmark_synthetic.json", "w"), indent=1)
