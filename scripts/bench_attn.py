"""Speed/equivalence of eager vs sdpa for IG; synthetic audio, untrained head."""
import sys, time, torch; sys.path.insert(0, "src")
from sxa import model as M
from transformers import AutoModel
from sxa.explain import explain
torch.manual_seed(0); x = torch.randn(4, 80000, device="cuda") * .05; h = M.Head().cuda().eval()
for impl in ("eager", "sdpa"):
    try:
        enc = M.Encoder("microsoft/wavlm-base")
        enc.m = AutoModel.from_pretrained("microsoft/wavlm-base", revision=M.PINS["microsoft/wavlm-base"][0], attn_implementation=impl).eval().requires_grad_(False).cuda()
    except Exception as e:
        print(impl, "unsupported:", str(e)[:120]); continue
    explain(enc, 6, h, x[:1], "ig", steps=8)
    for bs in (8, 16, 32):
        torch.cuda.synchronize(); t = time.time(); r = explain(enc, 6, h, x[:2], "ig", steps=32, bs=bs); torch.cuda.synchronize()
        print(impl, "bs", bs, round((time.time() - t) / 64 * 1000, 2), "ms/step", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", float(r.abs().sum()), flush=True)
