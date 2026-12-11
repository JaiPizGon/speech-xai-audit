"""STFT-domain attribution: gradients w.r.t. magnitude with phase fixed, through the frozen encoder."""
import torch, torch.nn.functional as F
NFFT, HOP, WIN = 512, 160, 400

def stft(x):
    w = torch.hann_window(WIN, device=x.device, dtype=x.dtype)
    return torch.stft(x, NFFT, HOP, WIN, w, center=True, return_complex=True)

def istft(X, n):
    w = torch.hann_window(WIN, device=X.device, dtype=X.real.dtype)
    return torch.istft(X, NFFT, HOP, WIN, w, center=True, length=n)

def _grad(f, mag):
    mag = mag.detach().requires_grad_(True)
    return torch.autograd.grad(f(mag).sum(), mag)[0]

def saliency(f, mag):
    return _grad(f, mag).abs()

def quadrature(kind, steps):
    """(alphas, weights) on (0,1). 'uniform': midpoint rule. 'log': cells geometric in alpha from 1e-5 to 1 (nodes at the
    geometric mean of each cell); needed for the zero baseline, where the logit moves mostly below alpha=0.01."""
    import numpy as np
    if kind == "uniform":
        return (np.arange(steps) + .5) / steps, np.full(steps, 1 / steps)
    e = np.geomspace(1e-5, 1.0, steps + 1)
    return np.sqrt(e[1:] * e[:-1]), np.diff(e)

def ig(f, mag, baseline, steps=32, bs=8, kind="uniform"):
    """Integrated gradients along the straight path baseline -> mag, per-row phase fixed."""
    a, w = quadrature(kind, steps)
    a = torch.as_tensor(a, dtype=mag.dtype, device=mag.device); w = torch.as_tensor(w, dtype=mag.dtype, device=mag.device)
    tot = torch.zeros_like(mag)
    for b in range(mag.shape[0]):
        d = mag[b:b + 1] - baseline[b:b + 1]
        for i in range(0, steps, bs):
            al, wt = a[i:i + bs].view(-1, 1, 1), w[i:i + bs].view(-1, 1, 1)
            tot[b] += (f.repeat(b, al.shape[0], baseline[b:b + 1] + al * d) * wt).sum(0)
        tot[b] *= d[0]
    return tot

class STFTFn:
    """f(mag) -> logit; rowwise phase; supports gradient of K interpolants of row b."""
    def __init__(self, enc, layer, head, x):
        self.X = stft(x); self.n = x.shape[-1]
        self.enc, self.layer, self.head = enc, layer, head
        self.phase = self.X.angle(); self.mag = self.X.abs()
    def __call__(self, mag, phase=None):
        ph = self.phase if phase is None else phase
        return self.head(self.enc.pooled(istft(torch.polar(mag, ph), self.n), self.layer))
    def repeat(self, b, k, mags):
        """Sum-able gradients (k,F,T) for k interpolants of row b."""
        m = mags.detach().requires_grad_(True)
        out = self(m, self.phase[b:b + 1].expand(k, -1, -1)).sum()
        return torch.autograd.grad(out, m)[0]

def explain(enc, layer, head, x, method, steps=32, baseline="zero", bs=8):
    f = STFTFn(enc, layer, head, x)
    if method == "saliency":
        return saliency(f, f.mag)
    if method == "ig":
        return ig(f, f.mag, torch.zeros_like(f.mag), steps, bs, "log") if baseline == "zero" else \
            ig(f, f.mag, f.mag.mean(-1, keepdim=True).expand_as(f.mag), steps, bs, "uniform")
    if method == "random":
        return torch.rand_like(f.mag)
    raise ValueError(method)

def pool_map(R, fb=32, tb=50):
    """|relevance| pooled to fb x tb and L1-normalised."""
    q = F.adaptive_avg_pool2d(R.abs().unsqueeze(1), (fb, tb)).squeeze(1)
    return q / q.sum((1, 2), keepdim=True).clamp_min(1e-20)
