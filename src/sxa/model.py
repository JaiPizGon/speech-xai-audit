import numpy as np, torch, torch.nn as nn
from transformers import AutoModel

PINS = {"microsoft/wavlm-base": ("efa81aae7ff777e464159e0f877d54eac5b84f81", False),
        "facebook/wav2vec2-base": ("0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8", True),
        "facebook/hubert-base-ls960": ("dba3bb02fda4248b6e082697eee756de8fe8aa8a", True)}

class Encoder(nn.Module):
    """Frozen encoder, differentiable to the waveform. do_normalize is applied inside the graph exactly as the
    released feature extractor would (per utterance zero mean, unit variance)."""
    def __init__(self, name, device="cuda"):
        super().__init__()
        rev, self.norm = PINS[name]
        self.m = AutoModel.from_pretrained(name, revision=rev, attn_implementation="eager")
        self.m.eval().requires_grad_(False).to(device)
        self.m.config.apply_spec_augment = False
        self.device = device
    def wav(self, x):
        if self.norm:
            x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-7)
        return x
    def forward(self, x):
        """x (B,T) -> mean-pooled hidden states (B, 13, 768)."""
        h = self.m(self.wav(x), output_hidden_states=True).hidden_states
        return torch.stack([q.mean(1) for q in h], 1)
    def pooled(self, x, layer):
        """Mean-pooled hidden state of `layer`, running only the first `layer` transformer blocks."""
        blocks = self.m.encoder.layers
        self.m.encoder.layers = blocks[:layer]
        try:
            # last_hidden_state with k blocks is hidden_states[k] of the full model (checked in scripts/check_truncation.py)
            h = self.m(self.wav(x)).last_hidden_state
        finally:
            self.m.encoder.layers = blocks
        return h.mean(1)

class Head(nn.Module):
    def __init__(self, d=768, hid=32, p=0.2, mu=None, sd=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Dropout(p), nn.Linear(hid, 1))
        self.register_buffer("mu", torch.zeros(d) if mu is None else mu)
        self.register_buffer("sd", torch.ones(d) if sd is None else sd)
    def forward(self, e):
        return self.net((e - self.mu) / self.sd).squeeze(-1)

def train_head(E, y, spk, seed, epochs=200, lr=1e-3, wd=1e-2, device="cpu"):
    """E (N,768) segments; weights equalise speakers within class and classes overall."""
    torch.manual_seed(seed)
    E = torch.as_tensor(E, dtype=torch.float32, device=device)
    y = np.asarray(y); spk = np.asarray(spk)
    w = np.array([1.0 / (spk == s).sum() for s in spk])
    for c in (0, 1):
        w[y == c] /= w[y == c].sum()
    w = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    h = Head(d=E.shape[1], mu=E.mean(0), sd=E.std(0).clamp_min(1e-6)).to(device)
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        h.train(); opt.zero_grad()
        loss = (w * nn.functional.binary_cross_entropy_with_logits(h(E), yt, reduction="none")).sum()
        loss.backward(); opt.step()
    h.eval()
    return h
