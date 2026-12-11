import sys; sys.path.insert(0,"src"); import torch
from sxa.model import Encoder, PINS
for name in PINS:
    enc = Encoder(name); x = torch.randn(2, 80000, device="cuda") * .05
    with torch.no_grad():
        full = enc.m(enc.wav(x), output_hidden_states=True).hidden_states
        print(name, {L: float((enc.pooled(x, L) - full[L].mean(1)).abs().max()) for L in (0, 3, 6, 9, 12)}, "scale", float(full[6].mean(1).abs().mean()))
