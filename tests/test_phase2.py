import torch, yaml
from sxa.phase2 import faithfulness, FRACS, jobs

class Toy:
    """logit = sum of bins weighted by w; relevance = w*mag puts the most important bins first."""
    def __init__(self, mag, w): self.mag, self.w = mag, w
    def __call__(self, m): return (m * self.w).sum((1, 2))

def test_faithfulness_endpoints_and_monotone():
    torch.manual_seed(0); mag = torch.rand(3, 10, 20); w = torch.rand(10, 20)
    f = Toy(mag, w); base = torch.zeros_like(mag); R = mag * w
    d, i = faithfulness(f, R, base)
    assert d.shape == (3, len(FRACS)) and torch.allclose(d[:, 0], f(mag)) and torch.allclose(d[:, -1], f(base))
    assert torch.allclose(i[:, 0], f(base)) and torch.allclose(i[:, -1], f(mag))
    assert (d[:, 1:] <= d[:, :-1] + 1e-6).all() and (i[:, 1:] >= i[:, :-1] - 1e-6).all()

def test_true_relevance_beats_random_on_deletion():
    torch.manual_seed(1); mag = torch.rand(4, 16, 32); w = torch.rand(16, 32) ** 4
    f = Toy(mag, w); base = torch.zeros_like(mag)
    dt, _ = faithfulness(f, mag * w, base); dr, _ = faithfulness(f, torch.rand_like(mag), base)
    assert (dt[:, 3] < dr[:, 3]).all()

def test_jobs_cells():
    cfg = dict(n_unplanted=3, seed_null=50000, seed_planted=60000, n_seeds=2,
               artifacts={"L1": dict(doses=[0, 5, 10, 15], rho_dose=15)})
    J = jobs(cfg); names = [j[0] for j in J]
    assert len(J) == 3 + (4 + 3 + 1) * 2 and len(set(names)) == len(names)
    assert sum(1 for j in J if j[1] and j[1]["linked"] == "HC") == 2

def test_job_lists_frozen():
    import yaml
    from sxa.phase2 import jobs
    J = lambda p: [n for n, _, _ in jobs(yaml.safe_load(open(p)))]
    a, b, c = J("configs/phase2.yaml"), J("configs/rep_hubert.yaml"), J("configs/rep_hubert_rho05.yaml")
    assert len(a) == 410 and len(b) == 200 and len(c) == 235 and set(b) <= set(c)
    assert sum("_rho0.5_PD_" in n for n in c) == 35
