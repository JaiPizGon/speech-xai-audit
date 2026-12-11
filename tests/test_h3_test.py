import pandas as pd
from sxa.h3_test import pairs

def _rows(t, art, score, n, k):
    return dict(type=t, art=art, control=False, score=score, n_models=n, n_learned=n, n_detected=k,
                rate=k / n if n else float("nan"), fail=(k / n < .5) if n else None)

def test_pairs_verdicts():
    R = []
    for t in ["gimeno:attn_time", "gimeno:attn_embed", "recapd:attn", "wavlm:saliency", "wavlm:ig_mean"]:
        att = not t.startswith("wavlm")
        R += [_rows(t, "D1", "B", 10, 0 if att else 10),          # attention fails D1, post hoc does not: p ~ 1e-5
              _rows(t, "L1", "B", 10, 10 if att else 9),          # both pass
              _rows(t, "L2", "B", 0 if att else 10, 0)]           # not estimable for attention -> dropped
    T, P = pairs(pd.DataFrame(R))
    assert len(P) == 6 and P.supports_H3.all() and not P.two_way.any()
    assert set(T.art) == {"D1", "L1"} and (T.groupby("pair").size() == 2).all()
    assert all(v == {"B": ["D1"]} for v in P.failed_att) and all(v == {"B": []} for v in P.failed_posthoc)

def test_pairs_no_difference():
    R = [_rows(t, a, "B", 10, 3) for t in ["gimeno:attn_time", "gimeno:attn_embed", "recapd:attn", "wavlm:saliency", "wavlm:ig_mean"]
         for a in ["D1", "L1"]]
    T, P = pairs(pd.DataFrame(R))
    assert not P.supports_H3.any() and all(v == [] for v in P.sets_differ_scores)
