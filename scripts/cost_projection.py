"""Project Phase-2 GPU cost from the measured pilot runs (results/pilot/runs/*.npz meta.seconds).

Model fitted on the 180 pilot runs: seconds = n_inputs * (b0 + b1 * mean_chosen_layer)
(each explained input = 74 segments x Saliency + IG64 + IGmean32 = 97 gradient evaluations per segment).
Design parameters for the scenarios are DESIGN CHOICES, not results; extra-explainer gradient-equivalents
(SmoothGrad, GradientSHAP, occlusion) are ASSUMPTIONS stated in the output, not measurements.
Usage: python scripts/cost_projection.py  -> results/pilot/cost_projection.json
"""
import glob, json, numpy as np

R = []
for f in sorted(glob.glob("results/pilot/runs/*.npz")):
    m = json.loads(str(np.load(f)["meta"]))
    n_in = 7 if m["spec"] is None else 2          # unplanted: clean + 6 conditions; planted: clean + own
    R.append((n_in, float(np.mean(m["layers"])), m["seconds"], m["spec"] is None))
R = np.array(R, float)
X = np.c_[R[:, 0], R[:, 0] * R[:, 1]]; y = R[:, 2]
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ beta; mape = float(np.mean(np.abs(pred - y) / y))
lay_typ = float(np.median(R[R[:, 3] == 1, 1]))     # typical chosen layer of unplanted models
u = float(beta[0] + beta[1] * lay_typ)             # seconds per (model, input condition), pilot explainer set

PILOT_GRAD = 1 + 64 + 32
EXTRA = {"smoothgrad_25": 25, "gradientshap_25": 25, "occlusion_320fwd_as_grad_equiv": 107}  # ASSUMPTIONS

def cost(corpora, encoders, arts, planted_per_art, nulls, null_inputs_per_art, grad_mult=1.0):
    """planted_per_art: planted models per artifact (dose x rho x link x seeds as designed). Each planted model
    explains 2 inputs; each null explains 1 clean + null_inputs_per_art * arts planted inputs."""
    per_unit = (arts * planted_per_art * 2 + nulls * (1 + null_inputs_per_art * arts)) * u * grad_mult
    return corpora * encoders * per_unit / 3600

full_mult = (PILOT_GRAD + sum(EXTRA.values())) / PILOT_GRAD
S = {
 "S0_full_factorial_all_explainers": dict(corpora=2, encoders=3, arts=7, planted_per_art=4 * 8 * 5, nulls=130, null_inputs_per_art=4, grad_mult=full_mult),
 "S1_full_factorial_pilot_explainers": dict(corpora=2, encoders=3, arts=7, planted_per_art=4 * 8 * 5, nulls=130, null_inputs_per_art=4),
 "S2_fractional_1corpus_1encoder_130nulls": dict(corpora=1, encoders=1, arts=7, planted_per_art=(4 + 3 + 1) * 5, nulls=130, null_inputs_per_art=4),
 "S3_fractional_1corpus_1encoder_70nulls": dict(corpora=1, encoders=1, arts=7, planted_per_art=(4 + 3 + 1) * 5, nulls=70, null_inputs_per_art=4),
}
out = dict(fit=dict(n_runs=len(R), b0=float(beta[0]), b1_per_layer=float(beta[1]), mean_abs_pct_error=mape,
                    typical_layer_unplanted=lay_typ, seconds_per_model_input=u),
           pilot_grad_evals_per_segment=PILOT_GRAD, extra_explainers_ASSUMED_grad_equiv=EXTRA, full_explainer_multiplier=full_mult,
           budget_hours=120, gpu="H200 MIG 1g.18gb (this allocation)",
           notes="Fractional S2/S3: per artifact 4 doses at rho=1 PD-linked + rho {0.5,0.75,0.9} at one dose + HC-linked at one dose, 5 seeds. "
                 "Excludes eGeMAPS, cross-attention models (not measured) and embedding caching.",
           scenarios={k: dict(v, gpu_hours=round(cost(**v), 1), gpu_days=round(cost(**v) / 24, 1)) for k, v in S.items()})
json.dump(out, open("results/pilot/cost_projection.json", "w"), indent=1)
print(json.dumps(out, indent=1))
