"""H3 configs from configs/rep_hubert_rho05.yaml (same cells as the HuBERT replication incl. rho 0.5; no hand-typed doses).
Usage: python scripts/make_h3_config.py"""
import yaml
base = yaml.safe_load(open("configs/rep_hubert_rho05.yaml"))
for fam in ("gimeno", "recapd"):
    ex = ["attn_time", "attn_embed"] if fam == "gimeno" else ["attn"]
    cfg = dict(base, encoder="microsoft/wavlm-base", family=fam, out=f"results/h3/{fam}", cache=None, dv_root="data/h3/disvoice",
               frames_root="data/h3/frames", explainers=ex, frame_hop=320, c_summaries={e: "attention" for e in ex})
    yaml.safe_dump(cfg, open(f"configs/h3_{fam}.yaml", "w"), sort_keys=False)
    b = dict(cfg, out=f"results/h3/bench_{fam}",
             artifacts={"L1": dict(doses=[10], rho_dose=10), "D1": dict(doses=[7000], rho_dose=7000)},
             bench_jobs=[["bench_null_s0", None, 59000], ["bench_null_s1", None, 59001],
                         ["bench_L1_10_rho1.0_PD", dict(art="L1", dose=10, rho=1.0, linked="PD"), 69000],
                         ["bench_D1_7000_rho1.0_PD", dict(art="D1", dose=7000, rho=1.0, linked="PD"), 69000]])
    yaml.safe_dump(b, open(f"configs/h3_bench_{fam}.yaml", "w"), sort_keys=False)
    print(fam, "ok")
