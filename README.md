# Hidden in the Recording: planted-shortcut audit of explanations for Parkinson's speech models

Code for the article "Hidden in the Recording: Can Explanations of Parkinson's Speech Models Reveal Localized and
Diffuse Shortcuts?" (J. Pizarroso Gonzalo). The study plants recording artifacts (noise bursts, inserted silence,
low-pass filtering, a noise floor, a gain change) into Parkinson's disease (PD) speech, trains models that learn them,
and tests whether post hoc explanations and cross-attention maps reveal the learned shortcut.

The aggregate results used to generate the paper tables and figures are deposited separately on Zenodo. See the article's Data Availability Statement for the results link. This repository contains code only; it does not include speech recordings, speaker metadata, the manuscript, or earlier Git history.

## Contents

| Path | What it is |
|---|---|
| `src/sxa/` | Library: corpora (`mdvr.py`, `italian.py`, `neurovoz.py`), artifacts (`artifacts.py`), models (`model.py`), explanations (`explain.py`), detection scores (`scores.py`), runners and analyses. |
| `src/sxa/xattn/` | Cross-attention models vendored verbatim from interpreting-ssl-parkinson-speech @45a4c31 and RECA-PD @ee56f2e, each with its MIT licence. |
| `src/sxa_disvoice/` | Thin wrapper that calls DisVoice (run in a separate environment, see below). |
| `configs/` | One YAML file per experiment; `out:` names its results folder. |
| `scripts/` | Data preparation, analyses, paper tables and figure generators. |
| `tests/` | Unit tests (`pytest`). |

## Setup

- Python 3.11. Install the pinned environment: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.lock`.
- Encoders (downloaded once, pinned revisions in `src/sxa/model.py`): `microsoft/wavlm-base` and
  `facebook/hubert-base-ls960`. The runs used `HF_HOME=data/hf` and `HF_HUB_OFFLINE=1` after the first download.
- H3 only: DisVoice at commit 3d7a736 in `third_party/DisVoice`
  (`git clone https://github.com/jcvasquezc/DisVoice.git third_party/DisVoice && git -C third_party/DisVoice checkout 3d7a736`)
  and a Python 3.10 environment `.venv-disvoice` built from `env/disvoice_freeze.txt`.
- A GPU is needed for training and explanation (we used one 35 GB slice of an H200).

## Data

The speech corpora are not redistributed. Download them from their sources and place them under `data/`:

- MDVR-KCL (CC BY 4.0), https://doi.org/10.5281/zenodo.2867216, unzipped to `data/mdvr/` (`ReadText/` is used).
- Italian Parkinson's Voice and Speech, https://doi.org/10.21227/aw6b-tg17, unzipped to `data/italian_pvs/`.
  Speakers are pseudonymized from the folder paths (`src/sxa/italian.py`); never publish the folder names.
- NeuroVoz (CC BY 4.0), https://doi.org/10.5281/zenodo.10777657, in `data/neurovoz_v3/` (`data/audios/`, `metadata/`).

## Running the experiments

All commands run from the repository root with `PYTHONPATH=src` and the `.venv` interpreter; GPU runs used `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Training and explanation
runs are resumable (finished runs are skipped) and can be split across workers with `--shard i/n`. `N` is the number
of analysis processes.

| Step | Commands |
|---|---|
| Native (unplanted) audits | `python -m sxa.native configs/pilot.yaml`; `python scripts/italian_native.py`; `python scripts/neurovoz_native.py` |
| Pilot | `python -m sxa.pilot configs/pilot.yaml all`; `python -m sxa.analyse_pilot configs/pilot.yaml` |
| Dose calibration | `python -m sxa.calibrate configs/calib.yaml all`; `python scripts/make_phase2_config.py` |
| Main experiment (WavLM, MDVR-KCL) | `python -m sxa.phase2 configs/phase2.yaml embed`; `python -m sxa.phase2 configs/phase2.yaml run --shard i/n` |
| Analysis of any run set | `python -m sxa.analyse_phase2 CONFIG N`; `python -m sxa.stats_phase2 RESULTS_DIR`; `python -m sxa.c_ident CONFIG N` |
| HuBERT replication | `python -m sxa.phase2 configs/rep_hubert.yaml embed`; `... run --shard i/n`; then `configs/rep_hubert_rho05.yaml run` (same results folder) |
| Cross-attention models (H3) | `python scripts/h3_export_wavs.py configs/rep_hubert.yaml data/h3/wav`; `python scripts/h3_frames.py configs/rep_hubert.yaml data/h3/frames`; DisVoice: `.venv-disvoice/bin/python -m sxa_disvoice.extract data/h3/wav data/h3/disvoice N`; `python -m sxa.h3 configs/h3_bench_{gimeno,recapd}.yaml bench`; `python -m sxa.h3 configs/h3_{gimeno,recapd}.yaml run --shard i/n`; `python -m sxa.analyse_phase2 configs/h3_{gimeno,recapd}.yaml N`; `python -m sxa.h3_test` |
| Italian PVS replication | `python scripts/italian_segments.py`; `python -m sxa.phase2 configs/italian.yaml embed`; `... run --shard i/n` |
| NeuroVoz replication | `python scripts/neurovoz_segments.py`; `python -m sxa.phase2 configs/neurovoz.yaml embed`; `... run --shard i/n` |
| Second explainer pass | `python -m sxa.pass2 configs/pass2.yaml --shard i/n` |
| Follow-up A (resampled-speaker nulls) | `python -m sxa.resampled_nulls configs/resampled_nulls.yaml --shard i/n`; `python -m sxa.analyse_phase2 configs/resampled_nulls_analysis.yaml N`; `python -m sxa.stats_phase2 results/resampled_nulls/combined` |
| Follow-up B (saliency of the cross-attention models) | `python -m sxa.xattn_grad configs/xattn_grad_{recapd,gimeno}.yaml --shard i/n`; `python scripts/xattn_grad_analysis.py` |
| Post hoc analyses | `python scripts/logit_shift.py CONFIG ...`; `python scripts/review_analyses.py` |

## Regenerating the article's numbers, tables and figures

Unpack the Zenodo results archive at the repository root so its `results/` directory sits alongside `src/`, then:

```
PYTHONPATH=src .venv/bin/python scripts/make_paper_assets.py   # -> paper/macros.tex, paper/tables/
PYTHONPATH=src .venv/bin/python scripts/paper_figures.py       # -> paper/figures/
PYTHONPATH=src .venv/bin/python -m pytest -q
```


## Use of generative AI

The code, experiments, analyses and first draft of the article were produced with Claude Code (Anthropic, model Claude
Opus 5.5) under the author's written protocol and approval checkpoints; see the article's Methods and Acknowledgments.

## Licence

MIT (see `LICENSE`). The vendored files in `src/sxa/xattn/` keep their own MIT licences. The MDPI LaTeX template in
