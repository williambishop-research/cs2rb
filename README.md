# CS2RB: the Counter-Strike 2 Round Benchmark

CS2RB asks how the predictive advantage of individual-player models over aggregate models changes as training data grow. The task is round-win prediction in professional Counter-Strike 2.

- **Paper (v1.1, December 2026):** [paper/CS2RB.pdf](paper/CS2RB.pdf) ([Markdown source](paper/CS2RB.md)). It revises the analysis of v1.0 ([archived v1.0 paper](paper/CS2RB_v1.0.pdf)) on the same dataset, and [CHANGELOG.md](CHANGELOG.md) lists the changes.
- **Data (unchanged from v1.0):** https://doi.org/10.5281/zenodo.22970589. 4,768,984 live round states from 12,742 map recordings (5,725 matches, January–August 2026, seven maps). See the [dataset card](DATASET_CARD.md).
- **Results:** v1.1 protocol, search logs, per-fit records and result tables are in [benchmark/v1_1/](benchmark/v1_1/) and [results/v1_1/](results/v1_1/). Every v1.0 per-fit metric, trace and analysis output remains intact in [results/](results/).

## Headline result (v1.1)

Version 1.0 reported a full-scale set-model advantage of `1.74 × 10⁻³` in test log loss (`1.73 × 10⁻³` on the later holdout). Version 1.1 corrects two weaknesses in the aggregate models. It adds six living-player height summaries derived from the released token columns (34 aggregate features, resolving horizontal-only site distances on vertically stacked Nuke), and it tunes both XGBoost and the MLP on validation loss at every map and training scale (20%, 50%, 100%). It also combines match-bootstrap sampling with four-seed training variation in all reported intervals.

| Set model minus aggregate model (× 10⁻³ log loss, 95% interval including seed variation) | 20% of matches | 100% of matches | Change, 20% → 100% |
|---|---:|---:|---:|
| **Validation-selected pair (v1.1, seven maps, test)** | −1.44 [−2.39, −0.48] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
| Deep Sets − tuned XGBoost (test) | −1.93 [−3.10, −0.75] | −0.61 [−1.42, +0.20] | +1.32 [+0.34, +2.29] |
| Set Transformer − tuned XGBoost (test) | −2.37 [−3.54, −1.20] | −0.97 [−1.73, −0.20] | +1.40 [+0.43, +2.37] |
| Set Transformer − tuned MLP (test) | −2.21 [−3.18, −1.24] | −1.98 [−2.52, −1.44] | +0.23 [−1.12, +1.58] |
| *Validation-selected pair (v1.0 refitted aggregates, test)* | −2.35 [−3.25, −1.44] | −1.75 [−2.67, −0.84] | +0.59 [−0.83, +2.01] |

**Confirmed on 1,536 later matches.** Because the two aggregate corrections were chosen after reviewing v1.0 test results, a protocol note ([benchmark/v1_1/PROTOCOL_v1.1.md](benchmark/v1_1/PROTOCOL_v1.1.md)) fixed the features, grids, selection rule, interval method and four checks before scoring any v1.1 model on the out-of-time holdout (19 August – 25 September 2026, 1,192,077 live states, six maps). All three rule-bearing checks were confirmed:

- **C1 (primary holdout gap at 100%):** **−0.61 [−1.18, −0.03] × 10⁻³** (against −0.86 on the same six maps' test period, and −1.71 with refitted v1.0 aggregates).
- **C3 (Nuke height features on XGBoost at 100%):** **−2.70 [−3.35, −2.04] × 10⁻³** (Nuke's full-scale selected gap falls from −4.63 [−4.73 published] to −1.56 on test, and from −4.38 to −1.10 on holdout).
- **C4 (XGBoost tuning at 20%, six maps):** **−2.47 [−2.96, −1.99] × 10⁻³**.
- **Practical size:** At full scale, set models without player positions are level with the corrected aggregate models (`+0.25` and `−0.14`), forecasts differ by ≥10 percentage points in 3.4% of states, and an eight-fit `XGBoost + MLP` aggregate ensemble comes within `0.51 × 10⁻³` of the Set Transformer ensemble on test and is level on the holdout (`−0.18 [−0.50, +0.15]`).

All per-map results, ablations, situation breakdowns and sensitivity checks are in [paper/CS2RB.pdf](paper/CS2RB.pdf), [results/v1_1/](results/v1_1/) and [results/](results/).

## Quick start

```bash
pip install -r requirements.txt
# download the archive from the DOI above and put its states/ folder at data/states/
cd data && sha256sum -c SHA256SUMS.txt && cd ..            # all files must report OK
python benchmark/run_grid.py --data data --inspect           # checks the dataset contract, prints counts
```

Load one map for your own model:

```python
import pandas as pd
states = pd.read_parquet("data/states/de_mirage.parquet")
splits = pd.read_parquet("data/splits.parquet").query("map_name == 'de_mirage'")
train = states[states.match_id.isin(splits.query("partition == 'train'").match_id)]
```

The label is `label_ct` (1 when CT wins the round). Use the 28 released aggregate columns in `benchmark/models.py` (`AGG_COLS`), the six living-player height summaries derived in `benchmark/v1_1/fit_v11.py` (`HEIGHT_COLS`), and/or the 100 player-token columns `p{0-9}_{side,x,y,z,cos_yaw,sin_yaw,hp,alive,vx,vy}`. `win_reason` and anything in `rounds.parquet` describe the outcome and must not be used as inputs. To compare with the paper, score test log loss per map with the frozen splits and keep all states.

## Reproducing the v1.1 paper

| Output | Command | Files |
|---|---|---|
| Rebuild `paper/CS2RB.md` from tracked v1.1 results (no state tables or predictions required) | `python benchmark/v1_1/build_paper.py` | `paper/CS2RB.md` |
| Render `paper/CS2RB.pdf` (needs `pandoc`, `xelatex`, `TeX Gyre Pagella`) | `python benchmark/v1_1/build_pdf.py` | `paper/CS2RB.pdf` |
| Refit the 504 v1.1 aggregate models (about 5 core-hours, needs `data/states/` and `data_holdout/states/`) | `bash benchmark/v1_1/run_fits.sh` | `runs/v1_1_fits_rerun/` |
| Pack the archived v1.0 set-model predictions, once, before any scoring (needs `runs/v1_full/`, `runs/ablation_spatial/` and `runs/holdout_v1/` from the Zenodo archive) | The three `pack_archived_predictions.py` commands below | `runs/v1_1_cache/` |
| Score v1.1 test and holdout analyses (needs the v1.1 fits, `runs/v1_full/`, the packed cache and `data/states/`) | `python benchmark/v1_1/analyse_v11.py test && python benchmark/v1_1/analyse_v11.py holdout` | `results/v1_1/results_test.json`, `results_holdout.json` |
| Regenerate v1.1 figures and run independent headline check (needs the same inputs as scoring, plus `data_holdout/states/`) | `python benchmark/v1_1/make_figures.py && python benchmark/v1_1/verify_headline.py` | `paper/figures_v1.1/*.png` |
| Plant-flag check added after the holdout (needs the same inputs as scoring, plus `data_holdout/states/` and `evidence/`) | `python benchmark/v1_1/posthoc_plant_flag.py` | `results/v1_1/posthoc_plant_flag.json` |

The per-state predictions of the 504 v1.1 fits are not yet archived. Until they are, the scoring, figure, headline-check and plant-flag rows need a refit first (`bash benchmark/v1_1/run_fits.sh`, then set `CS2RB_V11_FITS=runs/v1_1_fits_rerun`) and the packed v1.0 predictions:

```bash
MAPS6="de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis"
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache test50 $MAPS6 de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache nospace $MAPS6 de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache holdout $MAPS6
```

XGBoost is not bit-identical across platforms, so a refit on another system can differ from the reported fits in the fourth decimal place of individual losses.

See [benchmark/v1_1/README.md](benchmark/v1_1/README.md) for full v1.1 rerun notes and environment details.

## Reproducing the v1.0 baseline and audits

| Output | Command | Files |
|---|---|---|
| The 336 v1.0 fits (16 hours at four threads per fit; 4.4 hours on four parallel processes) | `python benchmark/run_grid.py --data data --out runs/v1_full --maps de_dust2` (first), then `... --resume --maps <other maps>` | `runs/v1_full/jobs/*` (metrics/traces in `results/jobs/`) |
| v1.0 main evaluation | `python benchmark/evaluate.py --run runs/v1_full --out analyses/v1_full` | `results/evaluation/` |
| v1.0 secondary analyses (ensembles, tail-trim, timelines) | `python benchmark/secondary.py --run runs/v1_full --analysis analyses/v1_full --data data --out results/secondary` | `results/secondary/` |
| v1.0 game-situation breakdown | `python benchmark/breakdown.py --run runs/v1_full --analysis analyses/v1_full --data data --out results/breakdown` | `results/breakdown/` |
| v1.0 out-of-time holdout (`benchmark/holdout_protocol.md`) | `python benchmark/holdout.py --data data --holdout data_holdout --run runs/v1_full --out runs/holdout_v1` then `benchmark/holdout_eval.py ...` | `results/holdout/`, `results/holdout_gate.json` |
| v1.0 tuned baselines & spatial ablation | `benchmark/stress_tuning.py`, `benchmark/ablation_spatial.py`, `benchmark/robustness_eval.py` | `results/robustness/` |
| Section 3.3 eligibility audit (needs `data/states/` + `evidence/`) | `python benchmark/audit_eligibility.py` | `results/eligibility_audit_public.json` (matches canary/stored sections of `results/eligibility_audit.json`) |
| Archived v1.0 paper tables, figures and PDF | `python paper/make_assets.py` then `python paper/build_pdf.py --src paper/CS2RB_v1.0.md --out paper/CS2RB_v1.0.pdf` | `paper/CS2RB_v1.0.md/.pdf`, `paper/figures/` |

Every v1.0 fit records the SHA-256 of its inputs, code and protocol (`results/run.json`). The complete v1.0 run directory (`cs2rb_v1_predictions.zip`), holdout state tables (`cs2rb_v1_holdout_data.zip`), and v1.0 check runs (`cs2rb_v1_checks_runs.zip`) are archived at https://doi.org/10.5281/zenodo.22970589. `benchmark/build/` documents construction from the unreleased per-second position files.

## Repository layout

```text
benchmark/           v1.0 scripts (run_grid.py, models.py, evaluate.py, secondary.py, breakdown.py,
                     holdout.py, holdout_eval.py, holdout_protocol.md, stress_tuning.py,
                     ablation_spatial.py, robustness_eval.py, protocol.json, audit_eligibility.py)
benchmark/v1_1/      v1.1 protocol (PROTOCOL_v1.1.md), fitting, scoring, paper and figure scripts
benchmark/build/     construction code for the state tables (documentation)
data/                metadata, splits, geometry, manifest, checksums (state tables: Zenodo archive)
data_holdout/        holdout metadata, build report, checksums (state tables: Zenodo archive)
evidence/            raw-event canary rounds, stored timestamps and freeze diagnostics for the audit
results/             v1.0 run.json, 336 per-fit metrics/traces, evaluation, holdout, robustness, audit
results/v1_1/        v1.1 results_test.json, results_holdout.json, fits.csv (504 fits), search_log.csv,
                     posthoc_plant_flag.json (check added after the holdout)
paper/               CS2RB.md/.pdf (v1.1), CS2RB_v1.0.md/.pdf (v1.0), v1_1_source/, figures_v1.1/, figures/
```

## Citation and licence

Cite the paper and the data archive; see [CITATION.cff](CITATION.cff). The data are licensed under [CC BY 4.0](LICENSE-DATA.md) and the code under the [MIT licence](LICENSE).
