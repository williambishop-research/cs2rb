# CS2RB v1.1 reanalysis

Conducted on 29 November 2026 following a review of the v1.0 paper and finalised for public release in December 2026. Nothing in the v1.0 dataset or v1.0 hash-pinned provenance artifacts was changed.

The product is the finalised v1.1 paper, `paper/CS2RB.md` and `paper/CS2RB.pdf` (with the v1.0 paper archived as `paper/CS2RB_v1.0.md` and `paper/CS2RB_v1.0.pdf`), and its figures in `paper/figures_v1.1/`. Every result number in the paper is written from the tracked result files in `results/v1_1/` by `benchmark/v1_1/build_paper.py`.

## What changed from v1.0

1. The aggregate models get six height summaries (each side's mean, minimum and maximum z of living players), because the released site-distance features use x and y only and Nuke's bombsites are stacked. 34 features instead of 28.
2. XGBoost and the MLP are tuned on validation loss for every map and every training scale. v1.0 used one fixed configuration everywhere.
3. Intervals combine test-match resampling with seed variation. v1.0 reported test-match resampling only.

The set models are the archived v1.0 predictions. They were not tuned in v1.0 and are not tuned here.

`PROTOCOL_v1.1.md` fixed the features, the grids, the selection rule, the interval method and four holdout checks before any v1.1 model was scored on the holdout.

## Results in brief

All figures are test log loss differences × 10⁻³ with 95% intervals that include seed variation. Negative favours the set model.

| Selected set model minus selected aggregate model | 20% | 100% | Change |
|---|---:|---:|---:|
| v1.0 aggregate models, test period (published: −2.33, −1.74, +0.59) | −2.35 [−3.25, −1.44] | −1.75 [−2.67, −0.84] | +0.59 [−0.83, +2.01] |
| v1.1 aggregate models, test period, seven maps | −1.44 [−2.39, −0.48] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
| v1.1 aggregate models, test period, six holdout maps | −1.53 [−2.45, −0.60] | −0.86 [−1.74, +0.02] | +0.67 [−0.64, +1.98] |
| v1.1 aggregate models, later holdout, six maps | −1.43 [−2.08, −0.78] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |
| v1.0 aggregate models, later holdout (published: −1.73 at 100%) | −1.82 [−2.83, −0.82] | −1.71 [−2.34, −1.09] | +0.11 [−1.14, +1.36] |

Holdout checks fixed in the protocol:

| Check | Result | Outcome |
|---|---:|---|
| C1. Selected gap at 100%, six maps (rule: interval below zero) | −0.61 [−1.18, −0.03] | confirmed |
| C2a. Selected gap at 20% (reported) | −1.43 [−2.08, −0.78] | |
| C2b. Change in the selected gap, 20% → 100% (reported) | +0.82 [−0.01, +1.66] | |
| C3. Nuke, XGBoost at published settings, height features minus none (rule: interval below zero) | −2.70 [−3.35, −2.04] | confirmed |
| C4. XGBoost with height features at 20%, tuned minus published (rule: interval below zero) | −2.47 [−2.96, −1.99] | confirmed |

Other results the paper reports:

- Nuke, selected gap at 100%: −4.63 [−6.59, −2.67] with the refitted v1.0 aggregate models (−4.73 published), −1.56 [−3.29, +0.18] with the v1.1 ones.
- Against tuned XGBoost the gap still narrows with data (+1.32 [+0.34, +2.29] for Deep Sets, +1.40 [+0.43, +2.37] for the Set Transformer, against the published +3.27 and +3.35). Against the tuned MLP it does not.
- Set models with player space removed, minus the selected aggregate model at 100%: +0.25 [−0.50, +1.00] (Deep Sets) and −0.14 [−0.93, +0.65] (Set Transformer). At 20% the set models gain nothing from player space but are still ahead.
- The v1.0 finding that the advantage concentrates before the plant does not survive: pre-plant minus post-plant is −0.81 [−2.22, +0.59] once the 4,407 one-player states are set aside.
- Four-seed ensembles: the Set Transformer ensemble minus an ensemble of the four XGBoost and four MLP fits is −0.51 [−0.95, −0.07] on the test period and −0.18 [−0.50, +0.15] on the holdout (match-resampling intervals). This comparison was not selected on validation data.
- Seed-variance check that does not depend on the ordering of seeds (Section 4.4, added after the holdout results were known): −0.98 [−1.75, −0.21] on the test period and −0.61 [−1.19, −0.03] on the holdout.
- Plant-flag check (Section 5.7, added after the holdout results were known): with every round removed that ended by explosion or defusal without a plant flag, the selected gap at 100% is −0.97 [−1.84, −0.10] on the test period and −0.60 [−1.19, −0.02] on the holdout. Removing in addition the 76 test-period rounds that only the stored timestamps identify, because no plant time in seconds is stored for them, gives −0.98 [−1.84, −0.13].

## Limits to keep in view

- The two corrections were chosen after looking at the v1.0 test results, so the test-period figures are not a clean estimate. The holdout is the confirmatory evaluation.
- The holdout is not untouched in every sense. v1.0 reported its own models' holdout losses. While the scoring code was being tested, the mean holdout losses of the tuned XGBoost and MLP on Nuke at 20% were printed once, with no comparison against a set model. The ensemble comparison and the no-Nuke ablation were added after the protocol and before the holdout comparisons were computed. All of this is stated in Section 4.5 of the paper.
- The aggregate models are tuned and the set models are not, so the comparison now leans the other way from v1.0.
- The fits were run on Linux (Python 3.13, xgboost 3.1.2, scikit-learn 1.9.1, one thread per fit), not on the Windows machine used for v1.0. The v1.0 aggregate models were refitted in the same environment for like-for-like rows, and those refits reproduce the published pooled gaps to within 0.05 × 10⁻³.
- `results/v1_1/pre_holdout_state.txt` records the hash of `results_test.json` when the holdout comparisons were first computed. It is unchanged since.
- Three things were added on 21 December 2026, after the holdout results were known: the seed-variance check of Section 4.4, the plant-flag check of Section 5.7 (`posthoc_plant_flag.py`) and the remarks on unmasked dead player tokens. The plant-flag check was refined on 22 December 2026, when a five-second cutoff was replaced by whether the round has a stored plant time. All three are descriptive and change no reported estimate or interval. Section 4.5 of the paper records them.
- `pre_holdout_state.txt` was written on 29 November 2026 and is kept as it was. Its closing sentence describes the paper sources as they stood then. `paragraphs.py` and `template.md` have since changed for the additions above, for the plant-flag text of Section 3.3 and for the release wording. The paths it names are those of the working copy at the time. The pre-holdout `paragraphs.py` is kept as `paper/v1_1_source/history/paragraphs_before_holdout.py` and matches the recorded hash. The pre-holdout `template.md` was not kept.

## Tracked contents

| Path | Contents |
|---|---|
| `benchmark/v1_1/PROTOCOL_v1.1.md` | The protocol note, written before any v1.1 model was scored on the holdout |
| `benchmark/v1_1/fit_v11.py` | Fits the aggregate track: tuning searches and the 504 fits (`run_fits.sh` lists the commands) |
| `benchmark/v1_1/score_v11.py` | Loading, the match bootstrap and the combined interval |
| `benchmark/v1_1/analyse_v11.py` | `python benchmark/v1_1/analyse_v11.py test` and `holdout` write `results/v1_1/results_test.json` and `results_holdout.json` |
| `benchmark/v1_1/build_paper.py` | Fills `paper/v1_1_source/template.md` and `paragraphs.py` from `results/v1_1/` and writes `paper/CS2RB.md` |
| `benchmark/v1_1/make_figures.py` | Writes `paper/figures_v1.1/*.png` |
| `benchmark/v1_1/build_pdf.py` | Markdown to PDF through pandoc and XeLaTeX, set in TeX Gyre Pagella (`paper/CS2RB.pdf`) |
| `benchmark/v1_1/verify_headline.py` | Recomputes the two headline gaps from the prediction files with no shared code (expected −0.98 and −0.61) |
| `benchmark/v1_1/posthoc_plant_flag.py` | Plant-flag check added after the holdout results were known: splits the late-flag states of the stored-timestamp audit by whether a plant time is stored, counts rounds without a plant flag, and rescores the selected gap with those rounds removed. Writes `results/v1_1/posthoc_plant_flag.json` |
| `benchmark/v1_1/pack_archived_predictions.py` | Packs the archived v1.0 set-model predictions in `runs/` into `runs/v1_1_cache/`, which the scoring reads |
| `benchmark/v1_1/paths.py` | Folder locations relative to the repository root (`CS2RB_ROOT` / `CS2RB_V11_FITS` to override) |
| `paper/v1_1_source/` | Paper template, result-dependent paragraphs, and `history/paragraphs_before_holdout.py` |
| `results/v1_1/fits.csv` | One row per fit (504 fits): settings, validation, test and holdout loss, iterations, training size, seconds |
| `results/v1_1/search_log.csv` | Every configuration tried in the tuning searches (357 fits), with its validation loss |
| `results/v1_1/results_test.json`, `results_holdout.json` | Complete v1.1 test-period and holdout result tables |
| `results/v1_1/posthoc_plant_flag.json` | Output of the plant-flag check, added after the holdout results were known. `build_paper.py` reads it |
| `results/v1_1/pre_holdout_state.txt` | SHA-256 of `results_test.json` and of the paper sources when the holdout comparisons were first computed |

## Rerunning

From the repository root:

```bash
# Paper Markdown rebuild (uses tracked files only; needs numpy):
python benchmark/v1_1/build_paper.py

# Full scoring, figures, PDF and independent check. Needs numpy, pandas, pyarrow, scipy and matplotlib,
# pandoc, XeLaTeX and TeX Gyre Pagella for the PDF, data/states/ and data_holdout/states/, the archived v1.0
# runs in runs/ (v1_full, ablation_spatial, holdout_v1), and the v1.1 fits. The per-state predictions of those
# fits are not yet archived, so refit first:
bash benchmark/v1_1/run_fits.sh
export CS2RB_V11_FITS=runs/v1_1_fits_rerun

# Pack the archived v1.0 set-model predictions once (Overpass has no holdout matches):
MAPS6="de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis"
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache test50 $MAPS6 de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache nospace $MAPS6 de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache holdout $MAPS6

# Score, check, and rebuild the paper (build_paper.py reads posthoc_plant_flag.json, so that check runs first):
python benchmark/v1_1/analyse_v11.py test
python benchmark/v1_1/analyse_v11.py holdout
python benchmark/v1_1/verify_headline.py
python benchmark/v1_1/posthoc_plant_flag.py
python benchmark/v1_1/make_figures.py
python benchmark/v1_1/build_paper.py
python benchmark/v1_1/build_pdf.py
```

These commands overwrite the tracked files in `results/v1_1/`, `paper/figures_v1.1/` and `paper/`.

Refitting (about five core-hours, also needs `xgboost`, `scikit-learn` 1.9.1 and `threadpoolctl`) writes to `runs/v1_1_fits_rerun/`. XGBoost is not bit-identical across platforms, so a rerun on another system will differ slightly from the Linux fits reported in the paper.
