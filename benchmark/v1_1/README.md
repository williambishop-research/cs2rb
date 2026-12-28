# Version 1.1 code

These scripts made the reported results. They refit the aggregate models, score all gaps, and check the main
result on the later matches (the holdout). The reanalysis was made on 29 November 2026, after a review of the
version 1.0 paper, and was released on 22 December 2026. It changed no game state and none of the version 1.0
result files.

Version 1.2 keeps the scripts, the fits and the result files as they were and corrects statements in the text.
The further checks and the scripts that build the current paper are in `benchmark/v1_2/`. `CHANGELOG.md` lists
what changed in each version.

## What version 1.1 changed in the analysis

1. The aggregate models receive six height features (the mean, minimum and maximum z of each side's living
   players), 34 features instead of 28. The released distances to the bombsites use x and y only, and Nuke has
   one bombsite above the other.
2. XGBoost and the MLP are tuned on validation loss for every map and every training scale. Version 1.0 used one
   fixed setting everywhere.
3. The intervals of the gaps between single fits include the variation between the four seeds as well as the
   sampling of matches. Version 1.0 allowed for the sampling of matches only. The intervals of ensembles and of
   the disagreement between them still cover the sampling of matches only.

The set models are those of version 1.0 and are not tuned.

`PROTOCOL_v1.1.md` fixed the features, the grids, the selection rule, the interval method and four holdout checks
before any version 1.1 model was scored on the holdout. The note is dated 29 November 2026. It first became public
with version 1.1 on 22 December 2026, so its date rests on the author's record.

## Results

Differences in log loss × 10⁻³, set model minus aggregate model, with 95% intervals that include seed variation.
In the first two columns, negative values favour the set model. The change is the second column minus the first, taken
before rounding, so a positive change means that the advantage became smaller.

| Selected set model minus selected aggregate model | 20% of the matches | 100% of the matches | Change |
|---|---:|---:|---:|
| Version 1.1, test period, seven maps | −1.44 [−2.39, −0.48] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
| Version 1.1, test period, six holdout maps | −1.53 [−2.45, −0.60] | −0.86 [−1.74, +0.02] | +0.67 [−0.64, +1.98] |
| Version 1.1, holdout, six maps | −1.43 [−2.08, −0.78] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |
| Version 1.0 settings refitted, test period | −2.35 [−3.25, −1.44] | −1.75 [−2.67, −0.84] | +0.59 [−0.83, +2.01] |
| Version 1.0 settings refitted, holdout | −1.82 [−2.83, −0.82] | −1.71 [−2.34, −1.09] | +0.11 [−1.14, +1.36] |

Version 1.0 published −2.33, −1.74 and +0.59 for the test period, and −1.73 at 100% for the holdout.

The checks that the protocol fixed for the holdout:

| Check | Result | Outcome |
|---|---:|---|
| C1. Selected gap at 100%, six maps (rule: interval below zero) | −0.61 [−1.18, −0.03] | confirmed |
| C2. Selected gap at 20%, and its change from 20% to 100% (reported without a rule) | −1.43 [−2.08, −0.78] and +0.82 [−0.01, +1.66] | |
| C3. Nuke, XGBoost at version 1.0 settings, height features minus none (rule: interval below zero) | −2.70 [−3.35, −2.04] | confirmed |
| C4. XGBoost with height features at 20%, tuned minus version 1.0 settings (rule: interval below zero) | −2.47 [−2.96, −1.99] | confirmed |

## Limits

- The two corrections of the aggregate models were chosen after the version 1.0 results on the test period were
  known, so the holdout carries the confirmatory weight.
- The holdout was not unseen in every respect. Version 1.0 had reported the holdout losses of its own models.
  While the scoring code was being tested, the mean holdout losses of the tuned XGBoost and MLP on Nuke at 20%
  were printed once, without a comparison with a set model. The ensemble comparison and the comparison without Nuke
  were added after the protocol and before the holdout comparisons were computed.
- The seed check that needs no pairing of the seeds, the plant-flag check (`posthoc_plant_flag.py`) and the remarks
  on dead players were added on 21 and 22 December 2026, after the holdout results were known.
- The aggregate models are tuned and the set models are not.
- Whether the interval of the full-scale gap excludes zero depends on the particular fits. The next section gives
  the figures.

## Refits on another system

The reported fits were made on Linux with Python 3.13, xgboost 3.1.2, scikit-learn 1.9.1 and one thread per fit.
`run_fits.sh` passes `--threads 1`. The default of `fit_v11.py` is two threads, which gives slightly different
models.

The version 1.0 settings were refitted there as well. Those refits agree with the pooled gaps that version 1.0
published to within 0.05 × 10⁻³ for the selected pair and for both set models against the MLP. Against XGBoost they
agree to within 0.16 × 10⁻³. The difference is 0.15 at 20% of the matches and 0.16 in the change.

Version 1.0 had fitted its models on Windows. For version 1.2 the selected aggregate models were refitted there three
times (`benchmark/v1_2/refit_second_system.py`), and the MLP fits once more with the original order of the training
rows. Over all these fits, the loss differs from that of the Linux fit with the same settings and seed as follows,
× 10⁻³ and without sign:

| Loss of one fit | Test period, median | Test period, largest | Holdout, median | Holdout, largest |
|---|---:|---:|---:|---:|
| XGBoost at 20% | 0.34 | 1.57 | 0.25 | 1.97 |
| XGBoost at 100% | 0.17 | 0.88 | 0.13 | 0.60 |
| MLP at 20% | 0.04 | 0.60 | 0.03 | 1.37 |
| MLP at 100% | 0.10 | 0.95 | 0.07 | 0.69 |

With the three sets of refits, the full-scale gap of the selected pair is −0.92 to −0.98 on the test
period and −0.56 to −0.62 on the holdout. The upper ends of its intervals lie between −0.05 and +0.01 on the
test period and between −0.01 and +0.07 on the holdout. `results/v1_2/second_system.json` holds all of these figures.

## Files

| Path | Contents |
|---|---|
| `PROTOCOL_v1.1.md` | The protocol note. It cites the review as `analyses/review_controls/`, which is published as `review_controls/` in this folder |
| `fit_v11.py` | The tuning searches and the 504 aggregate fits |
| `run_fits.sh` | Runs `fit_v11.py` for the whole aggregate track |
| `score_v11.py` | Loading, the match bootstrap and the combined interval |
| `analyse_v11.py` | Writes `results/v1_1/results_test.json` and `results_holdout.json` |
| `posthoc_plant_flag.py` | The plant-flag check, written to `results/v1_1/posthoc_plant_flag.json`. Post hoc |
| `pack_archived_predictions.py` | Puts the archived set-model predictions in `runs/` into one file per map in `runs/v1_1_cache/` |
| `verify_headline.py` | Recomputes the two full-scale gaps from the prediction files without any code of the other scripts |
| `paths.py` | Folder locations. The environment variables `CS2RB_ROOT`, `CS2RB_V11_FITS` and `CS2RB_V11_CACHE` override them |
| `review_controls/` | The review of version 1.0 that led to the corrections, with its scripts and results |
| `results/v1_1/fits.csv` | One row per fit, with settings, losses, iterations, training size and seconds |
| `results/v1_1/search_log.csv` | The 357 fits of the tuning searches with their validation losses |
| `results/v1_1/pre_holdout_state.txt` | SHA-256 of `results_test.json` and of the paper sources when the holdout comparisons were first computed |

`pre_holdout_state.txt` names the paths of the working copy of that time. `results_test.json` still has the
recorded hash. The file `paragraphs.py` of that moment is kept as
`paper/source/history/paragraphs_before_holdout.py` and has the recorded hash. The file `template.md` of that
moment was not kept.

Two known points are left as they are, so that the scripts and result files stay byte-identical to version 1.1.
`results_test.json` holds `NaN` for the interval of one group of 116 states. Python reads the file, but a strict
JSON parser may refuse it. `pack_archived_predictions.py` prints `MISSING` and still finishes without an error
when an archive is not unpacked.

The scripts that built the version 1.1 paper, and its source and figures, are in the version tagged `v1.1`.

## Rerunning

Run the commands from the repository root. They need the state tables, the archived set-model predictions and, for
scoring, the archived aggregate fits. The section "Get the data" in the main README says how to unpack them.

First put the archived set-model predictions into one file per map. This takes about 15 seconds:

```bash
MAPS="de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis"
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache holdout $MAPS
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache test50 $MAPS de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache nospace $MAPS de_overpass
```

Then score the archived fits:

```bash
python benchmark/v1_1/verify_headline.py            # about 10 seconds, prints -0.984 and -0.605
python benchmark/v1_1/analyse_v11.py test           # 2 minutes
python benchmark/v1_1/analyse_v11.py holdout        # 1 minute
python benchmark/v1_1/posthoc_plant_flag.py         # 1 minute
```

The last three overwrite tracked files in `results/v1_1/`. The files were written on Linux. A rerun on Windows from
the archived fits agrees with them to nine significant digits, and all printed figures are the same. The line endings
differ there as well, so `git status` lists the files. `git checkout -- results/v1_1` restores the reported ones.

To repeat the 504 aggregate fits as well, which takes about five core-hours, and then score them:

```bash
bash benchmark/v1_1/run_fits.sh
export CS2RB_V11_FITS=runs/v1_1_fits_rerun
```

The fits then differ slightly from the reported ones, and so do the result files. `benchmark/v1_2/build_paper.py`
checks the wording of the paper against the results and stops if a sentence no longer holds. After a refit this
means that the numbers moved, and not that the setup is faulty.
