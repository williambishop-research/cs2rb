# Version 1.2 code

Version 1.2 checks and corrects the paper. It changes no reported model and no game state. The reported results
are still those of the version 1.1 scripts in `benchmark/v1_1/`, and the scripts here add further checks and build
the current paper.

**All analyses in this folder are post hoc.** They were added after the holdout results were known and are not
part of `benchmark/v1_1/PROTOCOL_v1.1.md`.

Run every script from the repository root, for example `python benchmark/v1_2/exclusions.py`. The docstring at
the top of each script gives the method, the limits and the options in full.

## Inputs

The table uses these short names.

| Name | Files | Source |
|---|---|---|
| tracked | `data/`, `data_holdout/` without the states, `evidence/`, `results/` | this repository |
| states | `data/states/` and `data_holdout/states/` | `cs2rb_v1_data.zip`, `cs2rb_v1_holdout_data.zip` |
| set predictions | `runs/v1_full/` and the packed files in `runs/v1_1_cache/` | `cs2rb_v1_predictions.zip`, `cs2rb_v1_checks_runs.zip` and the packing step below |
| v1.1 fits | `runs/v1_1_fits/` | `cs2rb_v1.1_fits.zip` |
| v1.2 fits | `runs/v1_2_fits/` | `cs2rb_v1.2_fits.zip` |

The section "Get the data" in the main README says how to unpack the archives. The packing step puts the archived
set-model predictions of version 1.0 into one file per map. It takes about 15 seconds in all.

```bash
MAPS="de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis"
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache holdout $MAPS
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache test50 $MAPS de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache nospace $MAPS de_overpass
```

The packing script prints `MISSING` and a file name, and still finishes without an error, when an archive is not
unpacked. Look for that word before going on.

To read files from other folders, set `CS2RB_STATES`, `CS2RB_HOLDOUT_STATES`, `CS2RB_RUNS`, `CS2RB_V11_FITS`,
`CS2RB_V11_CACHE` or `CS2RB_V12_FITS`.

## Scoring scripts

Each script writes the file of the same name in `results/v1_2/`, for example `results/v1_2/exclusions.json`. Times
are from one desktop computer with two threads, and no script needs more than 3 GB of memory. All of them are post
hoc.

On that computer, a rerun from the archives gives the same files byte for byte. Some scripts read the files in
`results/v1_1/`. If you have rerun the version 1.1 scoring, restore these files first with
`git checkout -- results/v1_1`, because the last digits of some values differ on another system.

| Script | What it answers | Inputs besides tracked | Time |
|---|---|---|---|
| `data_facts.py` | Counts and checks of the released data and of the reported fits | states | 15 seconds |
| `review_health.py` | What the health values of each side's five players did to the loss of the aggregate models in the review of version 1.0, at 20% and 100% of the training matches | none | 5 seconds |
| `composition.py` | The level of the matches in each partition (team ranking, online or LAN), the teams shared with the training matches, and the share of the known matches that CS2RB contains | an unreleased match list. Without it, the script checks the part that the released files allow and writes nothing | 2 seconds |
| `contrasts.py` | XGBoost against the MLP, the gaps without one map, seed variation, disagreement between ensembles, and the settings that the tuning chose | states, set predictions, v1.1 fits | 3 to 9 minutes |
| `breakdowns.py` | The game situations of Section 5.5, against each aggregate family and on the holdout | states, set predictions, v1.1 fits, v1.2 fits | 4 to 10 minutes |
| `exclusions.py` | The gaps without the last 10 seconds of each round, without the known data faults, and with equal weight for every round | states, set predictions, v1.1 fits | 1 to 3 minutes |
| `no_space.py` | Set models without player positions, by group of maps, on the holdout, and as the training data grow | set predictions, v1.1 fits, v1.2 fits | 3 minutes |
| `ensemble_seeds.py` | An approximate allowance for seed variation in the ensembles | set predictions, v1.1 fits, v1.2 fits | 1 to 6 minutes |
| `mlp_order.py` | The results with reshuffled MLP fits (a new minibatch order) | states, set predictions, v1.1 fits, v1.2 fits | 8 to 17 minutes |
| `second_system.py` | The results with the aggregate models refitted on a second system | states, set predictions, v1.1 fits, v1.2 fits | 2 to 3 minutes |
| `reference_models.py score` | Simple reference models, among them a logistic regression and a win-rate table | set predictions, v1.1 fits, v1.2 fits | 1 to 2 minutes |

`second_system.py` also makes a few small fits, and its block `cause` describes the system it runs on. That block
can therefore differ on another computer.

## Data files

| Script | Output | Inputs besides tracked | Time | Post hoc |
|---|---|---|---|---|
| `build_quality_flags.py --positions FOLDER` | `evidence/quality_flags.parquet` and `results/v1_2/quality_flags.json` | states and the unreleased position files | 8 to 35 minutes | yes |
| `build_quality_flags.py --check` | none. It recomputes from the released files whatever they allow and compares it with the released flags | states | 1 to 2 minutes | yes |
| `export_plant_records.py --db FILE --positions FOLDER` | `evidence/plant_records.parquet` | an unreleased database and the unreleased position files | 5 to 12 minutes | yes |
| `prepare_geometry.py` | none. It repeats the partitions, the matches of the 20% training subsets and the sampled recordings, and compares them with `data/splits.parquet` and `data/geometry.json`. With `--positions FOLDER` it also computes the bombsite centres and compares them. With `--out FILE` in addition it writes the rebuilt file | none, or the unreleased position files | 3 seconds, or under a minute with the position files | no. It is a cleaned copy of the version 1.0 step that `data/geometry.json` names `reproduction/dataset/prepare_geometry.py` |

## Additional fits

These fits are archived in `cs2rb_v1.2_fits.zip`, so the scoring scripts run without repeating them. The
`refit_` scripts write to a new folder and compare each fit with the archived one. All commands need the states and
the v1.1 fits, and `refit_mlp_order.py new_order_draw2` also needs the v1.2 fits.

| Script | Output | Time | Post hoc |
|---|---|---|---|
| `refit_nospace.py KIND FAMILY SEEDS MAP ...` | `runs/v1_2_fits/nospace_rerun/`, 80 fits in all | 22 seconds to 11 minutes a fit with four threads, about 4.5 hours for all 80 | yes |
| `refit_mlp_order.py SET` with `new_order`, `new_order_reported_settings`, `same_order_local` or `new_order_draw2` | `runs/v1_2_fits/mlp_order_rerun/` | about 2 hours for `new_order`, 20 to 40 minutes for each of the others | yes |
| `refit_second_system.py SET` with `a`, `b` or `c` | `runs/v1_2_fits/second_system_rerun/` | about 25 minutes a set | yes |
| `reference_models.py fit` | `runs/v1_2_fits/reference_models/`. It replaces the archived files of the same name | about 7 minutes | yes |

The number of threads changes the fits of the `refit_` scripts slightly. Their docstrings give the number that the
archived fits used. `reference_models.py` always uses one thread.

## Paper

These are tools and not analyses.

| Script | Output | Inputs | Time |
|---|---|---|---|
| `make_figures.py` | `paper/figures_v1.2/` | tracked. `--refresh-timelines` first computes the points of Figure 5 again, writes them to `results/v1_2/figure5_timelines.json`, and needs the states, the set predictions and the v1.1 fits | 10 seconds |
| `build_paper.py` | `paper/CS2RB.md` from `paper/source/` | tracked. `--check` compares with the released text and writes nothing | 1 second |
| `build_pdf.py` | `paper/CS2RB.pdf` from `paper/CS2RB.md` | tracked, a Chromium browser, and the font Palatino Linotype or TeX Gyre Pagella | 1 minute |
| `pack_fits.py FOLDER` | the two fit archives, and `results/v1_2/fit_archives.json` with their sizes and hashes | tracked, v1.1 fits, v1.2 fits | half a minute |

`common.py` holds the paths, the loaders and the shared statistics, and `paper_format.py` the number formats.
`hyphenation.txt` is the list of words that `build_pdf.py` may divide at the end of a line.
