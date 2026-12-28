# CS2RB: the Counter-Strike 2 Round Benchmark

CS2RB is a public dataset and benchmark for predicting who wins a round of professional Counter-Strike 2. It holds
4,768,984 live game states from 12,742 map recordings (5,725 matches on seven maps, January to August 2026) and a
holdout of 1,192,077 states from 1,536 later matches. The benchmark compares two aggregate models (XGBoost and a
multilayer perceptron, MLP), which see each team as a summary, with two set models (Deep Sets and a Set Transformer),
which also see every player's position, view direction and velocity. It asks how the difference between them changes as
the training data grow.

- **Paper:** [paper/CS2RB.pdf](paper/CS2RB.pdf), version 1.2 ([text](paper/CS2RB.md))
- **Data:** https://doi.org/10.5281/zenodo.22970588, described in the [dataset card](DATASET_CARD.md)
- **Changes between versions:** [CHANGELOG.md](CHANGELOG.md)

## Main result

At the full amount of training data, the selected set model has a lower log loss, a measure of the error of predicted
probabilities, than the selected aggregate model by 0.98 (95% interval 0.11 to 1.86) × 10⁻³ on the test period, which
is about 0.2% of the loss, and by 0.61 (0.03 to 1.18) × 10⁻³ on the later matches. Three refits of the aggregate models
on a second system leave the size of this advantage almost unchanged (0.92 to 0.98 and 0.56 to 0.62), but the interval
then includes zero in one of the three on the test period and in two on the later matches, so the evidence that the
advantage differs from zero is marginal. No change of the advantage between 20% and 100% of the training matches is
detected, and whether it narrows is undecided. The set models are small and were not tuned, unlike the aggregate
models, and the two kinds of model also differ in architecture. The result therefore sets no limit on what describing
every player can add, and the advantage cannot be credited to player positions alone.

Version 1.0 overstated this advantage, at 1.74 × 10⁻³ on the test period and 1.73 × 10⁻³ on the later matches. Its
aggregate models had no feature that says how high the players of a team stand, which matters on the map Nuke, where
one bombsite lies above the other, and they were not tuned for each amount of training data. Appendix D of the
[paper](paper/CS2RB.md) compares the versions.

| Set model minus aggregate model, log loss × 10⁻³ [95% interval] | 20% of the matches | 100% of the matches | Change |
|---|---:|---:|---:|
| Test period, seven maps | −1.44 [−2.39, −0.48] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
| Later matches, six maps | −1.43 [−2.08, −0.78] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |

In the first two columns, negative values favour the set model. The change is the second column minus the first, taken
before rounding, so a positive change means that the advantage became smaller. Both models of a pair are chosen on
validation data, map by map. The intervals cover the sampling of matches and the variation between four training runs.

## Find the right command

| To | Go to | Needs | Time |
|---|---|---|---|
| check the main result from the recorded losses | [Check the main result](#check-the-main-result) | this repository | seconds |
| recompute it from the predictions | the first two steps of [Rerun the analyses](#rerun-the-analyses) | four archives, 2.5 GB | under a minute |
| train and score your own model | [Use the data](#use-the-data) | one archive, 1.4 GB | minutes |
| repeat all analyses of the paper | [Rerun the analyses](#rerun-the-analyses) | six archives, 4.6 GB | about 40 minutes |
| build the paper | [Build the paper](#build-the-paper) | this repository | a minute |
| fit the models again | [Fit the models again](#fit-the-models-again) | the states | hours |

## Install

```bash
git clone https://github.com/williambishop-research/cs2rb.git
cd cs2rb
pip install -r requirements.txt
```

The code needs Python 3.13 and no graphics card. Run every command below from the repository folder, in a Unix shell
(on Windows, Git Bash).

## Check the main result

The repository holds the losses behind the main result. This Python code takes the models that were chosen on validation loss and
recomputes the two full-scale gaps. It needs only pandas and pyarrow.

```python
import json
import pandas as pd

fits = pd.read_csv("results/v1_1/fits.csv").query("settings == 'tuned' and scale == 1")
chosen = json.load(open("results/evaluation/selection.json"))["choices"]
test_sets = pd.DataFrame(json.load(open("results/evaluation/results.json"))["model_table"])
holdout_sets = pd.DataFrame(json.load(open("results/holdout/holdout_results.json"))["holdout_model_table"])
test_matches = pd.read_parquet("data/splits.parquet").query("partition == 'test'")
test_rounds = pd.read_parquet("data/rounds.parquet").merge(test_matches)
holdout_rounds = pd.read_parquet("data_holdout/rounds.parquet")

for period, sets, column, rounds in [("test", test_sets, "test_mean_individual_log_loss", test_rounds),
                                     ("holdout", holdout_sets, "mean_log_loss", holdout_rounds)]:
    states = rounds.groupby("map_name").v1_states.sum()
    total = 0
    for name, n in states.items():
        loss = fits[fits["map"] == name].groupby("family")[["validation_log_loss", f"{period}_log_loss"]].mean()
        aggregate = loss.sort_values("validation_log_loss").iloc[0, 1]
        model = chosen[f"{name}__s1"]["tokens"]
        row = sets[(sets["map"] == name) & (sets.scale == 1) & (sets.model == model)]
        total += n * (row[column].item() - aggregate)
    print(period, round(1000 * total / states.sum(), 2))
```

It prints

```text
test -0.98
holdout -0.61
```

## Get the data

The archives are at https://doi.org/10.5281/zenodo.22970588, which always leads to the newest version. Version 1.0 has
the DOI 10.5281/zenodo.22970589, and its states are the ones used here.

| Archive | Size | Contents |
|---|---:|---|
| `cs2rb_v1_data.zip` | 1.43 GB | states of the training, validation and test matches |
| `cs2rb_v1_holdout_data.zip` | 0.42 GB | states of the later matches |
| `cs2rb_v1_predictions.zip` | 0.78 GB | the 336 fits of version 1.0, with the set models of the main comparison |
| `cs2rb_v1_checks_runs.zip` | 0.77 GB | predictions of all version 1.0 models for the later matches, and the ablation and tuning runs of version 1.0 |
| `cs2rb_v1.1_fits.zip` | 0.50 GB | the 504 reported aggregate fits |
| `cs2rb_v1.2_fits.zip` | 0.75 GB | the additional fits of version 1.2 |

Put the archives in the repository folder, unpack the ones you need, and compare the files with their checksums:

```bash
unzip -q -j cs2rb_v1_data.zip "cs2rb_v1/states/*" -d data/states
unzip -q -n cs2rb_v1_holdout_data.zip
mkdir -p runs
unzip -q cs2rb_v1_predictions.zip -d runs
unzip -q cs2rb_v1_checks_runs.zip -d runs
unzip -q cs2rb_v1.1_fits.zip -d runs
unzip -q cs2rb_v1.2_fits.zip -d runs

(cd data && sha256sum -c SHA256SUMS.txt)
(cd data_holdout && sha256sum -c SHA256SUMS.txt)
(cd runs/v1_1_fits && sha256sum -c SHA256SUMS.txt)
(cd runs/v1_2_fits && sha256sum -c SHA256SUMS.txt)
```

Every line has to end in `OK`. On macOS the command is `shasum -a 256 -c`.

## Use the data

The first archive is enough to train and score a model. `python benchmark/run_grid.py --data data --inspect` checks
the files and prints the number of matches and states per map. To load one map:

```python
import pandas as pd
states = pd.read_parquet("data/states/de_mirage.parquet")
splits = pd.read_parquet("data/splits.parquet").query("map_name == 'de_mirage'")
train, validation, test = [states[states.match_id.isin(splits[splits.partition == p].match_id)]
                           for p in ("train", "validation", "test")]
```

The target is `label_ct`, which is 1 when the CT side wins the round. The inputs are

- the 28 aggregate features, listed as `AGG_COLS` in `benchmark/models.py`,
- the six height features of version 1.1, which `add_height` in `benchmark/v1_1/fit_v11.py` computes from the
  player columns,
- ten columns for each of the ten players, `p0_side` to `p9_vy`.

`win_reason` and the columns of `rounds.parquet` describe the outcome and must not be used as inputs. To compare with
the paper, choose the model on the validation matches, score the log loss on all test states of each map, and weight
the maps by their number of states. `evidence/quality_flags.parquet` and `evidence/plant_records.parquet` mark most
kinds of known data fault, round by round. The [dataset card](DATASET_CARD.md#known-data-faults) explains all of them,
including those without a flag.

## Rerun the analyses

First put the archived set-model predictions into one file per map:

```bash
MAPS="de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis"
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache holdout $MAPS
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache test50 $MAPS de_overpass
python benchmark/v1_1/pack_archived_predictions.py runs runs/v1_1_cache nospace $MAPS de_overpass
```

Then recompute the two full-scale gaps with a script that shares no code with the analysis. It prints −0.984 and
−0.605, with intervals that cover the sampling of matches only:

```bash
python benchmark/v1_1/verify_headline.py
```

This check needs the first of the three packing commands and the archives `cs2rb_v1_holdout_data.zip`,
`cs2rb_v1_predictions.zip`, `cs2rb_v1_checks_runs.zip` and `cs2rb_v1.1_fits.zip`. The commands below need all six
archives.

The reported results, written to `results/v1_1/`:

```bash
python benchmark/v1_1/analyse_v11.py test
python benchmark/v1_1/analyse_v11.py holdout
python benchmark/v1_1/posthoc_plant_flag.py
```

The released files were written on Linux. On another system the last digits of some values differ, which changes no
figure in the paper. The checks of version 1.2 read these files, so restore the released ones first:

```bash
git checkout -- results/v1_1
```

The checks added in version 1.2, written to `results/v1_2/`. All of them are post hoc:

```bash
for check in data_facts review_health contrasts breakdowns exclusions no_space ensemble_seeds mlp_order second_system; do
  python benchmark/v1_2/$check.py
done
python benchmark/v1_2/reference_models.py score
```

On the computer that made the released files of version 1.2, a rerun gives the same files byte for byte.
[benchmark/v1_1/README.md](benchmark/v1_1/README.md) and
[benchmark/v1_2/README.md](benchmark/v1_2/README.md) describe each script with its inputs, output and run time.

## Build the paper

```bash
python benchmark/v1_2/make_figures.py
python benchmark/v1_2/build_paper.py
python benchmark/v1_2/build_pdf.py
```

These commands need the tracked result files only. `build_paper.py` puts every result into the text from these files.
Constants of the design and numbers cited from other work are typed. `build_pdf.py` also needs a Chromium browser
(Edge, Chrome or Chromium) and the font Palatino Linotype or TeX Gyre Pagella.
[paper/source/README.md](paper/source/README.md) explains the source of the text.

## Fit the models again

| Models | Command | Time |
|---|---|---|
| Aggregate models of version 1.1, 504 fits and the tuning searches | `bash benchmark/v1_1/run_fits.sh` | about 5 core-hours |
| Set models and aggregate models of version 1.0, 336 fits | `python benchmark/run_grid.py --data data --out runs/v1_full_rerun --maps de_dust2`, then the same with `--resume --maps` and the other maps | 16 hours with four threads |
| Additional fits of version 1.2 | the `refit_` scripts and `reference_models.py fit` in `benchmark/v1_2/` | 7 minutes to 2 hours a set, and about 4.5 hours for the 80 fits of `refit_nospace.py` |

The first command writes to `runs/v1_1_fits_rerun/`. To score these fits, set the folder before running
`analyse_v11.py`:

```bash
export CS2RB_V11_FITS=runs/v1_1_fits_rerun
```

A refit on another system, or with another number of threads, gives slightly different models. The loss of an XGBoost
fit typically moves by 0.2 to 0.3 × 10⁻³ on the test period and by up to 1.6 × 10⁻³ in the largest case found, and by
up to 2.0 × 10⁻³ on the later matches. [benchmark/v1_1/README.md](benchmark/v1_1/README.md) gives the effect on the
main result.

## Version 1.0

The paper of version 1.0 ([paper/CS2RB_v1.0.pdf](paper/CS2RB_v1.0.pdf)) and its results are kept, but its main result is
superseded. Its scripts are in `benchmark/` and its results in `results/`, outside the folders `v1_1` and `v1_2`. These
commands recompute the results from the archives into the new folder `analyses/`, in about 8 minutes:

```bash
python benchmark/evaluate.py --run runs/v1_full --out analyses/v1_full
python benchmark/secondary.py --run runs/v1_full --analysis analyses/v1_full --data data --out analyses/secondary
python benchmark/breakdown.py --run runs/v1_full --analysis analyses/v1_full --data data --out analyses/breakdown
python benchmark/holdout_eval.py --holdout-run runs/holdout_v1 --holdout data_holdout --run runs/v1_full \
    --selection results/evaluation/selection.json --out analyses/holdout
python benchmark/robustness_eval.py --run runs/v1_full --stress runs/stress_tuning --ablation runs/ablation_spatial \
    --selection results/evaluation/selection.json --out analyses/robustness
python benchmark/audit_eligibility.py --out analyses/eligibility_audit_public.json
```

`benchmark/holdout.py`, `benchmark/stress_tuning.py` and `benchmark/ablation_spatial.py` made the runs of the holdout
and of the checks, which are in the archive. `benchmark/build/` documents how the states were built from position files
that are not released. `build_holdout.py --gate` in that folder wrote `results/holdout_gate.json` from the same files.
`python paper/make_assets.py` and `python paper/build_pdf.py` rebuild the tables, figures and PDF of the version 1.0
paper. The PDF needs the Cambria and Consolas fonts of Windows.

## Folders

```text
benchmark/v1_1/   scripts of the reported results, the protocol note and the review of version 1.0
benchmark/v1_2/   scripts of the later checks, the figures and the paper
benchmark/        scripts of version 1.0, and benchmark/build/ for the construction of the states
data/             matches, rounds, partitions, geometry and checksums, with the states in data/states/
data_holdout/     the same for the later matches
evidence/         exact events of re-parsed rounds, stored timestamps, plant records and data-quality flags
results/v1_1/     the reported results, with one row per fit in fits.csv
results/v1_2/     results of the later checks
results/          results of version 1.0
runs/             unpacked archives (not tracked)
paper/            the paper (CS2RB), its source (source/) and figures (figures_v1.2/), the version 1.0 paper with
                  figures/, and a conference abstract written for version 1.0 (SSAC27_abstract), whose results are
                  superseded
```

The paper of version 1.1, its source and its build scripts are in the version tagged `v1.1`.

## Citation

The paper:

> Bishop, W. (2026). *CS2RB: Aggregate and Individual-Player Models for Round-Win Prediction in Counter-Strike 2*
> (version 1.2). https://doi.org/10.5281/zenodo.22970588

The data:

> Bishop, W. (2026). *CS2RB: live round states from professional Counter-Strike 2 matches* (version 1.2) [Data set].
> Zenodo. https://doi.org/10.5281/zenodo.22970588

[CITATION.cff](CITATION.cff) holds both in machine-readable form.

## Licence

The code is under the [MIT licence](LICENSE). The data, the dataset card, the result files, the predictions and the
paper with its figures are under [CC BY 4.0](LICENSE-DATA.md). CS2RB is an independent research project and is not
affiliated with or endorsed by Valve, HLTV or any tournament organiser.
