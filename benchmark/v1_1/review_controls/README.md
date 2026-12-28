# Review controls for CS2RB v1.0

Note added on 23 December 2026: this folder is the November 2026 review of version 1.0 that led to version 1.1 of CS2RB. `PROTOCOL_v1.1.md` cites it as `analyses/review_controls/`, and it was published here with version 1.2. Its wording is a working record of that review, and the results of versions 1.1 and 1.2 supersede it. The points in this list belong to the note, and the record starts after the line.

- **Changes for publication.** The data files, the result files and the scripts are unchanged. This file differs from the original in three places: this note, the folder paths under "Rerunning", and the first paragraph of the record. In the original, that paragraph named the generative AI tool that ran the review and described the location of the folder in the present tense.
- **Terms.** In the record and in the scripts, "the paper", "published" and "the release" refer to version 1.0.
- **XGBoost at the published settings.** The review refitted XGBoost at the version 1.0 settings and used its own refits in the rows for the published settings and in the published selected pair. Those rows therefore differ from the figures in the version 1.0 paper. The check in the record covers these refits on Nuke only. At 20% the agreement is weaker on several other maps: the four-seed mean test loss of the refits is 0.0009 higher than that of the archived fits on Anubis and on Overpass, and 0.0005 lower on Inferno. At 100% the largest difference on any map is 0.0002, on Overpass. In units of 10^-3, at 100% on Nuke, the Set Transformer gap to XGBoost is -4.63 [-6.39, -2.93] here and -4.73 [-6.48, -3.05] in the paper. At 20% over the seven maps, the Set Transformer and Deep Sets gaps to XGBoost are -5.60 and -5.16 here and -5.45 and -5.00 in the paper, and their changes from 20% to 100% are +3.51 and +3.43 here and +3.35 and +3.27 in the paper. The selected pair is -1.74 [-2.40, -1.08] here and -1.74 [-2.41, -1.09] in the paper.
- **Health values.** Result 3 reports them at full scale only. They were also fitted at 20% of the training matches, and `results/v1_2/review_health.json` gives both scales.
- **Fits.** The predictions of the individual fits are not included. The steps under "Rerunning" cover 476 of the 512 fits in `fits.csv`. They leave out the 28 fits of the paper's tuned XGBoost with height and health at 100% (`fit.py --variants hpz --cfg '{...}' --tag __tuned`, one call per map as for the height features) and the eight MLP fits of the check on Nuke and Dust2 (`fit.py --models mlp --variants base`). `summary.py` omits any row whose fits are missing. No script in this folder writes `fits.csv` or `xgboost_search_at_20pct.json`, which collect the records of the individual fits and searches.

---

Run on 28 November 2026 by a generative AI tool, at the author's request, as a follow-up to a review of the paper. Nothing in the release was changed. The folder was then inside `analyses/`, which git ignores.

Three controls were run against the archived v1.0 fits:

1. Height-aware aggregate features (the published site-distance features use x and y only, and Nuke's sites are stacked).
2. Per-player health summaries in the aggregate models.
3. XGBoost tuned on validation loss at the 20% scale (the paper tuned at 100% only).

All numbers below are test log loss differences in units of 10^-3, with the paper's 95% match-bootstrap interval. Negative favours the set model. Intervals are conditional on the fitted models, as in the paper. The four per-seed estimates for every contrast are in `results.json`.

## How it was run

- `fit.py` reimplements the published pipeline (frozen splits, nested training subsets, training-row standardisation, stopping rules, seeds 7 / 123 / 2024 / 31337). Only the feature list or the XGBoost settings change.
- Check: refitting the published XGBoost reproduces the archived fits' four-seed mean test loss to within 0.0001 on Nuke at both 20% and 100%. Refitting the published MLP on Nuke and Dust2 reproduces the archived per-seed test losses to within 0.0003. The 20% training subset matches the archived `training_matches.json` exactly.
- `evaluate.py` reimplements the paper's scoring (per-state loss averaged over four seeds, 10,000 match resamples, seed 42). It reproduces the published selected-pair gap (-1.74 [-2.40, -1.08]) and the published gap to the tuned XGBoost (-1.46 [-2.19, -0.75]).
- The set models are the archived predictions, untuned, as in the paper's own robustness check.
- Environment: Linux, Python 3.13, xgboost 3.1.2, scikit-learn 1.9.1, two threads. XGBoost fits are not bit-identical to the Windows fits. 512 fits in total (`fits.csv`).

Features added to the 28 published aggregates:

- **height** (6): each side's mean, minimum and maximum height (z) of living players.
- **health** (10): each side's five player health values, sorted high to low.

## Result 1. Full scale: about half the published advantage goes away

Selected set model minus aggregate model, 100% of training matches.

| Aggregate model | Seven maps | Six maps without Nuke |
|---|---:|---:|
| Published selected pair | -1.74 [-2.40, -1.08] | -1.18 [-1.90, -0.46] |
| Same model families, plus height | -1.31 [-1.96, -0.66] | -1.14 [-1.87, -0.43] |
| The paper's tuned XGBoost | -1.46 [-2.19, -0.75] | -0.97 [-1.75, -0.19] |
| The paper's tuned XGBoost, plus height | -0.96 [-1.67, -0.25] | -0.86 [-1.65, -0.07] |
| Validation-selected of tuned XGBoost plus height and MLP plus height | -0.94 [-1.62, -0.27] | -0.84 [-1.59, -0.10] |

Fixed pairs against the tuned XGBoost plus height: Set Transformer -0.97 [-1.68, -0.26], Deep Sets -0.61 [-1.31, +0.09].

Combined with the paper's spatial ablation (full model minus no-space model: -0.85 for the Set Transformer, -0.89 for Deep Sets), a set model without positions sits at about -0.1 (Set Transformer) and +0.3 (Deep Sets) against the tuned, height-aware XGBoost. These two figures are arithmetic on pooled means and have no interval.

## Result 2. Nuke: most of the largest gap was missing height

Nuke, 100%, Set Transformer minus aggregate model.

| Aggregate model | Gap |
|---|---:|
| XGBoost, published | -4.63 [-6.39, -2.93] |
| XGBoost plus height | -2.15 [-3.71, -0.60] |
| Tuned XGBoost | -3.99 [-5.74, -2.31] |
| Tuned XGBoost plus height | -1.46 [-3.01, +0.07] |
| MLP, published | -4.52 [-5.71, -3.38] |
| MLP plus height | -2.51 [-3.35, -1.67] |

Effect of the height features on XGBoost by map (published settings, 100%): Nuke -2.48 [-3.19, -1.75], Overpass -0.88 [-1.37, -0.37], Dust2 -0.37 [-0.71, -0.03], Ancient -0.07, Inferno -0.06, Anubis +0.10, Mirage +0.26. Nuke and Overpass are the two maps whose bombsite centres are closest together in x and y.

## Result 3. Health summaries do not help

Pooled, 100%: adding the sorted health values makes XGBoost slightly worse (+0.24 [+0.05, +0.44]) and makes the MLP worse than height alone (MLP plus height -0.27 [-0.52, -0.01] against the published MLP, MLP plus both +0.22 [-0.12, +0.55]). Validation loss agrees: height alone has the lowest mean validation loss in every setting. The health features are not used in the headline rows above.

## Result 4. The convergence against XGBoost is largely a tuning effect

At 20% of training matches, validation loss improves steadily as trees get shallower. The chosen depth is 3 on six maps and 4 on Ancient, against the published depth of 7. Depth 3 is the edge of the grid searched here.

| XGBoost at 20% | Change in its test loss | Set Transformer gap | Deep Sets gap |
|---|---:|---:|---:|
| Published settings | | -5.60 [-6.65, -4.48] | -5.16 [-6.21, -4.06] |
| Tuned, the paper's grid (depth 5, 7, 9) | -1.79 [-2.15, -1.43] | -3.80 [-4.86, -2.72] | -3.36 [-4.43, -2.29] |
| Tuned, grid extended to depth 3 and 4 | -2.97 [-3.47, -2.45] | -2.63 [-3.66, -1.58] | -2.19 [-3.21, -1.17] |
| Tuned (extended) plus height | -3.23 [-3.75, -2.70] | -2.36 [-3.39, -1.33] | -1.92 [-2.94, -0.91] |

Change in the gap from 20% to 100% (positive means the set-model advantage narrowed):

| Comparison | Set Transformer | Deep Sets |
|---|---:|---:|
| XGBoost, published settings at both scales | +3.51 [+2.56, +4.46] | +3.43 [+2.47, +4.38] |
| XGBoost tuned at each scale, the paper's grid at both | +2.33 [+1.42, +3.24] | +2.25 [+1.35, +3.16] |
| XGBoost tuned at each scale, 20% grid extended to depth 3 | +1.16 [+0.25, +2.05] | +1.08 [+0.19, +1.95] |
| MLP plus height at both scales | +0.47 [-0.01, +0.94] | +0.38 [-0.10, +0.87] |

The extended-grid row is not like for like: the 100% side uses the paper's grid, which stopped at depth 5, and every map chose depth 5.

Selected set model against the validation-selected best aggregate (tuned XGBoost plus height, or MLP plus height) at each scale: -1.67 [-2.32, -1.04] at 20%, -0.94 [-1.62, -0.27] at 100%, change +0.74 [-0.06, +1.54]. The four per-seed changes are +0.38, +0.38, +0.72 and +1.45.

## What was not done

- No wider XGBoost search at 100% (depth below 5).
- The set models were not tuned.
- No same-architecture control (the PyTorch network fed aggregates only).
- Seed variance is not folded into the intervals.
- Height features are simple summaries. A level-aware site distance was not tried.

## Files

| File | Contents |
|---|---|
| `results.json` | Every table printed by `summary.py`, with per-seed points |
| `results_tables.txt` | The same tables as text, including per-map tables |
| `fits.csv` | One row per fit: settings, validation and test loss, stopping iteration |
| `xgboost_search_at_20pct.json` | The 20-setting XGBoost search on each map at 20% |
| `fit.py`, `tune.py`, `tune_same_grid.py` | Fitting |
| `evaluate.py`, `summary.py`, `nuke_check.py` | Scoring |

## Rerunning

From the repository root, with the state tables in `data/states` and the archived runs in `runs/`:

```
python benchmark/v1_1/review_controls/fit.py --states data/states --meta data --out runs/review_controls --maps de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis de_overpass --scales 1.0 0.2 --models xgboost --variants base z hp hpz
python benchmark/v1_1/review_controls/fit.py --states data/states --meta data --out runs/review_controls --maps de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis de_overpass --scales 1.0 0.2 --models mlp --variants z hpz
python benchmark/v1_1/review_controls/tune.py --states data/states --meta data --out runs/review_controls --maps de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis de_overpass --scale 0.2 --tag __tuned20 --refit-variants base z hpz
python benchmark/v1_1/review_controls/tune_same_grid.py data/states data runs/review_controls de_dust2 de_mirage de_inferno de_ancient de_nuke de_anubis de_overpass
python benchmark/v1_1/review_controls/summary.py runs/review_controls runs . runs/review_controls/results.json
```

The paper's tuned XGBoost settings on the height features (`--tag __tuned`) are fitted with `fit.py --variants z --cfg '{...}' --tag __tuned`, one call per map with that map's published settings (`results/robustness/robustness_results.json`, `chosen_configs`, with `n_estimators` 2000).
