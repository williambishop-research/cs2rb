# CS2RB v1.1 analysis protocol

Written 29 November 2026, 12:50 AEDT (01:50 UTC), before any v1.1 model was scored on the later-data holdout. This note fixes what the revised analysis will fit, how it will be scored, and which holdout results count as confirmation.

## Why there is a v1.1

A review of v1.0 on 28 November 2026 (see `analyses/review_controls/README.md`) found three weaknesses on the aggregate side of the comparison:

1. The site-distance features use x and y only, so on maps with stacked or overlapping sites (Nuke above all) the aggregate models could not tell which level players were on.
2. XGBoost used one fixed setting (depth 7) at every training scale and was tuned only at 100%.
3. Reported intervals conditioned on the fitted models and left out seed-to-seed variation.

Those findings came from looking at v1.0 **test** results. Every v1.1 design choice below was therefore made with knowledge of the test set, and v1.1 test results are not a clean estimate. The later-data holdout (six maps, 1,536 matches, 19 August to 25 September 2026) has not been scored for any v1.1 model, and is the confirmatory evaluation.

## What changes

**Aggregate features.** The 28 published features plus six height summaries: each side's mean, minimum and maximum height (z) of living players, computed from the released token columns. 34 features. Per-player health summaries were tried in the review and are not included (they raised validation loss).

**Tuning.** Both aggregate families are tuned separately for every map and every training scale (20%, 50%, 100%), on validation log loss only, with seed 7.

- XGBoost: `max_depth` in {2, 3, 4, 5, 7} crossed with `learning_rate` in {0.03, 0.1} at `min_child_weight` 1, then `min_child_weight` 10 tried at the best pair. Up to 4,000 trees, early stopping after 50 rounds, subsample 0.9, column sample 0.9, histogram method.
- MLP: hidden layers in {(64, 64), (128, 128), (256, 256)} crossed with L2 penalty in {1e-4, 1e-3}. Batch 1,024, the published stopping rule.

The chosen setting is refitted with the four published seeds (7, 123, 2024, 31337).

**Set models.** Unchanged. The archived v1.0 Deep Sets and Set Transformer predictions are used as they are. They were not tuned in v1.0 and are not tuned here, so the comparison is tuned aggregate models against set models at their published settings.

**Selection.** For each map and scale, the aggregate family with the lower mean validation loss over four seeds is the selected aggregate model. The selected set model is the v1.0 choice (`results/evaluation/selection.json`).

**Score and uncertainty.** The score is unchanged: per-state test log loss averaged over the four seeds, differences paired on the same states, pooled over maps. The interval now combines two sources: the match bootstrap of v1.0 (10,000 resamples of whole matches, seed 42) and seed variation (the standard deviation of the four per-seed estimates, divided by 2). The two standard errors are combined in quadrature, and the 95% interval uses a t quantile with Welch-Satterthwaite degrees of freedom, treating the bootstrap component as known and the seed component as having 3 degrees of freedom.

## Estimands

Primary: pooled test gap, selected set model minus selected aggregate model, at 100%.

Secondary: the same gap at 20% and 50%; the change in the gap from 20% to 100%; the four fixed pairs; per-map gaps; the gap by game situation; the gap between the archived no-space set models and the selected aggregate model.

## Holdout confirmation

Fitted v1.1 models are applied once to the holdout state tables. Four results are confirmatory, all on the six holdout maps:

- **C1.** The pooled gap at 100%, selected set model minus selected v1.1 aggregate model. Confirmed if the holdout interval excludes zero on the set-model side. The test estimate on the same six maps is reported beside it.
- **C2.** The same gap at 20%, and the change from 20% to 100%. Reported with intervals. No threshold is set, because the review left the direction of the change uncertain.
- **C3.** On Nuke at 100%, XGBoost at published settings with the height features minus the same model without them. Confirmed if the holdout interval excludes zero on the side of the height features.
- **C4.** At 20%, tuned XGBoost minus XGBoost at published settings, both with height features, pooled. Confirmed if the holdout interval excludes zero on the side of the tuned model.

Whatever the holdout shows is reported, including a failure of any of C1, C3 or C4.

## Not in scope

No set-model refits, no new state tables, no change to the v1.0 release, repository or archive.
