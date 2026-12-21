# Changelog

## v1.1 (2026-12-22)

Revised analysis and paper on the unchanged v1.0 dataset (`10.5281/zenodo.22970589`).

### Analysis

- Height-aware aggregate features. Six height summaries of living players (mean, minimum and maximum `z` per side, computed from the released token columns) bring the aggregate vector to 34 features. They address site-distance features that measured distance in x and y only, which mattered on Nuke, where the bombsites are stacked. On the test period the Nuke full-scale selected gap falls from −4.63 (−4.73 as published) to −1.56 × 10⁻³, and the height summaries lower XGBoost's Nuke loss by 2.48 × 10⁻³ on the test period and 2.70 × 10⁻³ on the holdout.
- Tuning at every scale. XGBoost and the MLP are tuned on validation log loss for every map and training scale (20%, 50%, 100%) and refitted with four seeds, 504 aggregate fits in all. Tuning lowers XGBoost's loss at 20% by 2.82 × 10⁻³ on the test period and 2.47 × 10⁻³ on the holdout.
- Intervals. Reported 95% intervals combine the match bootstrap (10,000 resamples) with four-seed variation in quadrature and use a Welch-Satterthwaite t quantile.
- Holdout confirmation. `benchmark/v1_1/PROTOCOL_v1.1.md` (29 November 2026) fixed the features, grids, selection rule, interval method and four holdout checks before any v1.1 model was scored on the 1,536-match holdout. The three checks with a rule were met: C1 −0.61 [−1.18, −0.03], C3 −2.70 [−3.35, −2.04] and C4 −2.47 [−2.96, −1.99].
- Other results. Four-seed ensembles of every family were added (Tables 9 and B10). The v1.0 statement that the advantage concentrates before the plant is withdrawn, because it does not hold once the 4,407 states with one player alive are set aside. The ESTA round count, which could not be confirmed, was removed, and references [8, 9] were added, both cited by DOI.

### Added on 21 and 22 December 2026, after the holdout results were known

These additions are descriptive and change no reported estimate or interval. Section 4.5 of the paper records them.

- A seed-variance check that does not depend on the ordering of seeds (Section 4.4): −0.98 [−1.75, −0.21] on the test period and −0.61 [−1.19, −0.03] on the holdout.
- A plant-flag check (`benchmark/v1_1/posthoc_plant_flag.py`, `results/v1_1/posthoc_plant_flag.json`). Of the 2,596 states that the stored-timestamp audit counts as late, 1,880 are single states just after the plant and 716 belong to 128 rounds (0.69% of those checked) in which the flag never turns on because no plant time in seconds is stored. In 121 of these rounds, all of them the first round of a map, the stored freeze-end timestamp is absent. In the other 7 the stored plant timestamp is earlier than the stored freeze end, so the two are inconsistent. Across the corpus, 11.79% of first rounds that ended by explosion or defusal have no plant flag, against 0.32% of later rounds (12.51% against 0.36% on the holdout). Removing every round that ended by explosion or defusal without a plant flag gives a full-scale gap of −0.97 [−1.84, −0.10] on the test period and −0.60 [−1.19, −0.02] on the holdout. Removing in addition the 76 test-period rounds that only the stored timestamps identify gives −0.98 [−1.84, −0.13]. The check was written on 21 December with a five-second cutoff and refined on 22 December to classify rounds by whether a plant time is stored. Sections 3.3, 5.7 and 7, Table B9 and `DATASET_CARD.md` describe it.
- A note that the v1.0 set models pool and attend over all ten player slots without masking dead players (Sections 5.5 and 7, Appendix C). The paper offers this as a possible reason for the weak result in states with one player alive and does not test it.

### Paper, figures and code

- `paper/CS2RB.md` and `paper/CS2RB.pdf` are now the v1.1 paper, set in TeX Gyre Pagella through pandoc and XeLaTeX. The v1.0 paper is kept as `paper/CS2RB_v1.0.md` and `paper/CS2RB_v1.0.pdf`.
- The PDF build keeps every figure on the same page as its caption and every table caption with its table.
- The v1.1 scripts (`benchmark/v1_1/`), results (`results/v1_1/`) and paper sources (`paper/v1_1_source/`) are tracked. `build_paper.py` rebuilds the paper text from tracked files alone.
- The per-state predictions of the 504 v1.1 fits are not yet archived. `benchmark/v1_1/run_fits.sh` regenerates them.
- Section 3.3 and `DATASET_CARD.md` now report one kept post-resolution state with the plant flag on in a round without a plant, and the dataset card documents the rows of `rounds.parquet` that have no states.
- Figure 3 shows slice shares to one decimal place, as Table B6 does. The `1v4` label in Figure 5 no longer collides with the plant line. Table 6 labels its two C2 rows C2a and C2b.
- `benchmark/audit_eligibility.py` now writes the stored-timestamp fields that `results/eligibility_audit.json` already held (`by_partition`, `plant_flag_late_max_seconds`), guards empty slices, and restricts its post-resolution count to states at or after the resolution tick, which changes nothing on the released data. `paper/build_pdf.py` names `release_fill.py` correctly, and `requirements.txt` lists `scipy`.
- The rerun notes list the step that packs the archived v1.0 predictions, which the scoring needs, and run the plant-flag check before the paper build. `build_paper.py` no longer needs Python 3.12.
- The v1.1 scripts gained row-order checks when reading archived predictions, a guard for an MLP whose validation loss is never finite, and zip handle clean-up. None of these changes a result.

### Known issues in v1.0 scripts, left unchanged

`benchmark/holdout_eval.py` is kept byte-identical to the version that produced `results/holdout/holdout_results.json`, so that the published file can be reproduced. In its round-weighted table the `optimization_sd_sample` field is computed from state-weighted seed estimates, and the field named `n_states` counts rounds. Neither enters a reported estimate or interval.

## v1.0 (2026-09-27)

- Initial public release of the CS2RB dataset (`10.5281/zenodo.22970589`), the 336-fit benchmark, the pre-registered 1,536-match holdout, the tuned-baseline and spatial-ablation checks, the eligibility audit and the v1.0 paper.
