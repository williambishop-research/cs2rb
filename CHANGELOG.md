# Changelog

## v1.2 (2026-12-28)

Corrected paper and further checks. The state tables, the reported fits and the files in `results/v1_1/` are the same as in v1.1. All new analyses are post hoc, as they were added after the holdout results were known and are not part of `PROTOCOL_v1.1.md`. Gaps are set model minus aggregate model in log loss × 10⁻³ with 95% intervals, and a negative gap favours the set model. A change is the gap at 100% of the training matches minus the gap at 20%, so a positive change means that the advantage became smaller. Appendix D of the paper compares the three versions subject by subject.

### Statements of v1.1 that are withdrawn or corrected

Main result and change with training data:

- Strength of the evidence. The full-scale gaps are unchanged, at −0.98 [−1.86, −0.11] on the test period and −0.61 [−1.18, −0.03] on the holdout. Three refits of the selected aggregate models on a second system give −0.92 to −0.98 and −0.56 to −0.62. The interval includes zero in one of the three refits on the test period and in two on the holdout, so the paper now calls the evidence that the advantage differs from zero marginal.
- Change on the holdout. v1.1 read the change of +0.82 [−0.01, +1.66] as a stronger sign of a narrowing than on the test period. This reading is withdrawn, because the result depends on the fits. With two sets of reshuffled MLP fits the change is +0.17 [−0.68, +1.01] and +0.08 [−0.71, +0.88], and with the refits on a second system two of three intervals lie above zero.
- Change on the test period. v1.1 said that the interval +0.45 [−0.82, +1.72] allows a change in either direction as large as the advantage. It excludes a widening of that size and includes a narrowing as large as the advantage estimated at 20%.
- Differences whose interval includes zero. v1.1 described some of them as equality. The paper now says that no difference is detected.
- Role of Nuke. v1.1 singled out Nuke because the interval without this map includes zero. Leaving out Ancient, Anubis or Overpass has the same effect. The share of the v1.0 gap that comes from Nuke is 44% for the published fits, and the 43% of v1.1 is for the refits.
- XGBoost against the MLP. v1.1 reported XGBoost ahead at full scale on the test period. This holds for the reported MLP fits but is not detected with either set of reshuffled MLP fits.
- Set models against the MLP. v1.1 reported the set models ahead of the tuned MLP at every scale. With the reshuffled MLP fits the interval at 20% on the holdout includes zero for the Set Transformer in both sets and for Deep Sets in one.

Source of the advantage:

- Set models without player positions. v1.1 said that they are level with the selected aggregate model at full scale, and that the remaining advantage is therefore about the size of what positions add. This is withdrawn. On the test period they are behind on Nuke by 2.82 (Deep Sets) and 2.31 (Set Transformer), although one of the two sets of reshuffled MLP fits does not detect this for the Set Transformer, and no difference is detected over the other six maps together. On the holdout they are behind on Nuke as well, by 3.28 and 2.65, which both sets of reshuffled MLP fits detect too. Over the other five holdout maps the reported fits detect no difference, while three of four intervals with the reshuffled MLP fits favour these models. The rows of v1.1 against the v1.0 MLP are no longer in Table 5. Against the tuned MLP of the reported fits alone these models are ahead by 0.74 and 1.13 on the test period.
- Player positions and height. v1.1 gave the gain from player positions at full scale, 0.89 (Deep Sets) and 0.85 (Set Transformer) on the test period, without separating the height of the players. Much of it is height on Nuke. Once the models without player positions receive the six height features, no gain is detected on Nuke for either set model, nor over all maps for Deep Sets, the only one refitted there, whose gain falls to 0.29 (−0.19 to 0.78) on the test period and 0.09 (−0.20 to 0.39) on the holdout.
- Positions at 20%. v1.1 said that the set models gain nothing from positions at 20%, and that the advantage there therefore does not come from positions. No gain is detected there, which does not show that there is none. The explanation that v1.1 cited for the advantage at 20% was a statement of v1.0 about full scale, and it is no longer cited.
- Health summaries. v1.1 said that they were not tried at 20%. They were tried at both scales, and at both they raised the mean test loss of the aggregate models in all four settings tried.
- Features of the set models. The introduction of v1.1 said that the set models receive the same aggregate features as the aggregate models. They receive the 28 released features without the six height features.

Game situations and practical size:

- Best set-model ensemble. The abstract of v1.1 compared the ensemble of the two aggregate families with the Set Transformer ensemble, from which it differs by 0.51 on the test period and 0.18 on the holdout. The best set-model ensemble is Deep Sets plus Set Transformer, and the differences are 0.63 and 0.33. With an approximate allowance for seed variation, the lead on the holdout is not established.
- Selected aggregate ensemble. v1.0 chose it by the validation loss of the ensemble, and v1.1 by the validation loss of single fits, without saying so. The rule of v1.0 could not be applied, because validation predictions were not kept for the aggregate models of v1.1. The paper now states this.
- Intervals of ensembles. The README of v1.1 said that all intervals include seed variation. Those of ensembles, and of the disagreement between them, cover the sampling of matches only.
- Last 10 s of a round. v1.1 counted them from the last kept state, and not from the last exported frame as the text said. The rule of v1.0 is restored. It removes 5.4% of the test states instead of 11.4%, and the full-scale gap without them is −1.13 [−2.03, −0.24] instead of −1.22 [−2.17, −0.26].
- One player alive. v1.1 offered unmasked slots of dead players as a possible reason for the higher loss of the set model. This is withdrawn, because the MLP has no player slots and is also far behind XGBoost there.
- First 15 s of a round. v1.1 said that no gap is expected there if positions are the main addition of the set models. On the holdout the reported aggregate models are ahead by 1.11 (0.43 to 1.80), and the result depends in part on the aggregate family. With the reshuffled MLP fits this gap is 0.59 (0.02 to 1.17) in one set and 0.24 (−0.68 to 1.16) in the other, where it is not detected.
- Economy. Equipment stored as zero is now counted as unknown. The test period then has 14,968 states with unknown economy instead of 116. The largest advantage, where T is richer by 10,000 or more, is not detected on the holdout with the reported fits.
- Disagreement between the two selected ensembles. v1.1 took a difference of ten percentage points in 3.4% of states to mean agreement in almost every state. Such a difference occurs at least once in 26% of rounds.
- Example rounds in Figure 5. v1.1 said that both models respond to the bomb plant. Three CT players die between the two states around the plant, so the effect of the plant alone cannot be seen, and the statement is withdrawn.

Data, methods and related work:

- Refits on another system. v1.1 said that losses differ in the fourth decimal place. This holds for a typical fit only. The largest differences found are 1.6 × 10⁻³ on the test period and 2.0 × 10⁻³ on the holdout, both for XGBoost at 20%.
- Agreement with v1.0. The v1.1 notes said that the refitted v1.0 models reproduce the published pooled gaps to within 0.05. This holds for the selected pair and against the MLP. Against XGBoost the difference is up to 0.15 for a gap and 0.16 for a change.
- Interval width. v1.1 said that seed variation widens the intervals of the paper 1.3 to 1.6 times. That range is for the selected pair on the test period. On the holdout it is 1.1 to 1.5 times.
- Nuke corrections. The v1.1 entry below attributes the fall of the full-scale gap on Nuke to the height features alone. They reduce it from −4.63 to −2.15, and tuning reduces it further to −1.56.
- Order of the player slots. v1.1 said that it carries no meaning. Within each side the living players come first and then the dead ones, each group in ascending order of SteamID. The set models of the paper ignore the order, but the slots of each side should be shuffled before training a model that does not. `DATASET_CARD.md` lists the other corrections of the card under "Versions".
- Rounds without an observed freeze end. v1.0 and v1.1 said that they are excluded. The states keep 1,612 such rounds in the corpus and 412 in the holdout.
- Eligibility audit. v1.0 and v1.1 explained extra entities as coaches in the first frames and one early plant flag by removed frames, and v1.1 said that one kept state carries the plant flag in a round without a plant. An extra entity often stays for much of the round, the early flag came from an entity that joined during a timeout, and the kept state follows a plant completed just after time ran out.
- Content of the holdout. The holdout contains every recording that was held when it was built, and not every recording of the period.
- Partitions. A match has one role per map. Because matches cover several maps, 493 matches have different roles on different maps, and 17 of them train on one map and test on another.
- Validation data. The paper now states that the validation matches are the same, in full number, at every training scale, so that at 20% they outnumber the training matches on every map.
- Kept epoch. The MLP and the set models keep an epoch only if it improves the best kept validation loss by more than 10⁻⁴, and not simply the epoch with the lowest loss.
- Table B2 called losses of refits "published" and now calls them refits.
- Numbers in the paper. The v1.1 paper said that a build script writes every number in the results sections from the result files, and `benchmark/v1_1/README.md` said the same of every result number in the paper. Some figures quoted from v1.0 and the counts of the holdout were typed by hand. In v1.2 the script writes the results, and constants of the design and numbers from other studies are typed. The first line of `benchmark/v1_1/analyse_v11.py` still says that every number comes from this script, because the file is kept byte-identical.
- ESTA. The round count (41,782), removed in v1.1, is restored. It is given in the README of the ESTA repository. The statement that the amount of data does not explain the difference from the ESTA result is withdrawn, because the ESTA benchmark trained on one state per round.
- Earlier studies. v1.1 said that work on economic decisions predicts outcomes at the start of a round. It predicts the winner of the map from the state at the start of a round. v1.1 called team health and equipment value the most important features of another study, which names them among the important ones. It also said that two studies support a well-built aggregate model as a strong baseline, which one of them does not show. The descriptions are corrected, the results of the CS2 study that v1.1 cited are given, and three further studies of CS2 and the software used are now cited.
- Version 1.0. v1.1 said that three choices of v1.0 overstated the value of the player-level representation. Two of them did, and the third, intervals without seed variation, overstated the precision.
- Provenance. The paper now states that the order of the first steps of v1.0 rests on the author's records, that the protocol note of 29 November 2026 was not public before v1.1 was released, that an earlier unreleased study used the test period, and that v1.0 had already reported a gap of −1.36 [−2.05, −0.69] against aggregate models tuned at full scale. It also states that the review of v1.0 had already obtained a full-scale gap of −0.94 on the test period for almost the same pair of models, so the main result there was largely known when the note was written. The list of analyses outside the protocol note is extended.

### Added

- Reshuffled MLP fits. In v1.0 and v1.1 every epoch of the MLP after the first used one minibatch order, which is now disclosed. Two sets of fits with a new order in every epoch give full-scale gaps of −0.89 [−1.71, −0.08] and −1.17 [−2.00, −0.35] on the test period, and of −0.88 [−1.39, −0.37] and −1.11 [−1.62, −0.60] on the holdout (`mlp_order.py`).
- Refits of the selected aggregate models on a second system (`second_system.py`).
- Fits of the set models without player positions for the holdout and with the height features (`no_space.py`).
- Reference models, among them a logistic regression and a table of win rates (`reference_models.py`).
- Game situations against each aggregate family and on the holdout (`breakdowns.py`), direct tests of XGBoost against the MLP and of the gain from positions with more data (`contrasts.py`, `no_space.py`), the gaps with each single map left out (`contrasts.py`), and an approximate allowance for seed variation in the ensembles (`ensemble_seeds.py`).
- The seed check that needs no pairing of the seeds now covers 91 of the 92 different intervals in Tables 3, 4, 5 and 7. Four of them move across zero.
- Data-quality flags. `evidence/quality_flags.parquet` marks rounds with known faults, among them equipment stored as zero (1.54% of the corpus states), a wrong bombsite (3.9% of the checked planted rounds of the corpus and none of the holdout), duplicate recordings and knife rounds. Removing all marked rounds gives full-scale gaps of −1.05 [−1.92, −0.18] on the test period and −0.66 [−1.26, −0.05] on the holdout (`exclusions.py`).
- Composition of the partitions (`composition.py`). Matches between two teams in the top 30 are nearly absent from the corpus before 11 June 2026, because almost all of the missing ones had been processed with an earlier parser that kept no player positions. Such matches make up 0.1% of the training recordings, 6.0% of the validation recordings, 4.6% of the test recordings and 5.5% of the holdout recordings.
- `evidence/plant_records.parquet` with the stored plant records. Nearly all rounds without a plant flag have either no stored plant time or a recording that breaks off early.
- The review of v1.0 that led to v1.1, which `PROTOCOL_v1.1.md` cites as `analyses/review_controls/`, is published in `benchmark/v1_1/review_controls/`.
- The predictions of the 504 aggregate fits of v1.1 and of the additional fits are archived as `cs2rb_v1.1_fits.zip` and `cs2rb_v1.2_fits.zip`. The scoring no longer needs a refit.
- `benchmark/v1_2/prepare_geometry.py`, a cleaned copy of the construction step that `data/geometry.json` names.

### Paper, code and documentation

- The source of the paper is now in `paper/source/`, one file per section, and `benchmark/v1_2/build_paper.py` fills in the results. `benchmark/v1_2/build_pdf.py` typesets the PDF with a Chromium browser and replaces the pandoc and XeLaTeX build. The figures are in `paper/figures_v1.2/`. The source, the figures and the build scripts of the v1.1 paper are in the version tagged `v1.1`.
- Some results of v1.1 are no longer in the paper and stay in `results/v1_1/`, among them the holdout gap on Nuke against the v1.0 aggregate models (−4.38 [−6.00, −2.76]), the test-period gap without Nuke (−0.87 [−1.92, +0.17]), the holdout loss of the corrected selected aggregate model compared with that of v1.0 (lower by 1.11 (0.77 to 1.45)), and the state counts and shares of the advantage in Table B6.
- `DATASET_CARD.md` describes every table and column, the known faults with the rule for each, and the steps to clean them.
- `README.md` says where to unpack each archive, gives a check of the main result that needs only the repository, and gives the full command of every step. `benchmark/v1_2/README.md` lists the new scripts.
- The commands for the v1.0 paper work again. The defaults of `paper/make_assets.py` and `paper/build_pdf.py` are the v1.0 files, the usage lines of `benchmark/secondary.py` name the released folders, and `paper/release_fill.py`, which had no further use, is removed.
- `benchmark/v1_1/run_fits.sh` works in a folder whose path contains a space. `benchmark/v1_1/paths.py` points to the new paper folders.
- `requirements.txt` gives the exact versions of all packages, including those of the PDF build.
- `results/holdout_gate.json` was attributed to the holdout scripts. It was written by `benchmark/build/build_holdout.py --gate`, which needs position files that are not released.
- `paper/source/history/paragraphs_before_holdout.py` keeps its line endings, so that the file has the recorded hash on Windows as well.
- `paper/SSAC27_abstract.md` and its PDF carry a note that this abstract was written for v1.0 and that its results are superseded.
- `CITATION.cff` separates the paper from the data, gives the DOI that covers all versions (10.5281/zenodo.22970588), and names one licence for the data. The MIT text in `LICENSE` stands alone. `LICENSE-DATA.md` names the files that it covers and states that the licence covers the rights of the author only. The paper is now among these files, so its text is under CC BY 4.0 as well.

### Known issues, left unchanged

- The comments at the top of `benchmark/build/rebuild_states.py` repeat three statements that are corrected above. Rounds already in motion at the first observation were kept, extra entities often stay in the recording for much of the round, and the order of the player slots carries information. The file is kept byte-identical, and `DATASET_CARD.md` is right.
- `benchmark/run_grid.py` is kept byte-identical, because `results/run.json` records its hash. Its usage lines and the default paths in `benchmark/build/` use the folder names from before the release (`benchmark/v1`, `data_v1`, `results_v1`). The commands in `README.md` are the correct ones.
- `benchmark/v1_1/pack_archived_predictions.py` prints `MISSING` and still finishes without an error when an archive is not unpacked.
- `results/v1_1/results_test.json` holds `NaN` for the interval of one group of 116 states. Python reads the file, but a strict JSON parser may refuse it.
- `benchmark/v1_1/fit_v11.py` uses two threads by default. The reported fits used one, which `run_fits.sh` sets.
- `benchmark/holdout_protocol.md` gives its writing time as 16:45 AEST. The commit that contains it is stamped 16:41 AEST, and the commit time is the one to rely on. The holdout tables were built after both.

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
