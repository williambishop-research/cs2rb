# CS2RB: Aggregate and Individual-Player Models for Round-Win Prediction in Counter-Strike 2

**William Bishop** · Independent researcher

Version 1.1 · December 2026 · Data: [https://doi.org/10.5281/zenodo.22970589](https://doi.org/10.5281/zenodo.22970589) · Code and results: [https://github.com/williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb)

*Version 1.1 revises the analysis of version 1.0 (September 2026). The dataset is unchanged. Section 4.5 and Appendix D set out what changed and why.*

## Abstract

Round-win probabilities help analysts review Counter-Strike rounds, and a model that produces them can describe a state either through team summaries or through every player individually. We ask how much the individual-player description adds, and how that changes as training data grow. CS2RB contains 4,768,984 live states from 12,742 professional Counter-Strike 2 map recordings (5,725 matches on seven maps, January to August 2026), split chronologically, with models trained on 20%, 50% and 100% of the training matches and four seeds. Version 1.0 of this study reported that Deep Sets and Set Transformer models held an advantage of 1.74 × 10⁻³ in test log loss over aggregate models at full scale. This version corrects two weaknesses in those aggregate models, whose site-distance features ignored height and whose settings were not tuned at each training scale, and it reports intervals that include seed variation. Against the corrected aggregate models the full-scale advantage of the selected set model is 0.98 (0.11 to 1.86) × 10⁻³, which is 57% of the published figure and about 0.2% of the loss, and it does not change detectably between 20% and 100% of the training matches. On Nuke, whose bombsites are stacked, the gap falls from 4.63 to 1.56 × 10⁻³ (against 4.73 in the published version 1.0). At full scale a set model without player positions is level with the corrected aggregate models, so the remaining advantage is about the size of what the set models gain from player positions. On 1,536 later matches, under checks fixed in advance, the corrected full-scale advantage is 0.61 (0.03 to 1.18) × 10⁻³ and both corrections to the aggregate models are confirmed. In practical terms the two forecasts differ by ten percentage points or more in 3.4% of states, and an ensemble of the two aggregate models comes within 0.51 × 10⁻³ of the best set-model ensemble on the test period and within 0.18 × 10⁻³ on the later matches. The data, the code and the per-fit results of both versions are public.

## 1 Introduction

During a Counter-Strike round, an analyst can see that a kill, a bomb plant or a change in positioning alters the situation. A round-win model puts those changes on a common probability scale. It estimates the chance that the defending side (CT) wins from the current state, where the attacking side (T) wins by eliminating the defenders or by planting the bomb and letting it explode. Such estimates support round review and underlie win-probability-added approaches to valuing actions [1, 3].

An analyst building this model faces a representation choice. Team summaries capture players alive, total health, equipment and distance to the bombsites. Individual-player models also keep who is positioned where, facing which direction and moving how fast. Those details can separate situations whose team summaries look alike, but a model has to learn from data how they relate to the outcome.

**How does the predictive advantage of individual-player models over aggregate models change as training data grow?** This is the central question of CS2RB. On the ESTA dataset, an aggregate-feature multilayer perceptron outperformed the tested set models [4]. That result leaves open whether a larger training corpus changes the comparison.

CS2RB examines the question in the current game, using one corpus, common evaluation states and nested subsets of training matches. On seven maps it compares two aggregate models (gradient-boosted trees and a multilayer perceptron) with two permutation-invariant set models (Deep Sets and a Set Transformer) that receive the same aggregate features plus one vector per player.

Version 1.0 of this paper answered that the set models held a small advantage that did not shrink detectably with more data. A review of that version found that the answer leaned on the aggregate side of the comparison being weaker than it needed to be. The bombsite-distance features measured distance in the horizontal plane only, so on a map with stacked bombsites the aggregate models could not tell which level players were on. XGBoost used one fixed configuration at every training scale, and that configuration overfitted the smaller training sets. The reported intervals also described test-match sampling only, leaving out the variation between training runs. This version repairs all three and reports what the comparison shows once they are repaired.

The contributions are as follows. First, a corpus of 4,768,984 live CS2 round states from 12,742 professional map recordings, in which each state is checked by rules that use only information available at that moment, with the checks validated against exact events re-parsed from raw recordings. Second, a fixed comparison protocol with frozen chronological splits, nested training subsets, four optimisation seeds per model and validation-only selection and tuning. Third, a corrected result: against aggregate models that see player height and are tuned at each scale, the set models' full-scale advantage is a little over half of what version 1.0 reported, and at full scale it is about the size of what the set models gain from player positions. Fourth, a confirmation of the corrected result on 1,536 later matches, under a protocol fixed before any corrected model was scored on them, in which the full-scale advantage is smaller again and its interval only just excludes zero.

Section 2 reviews related work. Section 3 describes the corpus and its eligibility checks, and Section 4 the experimental protocol and how this version was produced. Section 5 reports the full-scale result, the scaling trajectories, the map differences, the same-architecture check, a breakdown by game situation and the confirmation on later matches. Section 6 considers the practical size of the difference, and Section 7 discusses limitations.

## 2 Related work

Xenopoulos et al. [1] built a round-win model over aggregate CS:GO state and valued damage events through changes in its predicted probability. Their test matches are dated after all their training matches, a chronological evaluation precedent that CS2RB follows. Work on economic decisions predicts outcomes at the start of a round [2], a different target from the mid-round prediction studied here. Xenopoulos et al. [8] trained interpretable win-probability models on large professional and amateur CS:GO data sets and identified team health and equipment value as the most important features, and Xia et al. [9] reported that gradient boosting outperformed simpler models for round-result prediction on professional Dust2 matches. Both support the view that a well-built aggregate model is a strong baseline for this task.

Player-level representations are another way to model a game state. Xenopoulos and Silva [5] combined graph and aggregate inputs and reported lower loss than a feature-vector model on the same CS:GO data. Szmida and Toka [3] used temporal heterogeneous graphs for CS2 prediction, with Shapley-based explanations of action-associated probability changes. These approaches motivate keeping spatial relationships. Differences in corpus, sampling and evaluation prevent a direct ranking of their published losses against CS2RB.

ESTA is the closest dataset and representation comparison [4]. It contains 1,558 professional CS:GO recordings and 7.9 million frames sampled at 2 Hz, with between 132 and 289 recordings for each map in its benchmark. Its aggregate-feature MLP achieved lower log loss than both Deep Sets and Set Transformer on each of seven maps. ESTA's aggregate vector also carries current equipment value, armour and grenade counts, which CS2RB does not have. CS2RB has 8.2 times as many recordings, but fewer states, because it samples about every five seconds. Our question concerns the effect of more training matches within CS2RB, not a comparison of scores across the two datasets.

Deep Sets [6] and Set Transformer [7] are permutation-invariant architectures for collections of objects. They suit this task because a round contains players whose listing order should not affect the prediction. We use small reference architectures from both families. Each also receives the aggregate vector, so the player representation adds to the same global context rather than replacing it.

## 3 The CS2RB dataset

### 3.1 Corpus and sampling

CS2RB contains professional CS2 map recordings from matches played between 22 January and 18 August 2026. Publicly available match demos were parsed with demoparser2/awpy into position files holding about one observation per player per second: position, view direction, health, side and map callout. A match can contain several maps, and each map recording contains many rounds. The corpus comprises 12,742 recordings from 5,725 matches, with 273,053 rounds and 4,768,984 states (Table 1).

The end of freeze time is estimated as the first observation with player movement. From there, every fifth observation is kept, giving a state about every five seconds for up to 155 s of round time. Against database freeze-end timestamps available for 34,299 rounds, the estimate falls a median 0.58 s after the true freeze end, and 99.98% of estimates are within 2 s.

**Table 1. Corpus composition.** Matches are counted per map, and a match can appear on several maps.

| Map | Recordings | Rounds | States | Train / val. / test matches | Test period (2026) |
|---|---:|---:|---:|---:|---:|
| Dust2 | 2,595 | 55,245 | 980,813 | 1,816 / 389 / 390 | 17 Jul – 18 Aug |
| Mirage | 2,248 | 47,837 | 799,712 | 1,574 / 336 / 338 | 19 Jul – 18 Aug |
| Inferno | 1,561 | 33,361 | 628,740 | 1,093 / 234 / 234 | 18 Jul – 18 Aug |
| Ancient | 2,097 | 45,185 | 738,019 | 1,470 / 312 / 315 | 18 Jul – 18 Aug |
| Nuke | 2,090 | 44,797 | 767,221 | 1,463 / 313 / 314 | 15 Jul – 18 Aug |
| Anubis | 1,120 | 24,315 | 435,812 | 784 / 168 / 168 | 25 Jul – 18 Aug |
| Overpass | 1,031 | 22,313 | 418,667 | 722 / 154 / 155 | 28 May – 3 Jul |
| Total | 12,742 | 273,053 | 4,768,984 |  |  |

A state is not an independent observation. Every state of a round shares that round's outcome, so the number of independent outcomes behind a model is its number of training rounds, between about 15,600 (Overpass) and 38,700 (Dust2) at full scale, and a fifth of that at the smallest scale.

### 3.2 State representations

The released aggregate representation has 28 features: alive count and total health per side, elapsed time, bomb status, plant site and time since the plant, freeze-end equipment value and buy class per side, a pistol-round indicator, each side's minimum and mean distance to each bombsite centre, the number of each side's players on a bombsite, and positional spread. Bombsite centres are estimated only from training-period recordings.

The distances to the bombsite centres are measured in x and y only. On most maps that is adequate, because the two bombsites are far apart horizontally. On Nuke they are stacked, so their centres are only 393 units apart in x and y, against 1,539 to 2,885 units on the other six maps (Table B4), and a player's horizontal distance to one site says almost nothing about which site the player is near. The 28 features contain each side's spread in height but not its height. This version therefore adds six height summaries to the aggregate representation: each side's mean, minimum and maximum height of living players. They are computed from the released token columns, so the state tables do not change. All aggregate models in this version use the resulting 34 features.

The individual-player representation adds ten token slots, five per side. Each token records side, x/y/z position, sine and cosine of view yaw, health, an alive flag, and horizontal velocity (a trailing difference over the previous observation). Dead players' kinematics are zero, and no player identifiers are included. Slots are filled with living players first, so every living player is represented. The set models are permutation-invariant, so slot order carries no information.

### 3.3 Live states only

A round is decided at a specific moment, but recordings continue for several seconds afterwards. Including those seconds would reward models for recognising finished rounds. CS2RB therefore excludes a state when the state itself shows that the round is over:

- no CT player is alive,
- no T player is alive and no bomb is planted,
- the bomb was planted at least 40 s ago,
- at least 115 s have elapsed without a plant.

It also excludes states with more than five living entities on one side (usually a coach present in the first frames), and whole rounds whose freeze end was not observed. Every rule uses only information available at that state's own tick. Together the rules remove 328,264 states (6.4%) and no whole match.

We validated the rules against exact events. From 48 surviving raw recordings, we re-parsed the freeze-end, plant and decisive-resolution ticks of 962 rounds. Of the 16,747 live states in those rounds, the rules keep 16,730. A further 1,309 exported states fell after the decision, and the rules remove 91% of them. The remaining 121 are 0.72% of kept states, and 120 of them fall in the seconds after a bomb defusal (median 2.9 s), which the state features cannot show. The plant indicator never turned on before an actual plant, though it was on in one kept post-resolution state from a round without a plant, and it lagged by under a second in 61 states.

These recordings are a convenience sample drawn mostly from the training and validation periods. We therefore also checked the plant indicator against database plant timestamps for 18,608 later rounds. One round had the flag on early, up to 29 s early in 6 states, because 31 s of frames had been removed during its freeze time. A further 2,596 of 369,411 checked states (0.70%) fell after the stored plant timestamp without the flag. Of these, 1,880 are single states just after the plant, 1,879 of them within one second, which is consistent with the lag seen in the re-parsed recordings.

The remaining 716 states belong to 128 rounds (0.69% of those checked) in which the flag never turns on. The flag is set from the plant time counted in seconds from the freeze end, and in these rounds that time is missing from the database. In 121 of them (606 states) the stored freeze-end timestamp is absent. All 121 are the first round of a map, and every state after the plant carries the bomb features of an unplanted round. In the 22 that ended with an explosion, the recording ends a median 44.3 s after the stored plant timestamp, as it does in rounds whose flag is correct (44.4 s), which indicates that the plant was real and the flag is missing. In the other seven rounds (110 states) the stored plant timestamp is earlier than the stored freeze end, so the two are inconsistent and do not show when the plant happened. A missing plant time accounts for every checked round in which the flag is absent from more than one state after the plant.

Across the corpus, 635 of the 81,660 rounds that ended by explosion or defusal (0.78%) have no state with the flag on, a count that includes rounds whose plant came too late for any sampled state to follow it and that the dataset card lists as a known limitation. These rounds are concentrated in the first round of a map, at 385 of 3,266 (11.79%) against 250 of 78,394 (0.32%) in later rounds, and the holdout shows the same pattern (109 of 871, or 12.51%, against 71 of 19,844, or 0.36%). The stored timestamps begin on 21 July 2026, so the missing plant time is confirmed only for the checked rounds. The pattern in the rest of the corpus and in the holdout is consistent with the same cause but does not prove it. Section 5.7 tests whether the residual post-defusal states and these rounds affect the conclusions. All audit inputs are released.

## 4 Experimental design

### 4.1 Task, metric and partitions

For a state *x* in a round with outcome *y* (1 if CT wins), the target is P(*y* = 1 | *x*). Log loss is the primary metric, with probabilities clipped to [10⁻⁶, 1 − 10⁻⁶] and natural logarithms. Losses average over states, so rounds with more states carry more weight, and a round-weighted version is reported as a sensitivity.

Each map has its own model. Within a map, matches are ordered by date. The 70th and 85th percentiles of match timestamps divide training, validation and test. All states of a match stay in one partition, and every test match is later than every training and validation match (Appendix A). The partition roles were frozen before any v1.0 model was fitted and are unchanged.

### 4.2 Models

The two aggregate models are XGBoost and a two-layer multilayer perceptron (MLP), each on the 34 aggregate features. Both are tuned on validation log loss, separately for every map and every training scale, with one seed. For XGBoost the search covers maximum depth 2, 3, 4, 5 and 7 crossed with learning rates 0.03 and 0.1, followed by a larger minimum child weight at the best pair. For the MLP it covers hidden layers of 64, 128 and 256 units crossed with two L2 penalties. The chosen configuration is then refitted with four seeds. Appendix C gives all settings and Table B2 the chosen configurations.

The two individual-player models are Deep Sets, which pools player embeddings by mean and maximum, and a Set Transformer with two self-attention blocks followed by mean pooling. Both combine the pooled player representation with the 28 released aggregates before the output layers. They are the version 1.0 models, used through their archived predictions. They were not tuned in version 1.0 and are not tuned here, so the comparison in this version is between tuned aggregate models and set models at their original settings.

Every model stops on the chronological validation partition: XGBoost after 50 boosting rounds without improvement, the MLP after five epochs without improvement and the set models after three. Neural models are capped at 40 epochs. Standardisation uses training rows only.

### 4.3 Training scales, seeds and selection

Training matches are ordered by date and match ID, permuted once with seed 42, and the first 20%, 50% and 100% form nested training subsets. Validation and test states are the same at every scale, and every model sees the same subsets. Each model is fitted with four optimisation seeds (7, 123, 2024, 31337) at every map and scale. The benchmark score is the mean of the four individual-fit test losses.

We report every architecture and all four fixed aggregate/set pairs. For a single summary per cell, a *selected* pair takes the aggregate model and the set model with the lower mean validation loss. Test data never select or tune a model. The selected set model in each cell is the one version 1.0 selected.

### 4.4 Uncertainty

The *gap* is the set model's loss minus the aggregate model's loss, so negative values favour the set model. Its change with scale is the gap at 100% minus the gap at 20%. For each state we average the loss difference over the four seeds. Two sources of uncertainty are then combined. The first is test-match sampling: we resample whole test matches 10,000 times, with a match that appears on several maps resampled as one unit, and take the standard deviation of the resampled estimates. The second is variation between training runs: we compute the estimate separately for each of the four seeds and take the standard deviation of those four values divided by two. The two standard errors are combined in quadrature. The reported 95% interval is the estimate plus or minus a *t* quantile times the combined standard error, with Welch-Satterthwaite degrees of freedom that treat the bootstrap component as known and the seed component as having three degrees of freedom.

Version 1.0 reported the first source only. For the selected pair the two sources are of similar size, and the intervals of this version are between 1.3 and 1.6 times as wide as intervals computed from test-match resampling alone. The seed component rests on four runs, so it is itself imprecise, which the *t* quantile reflects. Pairing seeds by index across independent model families and maps is an arbitrary convention that leaves the point estimate unchanged and is unbiased in expectation, though a three-degree-of-freedom seed standard error can vary with the pairing. As a check that was added after the holdout results were known (Section 4.5), computing the seed variance from the separate per-map, per-family four-seed variances (invariant to seed ordering) gives −0.98 [−1.75, −0.21] on the test period and −0.61 [−1.19, −0.03] on the later holdout, leaving the headline conclusions unchanged. The intervals still describe one corpus and one nested ordering of training matches, and there is no adjustment for multiple comparisons.

### 4.5 How this version was produced

Version 1.0 fixed its protocol before its corpus was built, reported a test-period result and confirmed it on a later holdout. This version departs from that protocol, and the departures were chosen after the version 1.0 test results were known. A review on 28 November 2026 examined those results, identified the height-blind distance features from the map geometry, and tried three changes on the test period: height summaries, per-player health summaries, and XGBoost tuned at the 20% scale. The height summaries and the tuning lowered the aggregate models' test loss and were adopted. The health summaries raised validation loss and were dropped.

The test-period results in this version are therefore not a clean estimate, because the changes to the aggregate models were selected with knowledge of them. The later holdout is the confirmatory evaluation. A protocol note fixing the features, the tuning grids, the selection rule, the interval method and four holdout checks was written on 29 November 2026, before any model of this version was scored on the holdout, and is included in the repository (`benchmark/v1_1/PROTOCOL_v1.1.md`). The holdout is not untouched in every sense, because version 1.0 reported its own models' holdout losses and those were known. No feature, setting or model of this version was evaluated on it before the protocol was fixed. Two departures from a strictly blind procedure should be recorded. While the scoring code was being tested, after the protocol was fixed, the mean holdout losses of the tuned XGBoost and the tuned MLP on Nuke at 20% were printed. No comparison with a set model was computed from them and no decision followed. In addition, two descriptive analyses that the protocol note does not mention were added before the holdout comparisons were computed, namely the seed ensembles of every family (Tables 9 and B10) and the same-architecture check without Nuke (Section 5.4). Neither is one of the four checks. Three additions were made on 21 December 2026, after the holdout results were known, and should be read as descriptive. The plant-flag check among them was refined on 22 December 2026, when its rounds were reclassified by whether a plant time is stored. The additions are the seed-variance check of Section 4.4, the removal of rounds without a plant flag in Section 5.7, and the remarks on unmasked dead player tokens in Sections 5.5 and 7, which rest on a reading of the model code rather than on a new analysis. None of them changes a reported estimate or interval.

The aggregate models of this version were fitted on Linux with Python 3.13, XGBoost 3.1.2 and scikit-learn 1.9.1, one thread per fit, rather than on the Windows machine used for version 1.0. To keep the two versions comparable, the version 1.0 aggregate models were refitted in the same environment. Scored with the version 1.0 selection, those refits give pooled selected gaps of −2.35, −2.30 and −1.75 × 10⁻³ at the three scales, against the published −2.33, −2.25 and −1.74. Rows labelled "v1.0 aggregate models" in this paper are these refits.

## 5 Results

### 5.1 The full-scale advantage against corrected aggregate models

Table 2 gives the full-scale test loss of every model, and Table 3 and Figure 1 follow the selected gap from the version 1.0 aggregate models to those of this version. Against the version 1.0 aggregate models, the selected set model's advantage at full scale is 1.75 (0.84 to 2.67) × 10⁻³. Giving the same aggregate models the six height summaries reduces it to 1.31 (0.53 to 2.09). Tuning as well reduces it to 0.98 (0.11 to 1.86), which is 57% of the published 1.74.

The interval for the corrected advantage excludes zero, although not by a wide margin. An interval computed as in version 1.0, from test-match resampling alone, would have been 0.30 to 1.69, and the wider interval reported here adds the variation between training runs. It should be noted that the advantage is not spread evenly over maps, as without Nuke the selected gap on the remaining six maps is −0.87 [−1.92, +0.17], whose interval includes zero. As such, the corrected test-period result supports a small full-scale advantage for the set models when the seven maps are pooled, and it does not establish that advantage on the six maps other than Nuke.

The two changes act on different parts of the comparison (Table B3). The height summaries lower XGBoost's full-scale loss by 0.52 × 10⁻³ pooled, with 77% of that coming from Nuke, and tuning lowers it by a further 0.60. For the MLP the corresponding changes are −0.30 [−0.69, +0.09] and 0.00 [−0.38, +0.38], so the MLP gains little from either correction at full scale. Taken together, the selected aggregate model of this version has a full-scale test loss 0.77 × 10⁻³ lower than its version 1.0 counterpart (−1.19 to −0.34).

**Table 2. Full-scale test log loss** (mean of four seeds ± seed SD). The aggregate models use the 34 features and the tuned configurations of this version. An asterisk marks the model each track selects on validation loss.

| Map | XGBoost | MLP | Deep Sets | Set Transformer |
|---|---:|---:|---:|---:|
| Dust2 | 0.4505 ± 0.0002* | 0.4520 ± 0.0008 | 0.4504 ± 0.0005 | 0.4505 ± 0.0005* |
| Mirage | 0.4483 ± 0.0002* | 0.4500 ± 0.0005 | 0.4489 ± 0.0004 | 0.4486 ± 0.0005* |
| Inferno | 0.4594 ± 0.0002* | 0.4610 ± 0.0018 | 0.4585 ± 0.0006 | 0.4591 ± 0.0010* |
| Ancient | 0.4469 ± 0.0002* | 0.4478 ± 0.0014 | 0.4462 ± 0.0013 | 0.4452 ± 0.0006* |
| Nuke | 0.4486 ± 0.0002* | 0.4499 ± 0.0007 | 0.4484 ± 0.0009 | 0.4470 ± 0.0009* |
| Anubis | 0.4491 ± 0.0002* | 0.4471 ± 0.0006 | 0.4459 ± 0.0020* | 0.4458 ± 0.0014 |
| Overpass | 0.4501 ± 0.0001 | 0.4504 ± 0.0012* | 0.4486 ± 0.0007 | 0.4481 ± 0.0005* |

**Table 3. From the version 1.0 comparison to this one.** Selected set model minus aggregate model at 100% of training matches, test log loss × 10⁻³ (95% interval including seed variation), seven maps pooled.

| Aggregate model in the comparison | Gap at 100%, seven maps |
|---|---:|
| v1.0 selected aggregate model (28 features, published settings) | −1.75 [−2.67, −0.84] |
| Same model families with the height features | −1.31 [−2.09, −0.53] |
| v1.1 selected aggregate model (height features, tuned) | −0.98 [−1.86, −0.11] |

![Figure 1](figures_v1.1/figure1_steps.png)

**Figure 1. The full-scale gap as the aggregate models are corrected**, seven maps pooled and on Nuke. Points are four-seed means and bars are 95% intervals including seed variation. Left of zero favours the set model.

### 5.2 How the gap changes with training data

Table 4 and Figure 2 give the gaps at the three training scales. The selected gap is −1.44 [−2.39, −0.48] at 20%, −0.91 [−1.92, +0.11] at 50% and −0.98 [−1.86, −0.11] at 100%, giving a change of +0.45 [−0.82, +1.72] between the smallest and the largest scale. Thus the selected advantage does not change detectably with the amount of training data, which is the conclusion version 1.0 reached at a higher level of advantage, although an interval of this width could not exclude a change in either direction as large as the advantage itself. It should be noted that the selected aggregate model is not the same family at every scale, being the MLP on five of the seven maps at 20% and XGBoost on six at 100%, so the selected trajectory mixes two families that behave differently as data grow.

Version 1.0 reported that the set models' advantage over XGBoost narrowed by about 3.3 × 10⁻³ between 20% and 100% of the training matches, and attributed that to gradient boosting gaining most from additional data. Most of that narrowing was an effect of the fixed configuration. At 20% the search chooses a maximum depth of 3 on every map, against the depth of 7 used throughout version 1.0. Tuning lowers XGBoost's test loss at 20% by 2.82 × 10⁻³ pooled (−3.38 to −2.26), far more than at full scale. With XGBoost tuned at each scale, the Deep Sets gap moves from −1.93 at 20% to −0.61 at 100% and the Set Transformer gap from −2.37 to −0.97, changes of +1.32 [+0.34, +2.29] and +1.40 [+0.43, +2.37]. A narrowing therefore remains against XGBoost, at well under half of its published size, and at full scale the Deep Sets gap against the tuned XGBoost, −0.61 [−1.42, +0.20], has an interval that includes zero.

Against the tuned MLP there is no such narrowing. The Deep Sets gap is −1.77, −1.21 and −1.62 at the three scales and the Set Transformer gap −2.21, −1.97 and −1.98, with changes of +0.15 [−1.44, +1.74] and +0.23 [−1.12, +1.58], and each of these six gaps has an interval that excludes zero (Table 4). The MLP gains little from tuning or from the height summaries at any scale (Table B3), so its comparison with the set models remains close to the one that version 1.0 reported. The two aggregate families therefore behave differently, XGBoost closing on the set models as data grow while the MLP stays at a roughly constant distance, and at full scale the tuned XGBoost has the lower test loss of the two by 1.01 × 10⁻³ (−1.73 to −0.29), whereas at 20% the two cannot be separated (+0.15 [−1.42, +1.73]).

**Table 4. Set model minus aggregate model at each training scale**, test log loss × 10⁻³ (95% interval including seed variation), seven maps pooled. Negative gaps favour the set model, and a positive change means the set model's advantage narrowed. The last row uses the version 1.0 aggregate models.

| Pair | Gap at 20% | Gap at 50% | Gap at 100% | Change, 20% → 100% |
|---|---:|---:|---:|---:|
| **Selected set model − selected aggregate model** | −1.44 [−2.39, −0.48] | −0.91 [−1.92, +0.11] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
| Deep Sets − XGBoost | −1.93 [−3.10, −0.75] | −0.53 [−1.42, +0.36] | −0.61 [−1.42, +0.20] | +1.32 [+0.34, +2.29] |
| Deep Sets − MLP | −1.77 [−2.98, −0.56] | −1.21 [−1.78, −0.65] | −1.62 [−2.21, −1.04] | +0.15 [−1.44, +1.74] |
| Set Transformer − XGBoost | −2.37 [−3.54, −1.20] | −1.28 [−2.25, −0.31] | −0.97 [−1.73, −0.20] | +1.40 [+0.43, +2.37] |
| Set Transformer − MLP | −2.21 [−3.18, −1.24] | −1.97 [−3.12, −0.82] | −1.98 [−2.52, −1.44] | +0.23 [−1.12, +1.58] |
| *v1.0 aggregate models, for reference* | −2.35 [−3.25, −1.44] | −2.30 [−3.37, −1.22] | −1.75 [−2.67, −0.84] | +0.59 [−0.83, +2.01] |

![Figure 2](figures_v1.1/figure2_scaling.png)

**Figure 2. Set-model minus aggregate-model test log loss (× 10⁻³) against the share of training matches**, seven maps pooled. Points are means over four seeds and bars are 95% intervals including seed variation. Below zero favours the set model. Points are offset horizontally for legibility.

### 5.3 Maps

The version 1.0 gap was not spread evenly over maps. Nuke holds 16% of the test states and supplied 43% of the pooled full-scale gap. On Nuke the height summaries lower XGBoost's full-scale test loss by 2.48 × 10⁻³ (−3.23 to −1.72) and the MLP's by 1.98. On the other six maps no effect of the height summaries is distinguishable from zero. The largest is on Overpass, the map with the next closest bombsite centres (−0.88 [−1.94, +0.18] for XGBoost), and on the remaining five maps the effect on XGBoost is within 0.37 × 10⁻³ of zero (Table B4). The selected gap on Nuke falls from −4.63 [−6.59, −2.67] against the version 1.0 aggregate models to −1.56 [−3.29, +0.18] in this version.

Table B5 gives the selected gap on every map. At full scale its interval excludes zero on two of the seven maps (Ancient and Overpass), and on Dust2, Mirage and Inferno, which together hold 51% of the test states, the estimates are within 0.32 × 10⁻³ of zero. No map shows a change with scale whose interval excludes zero. However, the map-level intervals are wide, with half-widths between 1.6 and 3.5 × 10⁻³ at full scale, so these results cannot separate maps on which the individual-player description helps from maps on which it does not. The pooled figure is therefore best read as an average over maps that may differ.

### 5.4 What the remaining advantage is

Version 1.0 refitted both set models with every player's position, view direction and velocity set to zero, keeping side, health and the alive flag. Those fits allow the remaining advantage to be divided (Table 5). At full scale the full set models are better than their no-space versions by 0.89 and 0.85 × 10⁻³, and at 20% of the training matches removing player space makes no difference (+0.09 and −0.07).

At full scale the set models without player space are level with the selected aggregate model, the differences being +0.25 [−0.50, +1.00] for Deep Sets and −0.14 [−0.93, +0.65] for the Set Transformer. Thus the full-scale advantage of 0.98 × 10⁻³ is about the size of what the set models gain from player space, and a set model that cannot see where players are does no better than aggregate models that summarise where they are. Nuke supplies 56% of that gain for Deep Sets and 74% for the Set Transformer, which is consistent with the set models reading each player's level from the player tokens, since their own aggregate inputs are the 28 released features without the height summaries. On the other six maps player space is worth 0.47 × 10⁻³ (−0.90 to −0.04) to Deep Sets and 0.27 (−0.84 to +0.30) to the Set Transformer.

At 20% of the training matches the pattern differs. The set models gain nothing from player space, yet without it they remain ahead of the selected aggregate model, by 1.07 (−0.04 to 2.18) × 10⁻³ for Deep Sets, an interval that just reaches zero, and by 1.35 (0.42 to 2.28) for the Set Transformer. The advantage at the smallest scale therefore does not come from player positions. Version 1.0 attributed the corresponding gap to the set architecture together with per-player health and alive status. Per-player health summaries did not lower the aggregate models' loss when the review added them at full scale, and they were not tried at the smallest scale, so the present results do not identify the source of the small-scale advantage. It may reflect how the two kinds of model fit when data are scarce rather than information that only one of them receives.

**Table 5. Player space at a fixed architecture**, seven maps pooled, test log loss difference × 10⁻³ (95% interval including seed variation). "Without player space" is the same architecture with every player token's position, view direction and velocity set to zero.

| Comparison | 20% | 100% |
|---|---:|---:|
| Deep Sets − Deep Sets without player space | +0.09 [−0.27, +0.46] | −0.89 [−1.25, −0.52] |
| Set Transformer − Set Transformer without player space | −0.07 [−0.73, +0.59] | −0.85 [−1.24, −0.47] |
| Deep Sets without player space − selected aggregate model | −1.07 [−2.18, +0.04] | +0.25 [−0.50, +1.00] |
| Set Transformer without player space − selected aggregate model | −1.35 [−2.28, −0.42] | −0.14 [−0.93, +0.65] |
| Deep Sets without player space − v1.0 MLP | −1.98 [−2.96, −1.00] | −1.04 [−1.62, −0.46] |
| Set Transformer without player space − v1.0 MLP | −2.26 [−3.01, −1.50] | −1.43 [−2.09, −0.77] |

### 5.5 Where the remaining advantage sits

We split the full-scale test states of the selected pair by game situation, using the slices of version 1.0 (Figure 3, Table B6). The slices overlap, describe one test period and are not causal. Most slice intervals are wide relative to the overall gap of −0.98 × 10⁻³, so this section describes a pattern rather than establishing one.

Version 1.0 concluded that the advantage concentrates before the bomb plant. In this version the pre-plant gap is −1.24 [−2.22, −0.27] and the post-plant gap +0.29 [−0.91, +1.50], a difference of −1.54 [−2.92, −0.15]. However, that difference rests on a small group of states. In the 4,407 states with a single player alive, which are 0.6% of the test states and all of which follow a plant, the set model is worse by 19.18 × 10⁻³ (+10.20 to +28.17), a pattern consistent with the version 1.0 set architectures pooling and attending over all ten player slots without masking dead tokens (Appendix C), so nine of ten tokens are dead slots when one player remains, though these results do not establish that cause. With those states set aside the post-plant gap is −0.43 [−1.64, +0.78], and its difference from the pre-plant gap, −0.81 [−2.22, +0.59], is not distinguishable from zero. As such, the corrected results do not support the conclusion that the advantage concentrates before the plant.

The advantage is largest in the slices where the attacking side is ahead, being −2.68 [−3.65, −1.71] when T has at least two more players alive and −4.02 [−6.48, −1.56] when T's freeze-end equipment is worth at least 10,000 more, and in the middle of the round, between 45 and 90 s after freeze end (−1.89 [−3.22, −0.56] and −1.82 [−2.95, −0.69]) or with six or seven players left alive (−2.25 [−3.43, −1.07]). In the first 15 s the gap is +0.11 [−0.69, +0.90], which is what would be expected if the additional content of the player tokens is where players are, as positions at the start of a round differ little between rounds. These slices were defined for version 1.0 rather than for this comparison, and several of them overlap, so the pattern is better treated as a hypothesis for a later test than as a finding.

![Figure 3](figures_v1.1/figure3_breakdown.png)

**Figure 3. Full-scale gap by game situation** (selected pair, seven maps pooled, slice share of test states in brackets). The grey line is the overall gap. Slices overlap and describe one test period. The slice with one player alive lies beyond the axis and is given as text.

### 5.6 Confirmation on later matches

The holdout contains every recording on six of the maps from matches played between 19 August and 25 September 2026, after the corpus ends. Overpass has none. That is 1,536 matches, 3,182 recordings and 1,192,077 live states, built by the same code as the corpus. Each aggregate model of this version wrote its holdout predictions when it was fitted, and the set models' holdout predictions are those archived with version 1.0. The comparisons in this section were computed once, after the test-period analysis and its text were complete. The protocol note named four checks, and Table 6 gives their outcomes.

All three checks that carried a rule were met (Table 6). The selected gap at full scale on the six holdout maps is −0.61 [−1.18, −0.03], so the corrected advantage is confirmed on later matches, although its interval comes within 0.03 × 10⁻³ of zero and the estimate is smaller than the −0.86 that the same six maps gave on the original test period. The height summaries lower the loss of XGBoost at its published settings on Nuke by 2.70 × 10⁻³ (−3.35 to −2.04), and tuning lowers the loss of XGBoost at 20% by 2.47 (−2.96 to −1.99), so both corrections to the aggregate models carry over to matches that played no part in choosing them. With the version 1.0 aggregate models the same holdout gives a full-scale gap of −1.71 [−2.34, −1.09], close to the −1.73 that version 1.0 published for it, so the reduction of the advantage is reproduced as well, the selected aggregate model of this version having a holdout loss 1.11 × 10⁻³ lower than its predecessor (−1.45 to −0.77).

The scaling results on the holdout resemble those of the test period (Table 7, Figure 4). The selected gap is −1.43 [−2.08, −0.78] at 20% and its change to full scale is +0.82 [−0.01, +1.66], an interval whose lower end sits at zero, so the holdout gives a somewhat stronger indication than the test period that the selected advantage narrows with data, without establishing it. Against the tuned XGBoost the narrowing is again present for both set models (+1.39 [+0.59, +2.18] and +1.26 [+0.01, +2.51]), and against the tuned MLP it is again absent (+0.03 [−1.06, +1.12] and −0.10 [−1.12, +0.92]). At full scale the Deep Sets gap against the tuned XGBoost is −0.26 [−0.83, +0.32] and the Set Transformer gap −0.56 [−1.11, −0.02]. By map, the full-scale interval excludes zero on Ancient only (Table B8), and on Nuke the selected gap is −1.10 [−2.71, +0.50], against −4.38 [−6.00, −2.76] with the version 1.0 aggregate models. Thus the holdout supports the corrected result in each respect that was fixed in advance, while placing the full-scale advantage nearer to zero than the test period did.

**Table 6. Holdout checks fixed in the protocol note**, six maps, test log loss difference × 10⁻³ (95% interval including seed variation).

| Check | Holdout result | Rule | Outcome |
|---|---:|---|---|
| C1. Selected gap at 100%, six maps | −0.61 [−1.18, −0.03] | Interval below zero | Confirmed |
| C2a. Selected gap at 20% | −1.43 [−2.08, −0.78] | Reported | |
| C2b. Change in the selected gap, 20% → 100% | +0.82 [−0.01, +1.66] | Reported | |
| C3. Nuke, XGBoost at published settings: height features minus none, 100% | −2.70 [−3.35, −2.04] | Interval below zero | Confirmed |
| C4. XGBoost with height features at 20%: tuned minus published settings | −2.47 [−2.96, −1.99] | Interval below zero | Confirmed |

**Table 7. Out-of-time holdout** (matches played 19 August to 25 September 2026, six maps pooled), set model minus aggregate model, test log loss × 10⁻³ (95% interval including seed variation), beside the same six maps' original test period.

| Pair | Gap at 20% | Gap at 100% | Change, 20% → 100% |
|---|---:|---:|---:|
| **Selected pair, holdout** | −1.43 [−2.08, −0.78] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |
| Selected pair, original test period (same six maps) | −1.53 [−2.45, −0.60] | −0.86 [−1.74, +0.02] | +0.67 [−0.64, +1.98] |
| Deep Sets − XGBoost, holdout | −1.64 [−2.63, −0.66] | −0.26 [−0.83, +0.32] | +1.39 [+0.59, +2.18] |
| Deep Sets − MLP, holdout | −1.38 [−2.16, −0.61] | −1.35 [−1.95, −0.75] | +0.03 [−1.06, +1.12] |
| Set Transformer − XGBoost, holdout | −1.82 [−3.14, −0.50] | −0.56 [−1.11, −0.02] | +1.26 [+0.01, +2.51] |
| Set Transformer − MLP, holdout | −1.56 [−2.67, −0.44] | −1.66 [−1.99, −1.33] | −0.10 [−1.12, +0.92] |
| *Selected pair with v1.0 aggregate models, holdout* | −1.82 [−2.83, −0.82] | −1.71 [−2.34, −1.09] | +0.11 [−1.14, +1.36] |

![Figure 4](figures_v1.1/figure4_holdout.png)

**Figure 4. The selected gap on the original test period and on the later holdout** (six maps pooled), by share of training matches. Points are four-seed means and bars are 95% intervals including seed variation.

### 5.7 Sensitivity checks

Two checks from version 1.0 were repeated for the selected pair (Table B9). Weighting every round equally instead of every state gives a full-scale gap of −1.08 [−1.86, −0.30] × 10⁻³ and a change of +0.95 [−0.18, +2.07]. Removing every state within 10 s of its round's last exported frame, which uses the round's end and is therefore a sensitivity check rather than a benchmark rule, removes 11.4% of test states including nearly all residual post-defusal states, and gives −1.22 [−2.17, −0.26] and +0.26 [−1.12, +1.64]. Both checks leave the full-scale advantage with an interval that excludes zero and the change with an interval that includes it.

A third check was added after the holdout results were known (Section 4.5). It removes every round that ended by explosion or defusal without any state carrying the plant flag (Section 3.3), which is 0.23% of test states and 0.21% of holdout states. As with the previous check, the removal uses the round's ending, so it is a sensitivity check rather than a benchmark rule. The full-scale gap is then −0.97 [−1.84, −0.10] on the test period (Table B9) and −0.60 [−1.19, −0.02] on the holdout, against −0.98 [−1.86, −0.11] and −0.61 [−1.18, −0.03] with those rounds included. Removing in addition the 76 test-period rounds that only the stored timestamps identify, because their plant time is missing and they have states after the stored plant timestamp, gives −0.98 [−1.84, −0.13]. None of these removals moves a full-scale estimate by more than 0.02 × 10⁻³, and every full-scale interval still excludes zero.

## 6 Practical size of the difference

For round review, one forecast per state is more useful than four. At full scale we average the four seed models of the selected aggregate family and of the selected set family on each map (Table 8). Averaging seeds lowers test loss for both. It lowers the set models' loss by more, 1.50 × 10⁻³ pooled against 0.32 for the selected aggregate models, because the four fits of a neural network differ from one another more than the four fits of a boosted-tree model do. The pooled test loss of the selected set-model ensembles is 0.4478 against 0.4500 for the selected aggregate ensembles, a difference of 2.17 × 10⁻³ (1.48 to 2.86, from test-match resampling), which is larger than the difference between single fits.

However, the selected aggregate family is XGBoost on six of the seven maps, and XGBoost is the family that gains least from averaging. Table 9 therefore gives the seed ensembles of every family. The MLP ensemble has a lower test loss than the XGBoost ensemble, reversing their order as single fits, and an ensemble of the four XGBoost and the four MLP fits has a test loss of 0.4483, which is 0.51 (0.07 to 0.95) × 10⁻³ behind the Set Transformer ensemble and level with the Deep Sets ensemble (−0.09 [−0.53, +0.34]). It should be noted that the mixed ensemble was not selected on validation data, as validation predictions were not kept for the refitted aggregate models, so it is reported as a description of the test period rather than as a benchmark result. It indicates that an analyst who is willing to average models can recover most of the set models' advantage without an individual-player representation. On the holdout the same mixed ensemble is level with the Set Transformer ensemble (−0.18 [−0.50, +0.15], Table B10).

In absolute terms the difference is small on every measure. The advantage of the selected set model as a single fit is about 0.2% of the log loss. The pooled AUC of the two selected ensembles is 0.8601 and 0.8589, and their accuracy at a threshold of one half is 75.9% and 75.8%. Their forecasts differ by 2.8 percentage points on average and by ten points or more in 3.4% of states (Table B7). In those states the set-model ensemble has the lower log loss, by 14.6 × 10⁻³ (5.7 to 23.6), although it is the closer of the two to the outcome in only 48.9% of them (47.6 to 50.2%). An analyst reviewing rounds would therefore see the two models agree in almost every state, and where they disagree the set model is not the closer one more often than chance.

Figure 5 shows two held-out Dust2 rounds, the same two that version 1.0 chose by a fixed rule rather than for their forecasts. The two ensembles move together, and both respond to the plant and to changes in the number of players alive. A timeline like this lets an analyst find the moments where the forecast moved and inspect the state at those moments. A change in forecast is a model's assessment of the state, not a measure of any player's contribution.

**Table 8. Full-scale four-seed ensembles** of each track's selected model: test log loss, mean individual-fit log loss, Brier score, 10-bin expected calibration error (ECE) and AUC.

| Map | Model | Ensemble LL | Individual LL | Brier | ECE | AUC |
|---|---|---:|---:|---:|---:|---:|
| Dust2 | XGBoost | 0.4504 | 0.4505 | 0.1525 | 0.0072 | 0.858 |
|  | Set Transformer | 0.4491 | 0.4505 | 0.1521 | 0.0066 | 0.859 |
| Mirage | XGBoost | 0.4482 | 0.4483 | 0.1513 | 0.0050 | 0.860 |
|  | Set Transformer | 0.4472 | 0.4486 | 0.1509 | 0.0072 | 0.861 |
| Inferno | XGBoost | 0.4593 | 0.4594 | 0.1564 | 0.0093 | 0.849 |
|  | Set Transformer | 0.4575 | 0.4591 | 0.1559 | 0.0164 | 0.851 |
| Ancient | XGBoost | 0.4468 | 0.4469 | 0.1505 | 0.0094 | 0.863 |
|  | Set Transformer | 0.4438 | 0.4452 | 0.1496 | 0.0080 | 0.864 |
| Nuke | XGBoost | 0.4483 | 0.4486 | 0.1515 | 0.0131 | 0.860 |
|  | Set Transformer | 0.4455 | 0.4470 | 0.1505 | 0.0065 | 0.862 |
| Anubis | XGBoost | 0.4490 | 0.4491 | 0.1524 | 0.0090 | 0.857 |
|  | Deep Sets | 0.4441 | 0.4459 | 0.1505 | 0.0081 | 0.861 |
| Overpass | MLP | 0.4483 | 0.4504 | 0.1510 | 0.0144 | 0.858 |
|  | Set Transformer | 0.4466 | 0.4481 | 0.1505 | 0.0156 | 0.859 |

**Table 9. Full-scale seed ensembles of every model family**, seven maps pooled: test log loss, and differences between ensembles × 10⁻³ (95% interval from test-match resampling). The mixed ensembles average the four fits of each of two families.

| Ensemble | Fits averaged | Log loss | Minus XGBoost ensemble | Minus MLP ensemble | Minus XGBoost + MLP ensemble |
|---|---:|---:|---:|---:|---:|
| XGBoost | 4 | 0.4502 |  |  |  |
| MLP | 4 | 0.4491 | −1.01 [−1.70, −0.31] |  |  |
| XGBoost + MLP | 8 | 0.4483 |  |  |  |
| Deep Sets | 4 | 0.4482 | −1.91 [−2.62, −1.19] | −0.90 [−1.25, −0.56] | −0.09 [−0.53, +0.34] |
| Set Transformer | 4 | 0.4478 | −2.32 [−3.04, −1.60] | −1.32 [−1.66, −0.97] | −0.51 [−0.95, −0.07] |
| Deep Sets + Set Transformer | 8 | 0.4477 |  |  | −0.63 [−1.05, −0.22] |

![Figure 5](figures_v1.1/figure5_timelines.png)

**Figure 5. Two held-out Dust2 rounds** (one with a plant, one without), with the full-scale four-seed ensembles of each track's selected model. Labels show players alive (CT v T), and the grey line marks the first state after the plant.

## 7 Discussion and limitations

Against aggregate models that see player height and are tuned at each training scale, the individual-player models of CS2RB hold a full-scale advantage of about 1.0 × 10⁻³ in test log loss, which is 57% of the advantage that version 1.0 reported and about 0.2% of the loss. On later matches the advantage is 0.61 (0.03 to 1.18) × 10⁻³, so on both periods its interval excludes zero by a small margin only. The advantage does not change detectably with the amount of training data when each track's selected model is compared, although the later matches give some indication of a narrowing, and against XGBoost alone it narrows on both periods. At full scale it is about the size of what the set models gain from player positions, and much of that gain arises on the one map where position includes a level that the version 1.0 aggregate features could not see. At the smallest scale the advantage is present without player positions and its source is not identified. Thus the answer to the central question is more modest than the one version 1.0 gave. On this corpus an individual-player representation adds a small amount to a well-built aggregate model, that amount does not grow detectably over a fivefold range of training data, and its practical consequence for an analyst reviewing rounds is slight.

The comparison with version 1.0 is itself a finding about how such comparisons go wrong. Three ordinary choices, each defensible when made, produced a result that overstated the value of the player-level representation: a distance feature that happened to be blind on one map, a single configuration for a model whose best configuration depends on the amount of data, and intervals that treated the fitted models as fixed. None was visible in the pooled headline. The first appeared only when the gap was examined map by map against the map geometry, and the second only when the baseline was tuned at the smaller scale. A comparison between representations can therefore be trusted only as far as its weaker side has been given a fair configuration.

Unlike ESTA [4], where an aggregate MLP beat both set models, the set models here are ahead of the tuned MLP at every scale. The smallest training scale of CS2RB, between 144 and 363 recordings per map, is close to the size of ESTA's per-map data, so the amount of data does not explain the difference between the two studies. They differ in game, sampling rate, features and model settings, and this difference cannot be attributed to any one cause.

The benchmark uses single states at about five-second intervals. It does not include weapons, armour, utility, money after freeze end, sound or view dynamics within the interval, and aggregate models in earlier work [4, 8] had several of these. The conclusions therefore concern the value of player positions in a state description that lacks other important information, and could differ in a richer one. The set models receive more information and a different architecture than the aggregate models, so the main comparison is between complete systems, and the same-architecture check separates the two only partly.

The comparison is also uneven in the other direction from version 1.0. The aggregate models are now tuned at every scale and the set models are not. Tuned set models, or set models that mask dead player tokens rather than pooling and attending over all ten slots (Appendix C), might recover some of the advantage, so the figures in this version are better read as what small untuned set models achieve against tuned aggregate models than as an upper limit on the value of the representation. The search grids are also small. The chosen XGBoost depth lies inside its grid on every cell, but the MLP search chose its largest width on 11 of the 21 cells (Table B2), so a wider network might do better. The height summaries are simple, and a level-aware distance to each site was not tried.

The generality of the results is bounded. They come from one corpus and one nested ordering of training matches, with three training scales spanning a factor of five. Each map has its own model, so no model sees more than about 39,000 training rounds, and a model trained across maps would extend the range. The holdout extends the evaluation to five further weeks of play on six maps, but it is a short window close to the training period. Differences between maps combine layout, sample size, teams and period. The eligibility rules cannot see bomb defusals, leaving about 0.7% of states in the seconds after a defusal. The plant flag is missing from every state after the stored plant timestamp in 0.69% of the rounds that could be checked, nearly all of them the first round of a map, although removing the rounds in which this can be identified changes the full-scale gap by no more than 0.02 × 10⁻³ (Section 5.7). Finally, the changes in this version were chosen with knowledge of the test period, which is why the holdout carries the confirmatory weight, and the seed ensembles of Section 6 were examined on the test period without a validation-based selection.

## 8 Conclusion

CS2RB tests how the advantage of individual-player models over aggregate models changes as training data grow. Version 1.0 reported a persistent advantage of 1.74 × 10⁻³ in test log loss. With aggregate models that see player height and are tuned at each training scale, and with intervals that include the variation between training runs, the full-scale advantage on the test period is 0.98 (0.11 to 1.86) × 10⁻³. On 1,536 later matches it is 0.61 (0.03 to 1.18) × 10⁻³, and both corrections to the aggregate models are confirmed there. The advantage does not change detectably between 20% and 100% of the training matches, at full scale it is about the size of what the set models gain from player positions, and in practical terms it is small. The corpus, the splits, the scripts of both versions, the predictions of every version 1.0 fit and the per-fit results of this version are public, so that the comparison can be checked and extended, most usefully by tuning the set models, masking dead player tokens and training across maps.

## Data and code availability

The CS2RB v1.0 state tables, match and round metadata, frozen splits, bombsite geometry and checksums are archived at [https://doi.org/10.5281/zenodo.22970589](https://doi.org/10.5281/zenodo.22970589) under CC BY 4.0, together with the complete 336-fit version 1.0 run (per-state validation and test predictions, metrics, training traces and provenance hashes), the out-of-time holdout state tables, and the holdout, tuning and ablation runs. The repository [https://github.com/williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb) contains the construction, training and evaluation code of both versions under the MIT licence, together with the version 1.1 protocol note (`benchmark/v1_1/PROTOCOL_v1.1.md`), scripts (`benchmark/v1_1/`), search logs, per-fit records and result files (`results/v1_1/`), and paper build sources (`paper/v1_1_source/`). The per-state predictions of the 504 version 1.1 aggregate fits are not yet archived. They can be regenerated from the released state tables with `benchmark/v1_1/run_fits.sh`, although XGBoost is not bit-identical across platforms, so a rerun on another system can differ from the reported fits in the fourth decimal place of individual losses. Every number in the results sections of this paper is written from those result files by a build script.

## Acknowledgements

Generative AI tools assisted with software development, analysis and editing, including the review of version 1.0 and the reanalysis reported here. The author reviewed the work and is responsible for all analyses, results, references and text.

## References

[1] P. Xenopoulos, H. Doraiswamy and C. Silva. “Valuing Player Actions in Counter-Strike: Global Offensive.” IEEE International Conference on Big Data, 2020. [arXiv:2011.01324](https://arxiv.org/abs/2011.01324).

[2] P. Xenopoulos, B. Coelho and C. Silva. “Optimal Team Economic Decisions in Counter-Strike.” AI for Sports Analytics Workshop at IJCAI, 2021. [arXiv:2109.12990](https://arxiv.org/abs/2109.12990).

[3] P. P. Szmida and L. Toka. “Evaluating Player Actions in Professional Counter Strike using Temporal Heterogeneous Graph Neural Networks.” MIT Sloan Sports Analytics Conference, 2025. [Conference record](https://www.sloansportsconference.com/research-papers/evaluating-player-actions-in-professional-counter-strike-using-temporal-heterogeneous-graph-neural-networks).

[4] P. Xenopoulos and C. Silva. “ESTA: An Esports Trajectory and Action Dataset.” arXiv preprint, 2022. [arXiv:2209.09861](https://arxiv.org/abs/2209.09861).

[5] P. Xenopoulos and C. Silva. “Graph Neural Networks to Predict Sports Outcomes.” IEEE International Conference on Big Data, 2021. [doi:10.1109/BigData52589.2021.9671833](https://doi.org/10.1109/BigData52589.2021.9671833).

[6] M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov and A. J. Smola. “Deep Sets.” Advances in Neural Information Processing Systems, 2017. [arXiv:1703.06114](https://arxiv.org/abs/1703.06114).

[7] J. Lee, Y. Lee, J. Kim, A. Kosiorek, S. Choi and Y. W. Teh. “Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks.” International Conference on Machine Learning, 2019. [PMLR 97](https://proceedings.mlr.press/v97/lee19d.html).

[8] P. Xenopoulos, W. R. Freeman and C. Silva. “Analyzing the Differences between Professional and Amateur Esports through Win Probability.” The ACM Web Conference, 2022. [doi:10.1145/3485447.3512277](https://doi.org/10.1145/3485447.3512277).

[9] X. Xia, A. Salinas and F. Morstatter. “Precision Under Fire: Analysis and Predictive Modeling in Counter-Strike: Global Offensive.” IEEE Conference on Games, 2025. [doi:10.1109/CoG64752.2025.11114164](https://doi.org/10.1109/CoG64752.2025.11114164).

## Appendix A. Partition boundaries

**Table A1. Date range of each partition (UTC), by map.**

| Map | Train | Validation | Test |
|---|---|---|---|
| Dust2 | 2026-01-22 to 2026-05-28 | 2026-05-28 to 2026-07-17 | 2026-07-17 to 2026-08-18 |
| Mirage | 2026-01-22 to 2026-05-30 | 2026-05-30 to 2026-07-19 | 2026-07-19 to 2026-08-18 |
| Inferno | 2026-01-23 to 2026-05-29 | 2026-05-29 to 2026-07-18 | 2026-07-18 to 2026-08-18 |
| Ancient | 2026-01-22 to 2026-05-29 | 2026-05-29 to 2026-07-18 | 2026-07-18 to 2026-08-18 |
| Nuke | 2026-01-22 to 2026-05-25 | 2026-05-25 to 2026-07-15 | 2026-07-15 to 2026-08-18 |
| Anubis | 2026-01-23 to 2026-06-08 | 2026-06-10 to 2026-07-25 | 2026-07-25 to 2026-08-18 |
| Overpass | 2026-01-23 to 2026-05-01 | 2026-05-02 to 2026-05-28 | 2026-05-28 to 2026-07-03 |

## Appendix B. Complete results

**Table B1. Test log loss for every map, scale and model** (mean of four seeds ± seed SD, * = selected within its track on validation loss). Aggregate models use the 34 features and the tuned configurations of this version.

| Map | Scale | XGBoost | MLP | Deep Sets | Set Transformer |
|---|---:|---:|---:|---:|---:|
| Dust2 | 20% | 0.4573 ± 0.0001 | 0.4576 ± 0.0012* | 0.4558 ± 0.0003* | 0.4559 ± 0.0005 |
| Dust2 | 50% | 0.4532 ± 0.0001* | 0.4540 ± 0.0004 | 0.4531 ± 0.0009 | 0.4524 ± 0.0006* |
| Dust2 | 100% | 0.4505 ± 0.0002* | 0.4520 ± 0.0008 | 0.4504 ± 0.0005 | 0.4505 ± 0.0005* |
| Mirage | 20% | 0.4520 ± 0.0002* | 0.4550 ± 0.0002 | 0.4531 ± 0.0008* | 0.4530 ± 0.0006 |
| Mirage | 50% | 0.4489 ± 0.0001* | 0.4520 ± 0.0010 | 0.4513 ± 0.0007 | 0.4505 ± 0.0013* |
| Mirage | 100% | 0.4483 ± 0.0002* | 0.4500 ± 0.0005 | 0.4489 ± 0.0004 | 0.4486 ± 0.0005* |
| Inferno | 20% | 0.4645 ± 0.0006* | 0.4666 ± 0.0023 | 0.4650 ± 0.0014 | 0.4631 ± 0.0002* |
| Inferno | 50% | 0.4619 ± 0.0001* | 0.4647 ± 0.0029 | 0.4633 ± 0.0015 | 0.4607 ± 0.0016* |
| Inferno | 100% | 0.4594 ± 0.0002* | 0.4610 ± 0.0018 | 0.4585 ± 0.0006 | 0.4591 ± 0.0010* |
| Ancient | 20% | 0.4551 ± 0.0002 | 0.4532 ± 0.0029* | 0.4502 ± 0.0010* | 0.4509 ± 0.0018 |
| Ancient | 50% | 0.4514 ± 0.0001* | 0.4495 ± 0.0008 | 0.4476 ± 0.0005 | 0.4475 ± 0.0008* |
| Ancient | 100% | 0.4469 ± 0.0002* | 0.4478 ± 0.0014 | 0.4462 ± 0.0013 | 0.4452 ± 0.0006* |
| Nuke | 20% | 0.4564 ± 0.0002 | 0.4550 ± 0.0016* | 0.4545 ± 0.0004 | 0.4532 ± 0.0012* |
| Nuke | 50% | 0.4501 ± 0.0001* | 0.4520 ± 0.0011 | 0.4497 ± 0.0008 | 0.4503 ± 0.0008* |
| Nuke | 100% | 0.4486 ± 0.0002* | 0.4499 ± 0.0007 | 0.4484 ± 0.0009 | 0.4470 ± 0.0009* |
| Anubis | 20% | 0.4574 ± 0.0005 | 0.4542 ± 0.0013* | 0.4513 ± 0.0016* | 0.4516 ± 0.0012 |
| Anubis | 50% | 0.4529 ± 0.0002 | 0.4494 ± 0.0008* | 0.4483 ± 0.0009 | 0.4478 ± 0.0005* |
| Anubis | 100% | 0.4491 ± 0.0002* | 0.4471 ± 0.0006 | 0.4459 ± 0.0020* | 0.4458 ± 0.0014 |
| Overpass | 20% | 0.4585 ± 0.0004 | 0.4562 ± 0.0020* | 0.4557 ± 0.0008* | 0.4541 ± 0.0011 |
| Overpass | 50% | 0.4521 ± 0.0008 | 0.4515 ± 0.0017* | 0.4519 ± 0.0005 | 0.4501 ± 0.0012* |
| Overpass | 100% | 0.4501 ± 0.0001 | 0.4504 ± 0.0012* | 0.4486 ± 0.0007 | 0.4481 ± 0.0005* |

**Table B2. Chosen aggregate configurations**, selected on validation loss for each map and scale, with the model's test loss under the version 1.0 features and settings and under this version's (mean of four seeds). For XGBoost, "lr" is the learning rate and "mcw" the minimum child weight. For the MLP, α is the L2 penalty.

| Map | Scale | XGBoost chosen | Test loss, published → tuned | MLP chosen | Test loss, published → tuned |
|---|---:|---|---:|---|---:|
| Dust2 | 20% | depth 3, lr 0.03, mcw 10 | 0.4600 → 0.4573 | 256×256, α 0.0001 | 0.4577 → 0.4576 |
| Dust2 | 50% | depth 4, lr 0.03, mcw 1 | 0.4541 → 0.4532 | 128×128, α 0.001 | 0.4536 → 0.4540 |
| Dust2 | 100% | depth 5, lr 0.03, mcw 10 | 0.4511 → 0.4505 | 128×128, α 0.001 | 0.4518 → 0.4520 |
| Mirage | 20% | depth 3, lr 0.03, mcw 1 | 0.4551 → 0.4520 | 64×64, α 0.0001 | 0.4545 → 0.4550 |
| Mirage | 50% | depth 3, lr 0.03, mcw 1 | 0.4510 → 0.4489 | 256×256, α 0.0001 | 0.4525 → 0.4520 |
| Mirage | 100% | depth 5, lr 0.03, mcw 1 | 0.4488 → 0.4483 | 256×256, α 0.0001 | 0.4498 → 0.4500 |
| Inferno | 20% | depth 3, lr 0.1, mcw 1 | 0.4666 → 0.4645 | 256×256, α 0.0001 | 0.4667 → 0.4666 |
| Inferno | 50% | depth 4, lr 0.03, mcw 1 | 0.4637 → 0.4619 | 256×256, α 0.001 | 0.4628 → 0.4647 |
| Inferno | 100% | depth 4, lr 0.03, mcw 10 | 0.4605 → 0.4594 | 64×64, α 0.0001 | 0.4615 → 0.4610 |
| Ancient | 20% | depth 3, lr 0.03, mcw 10 | 0.4584 → 0.4551 | 256×256, α 0.0001 | 0.4535 → 0.4532 |
| Ancient | 50% | depth 5, lr 0.03, mcw 1 | 0.4530 → 0.4514 | 256×256, α 0.0001 | 0.4502 → 0.4495 |
| Ancient | 100% | depth 5, lr 0.03, mcw 1 | 0.4478 → 0.4469 | 256×256, α 0.0001 | 0.4484 → 0.4478 |
| Nuke | 20% | depth 3, lr 0.1, mcw 1 | 0.4604 → 0.4564 | 128×128, α 0.0001 | 0.4561 → 0.4550 |
| Nuke | 50% | depth 3, lr 0.03, mcw 10 | 0.4537 → 0.4501 | 256×256, α 0.001 | 0.4535 → 0.4520 |
| Nuke | 100% | depth 3, lr 0.1, mcw 1 | 0.4517 → 0.4486 | 256×256, α 0.001 | 0.4515 → 0.4499 |
| Anubis | 20% | depth 3, lr 0.03, mcw 1 | 0.4611 → 0.4574 | 256×256, α 0.001 | 0.4528 → 0.4542 |
| Anubis | 50% | depth 3, lr 0.03, mcw 1 | 0.4543 → 0.4529 | 64×64, α 0.001 | 0.4495 → 0.4494 |
| Anubis | 100% | depth 3, lr 0.03, mcw 1 | 0.4491 → 0.4491 | 128×128, α 0.0001 | 0.4466 → 0.4471 |
| Overpass | 20% | depth 3, lr 0.03, mcw 1 | 0.4628 → 0.4585 | 128×128, α 0.0001 | 0.4572 → 0.4562 |
| Overpass | 50% | depth 3, lr 0.1, mcw 10 | 0.4550 → 0.4521 | 64×64, α 0.0001 | 0.4519 → 0.4515 |
| Overpass | 100% | depth 4, lr 0.03, mcw 10 | 0.4517 → 0.4501 | 64×64, α 0.0001 | 0.4507 → 0.4504 |

**Table B3. What the two corrections do to the aggregate models**, seven maps pooled, change in test log loss × 10⁻³ (95% interval including seed variation). Negative values are improvements.

| Change to the aggregate model | 20% | 50% | 100% |
|---|---:|---:|---:|
| XGBoost: height features added | −0.41 [−0.64, −0.18] | −0.38 [−0.64, −0.12] | −0.52 [−0.75, −0.29] |
| XGBoost: tuned, height features kept | −2.82 [−3.38, −2.26] | −1.61 [−2.02, −1.21] | −0.60 [−0.88, −0.31] |
| XGBoost: both | −3.23 [−3.79, −2.67] | −1.99 [−2.41, −1.57] | −1.12 [−1.49, −0.74] |
| MLP: height features added | +0.12 [−0.39, +0.63] | −0.18 [−0.45, +0.09] | −0.30 [−0.69, +0.09] |
| MLP: tuned, height features kept | −0.23 [−1.67, +1.20] | +0.03 [−0.41, +0.46] | 0.00 [−0.38, +0.38] |
| MLP: both | −0.11 [−1.48, +1.25] | −0.15 [−0.59, +0.29] | −0.30 [−0.70, +0.09] |
| Selected aggregate model, v1.1 minus v1.0 | −0.91 [−2.18, +0.37] | −1.39 [−2.05, −0.73] | −0.77 [−1.19, −0.34] |

**Table B4. Effect of the height summaries by map**: change in full-scale test log loss × 10⁻³ at the version 1.0 settings (95% interval including seed variation), beside the horizontal distance between the map's two bombsite centres in game units.

| Map | XGBoost | MLP | Bombsite centres apart in x and y |
|---|---:|---:|---:|
| Dust2 | −0.37 [−0.94, +0.19] | −0.03 [−0.54, +0.49] | 2,885 |
| Mirage | +0.26 [−0.26, +0.78] | +0.02 [−0.70, +0.73] | 2,697 |
| Inferno | −0.06 [−0.62, +0.51] | −0.47 [−2.22, +1.27] | 2,818 |
| Ancient | −0.07 [−0.56, +0.43] | +0.50 [−0.95, +1.96] | 2,628 |
| Nuke | −2.48 [−3.23, −1.72] | −1.98 [−3.08, −0.87] | 393 |
| Anubis | +0.10 [−0.59, +0.80] | +0.39 [−0.57, +1.34] | 2,580 |
| Overpass | −0.88 [−1.94, +0.18] | −0.32 [−1.21, +0.57] | 1,539 |

**Table B5. Selected set model minus selected aggregate model by map**, test log loss × 10⁻³ (95% interval including seed variation).

| Map | Gap at 20% | Gap at 50% | Gap at 100% | Change, 20% → 100% |
|---|---:|---:|---:|---:|
| Dust2 | −1.85 [−3.34, −0.35] | −0.84 [−2.63, +0.95] | +0.01 [−1.59, +1.62] | +1.86 [−0.42, +4.15] |
| Mirage | +1.13 [−1.46, +3.72] | +1.55 [−0.90, +4.00] | +0.32 [−1.36, +1.99] | −0.81 [−2.98, +1.36] |
| Inferno | −1.41 [−4.24, +1.42] | −1.14 [−4.24, +1.96] | −0.23 [−2.78, +2.32] | +1.18 [−1.42, +3.77] |
| Ancient | −3.01 [−6.87, +0.86] | −3.92 [−6.07, −1.77] | −1.74 [−3.41, −0.08] | +1.26 [−2.40, +4.92] |
| Nuke | −1.81 [−4.57, +0.94] | +0.14 [−1.90, +2.18] | −1.56 [−3.29, +0.18] | +0.26 [−3.59, +4.10] |
| Anubis | −2.94 [−5.80, −0.07] | −1.66 [−3.25, −0.07] | −3.19 [−6.71, +0.32] | −0.26 [−5.75, +5.23] |
| Overpass | −0.49 [−4.63, +3.65] | −1.37 [−4.29, +1.55] | −2.27 [−4.13, −0.41] | −1.78 [−5.34, +1.79] |
| **Pooled** | −1.44 [−2.39, −0.48] | −0.91 [−1.92, +0.11] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |

**Table B6. Full-scale gap by game situation**, selected pair, all seven maps pooled (test log loss × 10⁻³, 95% interval including seed variation, last column: share of the total pooled advantage). The 116 states of rounds without an economy record are too few for an interval and are omitted from the economy rows.

| Dimension | Slice | States | Share | Gap | Share of advantage |
|---|---|---:|---:|---:|---:|
| Bomb phase | pre-plant | 592,354 | 83.2% | −1.24 [−2.22, −0.27] | 105% |
|  | post-plant | 119,297 | 16.8% | +0.29 [−0.91, +1.50] | −5% |
|  | post-plant, at least two players alive | 114,890 | 16.1% | −0.43 [−1.64, +0.78] | 7% |
| Players alive (CT v T) | 5v5 | 282,873 | 39.7% | −0.84 [−1.94, +0.26] | 34% |
|  | even, below five | 77,242 | 10.9% | −1.05 [−3.10, +0.99] | 12% |
|  | CT +1 | 99,170 | 13.9% | +0.45 [−1.27, +2.17] | −6% |
|  | CT +2 or more | 84,497 | 11.9% | −0.75 [−1.90, +0.40] | 9% |
|  | T +1 | 94,742 | 13.3% | −1.76 [−3.37, −0.14] | 24% |
|  | T +2 or more | 73,127 | 10.3% | −2.68 [−3.65, −1.71] | 28% |
| Total players alive | 10 | 282,873 | 39.7% | −0.84 [−1.94, +0.26] | 34% |
|  | 8–9 | 147,036 | 20.7% | −1.82 [−3.51, −0.13] | 38% |
|  | 6–7 | 125,965 | 17.7% | −2.25 [−3.43, −1.07] | 40% |
|  | 4–5 | 105,533 | 14.8% | −0.99 [−2.26, +0.28] | 15% |
|  | 2–3 | 45,837 | 6.4% | +2.35 [+0.07, +4.64] | −15% |
|  | 1 | 4,407 | 0.6% | +19.18 [+10.20, +28.17] | −12% |
| Time since freeze end | 0–15 s | 122,000 | 17.1% | +0.11 [−0.69, +0.90] | −2% |
|  | 15–30 s | 120,885 | 17.0% | −0.83 [−1.84, +0.18] | 14% |
|  | 30–45 s | 114,807 | 16.1% | −1.39 [−2.77, −0.01] | 23% |
|  | 45–60 s | 103,832 | 14.6% | −1.89 [−3.22, −0.56] | 28% |
|  | 60–90 s | 157,722 | 22.2% | −1.82 [−2.95, −0.69] | 41% |
|  | 90+ s | 92,405 | 13.0% | +0.33 [−1.01, +1.67] | −4% |
| Economy (freeze-end equipment) | pistol round | 53,271 | 7.5% | +1.51 [−2.98, +6.00] | −11% |
|  | T richer by 10k+ | 89,495 | 12.6% | −4.02 [−6.48, −1.56] | 51% |
|  | T richer by 3–10k | 70,669 | 9.9% | −1.32 [−3.65, +1.02] | 13% |
|  | within 3k | 179,117 | 25.2% | −0.42 [−1.71, +0.87] | 11% |
|  | CT richer by 3–10k | 191,603 | 26.9% | −1.10 [−2.26, +0.07] | 30% |
|  | CT richer by 10k+ | 127,380 | 17.9% | −0.26 [−2.28, +1.76] | 5% |

**Table B7. States where the two full-scale ensembles disagree**: ensemble log loss of each model on those states, their difference (× 10⁻³, 95% match-bootstrap interval) and the share of those states where the set model's probability is closer to the outcome.

| Disagreement | States | Set model LL | Aggregate LL | Difference | Set model closer |
|---|---:|---:|---:|---:|---:|
| ≥ 5 points | 128,158 (18.0%) | 0.5961 | 0.6038 | −7.76 [−10.60, −4.92] | 49.8% [49.1, 50.4] |
| ≥ 10 points | 23,851 (3.4%) | 0.6286 | 0.6432 | −14.63 [−23.59, −5.68] | 48.9% [47.6, 50.2] |
| ≥ 20 points | 1,441 (0.2%) | 0.6468 | 0.7080 | −61.24 [−120.60, −1.87] | 51.1% [46.2, 56.1] |

**Table B8. Holdout results by map**: full-scale holdout log loss of each model (mean of four seeds) and the selected gap at 100% and its change from 20% (× 10⁻³, 95% interval including seed variation).

| Map | XGBoost | MLP | Deep Sets | Set Transformer | Selected gap, 100% | Selected change |
|---|---:|---:|---:|---:|---:|---:|
| Dust2 | 0.4529 | 0.4540 | 0.4532 | 0.4528 | −0.01 [−1.20, +1.17] | +1.18 [−0.31, +2.67] |
| Mirage | 0.4486 | 0.4492 | 0.4484 | 0.4479 | −0.74 [−1.98, +0.50] | −0.26 [−1.88, +1.35] |
| Inferno | 0.4570 | 0.4586 | 0.4559 | 0.4566 | −0.38 [−1.92, +1.16] | +1.16 [−1.01, +3.34] |
| Ancient | 0.4439 | 0.4448 | 0.4435 | 0.4425 | −1.44 [−2.67, −0.21] | +1.15 [−2.31, +4.62] |
| Nuke | 0.4521 | 0.4529 | 0.4518 | 0.4510 | −1.10 [−2.71, +0.50] | −0.52 [−4.06, +3.02] |
| Anubis | 0.4598 | 0.4617 | 0.4599 | 0.4603 | +0.11 [−2.30, +2.52] | +2.89 [−0.22, +5.99] |

**Table B9. Sensitivity of the selected gap**, seven maps pooled, test period (× 10⁻³, 95% interval including seed variation). The last row was added after the holdout results were known.

| Version | Gap at 20% | Gap at 100% | Change, 20% → 100% |
|---|---:|---:|---:|
| Round-weighted | −2.03 [−3.09, −0.96] | −1.08 [−1.86, −0.30] | +0.95 [−0.18, +2.07] |
| Last 10 s of each round removed | −1.47 [−2.50, −0.45] | −1.22 [−2.17, −0.26] | +0.26 [−1.12, +1.64] |
| Rounds without a plant flag removed | −1.41 [−2.38, −0.44] | −0.97 [−1.84, −0.10] | +0.44 [−0.85, +1.73] |

**Table B10. Full-scale seed ensembles on the holdout**, six maps pooled: holdout log loss, and differences between ensembles × 10⁻³ (95% interval from holdout-match resampling).

| Ensemble | Fits averaged | Log loss | Minus XGBoost ensemble | Minus MLP ensemble | Minus XGBoost + MLP ensemble |
|---|---:|---:|---:|---:|---:|
| XGBoost | 4 | 0.4517 |  |  |  |
| MLP | 4 | 0.4508 | −0.89 [−1.40, −0.39] |  |  |
| XGBoost + MLP | 8 | 0.4499 |  |  |  |
| Deep Sets | 4 | 0.4501 | −1.57 [−2.08, −1.06] | −0.67 [−0.94, −0.41] | +0.17 [−0.15, +0.49] |
| Set Transformer | 4 | 0.4498 | −1.92 [−2.44, −1.40] | −1.02 [−1.28, −0.77] | −0.18 [−0.50, +0.15] |
| Deep Sets + Set Transformer | 8 | 0.4496 |  |  | −0.33 [−0.63, −0.03] |

## Appendix C. Model settings

**XGBoost.** Histogram tree method, row and column subsampling 0.9, up to 4,000 trees with early stopping after 50 rounds without validation improvement. The search, run with seed 7 for each map and training scale, covers maximum depth 2, 3, 4, 5 and 7 crossed with learning rates 0.03 and 0.1 at minimum child weight 1, and then minimum child weight 10 at the best of those ten. Version 1.0 used depth 7, learning rate 0.05 and up to 800 trees everywhere. **MLP.** scikit-learn `MLPClassifier`, two hidden layers, batch size 1,024, Adam with the library defaults. It is trained one epoch at a time with `partial_fit`, keeping the epoch with the best validation loss, and training stops after five epochs without a 10⁻⁴ improvement or at 40 epochs. The search covers hidden layers of 64, 128 and 256 units crossed with L2 penalties 10⁻⁴ and 10⁻³. Version 1.0 used 64 units and 10⁻⁴ everywhere.

**Deep Sets.** Each player token passes through two 64-unit ReLU layers. Mean and max pooling are concatenated with the aggregate vector and passed through layers of 128 and 64 units to one logit. **Set Transformer.** A 64-unit token projection, two self-attention blocks (four heads, 128-unit feed-forward, residual connections and layer normalisation) and mean pooling. The pooled vector is concatenated with the aggregates and passed through layers of 128 and 64 units. Dead player slots are included unmasked in the pooling and self-attention layers. **Set-model training.** Adam, learning rate 10⁻³, weight decay 10⁻⁵, batch size 2,048, at most 40 epochs, keeping the epoch with the best validation loss, and training stops after three epochs without a 10⁻⁴ improvement. The set models are unchanged from version 1.0.

**Preprocessing.** Aggregate and token features are standardised with training-row statistics. Missing aggregate values (distances and heights when a side has no living player, equipment for rounds without an economy record) become the training mean.

## Appendix D. Changes from version 1.0

| Version 1.0 | This version |
|---|---|
| Aggregate models on 28 features, with site distances in x and y only | Six height summaries added (34 features) |
| XGBoost and the MLP at one fixed configuration at every scale, tuned at 100% only as a robustness check | Both tuned on validation loss for every map and scale |
| Intervals from test-match resampling only | Intervals combine test-match resampling and seed variation |
| Full-scale selected advantage 1.74 × 10⁻³ | 0.98 × 10⁻³ |
| Advantage "does not change detectably" with data, change +0.59 | Change +0.45 [−0.82, +1.72] |
| Advantage over XGBoost narrows by about 3.3 × 10⁻³ | Narrows by 1.32 to 1.40 × 10⁻³ once XGBoost is tuned at each scale |
| Nuke selected gap −4.73 × 10⁻³ (−4.63 refitted) | −1.56 × 10⁻³ |
| Holdout full-scale selected advantage 1.73 × 10⁻³ | 0.61 × 10⁻³ |
| Advantage attributed in part to "the set architecture together with per-player health and alive status" | At full scale the set models without player space are level with the selected aggregate model, and the source of the advantage at 20% is not identified |
| Advantage "concentrates before the bomb plant" | Pre-plant minus post-plant difference of −0.81 [−2.22, +0.59] once the states with one player alive are set aside |
| ESTA described with 41,782 rounds | Round count removed, as it could not be confirmed against the ESTA paper |
| Related work of seven references | Two further CS:GO win-probability studies added [8, 9] |
