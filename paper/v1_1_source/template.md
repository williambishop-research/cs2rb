# CS2RB: Aggregate and Individual-Player Models for Round-Win Prediction in Counter-Strike 2

**William Bishop** · Independent researcher

Version 1.1 · December 2026 · Data: [https://doi.org/10.5281/zenodo.22970589](https://doi.org/10.5281/zenodo.22970589) · Code and results: [https://github.com/williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb)

*Version 1.1 revises the analysis of version 1.0 (September 2026). The dataset is unchanged. Section 4.5 and Appendix D set out what changed and why.*

## Abstract

Round-win probabilities help analysts review Counter-Strike rounds, and a model that produces them can describe a state either through team summaries or through every player individually. We ask how much the individual-player description adds, and how that changes as training data grow. CS2RB contains 4,768,984 live states from 12,742 professional Counter-Strike 2 map recordings (5,725 matches on seven maps, January to August 2026), split chronologically, with models trained on 20%, 50% and 100% of the training matches and four seeds. Version 1.0 of this study reported that Deep Sets and Set Transformer models held an advantage of 1.74 × 10⁻³ in test log loss over aggregate models at full scale. This version corrects two weaknesses in those aggregate models, whose site-distance features ignored height and whose settings were not tuned at each training scale, and it reports intervals that include seed variation. Against the corrected aggregate models the full-scale advantage of the selected set model is {{ai:T/selected/s1}} × 10⁻³, which is {{x:share_of_v10}} of the published figure and about {{x:pct_of_loss}} of the loss, and it does not change detectably between 20% and 100% of the training matches. On Nuke, whose bombsites are stacked, the gap falls from {{a:T/nuke_steps/v1.0 selected aggregate}} to {{a:T/nuke_steps/v1.1 selected aggregate}} × 10⁻³ (against 4.73 in the published version 1.0). At full scale a set model without player positions is {{x:nospace_phrase}} the corrected aggregate models, so the remaining advantage is about the size of what the set models gain from player positions. {{x:sentence_abstract_holdout}} In practical terms the two forecasts differ by ten percentage points or more in {{x:disagree10}} of states, and an ensemble of the two aggregate models comes within {{a:T/ensemble_families/differences/settransformer minus xgboost+mlp}} × 10⁻³ of the best set-model ensemble on the test period and within {{a:H/ensemble_families/differences/settransformer minus xgboost+mlp}} × 10⁻³ on the later matches. The data, the code and the per-fit results of both versions are public.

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

These recordings are a convenience sample drawn mostly from the training and validation periods. We therefore also checked the plant indicator against database plant timestamps for 18,608 later rounds. One round had the flag on early, up to 29 s early in 6 states, because 31 s of frames had been removed during its freeze time. A further {{x:pf_late_states}} of {{x:pf_states_checked}} checked states ({{x:pf_late_share}}) fell after the stored plant timestamp without the flag. Of these, {{x:pf_known_states}} are single states just after the plant, {{x:pf_known_within_1s}} of them within one second, which is consistent with the lag seen in the re-parsed recordings.

The remaining {{x:pf_missing_states}} states belong to {{x:pf_missing_rounds}} rounds ({{x:pf_missing_round_share}} of those checked) in which the flag never turns on. The flag is set from the plant time counted in seconds from the freeze end, and in these rounds that time is missing from the database. In {{x:pf_nofreeze_rounds}} of them ({{x:pf_nofreeze_states}} states) the stored freeze-end timestamp is absent. All {{x:pf_nofreeze_rounds}} are the first round of a map, and every state after the plant carries the bomb features of an unplanted round. In the {{x:pf_nofreeze_exploded}} that ended with an explosion, the recording ends a median {{x:pf_exploded_median}} s after the stored plant timestamp, as it does in rounds whose flag is correct ({{x:pf_exploded_ref_median}} s), which indicates that the plant was real and the flag is missing. In the other {{x:pf_inconsistent_rounds}} rounds ({{x:pf_inconsistent_states}} states) the stored plant timestamp is earlier than the stored freeze end, so the two are inconsistent and do not show when the plant happened. A missing plant time accounts for every checked round in which the flag is absent from more than one state after the plant.

Across the corpus, {{x:pf_corpus_missed}} of the {{x:pf_corpus_bomb_ended}} rounds that ended by explosion or defusal ({{x:pf_corpus_share}}) have no state with the flag on, a count that includes rounds whose plant came too late for any sampled state to follow it and that the dataset card lists as a known limitation. These rounds are concentrated in the first round of a map, at {{x:pf_corpus_r1}} ({{x:pf_corpus_r1_share}}) against {{x:pf_corpus_later}} ({{x:pf_corpus_later_share}}) in later rounds, and the holdout shows the same pattern ({{x:pf_holdout_r1}}, or {{x:pf_holdout_r1_share}}, against {{x:pf_holdout_later}}, or {{x:pf_holdout_later_share}}). The stored timestamps begin on 21 July 2026, so the missing plant time is confirmed only for the checked rounds. The pattern in the rest of the corpus and in the holdout is consistent with the same cause but does not prove it. Section 5.7 tests whether the residual post-defusal states and these rounds affect the conclusions. All audit inputs are released.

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

Version 1.0 reported the first source only. For the selected pair the two sources are of similar size, and the intervals of this version are between {{x:widen_min}} and {{x:widen_max}} times as wide as intervals computed from test-match resampling alone. The seed component rests on four runs, so it is itself imprecise, which the *t* quantile reflects. Pairing seeds by index across independent model families and maps is an arbitrary convention that leaves the point estimate unchanged and is unbiased in expectation, though a three-degree-of-freedom seed standard error can vary with the pairing. As a check that was added after the holdout results were known (Section 4.5), computing the seed variance from the separate per-map, per-family four-seed variances (invariant to seed ordering) gives {{x:ind_seed_test}} on the test period and {{x:ind_seed_holdout}} on the later holdout, leaving the headline conclusions unchanged. The intervals still describe one corpus and one nested ordering of training matches, and there is no adjustment for multiple comparisons.

### 4.5 How this version was produced

Version 1.0 fixed its protocol before its corpus was built, reported a test-period result and confirmed it on a later holdout. This version departs from that protocol, and the departures were chosen after the version 1.0 test results were known. A review on 28 November 2026 examined those results, identified the height-blind distance features from the map geometry, and tried three changes on the test period: height summaries, per-player health summaries, and XGBoost tuned at the 20% scale. The height summaries and the tuning lowered the aggregate models' test loss and were adopted. The health summaries raised validation loss and were dropped.

The test-period results in this version are therefore not a clean estimate, because the changes to the aggregate models were selected with knowledge of them. The later holdout is the confirmatory evaluation. A protocol note fixing the features, the tuning grids, the selection rule, the interval method and four holdout checks was written on 29 November 2026, before any model of this version was scored on the holdout, and is included in the repository (`benchmark/v1_1/PROTOCOL_v1.1.md`). The holdout is not untouched in every sense, because version 1.0 reported its own models' holdout losses and those were known. No feature, setting or model of this version was evaluated on it before the protocol was fixed. Two departures from a strictly blind procedure should be recorded. While the scoring code was being tested, after the protocol was fixed, the mean holdout losses of the tuned XGBoost and the tuned MLP on Nuke at 20% were printed. No comparison with a set model was computed from them and no decision followed. In addition, two descriptive analyses that the protocol note does not mention were added before the holdout comparisons were computed, namely the seed ensembles of every family (Tables 9 and B10) and the same-architecture check without Nuke (Section 5.4). Neither is one of the four checks. Three additions were made on 21 December 2026, after the holdout results were known, and should be read as descriptive. The plant-flag check among them was refined on 22 December 2026, when its rounds were reclassified by whether a plant time is stored. The additions are the seed-variance check of Section 4.4, the removal of rounds without a plant flag in Section 5.7, and the remarks on unmasked dead player tokens in Sections 5.5 and 7, which rest on a reading of the model code rather than on a new analysis. None of them changes a reported estimate or interval.

The aggregate models of this version were fitted on Linux with Python 3.13, XGBoost 3.1.2 and scikit-learn 1.9.1, one thread per fit, rather than on the Windows machine used for version 1.0. To keep the two versions comparable, the version 1.0 aggregate models were refitted in the same environment. Scored with the version 1.0 selection, those refits give pooled selected gaps of {{p:T/v10_refit_selected/s0.2}}, {{p:T/v10_refit_selected/s0.5}} and {{p:T/v10_refit_selected/s1}} × 10⁻³ at the three scales, against the published −2.33, −2.25 and −1.74. Rows labelled "v1.0 aggregate models" in this paper are these refits.

## 5 Results

### 5.1 The full-scale advantage against corrected aggregate models

Table 2 gives the full-scale test loss of every model, and Table 3 and Figure 1 follow the selected gap from the version 1.0 aggregate models to those of this version. Against the version 1.0 aggregate models, the selected set model's advantage at full scale is {{ai:T/v10_refit_selected/s1}} × 10⁻³. Giving the same aggregate models the six height summaries reduces it to {{ai:T/v10_height_selected/s1}}. Tuning as well reduces it to {{ai:T/selected/s1}}, which is {{x:share_of_v10}} of the published 1.74.

{{x:para_headline_interval}}

The two changes act on different parts of the comparison (Table B3). The height summaries lower XGBoost's full-scale loss by {{a:T/aggregate_changes/s1/xgboost: height}} × 10⁻³ pooled, with {{x:nuke_share_height}} of that coming from Nuke, and tuning lowers it by a further {{a:T/aggregate_changes/s1/xgboost: tuning}}. For the MLP the corresponding changes are {{g:T/aggregate_changes/s1/mlp: height}} and {{g:T/aggregate_changes/s1/mlp: tuning}}, so the MLP gains little from either correction at full scale. Taken together, the selected aggregate model of this version has a full-scale test loss {{a:T/aggregate_changes/s1/selected aggregate: v1.1 minus v1.0}} × 10⁻³ lower than its version 1.0 counterpart ({{i:T/aggregate_changes/s1/selected aggregate: v1.1 minus v1.0}}).

**Table 2. Full-scale test log loss** (mean of four seeds ± seed SD). The aggregate models use the 34 features and the tuned configurations of this version. An asterisk marks the model each track selects on validation loss.

{{t:full_scale}}

**Table 3. From the version 1.0 comparison to this one.** Selected set model minus aggregate model at 100% of training matches, test log loss × 10⁻³ (95% interval including seed variation), seven maps pooled.

{{t:steps}}

![Figure 1](figures_v1.1/figure1_steps.png)

**Figure 1. The full-scale gap as the aggregate models are corrected**, seven maps pooled and on Nuke. Points are four-seed means and bars are 95% intervals including seed variation. Left of zero favours the set model.

### 5.2 How the gap changes with training data

Table 4 and Figure 2 give the gaps at the three training scales. {{x:para_scaling_selected}}

Version 1.0 reported that the set models' advantage over XGBoost narrowed by about 3.3 × 10⁻³ between 20% and 100% of the training matches, and attributed that to gradient boosting gaining most from additional data. Most of that narrowing was an effect of the fixed configuration. At 20% the search chooses a maximum depth of {{x:depth_at_20}}, against the depth of 7 used throughout version 1.0. Tuning lowers XGBoost's test loss at 20% by {{a:T/aggregate_changes/s0.2/xgboost: tuning}} × 10⁻³ pooled ({{i:T/aggregate_changes/s0.2/xgboost: tuning}}), far more than at full scale. With XGBoost tuned at each scale, the Deep Sets gap moves from {{p:T/fixed/deepsets-xgboost/s0.2}} at 20% to {{p:T/fixed/deepsets-xgboost/s1}} at 100% and the Set Transformer gap from {{p:T/fixed/settransformer-xgboost/s0.2}} to {{p:T/fixed/settransformer-xgboost/s1}}, changes of {{g:T/fixed/deepsets-xgboost/change}} and {{g:T/fixed/settransformer-xgboost/change}}. A narrowing therefore remains against XGBoost, at well under half of its published size, and at full scale the Deep Sets gap against the tuned XGBoost, {{g:T/fixed/deepsets-xgboost/s1}}, has an interval that includes zero.

{{x:para_scaling_mlp}}

**Table 4. Set model minus aggregate model at each training scale**, test log loss × 10⁻³ (95% interval including seed variation), seven maps pooled. Negative gaps favour the set model, and a positive change means the set model's advantage narrowed. The last row uses the version 1.0 aggregate models.

{{t:scaling}}

![Figure 2](figures_v1.1/figure2_scaling.png)

**Figure 2. Set-model minus aggregate-model test log loss (× 10⁻³) against the share of training matches**, seven maps pooled. Points are means over four seeds and bars are 95% intervals including seed variation. Below zero favours the set model. Points are offset horizontally for legibility.

### 5.3 Maps

The version 1.0 gap was not spread evenly over maps. Nuke holds {{x:nuke_share_states}} of the test states and supplied {{x:nuke_share_gap}} of the pooled full-scale gap. On Nuke the height summaries lower XGBoost's full-scale test loss by {{a:T/height_effect_by_map/de_nuke/xgboost}} × 10⁻³ ({{i:T/height_effect_by_map/de_nuke/xgboost}}) and the MLP's by {{a:T/height_effect_by_map/de_nuke/mlp}}. On the other six maps no effect of the height summaries is distinguishable from zero. The largest is on Overpass, the map with the next closest bombsite centres ({{g:T/height_effect_by_map/de_overpass/xgboost}} for XGBoost), and on the remaining five maps the effect on XGBoost is within {{x:height_other_max}} × 10⁻³ of zero (Table B4). The selected gap on Nuke falls from {{g:T/nuke_steps/v1.0 selected aggregate}} against the version 1.0 aggregate models to {{g:T/nuke_steps/v1.1 selected aggregate}} in this version.

{{x:para_maps}}

### 5.4 What the remaining advantage is

Version 1.0 refitted both set models with every player's position, view direction and velocity set to zero, keeping side, health and the alive flag. Those fits allow the remaining advantage to be divided (Table 5). At full scale the full set models are better than their no-space versions by {{a:T/ablation/s1/deepsets: full minus no-space}} and {{a:T/ablation/s1/settransformer: full minus no-space}} × 10⁻³, and at 20% of the training matches removing player space makes no difference ({{p:T/ablation/s0.2/deepsets: full minus no-space}} and {{p:T/ablation/s0.2/settransformer: full minus no-space}}).

{{x:para_ablation}}

**Table 5. Player space at a fixed architecture**, seven maps pooled, test log loss difference × 10⁻³ (95% interval including seed variation). "Without player space" is the same architecture with every player token's position, view direction and velocity set to zero.

{{t:ablation}}

### 5.5 Where the remaining advantage sits

We split the full-scale test states of the selected pair by game situation, using the slices of version 1.0 (Figure 3, Table B6). The slices overlap, describe one test period and are not causal. Most slice intervals are wide relative to the overall gap of {{p:T/selected/s1}} × 10⁻³, so this section describes a pattern rather than establishing one.

{{x:para_breakdown}}

![Figure 3](figures_v1.1/figure3_breakdown.png)

**Figure 3. Full-scale gap by game situation** (selected pair, seven maps pooled, slice share of test states in brackets). The grey line is the overall gap. Slices overlap and describe one test period. The slice with one player alive lies beyond the axis and is given as text.

### 5.6 Confirmation on later matches

The holdout contains every recording on six of the maps from matches played between 19 August and 25 September 2026, after the corpus ends. Overpass has none. That is 1,536 matches, 3,182 recordings and 1,192,077 live states, built by the same code as the corpus. Each aggregate model of this version wrote its holdout predictions when it was fitted, and the set models' holdout predictions are those archived with version 1.0. The comparisons in this section were computed once, after the test-period analysis and its text were complete. The protocol note named four checks, and Table 6 gives their outcomes.

{{x:para_holdout}}

**Table 6. Holdout checks fixed in the protocol note**, six maps, test log loss difference × 10⁻³ (95% interval including seed variation).

{{t:confirmation}}

**Table 7. Out-of-time holdout** (matches played 19 August to 25 September 2026, six maps pooled), set model minus aggregate model, test log loss × 10⁻³ (95% interval including seed variation), beside the same six maps' original test period.

{{t:holdout}}

![Figure 4](figures_v1.1/figure4_holdout.png)

**Figure 4. The selected gap on the original test period and on the later holdout** (six maps pooled), by share of training matches. Points are four-seed means and bars are 95% intervals including seed variation.

### 5.7 Sensitivity checks

Two checks from version 1.0 were repeated for the selected pair (Table B9). Weighting every round equally instead of every state gives a full-scale gap of {{g:T/sensitivity/round_weighted/s1}} × 10⁻³ and a change of {{g:T/sensitivity/round_weighted/change}}. Removing every state within 10 s of its round's last exported frame, which uses the round's end and is therefore a sensitivity check rather than a benchmark rule, removes {{x:last10_share}} of test states including nearly all residual post-defusal states, and gives {{g:T/sensitivity/last_10s_removed/s1}} and {{g:T/sensitivity/last_10s_removed/change}}. {{x:sentence_sensitivity}}

A third check was added after the holdout results were known (Section 4.5). It removes every round that ended by explosion or defusal without any state carrying the plant flag (Section 3.3), which is {{x:pf_excl_share_test}} of test states and {{x:pf_excl_share_holdout}} of holdout states. As with the previous check, the removal uses the round's ending, so it is a sensitivity check rather than a benchmark rule. The full-scale gap is then {{g:X/exclusion/test/s1}} on the test period (Table B9) and {{g:X/exclusion/holdout/s1}} on the holdout, against {{g:T/selected/s1}} and {{g:H/C1_C2_selected/s1}} with those rounds included. Removing in addition the {{x:pf_extra_rounds}} test-period rounds that only the stored timestamps identify, because their plant time is missing and they have states after the stored plant timestamp, gives {{g:X/exclusion/test_with_stored_check/s1}}. {{x:pf_sentence}}

## 6 Practical size of the difference

For round review, one forecast per state is more useful than four. At full scale we average the four seed models of the selected aggregate family and of the selected set family on each map (Table 8). Averaging seeds lowers test loss for both. {{x:para_practical}}

Figure 5 shows two held-out Dust2 rounds, the same two that version 1.0 chose by a fixed rule rather than for their forecasts. The two ensembles move together, and both respond to the plant and to changes in the number of players alive. A timeline like this lets an analyst find the moments where the forecast moved and inspect the state at those moments. A change in forecast is a model's assessment of the state, not a measure of any player's contribution.

**Table 8. Full-scale four-seed ensembles** of each track's selected model: test log loss, mean individual-fit log loss, Brier score, 10-bin expected calibration error (ECE) and AUC.

{{t:ensembles}}

**Table 9. Full-scale seed ensembles of every model family**, seven maps pooled: test log loss, and differences between ensembles × 10⁻³ (95% interval from test-match resampling). The mixed ensembles average the four fits of each of two families.

{{t:ensemble_families}}

![Figure 5](figures_v1.1/figure5_timelines.png)

**Figure 5. Two held-out Dust2 rounds** (one with a plant, one without), with the full-scale four-seed ensembles of each track's selected model. Labels show players alive (CT v T), and the grey line marks the first state after the plant.

## 7 Discussion and limitations

{{x:para_discussion_1}}

The comparison with version 1.0 is itself a finding about how such comparisons go wrong. Three ordinary choices, each defensible when made, produced a result that overstated the value of the player-level representation: a distance feature that happened to be blind on one map, a single configuration for a model whose best configuration depends on the amount of data, and intervals that treated the fitted models as fixed. None was visible in the pooled headline. The first appeared only when the gap was examined map by map against the map geometry, and the second only when the baseline was tuned at the smaller scale. A comparison between representations can therefore be trusted only as far as its weaker side has been given a fair configuration.

Unlike ESTA [4], where an aggregate MLP beat both set models, the set models here are ahead of the tuned MLP at every scale. The smallest training scale of CS2RB, between {{x:rec20_min}} and {{x:rec20_max}} recordings per map, is close to the size of ESTA's per-map data, so the amount of data does not explain the difference between the two studies. They differ in game, sampling rate, features and model settings, and this difference cannot be attributed to any one cause.

The benchmark uses single states at about five-second intervals. It does not include weapons, armour, utility, money after freeze end, sound or view dynamics within the interval, and aggregate models in earlier work [4, 8] had several of these. The conclusions therefore concern the value of player positions in a state description that lacks other important information, and could differ in a richer one. The set models receive more information and a different architecture than the aggregate models, so the main comparison is between complete systems, and the same-architecture check separates the two only partly.

The comparison is also uneven in the other direction from version 1.0. The aggregate models are now tuned at every scale and the set models are not. Tuned set models, or set models that mask dead player tokens rather than pooling and attending over all ten slots (Appendix C), might recover some of the advantage, so the figures in this version are better read as what small untuned set models achieve against tuned aggregate models than as an upper limit on the value of the representation. The search grids are also small. The chosen XGBoost depth lies inside its grid on every cell, but the MLP search chose its largest width on {{x:n_mlp_256}} of the 21 cells (Table B2), so a wider network might do better. The height summaries are simple, and a level-aware distance to each site was not tried.

The generality of the results is bounded. They come from one corpus and one nested ordering of training matches, with three training scales spanning a factor of five. Each map has its own model, so no model sees more than about 39,000 training rounds, and a model trained across maps would extend the range. The holdout extends the evaluation to five further weeks of play on six maps, but it is a short window close to the training period. Differences between maps combine layout, sample size, teams and period. The eligibility rules cannot see bomb defusals, leaving about 0.7% of states in the seconds after a defusal. The plant flag is missing from every state after the stored plant timestamp in {{x:pf_missing_round_share}} of the rounds that could be checked, nearly all of them the first round of a map, although removing the rounds in which this can be identified changes the full-scale gap by no more than {{x:pf_max_shift}} × 10⁻³ (Section 5.7). Finally, the changes in this version were chosen with knowledge of the test period, which is why the holdout carries the confirmatory weight, and the seed ensembles of Section 6 were examined on the test period without a validation-based selection.

## 8 Conclusion

{{x:para_conclusion}}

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

{{t:all_models}}

**Table B2. Chosen aggregate configurations**, selected on validation loss for each map and scale, with the model's test loss under the version 1.0 features and settings and under this version's (mean of four seeds). For XGBoost, "lr" is the learning rate and "mcw" the minimum child weight. For the MLP, α is the L2 penalty.

{{t:settings}}

**Table B3. What the two corrections do to the aggregate models**, seven maps pooled, change in test log loss × 10⁻³ (95% interval including seed variation). Negative values are improvements.

{{t:aggregate_changes}}

**Table B4. Effect of the height summaries by map**: change in full-scale test log loss × 10⁻³ at the version 1.0 settings (95% interval including seed variation), beside the horizontal distance between the map's two bombsite centres in game units.

{{t:height_by_map}}

**Table B5. Selected set model minus selected aggregate model by map**, test log loss × 10⁻³ (95% interval including seed variation).

{{t:per_map}}

**Table B6. Full-scale gap by game situation**, selected pair, all seven maps pooled (test log loss × 10⁻³, 95% interval including seed variation, last column: share of the total pooled advantage). The {{x:n_unknown_econ}} states of rounds without an economy record are too few for an interval and are omitted from the economy rows.

{{t:breakdown}}

**Table B7. States where the two full-scale ensembles disagree**: ensemble log loss of each model on those states, their difference (× 10⁻³, 95% match-bootstrap interval) and the share of those states where the set model's probability is closer to the outcome.

{{t:disagreement}}

**Table B8. Holdout results by map**: full-scale holdout log loss of each model (mean of four seeds) and the selected gap at 100% and its change from 20% (× 10⁻³, 95% interval including seed variation).

{{t:holdout_by_map}}

**Table B9. Sensitivity of the selected gap**, seven maps pooled, test period (× 10⁻³, 95% interval including seed variation). The last row was added after the holdout results were known.

{{t:sensitivity}}

**Table B10. Full-scale seed ensembles on the holdout**, six maps pooled: holdout log loss, and differences between ensembles × 10⁻³ (95% interval from holdout-match resampling).

{{t:holdout_ensemble_families}}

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
| Full-scale selected advantage 1.74 × 10⁻³ | {{a:T/selected/s1}} × 10⁻³ |
| Advantage "does not change detectably" with data, change +0.59 | Change {{g:T/selected/change}} |
| Advantage over XGBoost narrows by about 3.3 × 10⁻³ | Narrows by {{a:T/fixed/deepsets-xgboost/change}} to {{a:T/fixed/settransformer-xgboost/change}} × 10⁻³ once XGBoost is tuned at each scale |
| Nuke selected gap −4.73 × 10⁻³ (−4.63 refitted) | {{p:T/nuke_steps/v1.1 selected aggregate}} × 10⁻³ |
| Holdout full-scale selected advantage 1.73 × 10⁻³ | {{a:H/C1_C2_selected/s1}} × 10⁻³ |
| Advantage attributed in part to "the set architecture together with per-player health and alive status" | {{x:appendix_d_ablation}} |
| Advantage "concentrates before the bomb plant" | {{x:appendix_d_breakdown}} |
| ESTA described with 41,782 rounds | Round count removed, as it could not be confirmed against the ESTA paper |
| Related work of seven references | Two further CS:GO win-probability studies added [8, 9] |
