# CS2RB: Aggregate and Individual-Player Models for Round-Win Prediction in Counter-Strike 2

**William Bishop** · Independent researcher

Version 1.2 · December 2026 · Data: [https://doi.org/10.5281/zenodo.22970588](https://doi.org/10.5281/zenodo.22970588) · Code and results: [https://github.com/williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb)

*Version 1.2 corrects and extends the analysis of version 1.1. The dataset and the reported models are unchanged. Section 4.5 and Appendix D set out what changed and why.*

## Abstract

Round-win probabilities help analysts review Counter-Strike rounds. We ask how much describing every player adds to team summaries, and how this changes as training data grow. CS2RB contains 4,768,984 round states from 12,742 professional Counter-Strike 2 recordings, split by date. Aggregate models receive team summaries, whereas individual-player models (set models) also receive every player's position, view direction and velocity. With all training matches, the set model selected on validation data has a test prediction error (log loss) 0.98 × 10⁻³, or 0.2%, lower than the selected aggregate model (95% interval 0.11 to 1.86). On 1,536 later matches from six maps, under a protocol written before these aggregate models were scored there, the advantage is 0.61 (0.03 to 1.18) × 10⁻³. Refitting the aggregate models on a second system hardly changes these estimates but moves some intervals across zero. Between 20% and 100% of the training matches the advantage does not change detectably, narrowing by an estimated 0.45 (−0.82 to 1.72) × 10⁻³ on the test period and 0.82 (−0.01 to 1.66) on the later matches. Much of what player positions add comes from height on one map, Nuke, and their value elsewhere is unclear. The practical difference is small, as averaging both aggregate models comes within 0.63 × 10⁻³ of averaging both set models (0.33 on the later matches). The set models are small and, unlike the aggregate models, untuned, so what describing every player can add remains open. Version 1.0 reported 1.74 × 10⁻³, over less developed aggregate models.

## 1 Introduction

During a Counter-Strike round, an analyst can see that a kill, a bomb plant or a change in positioning alters the situation. A round-win model puts such changes on a common scale, estimating from the current state the probability that the defending side (CT) wins the round against the attacking side (T). T wins by eliminating CT or exploding a bomb planted at one of two bombsites, and CT by eliminating T before a plant, defusing the bomb or running out the clock. The estimates support the review of rounds and underlie approaches to valuing player actions [1, 2].

Team summaries of the state capture players alive, total health, equipment and distances to the bombsites. An individual-player description also keeps who is standing where, facing which direction and moving how fast. Those details can separate situations whose team summaries look alike, but a model has to learn from data how they relate to the outcome.

**How does the predictive advantage of individual-player models over aggregate models change as training data grow?** Earlier results differ. On the ESTA dataset of Counter-Strike: Global Offensive (CS:GO), a multilayer perceptron (MLP) with aggregate features had a lower log loss, a measure of the error of predicted probabilities, than the individual-player models tested [3], whereas on a larger collection of CS:GO recordings the lowest loss came from a graph attention model that combined the players with aggregate features [4]. In CS2, a graph network of the players had a lower log loss than tabular models on 114 matches [2]. How the comparison changes with the amount of training data was left open.

CS2RB examines this in Counter-Strike 2 (CS2), with one corpus, common evaluation states and nested subsets of the training matches. On each of seven maps, the fixed arenas in which the game is played, it compares two aggregate models (XGBoost, a gradient-boosted tree model, and an MLP) with two individual-player models (Deep Sets and a Set Transformer), called *set models* because they treat the players as an unordered set. The set models receive 28 team features and one vector per player. The aggregate models receive the same 28 features and six more that summarise player height, which the set models can read from the player vectors.

The paper makes four contributions. The first is a corpus of 4,768,984 live round states from 12,742 professional map recordings, screened by rules that were checked against raw recordings, with a file that marks rounds with known data faults. The second is a comparison protocol with chronological partitions, four seeds per model, and settings and models chosen on validation data. The third is the result that, with all training matches, the set model selected on validation data has a log loss 0.98 × 10⁻³ (95% interval 0.11 to 1.86) lower than the aggregate model selected in the same way, and that no change of this advantage is detected as training data grow. The fourth is a check on 1,536 later matches, under a protocol written before the final aggregate models were scored on them, where the advantage is 0.61 (0.03 to 1.18) × 10⁻³.

## 2 Related work

Xenopoulos et al. [1] built a round-win model over aggregate CS:GO states and valued damage events by the change in its predicted probability. Their test matches were played after all their training matches, a precedent that CS2RB follows. Work on economic decisions predicts the winner of the map, not of the round, from the state at the start of a round [5]. A comparison of professional and amateur play named team health and equipment value among the important features [6], and Xia et al. [7] reported that gradient boosting outperformed simpler models on professional Dust2 matches. Gradient boosting on hand-built features is therefore a natural baseline.

Other studies describe every player. On 9,414 CS:GO recordings, Xenopoulos and Silva [4] reported a log loss of 0.4276 for a graph attention model with aggregate inputs, against 0.4351 for the aggregate inputs alone, while a graph convolutional model with the same aggregate inputs reached 0.4357. These values come from one split, without intervals. On 114 professional CS2 matches on Inferno, Szmida and Toka [2] reported a log loss of 0.4587 for a temporal graph network of the players, against 0.4688 for logistic regression and 0.5353 for XGBoost on tabular features. Their network also received the preceding five seconds of play and player ratings from the previous year, and no intervals are given.

Two later studies of CS2 found smaller differences between model families. On 220 professional Inferno matches, Huang et al. [8] found no detectable difference in AUC, a measure of how well forecasts rank the states, between a player-graph attention network and logistic regression on engineered features, and expected the network to gain with about ten times more matches. On team-level features from 764 map recordings, Čech [9] reported log losses of 0.4272 for XGBoost and 0.4294 for a neural network, a small difference but larger than the main gap of this paper. Qu et al. [10] used the version 1.0 data and predictions of CS2RB to study when a live forecast should be refreshed, and the model comparison that they quote has since been revised (Appendix D).

ESTA is the closest dataset and comparison [3]. It holds 1,558 professional CS:GO recordings with 41,782 rounds [11] and 7.9 million frames sampled at 2 Hz. On each of the seven maps of its benchmark, with 132 to 289 recordings per map, an aggregate MLP had a lower log loss than both Deep Sets and Set Transformer. CS2RB has 8.2 times as many recordings and 6.5 times as many rounds, but samples them only about every five seconds and lacks the current equipment value, armour and grenade counts of ESTA's aggregate features. The losses of the two studies therefore cannot be ranked against each other.

## 3 The CS2RB dataset

### 3.1 Corpus and sampling

A match is played on one or more maps, each with its own recording, and every map consists of many rounds. CS2RB covers 5,725 professional CS2 matches played between 22 January and 18 August 2026, giving 12,742 map recordings with 273,053 rounds and 4,768,984 states (Table 1). The source is the public match recordings (demos) linked from HLTV.org, parsed with awpy [12] and demoparser2 [13] into position files holding about one observation per player per second.

The end of freeze time, the buying period in which players cannot move, is estimated as the first observation with player movement. From there, every fifth observation is kept, giving a state about every five seconds for up to 155 s of round time. Against the freeze-end timestamps of 34,299 rounds, stored only from 21 July 2026 on, the estimate is late by a median 0.58 s, and 99.98% of estimates are within 2 s. This check does not cover rounds whose recording starts late (Section 3.4).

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

Most of these matches are below the top level of the game. By the HLTV ranking at the time, both teams are in the top 100 in 23% of them, at least one team is unranked in 25%, and 69% were played online. Matches between two top-30 teams are nearly absent before 11 June 2026, because almost all of them had been processed with an earlier parser that kept no player positions. They make up 0.1% of the training recordings against 4.6% in the test period (Appendix E). Overpass left the competitive map pool on 8 July 2026 and was replaced by Cache [14], which CS2RB does not cover.

Every state of a round shares that round's outcome, so a model has at most as many independent outcomes as training rounds, between about 15,600 (Overpass) and 38,700 (Dust2) with all training matches and about a fifth of that with 20% of them.

### 3.2 State representations

The released aggregate representation has 28 features. Nine describe the state of the round: alive count and total health per side, elapsed time, whether the bomb is planted (the *plant flag*), plant site as two indicators and time since the plant. Five describe the economy: freeze-end equipment value per side, its buy class (one of four ranges of that value, or a class of its own for pistol rounds, the first of each half) and a pistol-round indicator (rounds 1 and 13 of the recording's own count). The other 14 summarise where the players are: each side's minimum and mean distance to each bombsite centre, its number of players on a bombsite, and the spread of its players, horizontally and in height. Bombsite centres are estimated only from training-period recordings.

The distances are straight lines in x and y only, whereas Xenopoulos et al. [1] argued for path distance. On Nuke, the bombsites are stacked, with centres only 393 game units apart against 1,539 to 2,885 on the other maps (Table B4), so horizontal distance says little about which site a player is near. The aggregate models therefore receive six height features as well, each side's mean, minimum and maximum height of living players, bringing their input to 34 features.

The individual-player representation adds ten player slots, five per side. Each slot records side, x/y/z position, sine and cosine of view yaw, health, an alive flag, and horizontal velocity since the previous observation. "Player positions" stands for the position, view direction and velocity in these slots, all zero for dead players. No player identifiers are included, and slot order does not affect the predictions of the set models.

### 3.3 Live states only

Recordings continue for several seconds after a round is decided, and including them would reward models for recognising finished rounds. CS2RB therefore excludes a state when it shows that the round is over:

- no CT player is alive,
- no T player is alive and no bomb is planted,
- the bomb was planted at least 40 s ago (it explodes after about 41 s),
- at least 115 s have elapsed without a plant (the time limit of a round).

It also excludes states with more than five living entities on one side, usually because of a coach, and the 86 rounds without any observed player movement. The rules for single states use only information available at the moment of that state. Together the rules remove 328,264 states (6.4%) and no whole match.

We validated the rules against the exact events of 962 rounds from 48 surviving raw recordings (Appendix E). They keep 16,730 of the 16,747 live states and remove 91% of the 1,309 states after the decision. All but one of the remaining 121 (0.72% of the kept states) follow a bomb defusal, which the state features cannot show. Their effect is tested in Section 5.7 by removing the last 10 s of each round's recording.

### 3.4 Known data faults

Checks made after fitting the models led us to mark 4.5% of the corpus rounds and 3.4% of the holdout rounds (later matches, Section 5.6) with data-quality flags in `evidence/quality_flags.parquet`. The state tables and the reported models are unchanged, and Section 5.7 tests the effect of leaving these rounds out. Table E1 lists the flags and Appendix E further, unmarked faults.

The stored plant site is wrong in 5,305 of the 135,406 planted corpus rounds that could be checked (3.9%), most often on Nuke, and in none of the 34,149 checked in the holdout, because the site was inferred from player positions for most corpus recordings and taken from the bomb event in later ones. Equipment is missing but stored as zero for both sides in 4,202 corpus rounds. In 1,612 corpus rounds, nearly all of them the first of a map, the recording is marked as starting after freeze time. In all but four the round clock starts too late, and the equipment record and any plant flag are missing. The plant flag never appears in 635 corpus rounds that ended by explosion or defusal, nearly always because the plant time is missing or the recording breaks off early.

## 4 Experimental design

### 4.1 Task, metric and partitions

For a state *x* in a round with outcome *y* (1 if CT wins), a model estimates P(*y* = 1 | *x*). The primary metric is log loss, the mean of −ln(*q*), where *q* is the probability that the model gave to the outcome that occurred. It is lower for better forecasts, and probabilities are clipped to [10⁻⁶, 1 − 10⁻⁶]. As losses average over states, rounds with more states carry more weight.

Each map has its own model. Within a map, the 70th and 85th percentiles of the match timestamps divide training, validation and test, so all states of a match stay in one partition and every test match is later than every training and validation match (Appendix A). Because roles are assigned per map, 493 of the 5,725 matches have different roles on different maps, although no model is trained and tested on the same match.

### 4.2 Models

The two aggregate models, XGBoost [15] and an MLP with two hidden layers from scikit-learn [16], receive the 34 aggregate features of Section 3.2. Both are tuned on validation log loss, separately for every map and training scale, in small searches with one seed.

The two set models are small versions of Deep Sets [17], which encodes each player separately and pools the encodings by mean and maximum, and of the Set Transformer [18], in which players attend to one another in two self-attention blocks before mean pooling. Both combine the pooled players with the 28 released features. They are the models of version 1.0, scored through their archived predictions, and unlike the aggregate models they were never tuned. Appendix C gives all settings, and Table B2 the chosen ones.

### 4.3 Training scales, seeds and selection

Training matches are ordered by date and match ID and permuted once with seed 42, and the first 20%, 50% and 100% of them (100% is called *full scale*) form nested subsets, the same for every model. The validation matches are the same, in full number, at every scale. At 20% they outnumber the training matches on every map (154 to 389 against 144 to 363), so tuning, stopping and selection there rest on more data than a study of that size would have. Each model is fitted with four random seeds (7, 123, 2024 and 31337) on every map and scale and scored by the mean of the four test losses. The reported MLP fits used one order of the training rows in every epoch after the first (Appendix C), so two further sets draw a new order in every epoch (the *reshuffled MLP fits*, Section 5.7).

We report all four pairs of an aggregate model and a set model. As a single summary, the *selected* pair of each map and scale takes the aggregate model and the set model with the lower mean validation loss. Test data never choose a setting or a model here, although they influenced how the aggregate models were corrected (Section 4.5).

### 4.4 Uncertainty

The *gap* is the set model's loss minus the aggregate model's loss, so a negative gap is an *advantage* of the set model, and the selected gap is that of the selected pair. The *change* is the gap at 100% of the training matches minus the gap at 20%. A positive change thus means that the advantage narrows. Both are given × 10⁻³ with 95% intervals that cover the sampling of test matches and the variation between training runs [19]. For the first, whole test matches are resampled 10,000 times, a match on several maps being resampled as one unit, and the standard deviation of the estimates is taken. For the second, the estimate is computed for each of the four seeds, and the standard deviation of the four values is divided by two. The two standard errors are combined in quadrature and multiplied by a *t* quantile (Appendix C). Where an interval includes zero, no difference is detected, which does not show that the models are equally good.

The seed component rests on four runs and on pairing the fits of two models that share a seed, which is arbitrary. With random pairings, the interval of the full-scale gap would include zero in 1% of cases on the test period and in 28% on the holdout. A check that does not depend on the pairing (Appendix C) leaves both intervals below zero, at −0.98 [−1.75, −0.21] and −0.61 [−1.19, −0.03]. However, four of the 91 intervals that it covers in Tables 3, 4, 5 and 7 move across zero. As such, an interval that ends close to zero is best read as borderline.

The intervals treat matches as independent, although many teams play several. They take the tuned settings and selected families as fixed, describe one corpus and one nested ordering of training matches, and are not adjusted for the number of comparisons. Those for ensembles (Tables 9, B7 and B10) cover match resampling only, and Section 6 states what seed variation adds.

### 4.5 How this version was produced

Version 1.0 (September 2026) introduced the dataset and the set models, version 1.1 (December 2026) corrected the aggregate models, and version 1.2 adds checks and corrects statements without refitting any reported model. The aggregate models were corrected with knowledge of what version 1.0 had found on the test period, so the test-period results are not a clean estimate, and the holdout carries the confirmatory weight. By the author's records, which the public history cannot confirm, version 1.0 had fixed its protocol, code and selection rule before its corpus was built, and the partitions before its first model was fitted, although an earlier, unreleased study had already used the same test period. Version 1.0 reported a full-scale advantage of 1.74 × 10⁻³, and a smaller one of 1.36 (0.69 to 2.05) against aggregate models tuned at full scale. Our review of version 1.0 on 28 November 2026 found that the site distances ignored height, and tried three changes on the test period. Height features and tuning XGBoost at the 20% scale lowered the test loss and were adopted, whereas per-player health summaries raised the validation loss and were dropped.

A protocol note dated 29 November 2026 (`benchmark/v1_1/PROTOCOL_v1.1.md`) fixed the features, tuning grids, selection rule, interval method and four checks before any corrected model was scored on the holdout. Unlike the version 1.0 holdout protocol, it was not public at the time. A draft with the holdout results was public from 6 December and the note itself from 22 December, so its date rests on the author's records. The review had already obtained a full-scale gap of −0.94 × 10⁻³ for almost the same pair of models as in Section 5.1. The main result was thus largely known when the note was written. The holdout losses of the version 1.0 models, set models included, were known as well, and after the note was written a test of the scoring code printed the mean holdout losses of the tuned XGBoost and MLP on Nuke at 20%, from which no decision followed.

Every analysis other than the four checks fixed in the note (Table 6) is descriptive. Appendix C lists those that the note does not mention, among them the gain from player positions (Table 5) and every ensemble (Section 6), and says which were first computed after the holdout results were known. Every result in `results/v1_2/` is of that kind, including the reference models, the refits on a second system and the reshuffled MLP fits. In the tables and figures outside Appendix D, every result of the version 1.0 aggregate models comes from refits made for version 1.1 (Appendix C).

## 5 Results

### 5.1 The full-scale advantage

At full scale, the test log loss of the selected set model is 0.98 (0.11 to 1.86) × 10⁻³ lower than that of the selected aggregate model (Tables 2 and 3). This advantage is about 0.2% of the loss and 57% of the 1.74 × 10⁻³ that version 1.0 published. Its interval excludes zero by a small margin, and whether it does so depends on the particular fits (Section 5.7) and on the maps that are pooled. When any one map is left out, the advantage lies between 0.76 and 1.25 × 10⁻³, but in four of the seven cases (Ancient, Nuke, Anubis and Overpass) the interval reaches past zero, by at most 0.17.

Two corrections to the aggregate models separate this result from that of version 1.0 (Table 3, Figure 1). Against the aggregate models of version 1.0, refitted for this comparison (Section 4.5), the advantage is 1.75 (0.84 to 2.67) × 10⁻³. Giving them the six height features reduces it to 1.31 (0.53 to 2.09), and tuning them as well reduces it to the figure above. For XGBoost, the height features lower the pooled loss by 0.52 (0.29 to 0.75) × 10⁻³, with 77% of that from Nuke, where one bombsite lies above the other (Section 3.2), and tuning lowers it by a further 0.60 (0.31 to 0.88). For the MLP, no pooled effect of either correction is detected (Table B3).

**Table 2. Full-scale test log loss** (mean of four seeds ± seed SD). The aggregate models use the 34 features and the tuned configurations. An asterisk marks the aggregate model and the set model selected on validation loss. Table B1 gives the losses at every training scale, and Table B11 those pooled over the maps.

| Map | XGBoost | MLP | Deep Sets | Set Transformer |
|---|---:|---:|---:|---:|
| Dust2 | 0.4505 ± 0.0002* | 0.4520 ± 0.0008 | 0.4504 ± 0.0005 | 0.4505 ± 0.0005* |
| Mirage | 0.4483 ± 0.0002* | 0.4500 ± 0.0005 | 0.4489 ± 0.0004 | 0.4486 ± 0.0005* |
| Inferno | 0.4594 ± 0.0002* | 0.4610 ± 0.0018 | 0.4585 ± 0.0006 | 0.4591 ± 0.0010* |
| Ancient | 0.4469 ± 0.0002* | 0.4478 ± 0.0014 | 0.4462 ± 0.0013 | 0.4452 ± 0.0006* |
| Nuke | 0.4486 ± 0.0002* | 0.4499 ± 0.0007 | 0.4484 ± 0.0009 | 0.4470 ± 0.0009* |
| Anubis | 0.4491 ± 0.0002* | 0.4471 ± 0.0006 | 0.4459 ± 0.0020* | 0.4458 ± 0.0014 |
| Overpass | 0.4501 ± 0.0001 | 0.4504 ± 0.0012* | 0.4486 ± 0.0007 | 0.4481 ± 0.0005* |

**Table 3. The full-scale gap as the aggregate models are corrected.** Selected set model minus selected aggregate model at 100% of the training matches, test log loss × 10⁻³ (95% interval including seed variation), for the seven maps pooled (711,651 states from 1,048 matches) and for Nuke. The models of version 1.0 are refits (Section 4.5). In the last row the aggregate model is selected again on validation loss, which changes it on Anubis from the MLP to XGBoost.

| Selected aggregate model in the comparison | Seven maps | Nuke |
|---|---:|---:|
| Version 1.0 aggregate models (28 features) | −1.75 [−2.67, −0.84] | −4.63 [−6.59, −2.67] |
| Height features added (34 features, version 1.0 settings) | −1.31 [−2.09, −0.53] | −2.15 [−3.96, −0.34] |
| Height features added and tuned (34 features) | −0.98 [−1.86, −0.11] | −1.56 [−3.29, +0.18] |

![Figure 1. Dot plot with intervals in two panels, all seven maps pooled and Nuke alone. In both panels the gap between the selected set model and the aggregate model moves towards zero when height features are added to the aggregate models, and again when they are also tuned. The last interval lies below zero for the pooled maps and includes zero for Nuke.](figures_v1.2/figure1_steps.png)

**Figure 1. The full-scale gap as the aggregate models are corrected**, (a) for the seven maps pooled and (b) for Nuke. Each row compares the selected set model with a different selected aggregate model: that of version 1.0, the same model family and settings with the height features added, and the corrected model with height features and tuning, selected again on validation loss. Points are four-seed means, with their values printed above, and bars are 95% intervals including seed variation. The grey line marks zero, and left of zero favours the set model.

### 5.2 How the gap changes with training data

No change in the selected advantage is detected between the smallest and the largest training scale (Table 4, Figure 2). The selected gap is −1.44 × 10⁻³ at 20% of the training matches, −0.91 at 50% and −0.98 at 100%, a change of +0.45 [−0.82, +1.72]. This interval excludes a widening as large as the full-scale advantage. However, it includes a narrowing as large as the advantage estimated at 20%, so the result is no evidence that the advantage is constant. The selected aggregate model also differs between scales, as validation loss selects the MLP on five of the seven maps at 20% and XGBoost on six at 100%.

Against tuned XGBoost alone, the advantage of both set models narrows, with a change of +1.32 [+0.34, +2.29] for Deep Sets and +1.40 [+0.43, +2.37] for the Set Transformer, and at full scale the interval of the Deep Sets gap includes zero (−0.61 [−1.42, +0.20]). Against the tuned MLP no narrowing is detected, and both set models are ahead of it at every scale. Tested directly, the advantage over XGBoost narrows by 1.17 (−0.50 to 2.84) × 10⁻³ more than the advantage over the MLP, but the interval includes zero. On the later matches (Section 5.6) the figure is 1.36 (0.04 to 2.67), and with the reshuffled MLP fits the interval excludes zero on both periods (Table D1, row on XGBoost and the MLP as data grow). Thus the two aggregate models appear to respond differently to more data.

Without the two corrections the change against XGBoost would be more than twice as large, at +3.43 [+2.37, +4.49] × 10⁻³ for Deep Sets and +3.51 [+2.44, +4.58] for the Set Transformer. The search at 20% chooses much shallower trees than version 1.0 used (Table B2), and tuning lowers the test loss of XGBoost by 2.82 (2.26 to 3.38) at that scale, against 0.60 at 100%.

At full scale the tuned XGBoost has a lower loss than the tuned MLP by 1.01 (0.29 to 1.73) × 10⁻³, but this margin depends on the particular fits, as it is 0.58 (−0.18 to 1.34) with the reshuffled MLP fits. At 20% neither is detectably ahead (Table B3).

**Table 4. Set model minus aggregate model at each training scale**, test log loss × 10⁻³ (95% interval including seed variation), seven maps pooled. Negative gaps favour the set model, and a positive change means that the advantage of the set model narrowed. The selected pair is the set model and the aggregate model with the lower validation loss, and the last row takes the aggregate model from those of version 1.0.

| Pair | Gap at 20% | Gap at 50% | Gap at 100% | Change, 20% → 100% |
|---|---:|---:|---:|---:|
| **Selected pair** | −1.44 [−2.39, −0.48] | −0.91 [−1.92, +0.11] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
| Deep Sets − XGBoost | −1.93 [−3.10, −0.75] | −0.53 [−1.42, +0.36] | −0.61 [−1.42, +0.20] | +1.32 [+0.34, +2.29] |
| Deep Sets − MLP | −1.77 [−2.98, −0.56] | −1.21 [−1.78, −0.65] | −1.62 [−2.21, −1.04] | +0.15 [−1.44, +1.74] |
| Set Transformer − XGBoost | −2.37 [−3.54, −1.20] | −1.28 [−2.25, −0.31] | −0.97 [−1.73, −0.20] | +1.40 [+0.43, +2.37] |
| Set Transformer − MLP | −2.21 [−3.18, −1.24] | −1.97 [−3.12, −0.82] | −1.98 [−2.52, −1.44] | +0.23 [−1.12, +1.58] |
| *Selected pair, v1.0 aggregate models* | −2.35 [−3.25, −1.44] | −2.30 [−3.37, −1.22] | −1.75 [−2.67, −0.84] | +0.59 [−0.83, +2.01] |

![Figure 2. Line chart in three panels of the gap at 20%, 50% and 100% of the training matches. Against tuned XGBoost both set models are furthest below zero at 20% and closer to it at 50% and 100%. Against the tuned MLP both stay well below zero at every scale. In the panel for the selected models, the gap is smaller against the corrected aggregate models than against those of version 1.0 at every scale.](figures_v1.2/figure2_scaling.png)

**Figure 2. Set-model minus aggregate-model test log loss (× 10⁻³) against the share of training matches**, seven maps pooled. Panels (a) and (b) compare each set model with one tuned aggregate model, and panel (c) compares the selected set model with the selected aggregate model of version 1.0 and with the corrected one. Points are four-seed means and bars are 95% intervals including seed variation. Below zero favours the set model. Points are offset horizontally for legibility.

### 5.3 Maps

Nuke holds 16% of the test states and supplied 43% of the full-scale gap against the aggregate models of version 1.0. There the height features lower the full-scale loss of XGBoost by 2.48 (1.72 to 3.23) × 10⁻³ and that of the MLP by 1.98 (0.87 to 3.08), whereas no effect is detected on any of the other six maps (Table B4).

Against the corrected aggregate models, the full-scale gap has an interval below zero on Ancient and Overpass, but no longer on Nuke (Table 3), and no map shows a detectable change with training data (Table B5). The map-level intervals are wide, with half-widths between 1.6 and 3.5 × 10⁻³ at full scale, so these results cannot tell on which maps the individual-player description helps.

### 5.4 What player positions contribute

Both set models were also fitted without player positions, at 20% and 100% of the training matches, with the position, view direction and velocity of every player set to zero. These versions still receive each player's side, health and alive flag and the 28 released features, which summarise where the players are but give only the spread of a side's height, not its level.

At full scale, player positions lower the test loss of Deep Sets by 0.89 (0.52 to 1.25) × 10⁻³ and that of the Set Transformer by 0.85 (0.47 to 1.24), whereas at 20% no gain is detected (Table 5). The full-scale gain is found again on the later matches (Table B12).

On the test period, the growth of this gain with training data is itself detectable, at 0.98 (0.58 to 1.38) × 10⁻³ for Deep Sets and 0.78 (0.24 to 1.33) for the Set Transformer. Over the same range, the models without player positions lose ground to the selected aggregate model, by 1.32 and 1.21. The gap of each set model thus combines two opposite movements. Without Nuke the changes are smaller, and in the reported fits only the growth for Deep Sets and the ground that both models lose to XGBoost alone are still detected (Table 5).

Much of the full-scale gain comes from Nuke, an estimated 56% of it for Deep Sets and 74% for the Set Transformer on the test period, and on both periods it is detectably larger there than on the other maps (Table B12). Much of the gain on Nuke is height, which a team summary can give as well. When the models without player positions receive the six height features too, the test-period gain there falls from 3.03 to 0.28 (−0.83 to 1.38) × 10⁻³ for Deep Sets and from 3.87 to 1.36 (−0.15 to 2.88) for the Set Transformer, and is no longer detected. For Deep Sets, the only set model refitted with these features on every map, the gain over all maps falls from 0.89 to 0.29 (−0.19 to 0.78), and on the later matches from 0.72 to 0.09 (−0.20 to 0.39). Away from Nuke, a gain is detected only for Deep Sets on the test period, at 0.47 (0.04 to 0.90) × 10⁻³, and not once the height features are added.

On Nuke the models without player positions are behind the selected aggregate model on both periods, with test-period gaps of +2.82 [+0.91, +4.73] for Deep Sets and +2.31 [+0.57, +4.05] for the Set Transformer, although one of the two sets of reshuffled MLP fits does not detect the latter. With the height features no deficit is detected. On the test period no difference is detected over the other six maps together or over all seven, so the pooled figure averages two situations that differ detectably. The same holds for the reported fits on the later matches, but with the reshuffled MLP fits three of four intervals without Nuke favour the models without player positions (Table B12). The results therefore do not show how much of the advantage on the other maps comes from player positions.

At 20% of the training matches, the Set Transformer without player positions is ahead of the selected aggregate model by 1.35 (0.42 to 2.28) × 10⁻³, whereas for Deep Sets the interval ends just above zero with the reported fits (Table 5) and just below it with the reshuffled MLP fits. Per-player health summaries did not help the aggregate models at either scale (Table D1, row on health summaries), giving no sign that the lead comes from individual health values.

**Table 5. What player positions contribute**, test log loss difference × 10⁻³ (95% interval including seed variation). "Without player positions" is the same architecture with the position, view direction and velocity of every player set to zero. Negative values favour the model named first, and a positive change means that this model lost ground. XGBoost is the tuned model. The changes, and the rows without Nuke apart from the gain at 100%, were computed after the holdout results were known. With the reshuffled MLP fits, Deep Sets without player positions minus the selected aggregate model at 20% is −0.94 [−1.79, −0.08] and −0.88 [−1.71, −0.05] on the seven maps, and the interval of its change also excludes zero on the maps other than Nuke, at +1.17 [+0.13, +2.21] and +0.98 [+0.06, +1.89]. Table B12 gives Nuke alone and the holdout.

| Comparison | Maps | 20% | 100% | Change, 20% → 100% |
|---|---|---:|---:|---:|
| Deep Sets, with − without player positions | Seven maps | +0.09 [−0.27, +0.46] | −0.89 [−1.25, −0.52] | −0.98 [−1.38, −0.58] |
|  | Without Nuke | +0.30 [−0.09, +0.69] | −0.47 [−0.90, −0.04] | −0.77 [−1.22, −0.32] |
| Set Transformer, with − without player positions | Seven maps | −0.07 [−0.73, +0.59] | −0.85 [−1.24, −0.47] | −0.78 [−1.33, −0.24] |
|  | Without Nuke | +0.13 [−0.67, +0.93] | −0.27 [−0.84, +0.30] | −0.40 [−1.41, +0.61] |
| Deep Sets without player positions − selected aggregate model | Seven maps | −1.07 [−2.18, +0.04] | +0.25 [−0.50, +1.00] | +1.32 [+0.15, +2.49] |
|  | Without Nuke | −1.36 [−2.48, −0.25] | −0.25 [−1.01, +0.52] | +1.11 [−0.14, +2.37] |
| Set Transformer without player positions − selected aggregate model | Seven maps | −1.35 [−2.28, −0.42] | −0.14 [−0.93, +0.65] | +1.21 [+0.06, +2.36] |
|  | Without Nuke | −1.47 [−2.57, −0.37] | −0.62 [−1.45, +0.22] | +0.86 [−0.32, +2.03] |
| Deep Sets without player positions − XGBoost | Seven maps | −2.02 [−3.12, −0.92] | +0.28 [−0.47, +1.02] | +2.30 [+1.38, +3.21] |
|  | Without Nuke | −2.23 [−3.45, −1.02] | −0.22 [−1.00, +0.56] | +2.02 [+0.96, +3.07] |
| Set Transformer without player positions − XGBoost | Seven maps | −2.30 [−3.36, −1.23] | −0.12 [−0.90, +0.67] | +2.18 [+1.25, +3.11] |
|  | Without Nuke | −2.34 [−3.53, −1.16] | −0.59 [−1.44, +0.27] | +1.76 [+0.66, +2.85] |

### 5.5 Where the advantage sits

The advantage is clearest in the middle of the round (Figure 3, Table B6), although the situations overlap and no cause was tested. The selected gap is −1.82 [−2.95, −0.69] between 60 and 90 s after freeze end and −2.25 [−3.43, −1.07] with six or seven players alive, and both intervals are below zero against XGBoost and the MLP separately, on the later matches, and with the reshuffled MLP fits. The test-period advantage is largest where the equipment of T is worth at least 10,000 dollars more (−4.02 [−6.48, −1.56]), whereas on the later matches it is detected there with only one of the two sets of reshuffled MLP fits, and not with the reported ones (−1.55 [−3.40, +0.29]).

In the first 15 s no selected advantage is detected on the test period (+0.11 [−0.69, +0.90]), and on the later matches the reported aggregate models are ahead (+1.11 [+0.43, +1.80]), as in pistol rounds. This depends in part on the aggregate family, as against the reported MLP fits alone the set model is ahead in these 15 s of the test period (−1.05 [−1.82, −0.28], Table B6), though not detectably on the later matches. Player positions do not detectably lower the loss of either set model in these 15 s, whereas between 60 and 90 s they lower it on both periods, on the test period by 1.58 (0.94 to 2.22) × 10⁻³ for Deep Sets and 1.44 (0.80 to 2.08) for the Set Transformer.

Whether the advantage is larger before the bomb plant than after it is undecided. The difference, before minus after, is −1.54 [−2.92, −0.15] on the test period and −0.57 [−1.52, +0.39] on the later matches. With the reshuffled MLP fits the interval of this difference excludes zero in only one of four cases, on the later matches. Once the states with a single player alive are left out, it includes zero with the reported and with the reshuffled MLP fits. In these 4,407 states (0.6% of the test period) one CT player faces a planted bomb with no T player alive, and the selected gap favours the aggregate model (+19.18 [+10.20, +28.17]). The same holds on the later matches and with the reshuffled MLP fits, although one of these intervals just includes zero. The set model is also behind with two or three players alive (+2.35 [+0.07, +4.64]), but not detectably on the later matches or with the reshuffled MLP fits.

![Figure 3. Dot plot with intervals of the full-scale gap by game situation, in five groups: bomb phase, players alive, total players alive, time since freeze end and economy. Most points lie below zero, furthest where the T side is much the richer side. The interval lies above zero in only two situations, with two or three players alive and with one player alive.](figures_v1.2/figure3_breakdown.png)

**Figure 3. Full-scale gap by game situation** (selected set model minus selected aggregate model, test period, seven maps pooled). Points are four-seed means and bars are 95% intervals including seed variation. Left of zero favours the set model. The solid grey line marks zero and the dashed grey line marks the gap over all states. The situations overlap and describe one test period. The one with a single player alive lies beyond the axis and is given as text. Equipment stored as zero for both sides is treated as unknown. Table B6 gives the same situations against each aggregate model.

### 5.6 Later matches

The advantage is found again, with a smaller estimate, on 1,536 matches played after the corpus ends, on which no model was fitted, tuned or selected. The selected set model is ahead by 0.61 (0.03 to 1.18) × 10⁻³, against 0.86 (−0.02 to 1.74) on the same six maps of the test period. Version 1.0 had reported 1.73 (1.22 to 2.23) on these later matches (Table D1). Of the four checks fixed in the protocol note (Section 4.5), the three that carried a rule were met (Table 6).

This holdout contains every recording that we held on 26 September from matches of 19 August to 25 September 2026 on the six maps other than Overpass (Section 3.1). These are 3,182 recordings with 1,192,077 states, or 99% of the maps known to have been played (Appendix E). Three recordings are copies, two of them of test-period recordings, and without these the interval of the full-scale gap still excludes zero (Table E1).

As on the test period, no change of the selected advantage with training data is detected (Table 7, Figure 4). The change is +0.82 [−0.01, +1.66], and much smaller with the reshuffled MLP fits (Table B13). Against the tuned XGBoost the advantage of both set models narrows, and against the tuned MLP no narrowing is detected. The full-scale interval includes zero when Mirage, Ancient or Nuke is left out, and of the single maps only Ancient has an interval that excludes zero with the reported fits (Table B8).

**Table 6. Checks fixed in the protocol note** and their results on the later matches. Difference in log loss × 10⁻³ (95% interval including seed variation), six maps pooled except for C3. The aggregate models made their predictions for the later matches when they were fitted, and those of the set models are the ones archived with version 1.0. The comparisons were first computed on 29 November 2026, after the note was written and the file of test-period results was final (`results/v1_1/pre_holdout_state.txt`).

| Check | Result | Rule | Outcome |
|---|---:|---|---|
| C1. Selected gap at 100% | −0.61 [−1.18, −0.03] | Interval below zero | Met |
| C2a. Selected gap at 20% | −1.43 [−2.08, −0.78] | None, reported only |  |
| C2b. Change in the selected gap, 20% → 100% | +0.82 [−0.01, +1.66] | None, reported only |  |
| C3. Nuke, XGBoost at version 1.0 settings, 100%: with minus without height features | −2.70 [−3.35, −2.04] | Interval below zero | Met |
| C4. XGBoost with height features, 20%: tuned minus version 1.0 settings | −2.47 [−2.96, −1.99] | Interval below zero | Met |

**Table 7. The gap on later matches** (19 August to 25 September 2026), set model minus aggregate model, log loss × 10⁻³ (95% interval including seed variation), six maps pooled. The second row gives the same six maps of the test period, and the last row takes the aggregate model from those of version 1.0. The models are the same on both periods, so the results of the two periods share the variation between training runs and are not independent. With the reshuffled MLP fits the interval at 20% includes zero for Set Transformer − MLP in both sets and for Deep Sets − MLP in one.

| Pair | Gap at 20% | Gap at 50% | Gap at 100% | Change, 20% → 100% |
|---|---:|---:|---:|---:|
| **Selected pair** | −1.43 [−2.08, −0.78] | −1.02 [−1.93, −0.12] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |
| Selected pair, test period | −1.53 [−2.45, −0.60] | −0.86 [−1.82, +0.10] | −0.86 [−1.74, +0.02] | +0.67 [−0.64, +1.98] |
| Deep Sets − XGBoost | −1.64 [−2.63, −0.66] | −0.38 [−1.08, +0.31] | −0.26 [−0.83, +0.32] | +1.39 [+0.59, +2.18] |
| Deep Sets − MLP | −1.38 [−2.16, −0.61] | −1.03 [−1.62, −0.44] | −1.35 [−1.95, −0.75] | +0.03 [−1.06, +1.12] |
| Set Transformer − XGBoost | −1.82 [−3.14, −0.50] | −1.04 [−1.94, −0.14] | −0.56 [−1.11, −0.02] | +1.26 [+0.01, +2.51] |
| Set Transformer − MLP | −1.56 [−2.67, −0.44] | −1.69 [−3.03, −0.34] | −1.66 [−1.99, −1.33] | −0.10 [−1.12, +0.92] |
| *Selected pair, v1.0 aggregate models* | −1.82 [−2.83, −0.82] | −2.40 [−3.34, −1.46] | −1.71 [−2.34, −1.09] | +0.11 [−1.14, +1.36] |

![Figure 4. Line chart of the selected gap on six maps at 20%, 50% and 100% of the training matches, one line for the test period and one for the later matches. All six points lie below zero, both lines are closer to zero at 100% than at 20%, and the intervals of the two periods overlap at every scale.](figures_v1.2/figure4_holdout.png)

**Figure 4. The selected gap on the test period and on the later matches of the holdout**, by share of training matches, on the six maps that both periods contain. Points are four-seed means and bars are 95% intervals including seed variation. Below zero favours the set model. Points are offset horizontally for legibility.

### 5.7 Sensitivity checks

No check in this section reverses the full-scale advantage. As the same settings and seeds need not give the same models on another system, we refitted the selected aggregate models, but not the set models, three times on a second one (Table B13). The advantage stays between 0.92 and 0.98 × 10⁻³ on the test period and between 0.56 and 0.62 on the later matches, against the reported 0.98 and 0.61. However, the interval of the gap includes zero in one of the three refits on the test period and in two on the later matches. Without pairing of the seeds (Section 4.4) it does so in one refit only, on the later matches. Thus the evidence that the advantage differs from zero is marginal on both periods.

The two sets of reshuffled MLP fits give advantages of 0.89 and 1.17 on the test period and of 0.88 and 1.11 on the later matches, and all four intervals exclude zero. Three of these values are above the reported ones only because validation loss then selects the MLP on further maps (Table B13).

The change with training data is less stable (Tables B9 and B13). On the test period it is not detected with any set of fits. On the later matches its interval includes zero as reported and with the reshuffled MLP fits, but lies above zero in two of the three refits, when every round is weighted equally, when Mirage or Nuke is left out and, by only 0.001 × 10⁻³, when the three copied recordings are removed. Without pairing of the seeds it does so only when Nuke is left out. Thus whether the selected advantage narrows is undecided.

Four further checks score the reported models again (Table B9). One weights every round equally. The others leave out the last 10 s of each round's recording, the rounds that ended by an explosion or a defusal without a plant flag, and the rounds with any data-quality flag (Section 3.4). The full-scale interval stays below zero in all four on both periods, with or without pairing of the seeds. Leaving out all marked rounds, or any one of the ten groups in Table E1, moves the full-scale gap by at most 0.07 × 10⁻³, with every interval below zero. However, this tests the evaluation only, as the models were trained on these rounds.

## 6 Practical size of the difference

In single fits, averaged over all states, the selected set model is ahead by 0.98 × 10⁻³, only about 0.2% of the log loss. The selected aggregate model is ahead of a logistic regression on the same features by 12.14 × 10⁻³ and of a table of win rates by players alive and bomb plant by 58.15, more than ten and more than fifty times as much (Table B11).

As one forecast per state is more useful for round review than four, we average the four full-scale seed fits of each selected model (Table 8). The advantage is then larger, at 2.17 (1.48 to 2.86) × 10⁻³ or 0.5% of the loss, with an interval that covers the sampling of matches only (Section 4.4). Averaging favours the set models, lowering their loss by 1.50 and that of the selected aggregate models by only 0.32. Against the MLP ensemble, which has a lower loss than the XGBoost ensemble, the advantage is 1.30 (0.96 to 1.65).

With eight fits on each side, those of XGBoost and the MLP against those of Deep Sets and the Set Transformer, the advantage is 0.63 (0.22 to 1.05) × 10⁻³ on the test period, about 0.1% of the loss, and 0.33 (0.03 to 0.63) on the later matches (Tables 9 and B10). An approximate allowance for the variation between fits (Appendix C) widens the intervals to 0.13 to 1.14 and −0.06 to 0.72, so no lead over averaged aggregate models is established on the later matches. With the reshuffled MLP fits the advantage is smaller on both periods, and the widened interval on the test period includes zero with one of the two sets and stays only just above it with the other, which makes the lead marginal there.

The two selected ensembles are close on average, with an AUC of 0.860 for the set models against 0.859. Their forecasts differ by 2.8 percentage points on average and by ten points or more in 3.4% of states (fewer with the reshuffled MLP fits, Table B7), and 26% of rounds contain at least one such state. Most of the disagreement lies between trees and neural networks, as the XGBoost and MLP ensembles differ that much in 3.5% of states, and the set-model and MLP ensembles in only 0.9%. Where the two selected ensembles differ by ten points or more, the set models have the lower log loss, by 14.6 × 10⁻³ (5.7 to 23.6), but are closer to the outcome in only about half of these states (48.9%). An analyst who sees the two disagree thus cannot assume that the set model is right. In the two test-period rounds of Figure 5, drawn at random, both models move together.

**Table 8. Full-scale ensembles of the selected aggregate model and the selected set model**, four seed fits averaged, test period: log loss of the ensemble, mean log loss of the single fits, Brier score, expected calibration error (ECE) and AUC. The Brier score is the mean squared difference between forecast and outcome. The ECE sorts the states into ten equally wide bands of the forecast and averages the absolute difference between the mean forecast and the share of states whose round CT won, weighting each band by its states. Lower values are better for both. The ECE has no interval, and which model has the lower one differs between maps. The last two rows pool the seven maps, for which the Brier score and the ECE were not computed. At a threshold of one half, the pooled set-model ensemble is right in 75.9% of states and the pooled aggregate ensemble in 75.8%.

| Map | Model | Ensemble loss | Single-fit loss | Brier | ECE | AUC |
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
| **Seven maps** | Selected aggregate model | 0.4500 | 0.4503 | – | – | 0.859 |
|  | Selected set model | 0.4478 | 0.4493 | – | – | 0.860 |

**Table 9. Full-scale ensembles of every model family**, seven maps pooled, test period: log loss, and differences between ensembles × 10⁻³ (95% interval from the sampling of matches only). The mixed ensembles average the four fits of each of two families. They were not selected on validation data and are thus not a benchmark result. With the allowance for the variation between fits (Appendix C), every interval in Tables 9 and B10 that excludes zero still does so, except those of the Set Transformer against XGBoost + MLP on the test period and of the two ensembles of eight fits against each other on the later matches. The two intervals of Section 6 for the selected set ensemble, against the selected aggregate ensemble and against that of the MLP, also still exclude zero.

| Ensemble | Fits averaged | Log loss | Minus XGBoost | Minus MLP | Minus XGBoost + MLP |
|---|---:|---:|---:|---:|---:|
| XGBoost | 4 | 0.4502 |  |  |  |
| MLP | 4 | 0.4491 | −1.01 [−1.70, −0.31] |  |  |
| XGBoost + MLP | 8 | 0.4483 |  |  |  |
| Deep Sets | 4 | 0.4482 | −1.91 [−2.62, −1.19] | −0.90 [−1.25, −0.56] | −0.09 [−0.53, +0.34] |
| Set Transformer | 4 | 0.4478 | −2.32 [−3.04, −1.60] | −1.32 [−1.66, −0.97] | −0.51 [−0.95, −0.07] |
| Deep Sets + Set Transformer | 8 | 0.4477 |  |  | −0.63 [−1.05, −0.22] |

![Figure 5. Two line charts of the forecast probability of a CT win against the time since freeze end, each with one line for the aggregate model and one for the set model. In round 6, which T won, both lines stay low and fall almost to zero at the first state after the plant, where only one CT player is left. In round 4, which CT won, both lines begin high and end close to one. The two lines lie close together throughout.](figures_v1.2/figure5_timelines.png)

**Figure 5. Two Dust2 rounds from the test period**, (a) one that T won when the bomb exploded and (b) one that CT won by eliminating T. Lines are the four-seed mean forecasts of the full-scale aggregate model and set model selected on Dust2. Labels show players alive (CT v T) at the first state and whenever the count changes, and the grey line marks the first state after the plant. In round 6 the plant and the deaths of three CT players fall between two consecutive states, so the effect of the plant alone cannot be seen. The timelines show where a forecast moved, but do not measure any player's contribution.

## 7 Discussion and limitations

With all training matches, the models that see every player are slightly ahead, by 0.98 × 10⁻³ in log loss on the test period and 0.61 on the later matches, which is small in practice (Section 6). Three refits of the aggregate models on a second system hardly move these estimates, but three of the six intervals include zero. The evidence for an advantage is therefore marginal (Section 5.7).

Over a fivefold range of training data, the reported fits show no detectable change of the advantage. However, their intervals include a narrowing as large as the advantage estimated at 20%, and two of the three refits detect a narrowing on the later matches. Whether the advantage narrows is therefore undecided (Section 5.7). In every set of fits the estimate is a narrowing and the interval excludes a widening as large as that set's full-scale advantage. Thus there is no sign of the growth that a richer description might bring.

As the two kinds of model differ in architecture as well as inputs, the advantage cannot simply be credited to player positions (Section 5.4). On the test period what they add grows with training data, but over the same range the set models without them lose ground to the aggregate models. Much of the full-scale gain arises on Nuke, where positions tell a set model which level each player is on. Once the set models without them receive the height features, they are no longer detectably behind on that map, and no gain from positions is detected there. On the other maps the results leave open how much positions add. At 20% no gain from positions is detected, and why the Set Transformer is ahead there without them is not known.

The comparison with version 1.0 shows how easily such an advantage is overstated. Its distance features ignored height, which mattered on Nuke, and its XGBoost used one setting at every training scale, although the best setting depends on the amount of data. Both choices raised the loss of XGBoost and so enlarged the advantage, while intervals without the variation between training runs overstated its precision. A comparison between representations can therefore be trusted only as far as both sides have been given a fair configuration.

Here the set models are the less developed side. They are small, were not tuned, receive only the spread of each side's height among their team features, and let the slots of dead players take part in pooling and attention. The aggregate models could improve as well, as their distances ignore height and their searches were small and often ended at the grid's edge (Appendix C). The reported MLP fits also saw the training rows in one fixed order, and with the reshuffled MLP fits the advantage remains on both periods, although several secondary results change (Sections 5 and 6). The results thus set no limit on the value of describing every player.

In ESTA an aggregate MLP had a lower loss than both set models [3], whereas here both set models are ahead of the tuned MLP at every scale on the test period. Our smallest scale resembles ESTA in recordings but not in training states. The ESTA benchmark kept one random state of each round and split these 70/10/20, which leaves each of its models roughly 2,500 to 5,500 training states, against 58,000 to 134,000 here, and its set models, unlike ours, did not receive the team aggregates. As the studies also differ in game, features and model settings, no single cause can be named for their different results.

The results hold for a limited setting. The states lie about five seconds apart and lack money, weapons, armour, grenades, sound and changes in equipment value after freeze end, and the value of player positions could differ in a richer description. Most matches are below the top level of the game (Section 3.1), and the later matches cover only about five weeks. As each map has its own model, no model learns from more than about 38,700 rounds. Useful next steps are to tune the set models and mask dead players, to train across maps, and to repeat the comparison on newer matches under a protocol published beforehand.

## 8 Conclusion

CS2RB asks how the advantage of individual-player models over aggregate models changes as training data grow. With all training matches, the selected set model has a log loss 0.98 (0.11 to 1.86) × 10⁻³ lower than the selected aggregate model on the test period, and 0.61 (0.03 to 1.18) × 10⁻³ lower on 1,536 later matches from six of the seven maps. Both intervals end close to zero, so the evidence for an advantage is marginal. No change of this advantage is detected between 20% and 100% of the training matches, and whether it narrows is undecided. The advantage is small, and for reviewing rounds an average of both aggregate models forecasts almost as well as an average of both set models. The comparison is of small, untuned set models with tuned aggregate models, and sets no limit on the value of describing every player.

## Data and code availability

The archive at [https://doi.org/10.5281/zenodo.22970588](https://doi.org/10.5281/zenodo.22970588), which always leads to its newest version, holds the state tables of the corpus and the holdout, and the predictions of the models in the tables of this paper for the periods on which they were scored, under CC BY 4.0. These include the runs of version 1.0, with validation predictions for its main fits only, and the additional fits of version 1.2. This paper is under CC BY 4.0 as well. The repository [https://github.com/williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb) contains the code of all versions under the MIT licence, the match and round metadata, the partitions, the bombsite geometry, the protocol note (`benchmark/v1_1/PROTOCOL_v1.1.md`), the marked data faults (`evidence/`), the search logs and the result files (`results/`). The raw recordings, the position files made from them, the match list behind Table E2 and the predictions of the fits made in the review of version 1.0 (Sections 4.5 and 5.4) are not released.

The main result can be recomputed from the archived predictions without fitting a model. A new fit on another system does not reproduce the reported one exactly (Appendix D), and Section 5.7 shows what this means for the main result. A build script writes the results in this paper from the result files, while constants of the design and numbers from other studies are entered by hand (`paper/source/`).

## Acknowledgements

Generative AI tools assisted with software development, analysis and editing, including the review of version 1.0, the reanalysis and the version 1.2 audit. The author reviewed the work and is responsible for all analyses, results, references and text.

## References

[1] P. Xenopoulos, H. Doraiswamy and C. Silva. “Valuing Player Actions in Counter-Strike: Global Offensive.” IEEE International Conference on Big Data, 2020, pp. 1283–1292. [doi:10.1109/BigData50022.2020.9378154](https://doi.org/10.1109/BigData50022.2020.9378154), [arXiv:2011.01324](https://arxiv.org/abs/2011.01324).

[2] P. P. Szmida and L. Toka. “Evaluating Player Actions in Professional Counter Strike using Temporal Heterogeneous Graph Neural Networks.” MIT Sloan Sports Analytics Conference, 2025. [Conference record](https://www.sloansportsconference.com/research-papers/evaluating-player-actions-in-professional-counter-strike-using-temporal-heterogeneous-graph-neural-networks).

[3] P. Xenopoulos and C. Silva. “ESTA: An Esports Trajectory and Action Dataset.” arXiv preprint, 2022. [arXiv:2209.09861](https://arxiv.org/abs/2209.09861).

[4] P. Xenopoulos and C. Silva. “Graph Neural Networks to Predict Sports Outcomes.” IEEE International Conference on Big Data, 2021, pp. 1757–1763. [doi:10.1109/BigData52589.2021.9671833](https://doi.org/10.1109/BigData52589.2021.9671833), [arXiv:2207.14124](https://arxiv.org/abs/2207.14124).

[5] P. Xenopoulos, B. Coelho and C. Silva. “Optimal Team Economic Decisions in Counter-Strike.” AI for Sports Analytics Workshop at IJCAI, 2021. [arXiv:2109.12990](https://arxiv.org/abs/2109.12990).

[6] P. Xenopoulos, W. R. Freeman and C. Silva. “Analyzing the Differences between Professional and Amateur Esports through Win Probability.” The ACM Web Conference, 2022, pp. 3418–3427. [doi:10.1145/3485447.3512277](https://doi.org/10.1145/3485447.3512277).

[7] X. Xia, A. Salinas and F. Morstatter. “Precision Under Fire: Analysis and Predictive Modeling in Counter-Strike: Global Offensive.” IEEE Conference on Games, 2025, pp. 1–8. [doi:10.1109/CoG64752.2025.11114164](https://doi.org/10.1109/CoG64752.2025.11114164).

[8] H. Huang, H. Lu, J. D. Pipping and A. J. Wyner. “Where Win Probability Comes From, and Where It Breaks: Spatial Control, Bomb Geometry, and an Out-of-Time Reality Check for Live Win Probability in Counter-Strike 2.” Working draft, version 13.1, 2026. [github.com/Henry1145141919810/CS2_Win_Probability_Model](https://github.com/Henry1145141919810/CS2_Win_Probability_Model).

[9] O. Čech. “Predicting Round Outcomes in Counter-Strike 2 Using Machine Learning.” Bachelor thesis, Prague University of Economics and Business, 2026. [vskp.vse.cz/english/100656](https://vskp.vse.cz/english/100656).

[10] Z. Qu, Y. Jiang, B. Ming and E. Yao. “EventGate: Event-Triggered Refresh Scheduling for Live Counter-Strike Round-Win Probability Displays.” arXiv preprint, 2026. [arXiv:2612.07298](https://arxiv.org/abs/2612.07298).

[11] P. Xenopoulos and C. Silva. “Esports Trajectories & Actions (ESTA).” Data repository, accessed December 2026. [github.com/pnxenopoulos/esta](https://github.com/pnxenopoulos/esta).

[12] P. Xenopoulos. “awpy.” Counter-Strike 2 demo parser, software, accessed December 2026. [github.com/pnxenopoulos/awpy](https://github.com/pnxenopoulos/awpy).

[13] LaihoE. “demoparser2.” Counter-Strike 2 demo parser, software, accessed December 2026. [github.com/LaihoE/demoparser](https://github.com/LaihoE/demoparser).

[14] Valve. “Counter-Strike 2 Update.” Steam news, 8 July 2026. [Steam Community announcement](https://steamstore-a.akamaihd.net/news/externalpost/steam_community_announcements/1836506165581827).

[15] T. Chen and C. Guestrin. “XGBoost: A Scalable Tree Boosting System.” ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016, pp. 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).

[16] F. Pedregosa, G. Varoquaux, A. Gramfort et al. “Scikit-learn: Machine Learning in Python.” Journal of Machine Learning Research 12, 2011, pp. 2825–2830. [JMLR record](https://jmlr.org/papers/v12/pedregosa11a.html).

[17] M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov and A. J. Smola. “Deep Sets.” Advances in Neural Information Processing Systems 30, 2017. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html), [arXiv:1703.06114](https://arxiv.org/abs/1703.06114).

[18] J. Lee, Y. Lee, J. Kim, A. Kosiorek, S. Choi and Y. W. Teh. “Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks.” International Conference on Machine Learning, 2019, pp. 3744–3753. [PMLR 97](https://proceedings.mlr.press/v97/lee19d.html), [arXiv:1810.00825](https://arxiv.org/abs/1810.00825).

[19] X. Bouthillier, P. Delaunay, M. Bronzi et al. “Accounting for Variance in Machine Learning Benchmarks.” Machine Learning and Systems 3, 2021. [MLSys proceedings](https://mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html), [arXiv:2103.03098](https://arxiv.org/abs/2103.03098).

[20] J. Ansel, E. Yang, H. He et al. “PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation.” ACM International Conference on Architectural Support for Programming Languages and Operating Systems, 2024, pp. 929–947. [doi:10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366).

## Appendix A. Partition boundaries

The matches of each map are split in time order, so that every map has its own boundaries. Where two partitions share a date, the split falls between two matches of that day.

The game update of 8 July 2026 that changed the map pool [14] also changed the range and extent of the damage from the bomb's explosion. On the six maps other than Overpass it falls in the validation period, after all training matches and before all test matches, and the whole holdout was played after it. Every Overpass match was played before it. Its effect on either kind of model was not examined.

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

**Table B1. Test log loss for every map, scale and model** (mean of four seeds ± seed SD). An asterisk marks the aggregate model and the set model selected on validation loss. The aggregate models use the 34 features and the tuned configurations.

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

**Table B2. Chosen configurations of the aggregate models**, selected on validation loss for each map and scale. Beside each configuration is the test loss with the features and settings of version 1.0 and that of the corrected model with the height features and the chosen configuration (means of four seeds). For XGBoost, "lr" is the learning rate and "mcw" the minimum child weight. For the MLP, the first entry gives the units of the two hidden layers and α is the L2 penalty.

| Map | Scale | XGBoost chosen | Test loss, v1.0 refit → corrected | MLP chosen | Test loss, v1.0 refit → corrected |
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

**Table B3. What the two corrections do to the aggregate models**, seven maps pooled, change in test log loss × 10⁻³ (95% interval including seed variation). Negative values are improvements. The row for the selected aggregate model includes changes of the selected family, all of them from the MLP to XGBoost. The last row is the difference between the two corrected models, and negative values favour XGBoost.

| Change to the aggregate model | 20% | 50% | 100% |
|---|---:|---:|---:|
| XGBoost: height features added | −0.41 [−0.64, −0.18] | −0.38 [−0.64, −0.12] | −0.52 [−0.75, −0.29] |
| XGBoost: tuned, height features kept | −2.82 [−3.38, −2.26] | −1.61 [−2.02, −1.21] | −0.60 [−0.88, −0.31] |
| XGBoost: both | −3.23 [−3.79, −2.67] | −1.99 [−2.41, −1.57] | −1.12 [−1.49, −0.74] |
| MLP: height features added | +0.12 [−0.39, +0.63] | −0.18 [−0.45, +0.09] | −0.30 [−0.69, +0.09] |
| MLP: tuned, height features kept | −0.23 [−1.67, +1.20] | +0.03 [−0.41, +0.46] | 0.00 [−0.38, +0.38] |
| MLP: both | −0.11 [−1.48, +1.25] | −0.15 [−0.59, +0.29] | −0.30 [−0.70, +0.09] |
| Selected aggregate model: both | −0.91 [−2.18, +0.37] | −1.39 [−2.05, −0.73] | −0.77 [−1.19, −0.34] |
| Tuned XGBoost − tuned MLP | +0.15 [−1.42, +1.73] | −0.69 [−1.65, +0.28] | −1.01 [−1.73, −0.29] |

**Table B4. Effect of the height features by map**, change in full-scale test log loss × 10⁻³ at the settings of version 1.0 (95% interval including seed variation), beside the horizontal distance between the centres of the two bombsites in game units.

| Map | XGBoost | MLP | Bombsite centres apart in x and y |
|---|---:|---:|---:|
| Dust2 | −0.37 [−0.94, +0.19] | −0.03 [−0.54, +0.49] | 2,885 |
| Mirage | +0.26 [−0.26, +0.78] | +0.02 [−0.70, +0.73] | 2,697 |
| Inferno | −0.06 [−0.62, +0.51] | −0.47 [−2.22, +1.27] | 2,818 |
| Ancient | −0.07 [−0.56, +0.43] | +0.50 [−0.95, +1.96] | 2,628 |
| Nuke | −2.48 [−3.23, −1.72] | −1.98 [−3.08, −0.87] | 393 |
| Anubis | +0.10 [−0.59, +0.80] | +0.39 [−0.57, +1.34] | 2,580 |
| Overpass | −0.88 [−1.94, +0.18] | −0.32 [−1.21, +0.57] | 1,539 |

**Table B5. Selected set model minus selected aggregate model by map**, test log loss × 10⁻³ (95% interval including seed variation). With the reshuffled MLP fits no map shows a detectable change either, and Ancient and Overpass again have a full-scale interval below zero, joined by Nuke and Anubis in the second set.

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

**Table B6. Full-scale gap by game situation**, log loss × 10⁻³ (95% interval including seed variation). The shares of states and the first three gaps are for the test period, seven maps pooled, with the selected set model compared with the selected aggregate model, the tuned XGBoost and the tuned MLP. The last column is the selected gap on the later matches, six maps pooled. This column and those against XGBoost and the MLP were computed after the holdout results were known. "CT +1" means that CT has one player more than T. Differences in equipment are in thousands of dollars (k) at freeze end. Equipment is unknown where a round other than a pistol round has no equipment record or has zero stored for both sides. The situations are those of version 1.0, apart from the treatment of these zeros and the row for two or more players alive after the plant, which version 1.1 added. In the first 15 s the loss of the tuned MLP minus that of the tuned XGBoost is +1.33 [+0.50, +2.16] on the test period and +1.80 [+0.97, +2.63] on the later matches. The upper end shown as 0.00 is +0.002 and thus above zero.

| Situation | Share | Selected gap | Against XGBoost | Against the MLP | Later matches |
|---|---:|---:|---:|---:|---:|
| **Bomb phase** |  |  |  |  |  |
| pre-plant | 83.2% | −1.24 [−2.22, −0.27] | −1.25 [−2.18, −0.33] | −1.76 [−2.73, −0.78] | −0.70 [−1.33, −0.08] |
| post-plant | 16.8% | +0.29 [−0.91, +1.50] | +0.51 [−0.70, +1.72] | −3.03 [−4.23, −1.84] | −0.14 [−1.04, +0.77] |
| post-plant, at least two players alive | 16.1% | −0.43 [−1.64, +0.78] | −0.34 [−1.56, +0.88] | −2.65 [−4.02, −1.29] | −0.68 [−1.59, +0.23] |
| **Players alive (CT v T)** |  |  |  |  |  |
| 5v5 | 39.7% | −0.84 [−1.94, +0.26] | −0.77 [−1.85, +0.32] | −1.55 [−2.90, −0.19] | +0.17 [−0.61, +0.95] |
| even, below five | 10.9% | −1.05 [−3.10, +0.99] | −0.44 [−2.59, +1.71] | −4.66 [−6.19, −3.12] | −0.43 [−2.38, +1.52] |
| CT +1 | 13.9% | +0.45 [−1.27, +2.17] | +0.75 [−1.01, +2.51] | −2.72 [−4.02, −1.43] | −0.13 [−1.35, +1.10] |
| CT +2 or more | 11.9% | −0.75 [−1.90, +0.40] | −0.86 [−2.03, +0.31] | −1.45 [−2.21, −0.69] | −0.88 [−1.78, +0.02] |
| T +1 | 13.3% | −1.76 [−3.37, −0.14] | −2.41 [−4.00, −0.81] | −1.73 [−2.98, −0.48] | −2.64 [−3.93, −1.35] |
| T +2 or more | 10.3% | −2.68 [−3.65, −1.71] | −2.79 [−3.88, −1.70] | −0.66 [−1.27, −0.05] | −1.47 [−2.34, −0.59] |
| **Total players alive** |  |  |  |  |  |
| 10 | 39.7% | −0.84 [−1.94, +0.26] | −0.77 [−1.85, +0.32] | −1.55 [−2.90, −0.19] | +0.17 [−0.61, +0.95] |
| 8–9 | 20.7% | −1.82 [−3.51, −0.13] | −2.00 [−3.66, −0.34] | −1.92 [−3.48, −0.37] | −1.43 [−2.45, −0.41] |
| 6–7 | 17.7% | −2.25 [−3.43, −1.07] | −2.54 [−3.76, −1.32] | −1.75 [−2.51, −0.99] | −1.70 [−2.63, −0.78] |
| 4–5 | 14.8% | −0.99 [−2.26, +0.28] | −0.66 [−2.01, +0.68] | −2.02 [−2.91, −1.13] | −0.85 [−1.80, +0.10] |
| 2–3 | 6.4% | +2.35 [+0.07, +4.64] | +2.60 [+0.26, +4.94] | −4.17 [−7.11, −1.23] | −0.59 [−2.50, +1.33] |
| 1 | 0.6% | +19.18 [+10.20, +28.17] | +22.66 [+13.40, +31.91] | −12.99 [−24.34, −1.64] | +13.92 [+7.45, +20.40] |
| **Time since freeze end** |  |  |  |  |  |
| 0–15 s | 17.1% | +0.11 [−0.69, +0.90] | +0.28 [−0.52, +1.08] | −1.05 [−1.82, −0.28] | +1.11 [+0.43, +1.80] |
| 15–30 s | 17.0% | −0.83 [−1.84, +0.18] | −0.71 [−1.67, +0.26] | −1.35 [−2.71, 0.00] | −0.02 [−0.72, +0.68] |
| 30–45 s | 16.1% | −1.39 [−2.77, −0.01] | −1.29 [−2.58, −0.01] | −1.64 [−2.94, −0.35] | −0.95 [−1.72, −0.18] |
| 45–60 s | 14.6% | −1.89 [−3.22, −0.56] | −1.84 [−3.16, −0.52] | −2.49 [−3.48, −1.50] | −1.33 [−2.20, −0.47] |
| 60–90 s | 22.2% | −1.82 [−2.95, −0.69] | −2.02 [−3.16, −0.88] | −2.64 [−3.72, −1.55] | −2.02 [−2.93, −1.11] |
| 90+ s | 13.0% | +0.33 [−1.01, +1.67] | +0.30 [−1.08, +1.68] | −2.68 [−4.08, −1.27] | +0.02 [−1.00, +1.04] |
| **Economy (freeze-end equipment, $)** |  |  |  |  |  |
| pistol round | 7.5% | +1.51 [−2.98, +6.00] | +2.27 [−2.25, +6.79] | −4.45 [−9.67, +0.78] | +2.79 [+0.29, +5.28] |
| T richer by 10k+ | 12.6% | −4.02 [−6.48, −1.56] | −3.96 [−6.54, −1.38] | −2.27 [−3.96, −0.58] | −1.55 [−3.40, +0.29] |
| T richer by 3–10k | 9.9% | −1.32 [−3.65, +1.02] | −2.04 [−4.47, +0.38] | −2.12 [−3.95, −0.29] | −1.61 [−3.47, +0.24] |
| within 3k | 23.1% | −0.57 [−1.82, +0.68] | −0.78 [−2.05, +0.49] | −1.32 [−2.26, −0.38] | −0.57 [−1.70, +0.55] |
| CT richer by 3–10k | 26.9% | −1.10 [−2.26, +0.07] | −0.92 [−2.15, +0.30] | −1.82 [−2.85, −0.79] | −1.29 [−2.20, −0.38] |
| CT richer by 10k+ | 17.9% | −0.26 [−2.28, +1.76] | −0.04 [−2.16, +2.07] | −1.27 [−2.04, −0.51] | −0.02 [−1.60, +1.56] |
| equipment unknown | 2.1% | +0.53 [−5.82, +6.89] | +0.53 [−5.82, +6.89] | −5.62 [−18.23, +6.99] | +1.99 [−2.56, +6.53] |

**Table B7. States where the two selected ensembles of Table 8 differ**, test period: log loss of each ensemble on those states, their difference (× 10⁻³, 95% interval from the sampling of matches only) and the share of those states where the forecast of the set model is closer to the outcome. With the two sets of reshuffled MLP fits the ensembles differ by ten points or more in 2.4% and 2.2% of the states.

| Difference in forecast | States | Loss, set model | Loss, aggregate model | Difference in loss | Set model closer |
|---|---:|---:|---:|---:|---:|
| ≥ 5 points | 128,158 (18.0%) | 0.5961 | 0.6038 | −7.76 [−10.60, −4.92] | 49.8% [49.1, 50.4] |
| ≥ 10 points | 23,851 (3.4%) | 0.6286 | 0.6432 | −14.63 [−23.59, −5.68] | 48.9% [47.6, 50.2] |
| ≥ 20 points | 1,441 (0.2%) | 0.6468 | 0.7080 | −61.24 [−120.60, −1.87] | 51.1% [46.2, 56.1] |

**Table B8. Later matches by map**: full-scale log loss of each model (mean of four seeds), and the selected gap at 100% and its change from 20% (× 10⁻³, 95% interval including seed variation). With the reshuffled MLP fits the interval at 100% also excludes zero on Anubis in both sets and on Nuke in the second, and, as with the reported fits, no map shows a detectable change.

| Map | XGBoost | MLP | Deep Sets | Set Transformer | Selected gap, 100% | Change, 20% → 100% |
|---|---:|---:|---:|---:|---:|---:|
| Dust2 | 0.4529 | 0.4540 | 0.4532 | 0.4528 | −0.01 [−1.20, +1.17] | +1.18 [−0.31, +2.67] |
| Mirage | 0.4486 | 0.4492 | 0.4484 | 0.4479 | −0.74 [−1.98, +0.50] | −0.26 [−1.88, +1.35] |
| Inferno | 0.4570 | 0.4586 | 0.4559 | 0.4566 | −0.38 [−1.92, +1.16] | +1.16 [−1.01, +3.34] |
| Ancient | 0.4439 | 0.4448 | 0.4435 | 0.4425 | −1.44 [−2.67, −0.21] | +1.15 [−2.31, +4.62] |
| Nuke | 0.4521 | 0.4529 | 0.4518 | 0.4510 | −1.10 [−2.71, +0.50] | −0.52 [−4.06, +3.02] |
| Anubis | 0.4598 | 0.4617 | 0.4599 | 0.4603 | +0.11 [−2.30, +2.52] | +2.89 [−0.22, +5.99] |

**Table B9. Sensitivity of the selected gap to weighting and to data faults**, log loss × 10⁻³ (95% interval including seed variation), seven maps pooled on the test period and six on the later matches. The models are the reported ones in every row, and only the weights or the scored states change. The last 10 s are counted back from the last observation of the round, which takes out 114 of the 120 states recorded after a defusal in the audited recordings of Section 3.3. All checks shown were computed after the holdout results were known, except the round weighting on the test period. The check of the last 10 s on the test period had been made earlier with a wrong rule, which version 1.2 corrected (Appendix D).

| Period | Check | States removed | Gap at 20% | Gap at 100% | Change, 20% → 100% |
|---|---|---:|---:|---:|---:|
| Test period | None (as reported) |  | −1.44 [−2.39, −0.48] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
|  | Every round weighted equally |  | −2.03 [−3.09, −0.96] | −1.08 [−1.86, −0.30] | +0.95 [−0.18, +2.07] |
|  | Last 10 s of each round removed | 5.4% | −1.52 [−2.46, −0.57] | −1.13 [−2.03, −0.24] | +0.38 [−0.93, +1.70] |
|  | Rounds that ended by explosion or defusal without a plant flag removed | 0.2% | −1.41 [−2.38, −0.44] | −0.97 [−1.84, −0.10] | +0.44 [−0.85, +1.73] |
|  | Rounds with any data-quality flag removed | 4.5% | −1.46 [−2.42, −0.50] | −1.05 [−1.92, −0.18] | +0.42 [−0.82, +1.65] |
| Later matches | None (as reported) |  | −1.43 [−2.08, −0.78] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |
|  | Every round weighted equally |  | −1.94 [−2.65, −1.24] | −0.83 [−1.44, −0.21] | +1.11 [+0.46, +1.77] |
|  | Last 10 s of each round removed | 5.1% | −1.44 [−2.09, −0.80] | −0.73 [−1.33, −0.12] | +0.72 [−0.14, +1.57] |
|  | Rounds that ended by explosion or defusal without a plant flag removed | 0.2% | −1.42 [−2.07, −0.77] | −0.60 [−1.19, −0.02] | +0.81 [−0.02, +1.64] |
|  | Rounds with any data-quality flag removed | 3.2% | −1.34 [−2.01, −0.67] | −0.66 [−1.26, −0.05] | +0.69 [−0.20, +1.57] |

**Notes to Table B9.** With Mirage or with Nuke left out, which have no row here, the change on the later matches is +1.08 [+0.23, +1.93] and +1.08 [+0.17, +1.98]. Without the three copied recordings of Section 5.6 it is +0.835 [+0.001, +1.670], with a lower end so close to zero that resampling the matches once more could move it across.

**Table B10. Full-scale ensembles on the later matches**, six maps pooled: log loss, and differences between ensembles × 10⁻³ (95% interval from the sampling of matches only).

| Ensemble | Fits averaged | Log loss | Minus XGBoost | Minus MLP | Minus XGBoost + MLP |
|---|---:|---:|---:|---:|---:|
| XGBoost | 4 | 0.4517 |  |  |  |
| MLP | 4 | 0.4508 | −0.89 [−1.40, −0.39] |  |  |
| XGBoost + MLP | 8 | 0.4499 |  |  |  |
| Deep Sets | 4 | 0.4501 | −1.57 [−2.08, −1.06] | −0.67 [−0.94, −0.41] | +0.17 [−0.15, +0.49] |
| Set Transformer | 4 | 0.4498 | −1.92 [−2.44, −1.40] | −1.02 [−1.28, −0.77] | −0.18 [−0.50, +0.15] |
| Deep Sets + Set Transformer | 8 | 0.4496 |  |  | −0.33 [−0.63, −0.03] |

**Table B11. Reference models at 100% of the training matches**, on the test period (seven maps pooled) and on the holdout (six maps pooled). The differences are the log loss of each model minus that of the selected aggregate model, × 10⁻³ (95% interval including seed variation). "Constant" predicts the share of training states won by CT on the map. As this share differs between maps and the AUC ranks the states of all maps together, its AUC is slightly above one half. "Win-rate table" gives the share won by CT for each number of living CT and T players, with the bomb planted or not. "Logistic regression" uses the 34 aggregate features, and "with player counts" adds an indicator for each common cell of the win-rate table. These four are simple references and not tuned competitors, and they were added after the holdout results were known. The other rows are the models of this paper, as means over four seeds. On all six maps of the holdout the selected aggregate model is XGBoost.

| Model | Test log loss | Test Brier score | Test AUC | Test difference | Holdout log loss | Holdout difference |
|---|---:|---:|---:|---:|---:|---:|
| Constant | 0.6922 | 0.2495 | 0.5282 | +241.84 [+238.53, +245.14] | 0.6922 | +240.40 [+237.79, +243.01] |
| Win-rate table | 0.5085 | 0.1750 | 0.8014 | +58.15 [+55.83, +60.48] | 0.5100 | +58.17 [+56.41, +59.93] |
| Logistic regression | 0.4625 | 0.1557 | 0.8527 | +12.14 [+11.10, +13.18] | 0.4659 | +14.04 [+13.24, +14.84] |
| Logistic regression with player counts | 0.4579 | 0.1544 | 0.8550 | +7.60 [+6.65, +8.55] | 0.4608 | +8.95 [+8.21, +9.69] |
| XGBoost | 0.4503 | 0.1523 | 0.8587 | −0.03 [−0.30, +0.24] | 0.4518 | 0.00 [0.00, 0.00] |
| MLP | 0.4513 | 0.1527 | 0.8577 | +0.99 [+0.29, +1.68] | 0.4529 | +1.09 [+0.50, +1.69] |
| Deep Sets | 0.4497 | 0.1521 | 0.8589 | −0.64 [−1.49, +0.21] | 0.4516 | −0.26 [−0.83, +0.32] |
| Set Transformer | 0.4493 | 0.1520 | 0.8590 | −1.00 [−1.75, −0.24] | 0.4513 | −0.56 [−1.11, −0.02] |
| Selected aggregate model | 0.4503 | 0.1523 | 0.8586 |  | 0.4518 |  |
| Selected set model | 0.4493 | 0.1520 | 0.8590 | −0.98 [−1.86, −0.11] | 0.4512 | −0.61 [−1.18, −0.03] |

**Table B12. Set models without player positions, by period and map group**, at 100% of the training matches, log loss difference × 10⁻³ (95% interval including seed variation). Negative values favour the model named first, and the aggregate model is the selected one. "All maps" are the seven maps of the test period and the six of the holdout, and "Without Nuke" are the other six and five. The first and second reshuffled sets are the two sets of reshuffled MLP fits (Section 5.7). With the first set, validation loss still selects XGBoost on Nuke, so its row for that map equals that of the reported fits. "Height added" stands for refits of the models without player positions that also receive the six height features. Most of these comparisons were added after the holdout results were known.

| Comparison | Maps | Deep Sets, test | Deep Sets, holdout | Set Transformer, test | Set Transformer, holdout |
|---|---|---:|---:|---:|---:|
| With − without positions | All maps | −0.89 [−1.25, −0.52] | −0.72 [−1.26, −0.18] | −0.85 [−1.24, −0.47] | −0.70 [−0.96, −0.43] |
|  | Without Nuke | −0.47 [−0.90, −0.04] | −0.19 [−0.98, +0.60] | −0.27 [−0.84, +0.30] | −0.13 [−0.41, +0.15] |
|  | Nuke | −3.03 [−4.29, −1.76] | −3.55 [−4.65, −2.45] | −3.87 [−5.66, −2.07] | −3.75 [−4.78, −2.71] |
|  | Nuke − others | −2.56 [−3.98, −1.14] | −3.36 [−4.98, −1.74] | −3.60 [−5.80, −1.39] | −3.62 [−4.73, −2.50] |
| Without positions − aggregate model | All maps | +0.25 [−0.50, +1.00] | +0.46 [−0.13, +1.06] | −0.14 [−0.93, +0.65] | +0.13 [−0.39, +0.66] |
|  | Without Nuke | −0.25 [−1.01, +0.52] | −0.07 [−0.68, +0.55] | −0.62 [−1.45, +0.22] | −0.33 [−0.89, +0.22] |
|  | Nuke | +2.82 [+0.91, +4.73] | +3.28 [+1.84, +4.72] | +2.31 [+0.57, +4.05] | +2.65 [+1.29, +4.00] |
|  | Nuke − others | +3.07 [+1.09, +5.04] | +3.35 [+1.85, +4.85] | +2.93 [+1.09, +4.77] | +2.98 [+1.52, +4.44] |
| Without positions − aggregate model, first reshuffled set | All maps | +0.34 [−0.29, +0.98] | +0.19 [−0.31, +0.68] | −0.05 [−0.89, +0.79] | −0.14 [−0.66, +0.38] |
|  | Without Nuke | −0.14 [−0.81, +0.53] | −0.39 [−0.88, +0.10] | −0.51 [−1.40, +0.39] | −0.66 [−1.19, −0.13] |
|  | Nuke | +2.82 [+0.91, +4.73] | +3.28 [+1.84, +4.72] | +2.31 [+0.57, +4.05] | +2.65 [+1.29, +4.00] |
|  | Nuke − others | +2.95 [+0.90, +5.01] | +3.67 [+2.19, +5.15] | +2.82 [+0.97, +4.66] | +3.31 [+1.90, +4.71] |
| Without positions − aggregate model, second reshuffled set | All maps | +0.06 [−0.57, +0.70] | −0.04 [−0.54, +0.45] | −0.33 [−1.15, +0.49] | −0.37 [−0.80, +0.05] |
|  | Without Nuke | −0.33 [−0.97, +0.31] | −0.59 [−1.08, −0.10] | −0.70 [−1.55, +0.15] | −0.86 [−1.33, −0.39] |
|  | Nuke | +2.09 [+0.11, +4.07] | +2.89 [+1.55, +4.23] | +1.58 [−0.56, +3.73] | +2.25 [+1.21, +3.30] |
|  | Nuke − others | +2.42 [+0.41, +4.44] | +3.48 [+2.14, +4.83] | +2.29 [+0.08, +4.49] | +3.11 [+1.94, +4.29] |
| With positions − height added | All maps | −0.29 [−0.78, +0.19] | −0.09 [−0.39, +0.20] |  |  |
|  | Without Nuke | −0.30 [−0.77, +0.17] | −0.16 [−0.45, +0.12] |  |  |
|  | Nuke | −0.28 [−1.38, +0.83] | +0.26 [−0.71, +1.22] | −1.36 [−2.88, +0.15] | −0.68 [−2.54, +1.19] |
| Height added − without positions | All maps | −0.59 [−1.17, −0.01] | −0.62 [−1.37, +0.12] |  |  |
|  | Without Nuke | −0.17 [−0.85, +0.51] | −0.03 [−0.89, +0.83] |  |  |
|  | Nuke | −2.75 [−4.07, −1.43] | −3.81 [−4.86, −2.76] | −2.50 [−3.80, −1.20] | −3.07 [−4.33, −1.81] |
| Height added − aggregate model | All maps | −0.34 [−1.20, +0.52] | −0.16 [−0.75, +0.43] |  |  |
|  | Without Nuke | −0.42 [−1.44, +0.60] | −0.10 [−0.79, +0.60] |  |  |
|  | Nuke | +0.07 [−1.51, +1.64] | −0.52 [−1.73, +0.68] | −0.19 [−1.73, +1.34] | −0.42 [−1.68, +0.83] |

**Notes to Table B12.** Of the single maps other than Nuke, only Ancient has an interval that excludes zero against the aggregate model in the reported fits, with the Set Transformer without player positions ahead by 1.85 (0.23 to 3.47) on the test period and 1.53 (0.37 to 2.69) on the holdout. The fits of version 1.0 without player positions were scored on the test period only and their models were not kept. The holdout columns therefore use refits, which reproduce the archived test-period predictions to within rounding. The Set Transformer was refitted with the height features on Nuke only, so its cells for the other map groups are empty.

Against the tuned MLP of the reported fits alone, both models without player positions are ahead at full scale on the test period, by 0.74 (0.25 to 1.22) for Deep Sets and 1.13 (0.60 to 1.65) for the Set Transformer. On the holdout the leads are 0.63 (−0.16 to 1.43) and 0.96 (0.52 to 1.40).

**Table B13. The selected gap with refitted aggregate models and with reshuffled MLP fits**, log loss × 10⁻³ (95% interval including seed variation), seven maps pooled on the test period and six on the later matches. The set models are the same in every row, and all of these fits were made after the holdout results were known. The upper end shown as 0.00 is −0.003 and thus below zero.

| Period | Aggregate models | Gap at 20% | Gap at 100% | Change, 20% → 100% |
|---|---|---:|---:|---:|
| Test period | As reported | −1.44 [−2.39, −0.48] | −0.98 [−1.86, −0.11] | +0.45 [−0.82, +1.72] |
|  | Refitted on a second system, one thread per fit | −1.42 [−2.30, −0.54] | −0.92 [−1.85, +0.01] | +0.50 [−0.81, +1.81] |
|  | The same, inputs standardised slightly differently | −1.40 [−2.27, −0.53] | −0.93 [−1.87, 0.00] | +0.47 [−0.82, +1.76] |
|  | The same as the first refit, two threads per fit | −1.38 [−2.26, −0.51] | −0.98 [−1.91, −0.05] | +0.40 [−0.93, +1.74] |
|  | MLP search and fits with reshuffled rows, first set | −1.30 [−2.30, −0.31] | −0.89 [−1.71, −0.08] | +0.41 [−0.45, +1.27] |
|  | MLP fits with reshuffled rows, second set | −1.25 [−2.21, −0.28] | −1.17 [−2.00, −0.35] | +0.07 [−0.72, +0.86] |
| Later matches | As reported | −1.43 [−2.08, −0.78] | −0.61 [−1.18, −0.03] | +0.82 [−0.01, +1.66] |
|  | Refitted on a second system, one thread per fit | −1.35 [−1.93, −0.76] | −0.62 [−1.22, −0.01] | +0.73 [−0.04, +1.50] |
|  | The same, inputs standardised slightly differently | −1.44 [−2.03, −0.85] | −0.57 [−1.17, +0.02] | +0.87 [+0.07, +1.66] |
|  | The same as the first refit, two threads per fit | −1.41 [−2.00, −0.83] | −0.56 [−1.19, +0.07] | +0.85 [+0.06, +1.65] |
|  | MLP search and fits with reshuffled rows, first set | −1.05 [−1.94, −0.15] | −0.88 [−1.39, −0.37] | +0.17 [−0.68, +1.01] |
|  | MLP fits with reshuffled rows, second set | −1.19 [−2.03, −0.36] | −1.11 [−1.62, −0.60] | +0.08 [−0.71, +0.88] |

**Notes to Table B13.** The second system has Windows and scikit-learn 1.8.0 in place of Linux and scikit-learn 1.9.1. The three refits use the settings, seeds and selected families of the reported fits, so they are not independent repeats. The second one holds the training data in another memory order, which makes the means and standard deviations that standardise the inputs slightly less precise, and the third uses two threads per fit. Of the upper ends of the three refits at 100%, with and without pairing of the seeds, three are so close to zero that resampling the matches once more could change the counts in Section 5.7.

The reshuffled MLP fits were made on the second system as well, and with two threads per fit. These two differences alone change the full-scale test loss of the MLP by −0.01 [−0.15, +0.12]. For these fits the choice between XGBoost and the MLP was made again on validation loss, which selects the MLP on two or three further maps, and the second set uses the settings that the first one chose. In three of the four cases the advantage is larger than reported, because on most of these further maps the MLP that is now selected has a higher loss than XGBoost on the scored matches. With the reported choice instead, the full-scale gap is −0.94 [−1.80, −0.08] and −0.97 [−1.83, −0.10] on the test period and as reported on the later matches, where that choice is XGBoost on every map. The two sets change the test loss of the MLP by −0.43 [−0.83, −0.03] and −0.44 [−0.88, +0.01], and the new order alone, at the reported settings, changes it by −0.22 [−0.62, +0.19], so no effect of the order itself is detected.

## Appendix C. Model settings

**XGBoost.** Histogram tree method, row and column subsampling 0.9, and up to 4,000 trees with early stopping after 50 rounds without an improvement of the validation loss. The search, run with seed 7 for each map and training scale, covers maximum depth 2, 3, 4, 5 and 7 crossed with learning rates 0.03 and 0.1 at minimum child weight 1, and then minimum child weight 10 at the best of those ten settings. Version 1.0 used depth 7, learning rate 0.05, minimum child weight 1 and up to 800 trees everywhere.

**MLP.** scikit-learn `MLPClassifier` with two hidden layers of the same width, batch size 1,024 and Adam with the library defaults, trained one epoch at a time with `partial_fit` for at most 40 epochs. An epoch is kept only if it lowers the best validation loss kept so far by more than 10⁻⁴, and training stops after five epochs in a row that do not. The search, also with seed 7, covers widths of 64, 128 and 256 units crossed with L2 penalties 10⁻⁴ and 10⁻³. Version 1.0 used 64 units and 10⁻⁴ everywhere.

**Order of the training rows.** Because an integer seed is passed, scikit-learn restarts its random generator at every `partial_fit` call. As such, every MLP epoch after the first saw the training rows in the same order, in the searches and in all reported fits of versions 1.0 and 1.1, whereas the set models drew a new order for every epoch. This may put the MLP at a disadvantage. The search and the fits were therefore repeated with a new order in every epoch, and Section 5.7 and Table B13 give the results.

**Edges of the search grids.** Over the 21 combinations of map and training scale, the chosen XGBoost depth always lies inside its range (depth 3 in 13 of them, depth 4 in four and depth 5 in four). However, the lower learning rate was chosen in 17 and the larger minimum child weight in seven, and the MLP search chose its largest width in 11 and its larger penalty in seven, so a wider search might improve either family. When the MLP search was repeated with a new order in every epoch, the largest width was chosen in three.

**Deep Sets.** The vector of each player slot (a *token*) passes through two 64-unit ReLU layers. The mean and the maximum over the tokens are concatenated with the 28 released features and passed through layers of 128 and 64 units to one logit. **Set Transformer.** A 64-unit token projection, two self-attention blocks (four heads, a 128-unit feed-forward layer, residual connections and layer normalisation) and mean pooling, followed by the same output layers. In both models the slots of dead players take part in the pooling and in the attention without a mask, and the effect of this choice was not tested.

**Set-model training.** Both are implemented in PyTorch 2.13.0 [20] and trained with Adam, learning rate 10⁻³, weight decay 10⁻⁵ and batch size 2,048, for at most 40 epochs. The rule for keeping an epoch is that of the MLP, and training stops after three epochs in a row that are not kept. The set models are unchanged from version 1.0.

**Preprocessing.** All features are standardised with the mean and standard deviation of the training rows, and a missing aggregate value becomes the training mean, for XGBoost as for the other models. Missing are the distances and heights of a side with no living player and the equipment values of the 1,632 corpus rounds without an equipment record, nearly all of them first rounds whose recording starts late (Section 3.4). The buy class of these rounds enters as its stored value −1. The 4,202 corpus rounds whose equipment is stored as zero entered every model with that zero as if it had been measured.

**Analyses outside the protocol note.** The note of 29 November (Section 4.5) mentions no result at the version 1.0 settings (Tables 3, 4, 7 and B2 to B4) beyond checks C3 and C4 of Table 6. Nor does it mention the gain from player positions, the rows against XGBoost (both Table 5), the comparison of XGBoost with the MLP (Section 5.2), any ensemble (Section 6), the results without Nuke, the states after the plant with at least two players alive, or the round-weighted, last-10-s and disagreement analyses. On the test period these were first computed before the holdout comparisons, except the changes and most rows without Nuke in Table 5, the direct test of Section 5.2 and the comparisons with the MLP ensemble in Section 6. The check of the two full-scale gaps in Section 4.4 and the removal of rounds without a plant flag (Section 5.7) were added on 21 and 22 December, after the holdout results were known. Every result in `results/v1_2/` is also post hoc, including the reference models, the results with any map other than Nuke left out, the removal of other data faults, the refits on a second system and the reshuffled MLP fits.

**Intervals.** The degrees of freedom of the *t* quantile in Section 4.4 follow the Welch-Satterthwaite formula, with the standard error from match resampling treated as known and the one from the four seeds given three degrees of freedom. The check that does not depend on the pairing of the seeds estimates the seed variance separately for every map, scale and model family. It assumes that a seed has unrelated effects on different maps, and with four seeds the fits give a sign against this only at 20% on the holdout. Among the intervals that it moves across zero are those of the selected test-period gap at 50% (now −0.91 [−1.76, −0.05]) and of the full-scale holdout gap between the Set Transformer and XGBoost (now −0.56 [−1.14, +0.01]). The interval of the selected test-period gap at full scale stays below zero in this form whichever map is left out, though only narrowly in the four cases named in Section 5.1. The check still compares two fits of the same model family on the same map and scale seed by seed, as in the comparison with and without player positions (Table 5), where both fits start from the same weights and see the training rows in the same order. If these fits were treated as unrelated, the full-scale interval for Deep Sets without Nuke would include zero. The approximate allowance for seed variation in the ensembles of Section 6 is a jackknife, which leaves each of the four seeds out of all ensembles of a map in turn, estimates a variance from the four results, and adds these variances over the maps to the variance from match resampling.

**Systems.** The 504 aggregate fits behind the main results ran on Linux with Python 3.13, XGBoost 3.1.2 and scikit-learn 1.9.1, with one thread per fit. They are the tuned models, the version 1.0 settings with 34 features, and the version 1.0 settings with the original 28 features, which are the "v1.0 aggregate models" of this paper. These refits were needed because XGBoost and the MLP do not give identical results on different systems, and version 1.0 had used Windows, scikit-learn 1.8.0 and four threads. With the version 1.0 selection, the refits give selected gaps of −2.35, −2.30 and −1.75 × 10⁻³ at the three scales, against −2.33, −2.25 and −1.74 as published, while single pairs with XGBoost move by up to 0.15. Table B13 shows how far the selected gap moves when the selected aggregate models are refitted on a second system.

## Appendix D. Version history

Version 1.0 was released on 27 September 2026 (data at [https://doi.org/10.5281/zenodo.22970589](https://doi.org/10.5281/zenodo.22970589)) and version 1.1 on 22 December 2026. The state tables, the partitions and every reported fit of a set model are the same in all three versions, and every reported fit of an aggregate model is the same in versions 1.1 and 1.2. Table D1 lists the changes in methods and in the main statements. Smaller figures that moved with the corrected aggregate models are not listed one by one.

**Table D1. Changes between the versions**, by the section of this paper to which they belong. Gaps, changes and advantages are × 10⁻³ log loss with 95% intervals, and those of version 1.0 cover match resampling only. A dash means that a version did not address the point.

| Subject | Version 1.0 | Version 1.1 | Version 1.2 |
|---|---|---|---|
| **Models and training** | | | |
| Aggregate features (3.2) | 28, with distances to the bombsites in x and y only | 34, with six height features | As version 1.1 |
| Aggregate features of the set models (1, 4.2) | The same 28 as the aggregate models | Described as the same in the introduction, although the aggregate models now had 34 | Corrected to the 28 released features, without the height features |
| Settings of the aggregate models (4.2) | One fixed setting at every scale, tuned at full scale as a robustness check only | Tuned for every map and scale. The edge of the MLP search was mentioned | As version 1.1. The edges of both searches are given (Appendix C) |
| Order of the MLP's training rows (Appendix C) | – | – | Disclosed that every epoch after the first repeated one order in both earlier versions. Search and fits made again with new orders (5.7, Table B13) |
| Epoch that is kept (Appendix C) | Described as the one with the best validation loss | As version 1.0 | Corrected. An epoch is kept only if it improves the best kept loss by more than 10⁻⁴ |
| Partition roles (4.1) | All states of a match in one partition | As version 1.0 | Stated per map, as 493 matches have different roles on different maps, 17 of them training on one map and test on another |
| **Uncertainty** | | | |
| Sources in the intervals (4.4) | Match resampling | Match resampling and seed variation, except for ensembles. Said to widen the intervals of the paper 1.3 to 1.6 times | As version 1.1. That range is for the selected pair on the test period, and is 1.1 to 1.5 on the holdout |
| Check that does not depend on the pairing of the seeds (4.4) | – | Given for the two full-scale gaps, whose reading it left unchanged | Made for 91 of the 92 different intervals in Tables 3, 4, 5 and 7, four of which move across zero |
| Differences whose interval includes zero (5, 6) | In places described as equality | In places described as equality | Described as no detected difference |
| **Full-scale advantage** | | | |
| Test period (5.1) | 1.74 (1.09 to 2.41), about 0.4% of the loss | 0.98 (0.11 to 1.86), about 0.2% of the loss | As version 1.1. Refits on a second system give 0.92 to 0.98, and one of their three intervals includes zero (5.7) |
| Holdout (5.6) | 1.73 (1.22 to 2.23) | 0.61 (0.03 to 1.18), 35% of the version 1.0 figure | As version 1.1. Refits on a second system give 0.56 to 0.62, and two of their three intervals include zero (5.7) |
| Against aggregate models tuned at full scale (4.5) | 1.36 (0.69 to 2.05), with the 28 features | Not mentioned | Mentioned again |
| Maps other than Nuke (5.1) | – | Nuke singled out, as the interval without it includes zero | Leaving out Ancient, Anubis or Overpass has the same effect, so Nuke is not singled out |
| Nuke (5.3) | 4.73 (3.05 to 6.48), growing with data (change −1.91 [−3.87, −0.03]) | 1.56 (−0.18 to 3.29), with no change detected on any map. 43% of the version 1.0 gap said to come from Nuke | As version 1.1. That share is from the refits and is 44% for the published fits |
| Maps with an interval below zero (5.3, Tables B5 and B8) | Ancient, Nuke and Overpass on the test period, and Mirage, Ancient, Nuke and Anubis on the holdout | Ancient and Overpass on the test period, and Ancient on the holdout | As version 1.1 for the reported fits. With the reshuffled MLP fits up to two more maps join them on each period |
| **Change with training data** | | | |
| Selected aggregate model (5.2) | The MLP on every map at 20% and XGBoost on five at full scale | The MLP on five maps at 20% and XGBoost on six at full scale | As version 1.1 |
| Selected pair, test period (5.2) | +0.59 [−0.17, +1.35], no detectable change | +0.45 [−0.82, +1.72], said to allow a change in either direction as large as the advantage | Same estimate, statement corrected. The interval excludes a widening as large as the advantage and includes a narrowing as large as the advantage estimated at 20% |
| Selected pair, holdout (5.6) | +0.07 [−0.51, +0.66], no detectable change | +0.82 [−0.01, +1.66], read as a stronger sign of a narrowing than on the test period | Same estimate, reading withdrawn, as the result depends on the fits. The change is +0.17 and +0.08 with the reshuffled MLP fits, whose intervals include zero, and +0.73 to +0.87 with the refits on a second system, where two of the three intervals lie above zero |
| Set models against XGBoost (5.2) | Ahead at every scale, by a margin that narrows by about 3.3 | Narrows by 1.32 (Deep Sets) and 1.40 (Set Transformer) once XGBoost is tuned at each scale, and the interval for Deep Sets at full scale includes zero | As version 1.1 |
| XGBoost and the MLP as data grow (5.2) | Only XGBoost said to close on the set models | As version 1.0, without a direct test | Tested directly. XGBoost minus MLP changes by −1.17 [−2.84, +0.50] on the test period and −1.36 [−2.67, −0.04] on the holdout. With the first set of reshuffled MLP fits it changes by −0.99 [−1.90, −0.08] and −1.57 [−2.37, −0.77], and with the second set both intervals exclude zero as well |
| XGBoost against the MLP at full scale (5.2) | Within 2.5 of each other on every map, with XGBoost ahead on four | XGBoost ahead by 1.01 (0.29 to 1.73) on the test period | On the test period this holds for the reported fits only, as it is 0.58 (−0.18 to 1.34) with the reshuffled MLP fits. On the holdout XGBoost is ahead by 1.09 (0.50 to 1.69), and by 0.64 and 0.73 with the two sets of reshuffled MLP fits |
| Set models against the MLP (5.2, 7) | Ahead at every scale | Ahead of the tuned MLP at every scale | Holds for the reported fits. With the reshuffled MLP fits the interval at 20% on the holdout includes zero for the Set Transformer in both sets and for Deep Sets in one of the two |
| **Source of the advantage** | | | |
| Set models without player positions, full scale (5.4) | Ahead of the MLP by 1.00 and 1.39, credited to the architecture with per-player health and alive status | Said to match the selected aggregate model (+0.25 [−0.50, +1.00] and −0.14 [−0.93, +0.65]), so that the advantage is about the size of what positions add. Ahead of the version 1.0 MLP by 1.04 and 1.43 | Withdrawn. They are behind on Nuke by 2.82 and 2.31, although one of the two sets of reshuffled MLP fits does not detect this for the Set Transformer. No difference is detected over the other six maps together on the test period, and none on Nuke once they receive the height features. On the holdout three of four intervals without Nuke favour these models with the reshuffled MLP fits. Against the reported MLP fits alone they are ahead by 0.74 and 1.13 on the test period (notes to Table B12) |
| Value of player positions with more data (5.4) | Said to appear only with more data, without a test | None detected at 20% and 0.89 and 0.85 at full scale, without a test of the growth | Growth tested on the test period, at 0.98 (0.58 to 1.38) and 0.78 (0.24 to 1.33). Without Nuke it is 0.77 (0.32 to 1.22) for Deep Sets, and none is detected for the Set Transformer. The full-scale gain is no longer detected once the models without player positions receive the height features, on Nuke for both set models and over all maps for Deep Sets, the only one refitted there |
| Advantage at 20% without player positions (5.4) | Not explained | Source not identified. An explanation that version 1.0 gave for full scale was cited for it | Source not identified. The reference to that explanation is dropped |
| Health summaries (5.4) | – | Said not to have been tried at 20% | Corrected. They were tried at 20% as well. Each side's five health values in sorted order raised the mean test loss of the aggregate models in all four settings tried, by 0.31 to 0.80 at 20% and by 0.24 to 0.49 at 100%, for which no intervals were computed |
| **Game situations** | | | |
| Before and after the plant (5.5) | Advantage said to concentrate before the plant | Withdrawn, as the difference is −0.81 [−2.22, +0.59] without the states with one player alive | As version 1.1 |
| One player alive (5.5) | Set model worse by 18.0 (12.9 to 23.3) | Worse by 19.18 (10.20 to 28.17), with unmasked slots of dead players given as a possible reason | Same estimate, reason withdrawn. The MLP has no player slots and is also far behind XGBoost there (+35.65 [+27.79, +43.50]) |
| First 15 s of a round (5.5) | No gap | No gap, said to be expected if the player tokens mainly add positions | No gap detected on the test period, and the reported aggregate models ahead by 1.11 (0.43 to 1.80) on the holdout. With the reshuffled MLP fits this gap is +0.59 [+0.02, +1.17] in one set and +0.24 [−0.68, +1.16] in the other, where it is not detected. Partly a matter of the aggregate family, as the set model is ahead of the reported MLP fits by 1.05 (0.28 to 1.82) on the test period |
| Opening kills and pistol rounds (5.5, Table B6) | By players alive, the advantage said to be largest just after the opening kills, at 3.55 (2.25 to 4.82) with eight or nine alive. Said to be absent in pistol rounds, with a gap of +0.05 | Largest with six or seven players alive, at 2.25 (1.07 to 3.43). The pistol rounds in the appendix only, at +1.51 [−2.98, +6.00] | Same estimates, with 1.82 (0.13 to 3.51) for eight or nine alive. In pistol rounds the reported aggregate models are ahead by 2.79 (0.29 to 5.28) on the holdout, which neither set of reshuffled MLP fits detects |
| T richer by 10,000 or more (5.5) | The largest advantage in any situation, 4.68 (2.39 to 7.00) | The same, 4.02 (1.56 to 6.48) | Same estimate. On the holdout it is not detected with the reported fits (−1.55 [−3.40, +0.29]), but with one of the two sets of reshuffled MLP fits |
| Situations by equipment (5.5, Table B6) | Equipment stored as zero counted as measured, 116 states unknown | As version 1.0, with −0.42 [−1.71, +0.87] within 3,000 on 179,117 states | Stored zeros counted as unknown, which leaves −0.57 [−1.82, +0.68] within 3,000 on 164,265 states and 14,968 states unknown |
| **Practical size** | | | |
| Selected aggregate ensemble (6) | Chosen by the validation loss of the ensemble, the MLP on every map. The pooled gap was not given and is −1.84, computed for version 1.2 from the archived fits | Chosen by the validation loss of single fits, XGBoost on six maps, gap −2.17, without mention of the new rule | As version 1.1. The rule of version 1.0 could not be applied, because validation predictions were not kept for the refitted aggregate models |
| Best set-model ensemble (abstract, 6) | – | Set Transformer, with the mixed aggregate ensemble said to come within 0.51 of it on the test period and within 0.18 on the holdout | Corrected to Deep Sets plus Set Transformer, whose loss is lower than that of the mixed aggregate ensemble by 0.63 on the test period and 0.33 on the holdout. Once seed variation is allowed for, the lead on the holdout is not established, and with the reshuffled MLP fits the lead on the test period is only marginal |
| Forecasts ten points or more apart (6) | 3.7% of states, with the set model closer to the outcome in 50.7% of them and its loss lower by 21.8 | 3.4% of states, with the set model closer in 48.9% of them and its loss lower by 14.6. Said to mean agreement in almost every state | 3.4% of states in 26% of rounds (2.4% and 2.2% of states with the two sets of reshuffled MLP fits), mostly due to the model family |
| Example rounds in Figure 5 (6) | Both models said to respond to the plant and to changes in the number of players alive | As version 1.0 | The statement on the plant is withdrawn. Three CT players die between the last state before the plant and the first state after it, so the effect of the plant alone cannot be seen |
| **Checks and data** | | | |
| Every round weighted equally (5.7, Table B9) | Full-scale gap −1.90 [−2.49, −1.31], change +0.02 [−0.67, +0.70] | Full-scale gap −1.08 [−1.86, −0.30], change +0.95 [−0.18, +2.07] | As version 1.1. On the holdout the change is +1.11 [+0.46, +1.77], and its interval includes zero with the reshuffled MLP fits |
| Last 10 s of a round removed (5.7) | Counted from the last observation, 5.4% of test states | Counted from the last kept state, contrary to the text, 11.4% of test states. Full-scale gap −1.22 [−2.17, −0.26], change +0.26 [−1.12, +1.64] | Rule of version 1.0 restored, 5.4% of test states. Full-scale gap −1.13 [−2.03, −0.24], change +0.38 [−0.93, +1.70] |
| Rounds without an observed freeze end (3.3) | Said to be excluded | As version 1.0 | Corrected. Only rounds without any player movement were excluded, whereas 1,612 corpus rounds and 412 holdout rounds whose recording starts after the freeze end were kept |
| Faults in the data (3.4, Appendix E) | – | Rounds without a plant flag | Also equipment stored as zero (1.54% of states), a wrong bombsite (3.9% of checked planted rounds), duplicate recordings, knife rounds and others, with a file of flags. Removing them moves the full-scale gap by at most 0.07 |
| Audit of the eligibility rules (3.3, Appendix E) | Extra entities explained as coaches in the first frames, and one early plant flag by removed frames | As version 1.0, and one kept state said to carry the plant flag in a round without a plant | Corrected. An extra entity, usually a coach, often stays for much of the round, the early plant flag came from one that joined during a timeout, and the kept state follows a plant completed just after time ran out |
| Order of the player slots (3.2) | Said to carry no information | As version 1.0 | Corrected. Within each side the living players come first and then the dead ones, each group in ascending order of SteamID. The set models of this paper ignore the order, but another model could use it (`DATASET_CARD.md`) |
| Rounds without a plant flag (Appendix E) | – | Missing plant time confirmed as the cause for the checked rounds only | Cause found for nearly all of them, either a missing plant time or a recording that breaks off early |
| Content of the holdout (5.6) | Every recording on six maps | As version 1.0 | Every recording that was held when the holdout was built |
| Refits on another system | – | Said to differ in the fourth decimal place | Corrected, as this holds for a typical fit only. The loss of an XGBoost fit typically differs by 0.2 to 0.3 × 10⁻³ on the test period, but the largest difference found is 1.6 there and 2.0 on the holdout, that is in the third decimal place |
| Losses at version 1.0 settings (Table B2) | – | Called published | Called refits |
| **Related work and provenance** | | | |
| Rounds in ESTA (2) | 41,782 | Removed, as the ESTA paper does not confirm the number | Restored, with ESTA's repository as the source |
| Difference from the ESTA result (7) | No single cause can be named | The amount of data said not to explain it | Withdrawn, as ESTA's benchmark trained on one state per round. No single cause can be named |
| Why version 1.0 found a larger advantage (7) | – | Three choices said to overstate the value of the player-level representation | Two of them overstated it. The third, intervals without seed variation, overstated the precision |
| Earlier studies (2) | Seven references | Two win-probability studies added | Further studies and the software added, and the descriptions of four earlier studies corrected or completed |
| Earlier use of the test period (4.5) | Stated | Not mentioned | Stated again |
| Publication of the protocols (4.5) | Holdout protocol public before its analysis | Not stated that the protocol note of 29 November had not been public, nor that the order of the first steps of version 1.0 rests on the author's records | Both stated |
| Review of version 1.0 (4.5) | – | Cited without being public | Public in `benchmark/v1_1/review_controls/` |
| Analyses outside the protocol note (4.5, Appendix C) | – | List incomplete | List extended |
| Predictions of the aggregate fits | Archived | Not yet archived | Archived with this version |

Version 1.2 also adds results that have no counterpart in the earlier versions, namely the reference models (Table B11), the gap with single maps left out, except for Nuke on the test period (Sections 5.1, 5.6 and 5.7), the set models without player positions by group of maps and on the holdout (Table B12), the refitted aggregate models and the reshuffled MLP fits (Table B13), an approximate allowance for seed variation in the intervals of the ensembles (Section 6), the game situations against each aggregate family and on the holdout, the full-scale gap without the known data faults (Table E1), and the composition of the partitions (Table E2). All of them are post hoc (Section 4.5).

## Appendix E. Data quality

This appendix gives the detail behind Sections 3.1, 3.3 and 3.4. The audit against raw recordings and the comparison with stored timestamps were part of version 1.0, before any holdout was built. The rest, including the causes of their exceptions, was added after the holdout results were known.

**Audit of the screening rules.** Raw recordings were in general not kept after parsing. The 48 used here still existed when the audit was made, and are thus a convenience sample. They contain 1,010 rounds of the corpus, of which 962 could be matched to raw events. The kept states of these rounds are 8,824 from training, 7,605 from validation and 422 from the test period. The 17 live states that the rules remove lie in the last second before an explosion, between the limit of 40 s after the plant and the explosion at 41 s. The 48 unmatched rounds include 17 first rounds, among them every round of these recordings that starts late or lacks an equipment record, so this audit could hardly have shown the missing plant times described below, nearly all of which lie in such rounds. Of the 121 kept states that follow the decision, the one that does not follow a defusal belongs to a round in which the plant was completed just after time ran out. Such plants leave 163 kept states in the corpus and 38 in the holdout, which carry the plant flag although CT had already won the round.

**The plant flag against stored timestamps.** For matches from 21 July 2026, the stored plant timestamps of 18,608 rounds allow a second check on 369,411 states. The flag turned on early in one round, by up to 29 s in 6 states, because the movement of an extra entity that joined during a timeout was taken for the end of freeze time. A further 2,596 states (0.70%) fell after the stored plant without the flag. Of these, 1,880 are single states just after the plant, all but one of them within one second, which agrees with the audited recordings, where the flag is late in 61 states and always by less than one second. The other 716 belong to 128 rounds in which the flag never turns on.

**Missing plant flags.** The flag is set from the plant time in seconds after the freeze end, and stays off where the round record has no such time. This is the case in 957 of the 146,905 corpus rounds with a recorded plant, 912 of them first rounds of a map, and in 224 of the 37,067 holdout rounds with one, 212 of them first rounds. In 921 and 213 of these rounds, nearly all of which start late, the record lacks the equipment and the end of freeze time as well. In the other 36 and 11 the recorded plant lies before the end of freeze time, so it is not a plant of the live round, and any plant that followed is missing from the record. Column `plant_time_missing` of `evidence/plant_records.parquet` marks all of them.

The released states alone show a missing flag only where a round ended by explosion or defusal without any planted state. The corpus has 635 such rounds among 81,660 (0.78%), and they are concentrated in the first round of a map, at 11.8% against 0.3% in later rounds. The holdout has 180 among 20,715 (0.87%), with the same pattern (12.5% against 0.4%). In 396 of the corpus rounds and 110 of the holdout rounds the cause is the missing plant time, and in 231 and 70 the recording of the round breaks off before a released state could show the plant, which leaves 8 corpus rounds, 7 of them without a plant in the round record. When a timeout or pause is called during live play, the parser drops the rest of the round, and all four rounds of the audited recordings that break off had such a call before the decision. About 0.7% of all corpus rounds break off before the decision.

The counts of 635 and 180 leave out rounds that T won by elimination, in which the released states cannot show a missing flag. The position files show a plant in 417 corpus and 90 holdout rounds of that kind that start late or lack an equipment record, and so have no plant time. A user who needs a correct plant flag should therefore remove the rounds marked by `plant_time_missing` and those marked by `clock_starts_too_early` in `evidence/quality_flags.parquet` (see below). Apart from the single late states described above, these two groups cover nearly all errors of the flag that we found.

**The marked faults.** `evidence/quality_flags.parquet` has one row per round of the corpus and the holdout, with a column for each fault in Table E1. It has no column for plants completed after time ran out, for a wrong pistol-round indicator or for the 260 corpus and 72 holdout rounds in which the buy class and this indicator disagree on whether the round is a pistol round. Rounds whose recording breaks off are marked in `evidence/plant_records.parquet` instead. The counts of missing plant flags, knife rounds, extra entities, equipment values that are too high and clocks that start too early are lower bounds. The true plant site was read from the callout (the named area of the map) of the player carrying the bomb in the 3.5 s before the plant or, where no carrier could be read, from the only bombsite on which a living T player stood, and the file gives this site for correction. The share of wrong sites is 4.1% in training, 4.1% in validation and 2.8% in the test period. Equipment stored as zero comes from 198 corpus and 56 holdout recordings and entered the models as a real value, whereas a missing equipment record became the training mean (Appendix C). In 27 training and 29 holdout recordings the stored equipment values of one side, or in a few of both, are several thousand dollars too high.

In 22 corpus and 11 holdout rounds the clock starts too early, because a single entity moved at least 5 s before anyone else and this movement was taken for the end of freeze time. The plant flag follows the same clock, and in 17 of these corpus rounds, among them the one described above, and 4 of the holdout rounds it is on in 70 and 11 states while a T player still holds the bomb. Five rounds marked as starting late also have such a clock, and in two knife rounds with that mark it is right.

An extra entity, usually a coach, often stays in the recording for much of the round and is counted as a living player once a real player of its side has died, which makes the alive count and total health too high in at least 1,721 corpus states and 283 holdout states. Knife rounds, fought with knives before a map to decide which team chooses its side, are nearly all stored as the first round of the map and carry the pistol-round indicator. This indicator is meant for the first round of each half, when teams can afford little more than pistols. It follows the recording's own count, so an extra or replayed round shifts it, and at least 3.4% of the corpus rounds with it, and 2.3% in the holdout, are not pistol rounds.

Nine recordings appear twice under different match IDs. Five of these pairs lie within training, one within the test period, one within the holdout and two between those two periods, and two more training recordings hold their rounds twice. The corpus thus holds 12,736 distinct recordings from 5,722 matches and the holdout adds 3,179 from 1,535. No training recording has a copy in another partition.

**Table E1. Known data faults and the full-scale gap without them.** Gaps are for the selected pair (× 10⁻³ log loss), with 95% intervals. They come from scoring the reported models again without the marked rounds, and no model was refitted. States are all states of the marked rounds, and a round can carry several flags. The corpus columns count all three partitions, but only the test period enters the test gap. It holds 1,828 of the 12,389 marked corpus rounds, one of them with an extra entity and none with equipment values that are too high.

| Rounds marked | Corpus rounds | Corpus states | Holdout rounds | Holdout states | Test gap without them | Holdout gap without them |
|---|---:|---:|---:|---:|---:|---:|
| All rounds, as reported | 273,053 | 4,768,984 | 68,348 | 1,192,077 | −0.98 [−1.86, −0.11] | −0.61 [−1.18, −0.03] |
| Wrong plant site | 5,305 | 115,712 | 0 | 0 | −1.01 [−1.88, −0.14] | −0.61 [−1.18, −0.03] |
| Equipment stored as zero | 4,202 | 73,443 | 1,137 | 19,604 | −1.04 [−1.91, −0.17] | −0.67 [−1.27, −0.07] |
| Equipment stored as zero or not recorded | 5,834 | 94,144 | 1,546 | 24,631 | −1.01 [−1.88, −0.14] | −0.67 [−1.28, −0.07] |
| Recording starts late | 1,612 | 20,371 | 412 | 5,055 | −0.97 [−1.84, −0.10] | −0.61 [−1.20, −0.02] |
| Plant flag missing | 635 | 8,988 | 180 | 2,537 | −0.97 [−1.84, −0.10] | −0.60 [−1.19, −0.02] |
| Knife round | 334 | 1,720 | 55 | 278 | −0.98 [−1.86, −0.11] | −0.60 [−1.18, −0.02] |
| Second copy of a round | 188 | 3,011 | 61 | 937 | −0.98 [−1.85, −0.11] | −0.60 [−1.18, −0.02] |
| Extra entity counted as a player | 164 | 2,051 | 33 | 332 | −0.98 [−1.86, −0.11] | −0.60 [−1.18, −0.02] |
| Equipment value too high | 613 | 10,577 | 632 | 11,203 | −0.98 [−1.86, −0.11] | −0.59 [−1.17, −0.01] |
| Clock starts too early | 22 | 282 | 11 | 101 | −0.98 [−1.85, −0.11] | −0.61 [−1.19, −0.03] |
| Any data-quality flag | 12,389 | 226,649 | 2,358 | 38,022 | −1.05 [−1.92, −0.18] | −0.66 [−1.26, −0.05] |

**Composition.** Table E2 gives the level of play and the format by partition, counted in recordings, whereas the shares for the whole corpus in Section 3.1 count matches. The rank of a team is its HLTV world ranking on the page of the match. The split is by match and not by team, so in most recordings of the test period and the holdout at least one of the two teams also plays in the training matches of the same map. The match list behind these counts and those of Section 3.1 holds the matches that we collected from HLTV.org for both periods, and it is not released. Of its matches between two top-30 teams in the corpus period, 4 of 361 are included before 11 June 2026 and 89 of 96 from that day.

**Table E2. Composition of the partitions.** Shares of recordings. Shared teams were counted for the last two partitions only.

|  | Training | Validation | Test period | Holdout |
|---|---:|---:|---:|---:|
| Recordings | 8,922 | 1,906 | 1,914 | 3,182 |
| Both teams in the top 30 | 0.1% | 6.0% | 4.6% | 5.5% |
| Both teams in the top 50 | 3.6% | 10.2% | 9.4% | 10.7% |
| Both teams in the top 100 | 22.2% | 28.5% | 26.9% | 26.7% |
| At least one team unranked | 21.3% | 28.9% | 32.1% | 31.5% |
| Played online | 73.5% | 65.4% | 65.9% | 80.5% |
| Both teams also in the training matches of the map | – | – | 50.2% | 43.8% |
| Neither team in the training matches of the map | – | – | 11.4% | 13.7% |

Of the 15,160 benchmark maps played in the listed matches of the corpus period, 83.9% are included, as are 99.0% of the 3,207 in the holdout period. Coverage is uneven over time, with fewer than half included from 22 to 25 January (84 of 336), from 19 to 21 February (151 of 310) and from 6 to 11 July 2026 (2 of 173), mostly because we hold no processed recording of the rest. The same holds for 28 January (2 of 66) and 13 April (16 of 37), when most of the others had been processed without player positions.
