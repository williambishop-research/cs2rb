## 3 The CS2RB dataset

### 3.1 Corpus and sampling

A match is played on one or more maps, each with its own recording, and every map consists of many rounds. CS2RB covers {{n:C/composition/released_files/corpus/matches}} professional CS2 matches played between 22 January and 18 August 2026, giving {{n:D/dataset_manifest/totals/recordings}} map recordings with {{n:D/dataset_manifest/totals/rounds}} rounds and {{n:D/dataset_manifest/totals/states}} states (Table 1). The source is the public match recordings (demos) linked from HLTV.org, parsed with awpy [@awpy] and demoparser2 [@demoparser2] into position files holding about one observation per player per second.

The end of freeze time, the buying period in which players cannot move, is estimated as the first observation with player movement. From there, every fifth observation is kept, giving a state about every five seconds for up to 155 s of round time. Against the freeze-end timestamps of {{n:E/stored_timestamp_reference/rounds_with_stored_freeze_end}} rounds, stored only from 21 July 2026 on, the estimate is late by a median {{a:E/stored_timestamp_reference/freeze_end_estimate_minus_stored_seconds/median}} s, and {{pc:E/stored_timestamp_reference/freeze_end_estimate_within_2s_share#2}} of estimates are within 2 s. This check does not cover rounds whose recording starts late (Section 3.4).

**Table 1. Corpus composition.** Matches are counted per map, and a match can appear on several maps.

{{t:corpus}}

Most of these matches are below the top level of the game. By the HLTV ranking at the time, both teams are in the top 100 in {{pc:C/composition/matches_by_period/corpus/both_top_100/share#0}} of them, at least one team is unranked in {{pc:C/composition/matches_by_period/corpus/a_team_unranked/share#0}}, and {{pc:C/composition/matches_by_period/corpus/online/share#0}} were played online. Matches between two top-30 teams are nearly absent before 11 June 2026, because almost all of them had been processed with an earlier parser that kept no player positions. They make up {{pc:C/composition/entries_by_partition/train/both_top_30/share}} of the training recordings against {{pc:C/composition/entries_by_partition/test/both_top_30/share}} in the test period (Appendix E). Overpass left the competitive map pool on 8 July 2026 and was replaced by Cache [@valve2026pool], which CS2RB does not cover.

Every state of a round shares that round's outcome, so a model has at most as many independent outcomes as training rounds, between about {{x:train_rounds_min}} (Overpass) and {{x:train_rounds_max}} (Dust2) with all training matches and about a fifth of that with 20% of them.

### 3.2 State representations

The released aggregate representation has 28 features. Nine describe the state of the round: alive count and total health per side, elapsed time, whether the bomb is planted (the *plant flag*), plant site as two indicators and time since the plant. Five describe the economy: freeze-end equipment value per side, its buy class (one of four ranges of that value, or a class of its own for pistol rounds, the first of each half) and a pistol-round indicator (rounds 1 and 13 of the recording's own count). The other {{x:n_position_summaries}} summarise where the players are: each side's minimum and mean distance to each bombsite centre, its number of players on a bombsite, and the spread of its players, horizontally and in height. Bombsite centres are estimated only from training-period recordings.

The distances are straight lines in x and y only, whereas Xenopoulos et al. [@xenopoulos2020] argued for path distance. On Nuke, the bombsites are stacked, with centres only {{x:sites_apart_nuke}} game units apart against {{x:sites_apart_others}} on the other maps (Table B4), so horizontal distance says little about which site a player is near. The aggregate models therefore receive six height features as well, each side's mean, minimum and maximum height of living players, bringing their input to 34 features.

The individual-player representation adds ten player slots, five per side. Each slot records side, x/y/z position, sine and cosine of view yaw, health, an alive flag, and horizontal velocity since the previous observation. "Player positions" stands for the position, view direction and velocity in these slots, all zero for dead players. No player identifiers are included, and slot order does not affect the predictions of the set models.

### 3.3 Live states only

Recordings continue for several seconds after a round is decided, and including them would reward models for recognising finished rounds. CS2RB therefore excludes a state when it shows that the round is over:

- no CT player is alive,
- no T player is alive and no bomb is planted,
- the bomb was planted at least 40 s ago (it explodes after about 41 s),
- at least 115 s have elapsed without a plant (the time limit of a round).

It also excludes states with more than five living entities on one side, usually because of a coach, and the {{x:rounds_without_movement}} rounds without any observed player movement. The rules for single states use only information available at the moment of that state. Together the rules remove {{x:excluded_states}} states ({{x:excluded_share}}) and no whole match.

We validated the rules against the exact events of {{n:E/canary_reference/rounds}} rounds from {{n:E/canary_reference/recordings}} surviving raw recordings (Appendix E). They keep {{n:E/canary_reference/v1_live_states_kept}} of the {{n:E/canary_reference/live_states}} live states and remove {{pc:E/canary_reference/historical_after_resolution_removed_share#0}} of the {{n:E/canary_reference/historical_states_after_resolution}} states after the decision. All but one of the remaining {{n:E/canary_reference/v1_kept_states_after_resolution}} ({{pc:E/canary_reference/v1_kept_after_resolution_share#2}} of the kept states) follow a bomb defusal, which the state features cannot show. Their effect is tested in Section 5.7 by removing the last 10 s of each round's recording.

### 3.4 Known data faults

Checks made after fitting the models led us to mark {{pc:C/quality_flags/at_least_one_flag/corpus/share_of_rounds}} of the corpus rounds and {{pc:C/quality_flags/at_least_one_flag/holdout/share_of_rounds}} of the holdout rounds (later matches, Section 5.6) with data-quality flags in `evidence/quality_flags.parquet`. The state tables and the reported models are unchanged, and Section 5.7 tests the effect of leaving these rounds out. Table E1 lists the flags and Appendix E further, unmarked faults.

The stored plant site is wrong in {{n:C/quality_flags/plant_site/corpus/wrong_rounds}} of the {{n:C/quality_flags/plant_site/corpus/checked_rounds}} planted corpus rounds that could be checked ({{pc:C/quality_flags/plant_site/corpus/wrong_share_of_checked_rounds}}), most often on Nuke, and in none of the {{n:C/quality_flags/plant_site/holdout/checked_rounds}} checked in the holdout, because the site was inferred from player positions for most corpus recordings and taken from the bomb event in later ones. Equipment is missing but stored as zero for both sides in {{n:C/quality_flags/flags/equipment_stored_as_zero/corpus/rounds}} corpus rounds. In {{n:C/quality_flags/flags/starts_after_freeze_end/corpus/rounds}} corpus rounds, nearly all of them the first of a map, the recording is marked as starting after freeze time. In all but {{x:late_exceptions}} the round clock starts too late, and the equipment record and any plant flag are missing. The plant flag never appears in {{n:C/quality_flags/flags/plant_flag_missing/corpus/rounds}} corpus rounds that ended by explosion or defusal, nearly always because the plant time is missing or the recording breaks off early.
