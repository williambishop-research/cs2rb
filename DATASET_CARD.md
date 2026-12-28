# Dataset card: CS2RB, the Counter-Strike 2 Round Benchmark

CS2RB contains 4,768,984 game states from 273,053 rounds of professional Counter-Strike 2. A state is a snapshot of a round, taken about every five seconds of live play. It describes both teams and all ten players, and it is labelled with the side that won the round. A second set of 1,192,077 states from later matches is kept apart as a holdout. The data support one task: estimating the probability that the defending side (CT) wins the round, given the state at that moment.

**Version of the data.** This card describes the data of version 1.0. The state tables, the splits and all files in `data/` and `data_holdout/` are unchanged in versions 1.1 and 1.2 of the benchmark, with the same checksums. Version 1.2 adds two files, `evidence/quality_flags.parquet` and `evidence/plant_records.parquet`. Together they mark, round by round, most kinds of known data fault, most of which were found after the models had been fitted. None of the faults is corrected in the tables, so that the published results can still be reproduced.

- **Archive:** https://doi.org/10.5281/zenodo.22970588 (this address always leads to the newest version)
- **Code, results and paper:** https://github.com/williambishop-research/cs2rb
- **Licence:** CC BY 4.0 for the data ([LICENSE-DATA.md](LICENSE-DATA.md)), MIT for the code ([LICENSE](LICENSE)). The data licence covers the author's own rights. Counter-Strike 2 and its game assets belong to Valve Corporation. CS2RB is an independent research project and is not affiliated with or endorsed by Valve, HLTV or any tournament organiser.

| To find out | Read |
|---|---|
| how to download and load the data | [Getting started](#getting-started) |
| which files there are and what a column means | [Files](#files) and [Columns](#columns) |
| how the states were made and which were left out | [How the states were built](#how-the-states-were-built) |
| what is wrong in the data and what to do about it | [Known data faults](#known-data-faults) |
| which matches are included | [Composition and coverage](#composition-and-coverage) |

## Getting started

The state tables are in the archive. All other files described here are small and already in the repository.

| States of | File in the archive | Size | Where to put it |
|---|---|---:|---|
| the corpus | `cs2rb_v1_data.zip` | 1.43 GB | unpack it and move `cs2rb_v1/states/` to `data/states/` |
| the holdout | `cs2rb_v1_holdout_data.zip` | 0.42 GB | unpack it in the main folder of the repository, which fills `data_holdout/` |

`sha256sum -c SHA256SUMS.txt`, run inside `data/` and inside `data_holdout/`, checks the files. The other archives hold predictions of fitted models and are not needed to use the data (see the [README](README.md)).

```python
import pandas as pd

name = "de_mirage"
states = pd.read_parquet(f"data/states/{name}.parquet")
splits = pd.read_parquet("data/splits.parquet").query("map_name == @name")
states = states.merge(splits[["match_id", "partition"]], on="match_id", validate="many_to_one")

train = states[states.partition == "train"]            # 558,888 of the 799,712 states of Mirage
label = train["label_ct"]                              # 1 if CT won the round
team_features = train.loc[:, "ct_alive":"t_z_spread"]  # 28 columns
player_features = train.loc[:, "p0_side":"p9_vy"]      # 100 columns
```

Four things to know before the first model:

1. **Split by match, as in `splits.parquet`.** All states of a round share one label, so a random split of states would put the same round on both sides.
2. **Some columns are not inputs.** `win_reason` tells the outcome, `tick`, `fe_tick` and the ID columns are keys, and everything in `rounds.parquet` is known only after the round.
3. **Some team features are missing.** The four distances of the T side are NaN in the 2.2% of states without a living T player. `ct_equip` and `t_equip` are NaN where no record exists, but 0 for both sides also means missing. The paper replaced every NaN by the mean of the training states and left the zeros as they are.
4. **To compare a model with the paper,** fit one model per map on the training partition, choose it on the validation partition, and keep every released state. The paper averages the log loss (natural logarithm, probabilities clipped to [10⁻⁶, 1 − 10⁻⁶]) over all 711,651 test states, so a map with more states counts for more. The published losses are means of four fits with different seeds. Table 2 of the paper gives them for each map and Table B11 for all maps together. Those for the holdout are in Tables B8 and B11. For any other use, consider the [cleaning steps](#cleaning-steps) below.

## Contents

The corpus has 12,742 map recordings from 5,725 matches played between 22 January and 18 August 2026. A match usually has several maps, so the match counts per map do not add up to 5,725.

| Map | Recordings | Rounds | States | Train / validation / test matches | Test period (UTC) |
|---|---:|---:|---:|---:|---|
| Dust2 | 2,595 | 55,245 | 980,813 | 1,816 / 389 / 390 | 17 Jul – 18 Aug 2026 |
| Mirage | 2,248 | 47,837 | 799,712 | 1,574 / 336 / 338 | 19 Jul – 18 Aug 2026 |
| Inferno | 1,561 | 33,361 | 628,740 | 1,093 / 234 / 234 | 18 Jul – 18 Aug 2026 |
| Ancient | 2,097 | 45,185 | 738,019 | 1,470 / 312 / 315 | 18 Jul – 18 Aug 2026 |
| Nuke | 2,090 | 44,797 | 767,221 | 1,463 / 313 / 314 | 15 Jul – 18 Aug 2026 |
| Anubis | 1,120 | 24,315 | 435,812 | 784 / 168 / 168 | 25 Jul – 18 Aug 2026 |
| Overpass | 1,031 | 22,313 | 418,667 | 722 / 154 / 155 | 28 May – 3 Jul 2026 |

Over all maps the training partition has 3,331,108 states from 191,052 rounds, validation has 726,225 from 41,322 and test has 711,651 from 40,679.

Overpass left the competitive map pool on 8 July 2026 and was replaced by Cache, which CS2RB does not cover. The last Overpass recording is from 3 July, so its test period is earlier than those of the other maps.

The holdout has 3,182 recordings from 1,536 matches played between 19 August and 25 September 2026, with 68,348 rounds and 1,192,077 states on the same maps without Overpass.

CT won 52.3% of the corpus rounds, and 49.4% of the corpus states carry the label 1 (holdout: 52.2% and 49.2%). A round has between 1 and 31 states, with a median of 18.

## Files

| File | Content |
|---|---|
| `data/states/de_<map>.parquet` | One row per released state (archive only) |
| `data/rounds.parquet` | One row per exported round: label, ending and state counts |
| `data/matches.parquet` | Start time of every match, one row per map and match |
| `data/splits.parquet` | The frozen partition of every match, one row per map and match |
| `data/geometry.json` | The bombsite centres used for the distances, with the training matches and recordings they come from |
| `data/dataset_manifest.json`, `data/build_report.json`, `data/SHA256SUMS.txt` | Counts per map, the checks made during the build, and checksums |
| `data_holdout/` | The holdout: `states/`, `rounds.parquet`, `matches.parquet`, `build_report.json` and `SHA256SUMS.txt`, with the same columns as the corpus files. It has no splits, because all of it is for evaluation |
| `evidence/quality_flags.parquet` | New in version 1.2. One row per released round of both sets, with a column for each marked fault |
| `evidence/plant_records.parquet` | New in version 1.2. One row per released round of both sets: what the round records say about the plant |
| `evidence/freeze_rounds.parquet` | The estimated end of freeze time of every corpus round |
| `evidence/canary_rounds.parquet`, `evidence/canary_v01_states.parquet` | Exact events of the rounds that were parsed again from raw recordings, and the states of these rounds before any were excluded |
| `evidence/stored_round_timestamps.parquet` | Freeze-end and plant timestamps from the project database, for matches from 21 July 2026 |

`demo_id` and `round_num` together identify a round in every table of states or rounds, and no `demo_id` occurs in both the corpus and the holdout. `matches.parquet` and `splits.parquet` hold no rounds and are joined by `map_name` and `match_id`.

## Columns

"Never missing" means that the column has no empty values. It does not mean that every value is right, and the last column names the faults that matter.

### State tables: keys, label and outcome

| Column | Type | Meaning | Before you use it |
|---|---|---|---|
| `demo_id` | int64 | Number of the map recording | Key, not an input. Never missing |
| `match_id` | int32 | Number of the match | Key, not an input. Never missing. A match has at most one recording per map |
| `round_num` | int64 | Number of the round in the recording, from 1 | Key, not an input. Never missing. It is the recording's own count, which includes knife rounds and replayed rounds and in a few recordings skips numbers |
| `tick` | int64 | Tick of the recording at which the state was taken, 64 per second | Key, not an input. Never missing. In recordings joined from two files it starts again part-way, so order rounds by `round_num` |
| `map_name` | string | `de_dust2`, `de_mirage` and so on | Key. Never missing |
| `label_ct` | int8 | **The target:** 1 if CT won the round, 0 if T won it | Never missing |
| `win_reason` | string | How the round ended. CT won: `t_killed` (all T players dead), `bomb_defused`, `time_ran_out`. T won: `ct_killed` (all CT players dead), `bomb_exploded` | Never an input, because it is the outcome. Never missing |
| `fe_tick` | double | Tick of the estimated end of freeze time, a whole number | Not an input. Never missing |

### State tables: the 28 team features

All are of type float (32 bit). Each `ct_` column has a `t_` counterpart. "Living players" are the players of that side with health above zero.

| Column | Unit | Meaning | Missing values | Before you use it |
|---|---|---|---|---|
| `ct_alive`, `t_alive` | players | Living players, 1 to 5 for CT and 0 to 5 for T | never | `t_alive` is 0 only after a plant, because other states without a living T player are excluded. Too high by one or two in some states of the rounds marked `extra_entity` |
| `ct_hp`, `t_hp` | health points | Total health of the living players, 0 to 500 | never | Too high in the same states |
| `elapsed_s` | seconds | Time since the estimated end of freeze time, `(tick - fe_tick) / 64` | never | Usually about 0.6 s too low, more in rounds marked `starts_after_freeze_end` and too high in those marked `clock_starts_too_early` |
| `planted` | 0 or 1 | The bomb is planted | never, but see right | Stays 0 for the whole round where the plant time is unknown (`plant_time_missing`) |
| `time_since_plant` | seconds | Time since the plant, 0 while `planted` is 0 | never | About 0.6 s too low, because it is `elapsed_s` minus the plant time counted from the true end of freeze time. Always below 40 |
| `site_a`, `site_b` | 0 or 1 | The bomb is planted on A, or on B | both 0 in 425 planted corpus states | Wrong in 3.9% of the planted corpus rounds that could be checked. `plant_site` in `quality_flags.parquet` gives the right one |
| `ct_equip`, `t_equip` | in-game dollars | Equipment value of the side's players at the end of freeze time as the game counts it, added up. The same for the whole round | NaN in 0.43% of corpus states | A value of 0 for both sides also means missing (another 1.54% of corpus states). Too high in recordings marked `equipment_value_too_high` |
| `ct_buy`, `t_buy` | code | Buy class: 0 pistol (rounds 1 and 13), 1 eco (below 5,000), 2 semi-eco (5,000 to 9,999), 3 semi (10,000 to 19,999), 4 full (20,000 or more) | −1, where the equipment is NaN | An ordered code, not a measurement. Stored zeros are in class 1, or in class 0 in rounds 1 and 13 |
| `is_pistol` | 0 or 1 | `round_num` is 1 or 13 | never | Follows the recording's own count, so it is wrong in at least 3.4% of the corpus rounds that carry it |
| `ct_min_dA`, `ct_min_dB`, `t_min_dA`, `t_min_dB` | game units | Horizontal distance (x and y) from the centre of site A or B to the nearest living player of the side | NaN when the side has no living player, which happens for T only (2.2% of states) | Ignores height. On Nuke, where the sites lie above each other, it says little about which site a player is near |
| `ct_mean_dA`, `ct_mean_dB`, `t_mean_dA`, `t_mean_dB` | game units | The same distance, averaged over the living players | as above | As above |
| `ct_spread`, `t_spread` | game units | Horizontal spread of the living players: the square root of the summed sample variances of x and y, with divisor n − 1 for n living players | never | 0 with fewer than two living players. In numpy the divisor needs `ddof=1` |
| `ct_on_site`, `t_on_site` | players | Living players who stand in a bombsite, A and B together | never | Does not say which site |
| `ct_z_spread`, `t_z_spread` | game units | Sample standard deviation of the height of the living players, also with divisor n − 1 | never | As for the horizontal spread |

The paper adds six height features, the mean, lowest and highest `z` of each side's living players. They are not stored. `benchmark/v1_1/fit_v11.py` computes them from the player columns.

### State tables: the 100 player columns

Ten slots with ten values each, named `p<slot>_<value>`, all of type float (32 bit) and never missing. Slots 0 to 4 hold CT players and slots 5 to 9 hold T players. In the slot of a dead player every value except `side` is 0.

| Value | Unit | Meaning |
|---|---|---|
| `side` | 0 or 1 | 1 for CT, 0 for T |
| `x`, `y`, `z` | game units | Position, `z` is the height |
| `cos_yaw`, `sin_yaw` | none | Horizontal view direction, as cosine and sine of the angle |
| `hp` | fraction | Health divided by 100 |
| `alive` | 0 or 1 | The player is alive |
| `vx`, `vy` | game units per second | Horizontal velocity, the change of position since the previous observation about one second earlier. Limited to ±500, and 0 at the first observation of a player in a round |

**The order of the slots carries information.** Within each side the living players come first and then the dead ones, each group in ascending order of SteamID. While all five are alive, a slot therefore holds the same player from state to state. The SteamIDs themselves are not released. The set models of the paper ignore the order. Shuffle the slots within each side before training a model that does not.

### `rounds.parquet`

One row per exported round, 273,160 in the corpus and 68,378 in the holdout. Nothing in this table may be a model input. No column has empty values.

| Column | Type | Meaning |
|---|---|---|
| `demo_id`, `match_id`, `round_num`, `map_name` | int64, int32, int64, string | Keys, as in the state tables |
| `label_ct`, `win_reason` | int8, string | Winner and ending, as in the state tables |
| `historical_states` | int64 | States of the round before the exclusion rules |
| `v1_states` | int32 | Released states of the round. It is 0 for 107 corpus rounds and 30 holdout rounds in which every state was excluded, and these rounds do not appear in the state tables |
| `last_exported_tick` | int64 | Tick of the last sampled state before the exclusion rules. In the rounds checked against raw recordings it lies a median 3.6 s after the decision. In the last round of a recording it falls shortly before the decision, because the recording stops there. After the last round of a half it can come much later, by up to 96 s, and in a round that breaks off it can come long before the decision |

### `matches.parquet` and `splits.parquet`

One row per map and match, without empty values.

| Column | Type | Meaning |
|---|---|---|
| `map_name`, `match_id` | string, int32 | Keys |
| `datetime_utc` (`matches.parquet`) | timestamp | Start of the match in UTC, the same for all maps of a match |
| `partition` (`splits.parquet`) | string | `train`, `validation` or `test`. A match can have different roles on different maps |

### `geometry.json`

For each map, `centers` holds the x and y of the two bombsite centres, `sampled_demo_ids` and `training_match_ids` the 40 training recordings behind them and their matches, and `smallest_training_match_ids` the matches of the 20% training subset.

### `evidence/quality_flags.parquet`

One row for each of the 341,401 rounds with released states. No column has empty values. Every flag is a boolean and True marks a fault. The exact rules are at the top of [build_quality_flags.py](benchmark/v1_2/build_quality_flags.py), and the [fault table](#known-data-faults) says what to do.

| Column | Type | Meaning |
|---|---|---|
| `split` | string | `corpus` or `holdout` |
| `map_name`, `demo_id`, `match_id`, `round_num` | string, int64, int32, int64 | Keys, as in the state tables |
| `states` | int32 | Released states of the round |
| `plant_site` | string | The site on which the bomb was planted, `a` or `b`. It is read from the callout of the player carrying the bomb just before the plant. Where no carrier could be read (5,030 corpus and 3 holdout rounds), it is the only bombsite on which a living T player stood. Empty text if the round has no planted state, or if the site could not be read (106 and 3 rounds) |
| `plant_site_checked` | bool | `plant_site` could be read and the state table names a site, so that the two can be compared |
| `wrong_plant_site` | bool | The state table names the other site |
| `equipment_missing` | bool | `ct_equip` and `t_equip` are NaN |
| `equipment_stored_as_zero` | bool | `ct_equip` and `t_equip` are both 0 |
| `equipment_value_too_high` | bool | The recording has equipment values that are several thousand dollars too high on at least one side. Marks every round of the recording |
| `plant_flag_missing` | bool | The round ended by explosion or defusal, but no released state has `planted` = 1 |
| `starts_after_freeze_end` | bool | The recording of the round begins after freeze time has ended, so the clock starts too late |
| `clock_starts_too_early` | bool | The end of freeze time was estimated at least 5 s too early |
| `knife_round` | bool | A round fought with knives before the map, to decide which team chooses its side |
| `duplicate_copy` | bool | The round repeats a round of another recording, or an earlier round of the same recording. The first copy is not marked |
| `extra_entity` | bool | In at least one released state something that is not a player, usually a coach, is counted as a living player |

### `evidence/plant_records.parquet`

One row for each of the same 341,401 rounds, without empty values. The rules are at the top of [export_plant_records.py](benchmark/v1_2/export_plant_records.py).

| Column | Type | Meaning |
|---|---|---|
| `split`, `demo_id`, `round_num` | string, int64, int64 | Keys, as above |
| `plant_recorded` | bool | The round record contains a plant. It can be a plant made just after the decision |
| `plant_time_missing` | bool | The record has a plant but no plant time, so `planted` stays 0 for the whole round |
| `export_ends_before_plant` | bool | The last exported state lies before the recorded plant. This is common and harmless where T won by elimination at about the time of the plant |
| `recording_cut_short` | bool | The recorded positions stop before the round was decided |

### The other evidence files

| File | Column | Type | Meaning |
|---|---|---|---|
| `freeze_rounds.parquet` (273,174 rounds, 14 of them without a row in `rounds.parquet`) | `demo_id`, `round_num` | int64 | Keys |
| | `first_tick` | int64 | First recorded observation of the round |
| | `fe_tick` | double | Estimated end of freeze time, as in the state tables |
| | `max_gap_ticks_before_fe` | double | Largest gap between observations up to `fe_tick`. NaN in 99 rounds without any observed movement |
| | `premove_s` | double | Seconds from `first_tick` to `fe_tick` |
| `canary_rounds.parquet` (962 rounds) | `demo_id`, `match_id`, `map_name`, `round_num` | int64, int64, string, int64 | Keys |
| | `freeze_end_tick`, `resolution_tick` | int64 | End of freeze time and decision of the round, from the raw recording |
| | `plant_tick`, `defuse_tick`, `explode_tick` | int64 | Bomb events before or at the decision. Empty if there was none |
| | `win_reason`, `winner_side` | string | Ending as in the state tables, and `ct` or `t` |
| | `world_tick_gaps` | int64 | Gaps found in the tick sequence of the raw recording. No exact definition was recorded, and no script uses the column |
| | `pause_ticks_before_resolution` | int64 | Number of ticks before the decision on which a timeout or pause was set |
| `canary_v01_states.parquet` (18,056 states) | `demo_id`, `round_num`, `tick`, `map_name` | int64, int64, int64, string | Keys |
| | `v01_planted` | float | `planted` before the exclusion rules |
| | `kept_in_v1` | bool | The state was released |
| `stored_round_timestamps.parquet` (34,437 rounds, 6 of them without released states) | `demo_id`, `match_id`, `map_name`, `round_num` | int64, int32, string, int64 | Keys |
| | `stored_freeze_end_tick` | int64 | End of freeze time. Empty in 132 rounds |
| | `stored_plant_tick` | int64 | Plant. Empty if none is recorded |
| | `stored_plant_time_s` | double | Seconds from the end of freeze time to the plant. Empty if there is no plant, or if the plant time is unknown |

## How the states were built

**Source.** Publicly available match recordings (demos), linked from HLTV.org, were parsed with awpy and demoparser2 into position files. These hold about one observation per second for each player: position, view direction, health, side and callout (the named area of the map). Neither the demos nor the position files are redistributed.

**Sampling.** The end of freeze time, the buying period in which players cannot move, is estimated from the first movement: the first observation at which the horizontal velocity components of all players together exceed 30 units per second in absolute value. From there every fifth observation is kept, up to 155 s of round time. As such, 99.8% of successive corpus states of a round are exactly 5 s apart. Of the 6,931 larger steps, 88% are 6 or 7 s. Nearly all of them occur because the position file lacks one or more of the observations in between, and the others span excluded states. Against the timestamps stored for 34,299 rounds, the estimated end of freeze time is late by a median 0.58 s, and 99.98% of estimates are within 2 s. Rounds whose recording starts late have no such timestamp and are not covered by this check.

**Bombsite centres.** The centre of a site is the median position of players standing in its callout, first within each recording and then over 40 recordings of the smallest training subset (20% of the training matches) of that map. No validation, test or holdout recording was used.

**Excluded states.** A state is excluded when it shows by itself that the round is over, or when it cannot be used. A state can meet more than one rule. The rules for single states use only information available at the state's own tick.

| Rule | Corpus states | Holdout states |
|---|---:|---:|
| No CT player is alive | 118,057 | 29,226 |
| No T player is alive and no bomb is planted | 129,994 | 33,302 |
| The bomb was planted at least 40 s ago (it explodes 41 s after the plant) | 76,416 | 19,711 |
| At least 115 s have elapsed without a plant (time has run out) | 25,914 | 6,331 |
| More than five living entities on one side (usually a coach, who often stays in the recording for much of the round) | 1,490 | 321 |
| No player movement was observed in the round, so the end of freeze time cannot be estimated. Removes the whole round, 86 in the corpus | 285 | 91 |
| **Excluded in total** | **328,264 (6.4%)** | **83,510 (6.5%)** |

**Check against raw recordings.** For 962 rounds from 48 raw recordings that still exist, the exact end of freeze time, plant and decision were read again (`results/eligibility_audit.json`).

- The rules keep 16,730 of the 16,747 live states. The other 17 fall in the last second before an explosion, because the rule applies from 40 s and the bomb explodes after 41 s.
- They remove 91% of the 1,309 states after the decision. The remaining 121 are 0.72% of the kept states. All but one follow a bomb defusal, which the state features cannot show, and one follows a plant completed just after time ran out.
- The plant flag never turned on before the plant. In 61 states it was late, by less than one second.

These recordings are a convenience sample, mostly from the training and validation periods. They hold 1,010 rounds of the corpus. The 48 rounds that could not be matched to raw events include 17 first rounds, among them every round of these recordings that starts late or has no equipment record, so this check could hardly have shown the faults of such rounds.

**Check against stored timestamps.** For 18,608 rounds with a stored plant timestamp (369,411 states), the flag turned on early in one round, in 6 states. The estimated end of freeze time was too early there, because an extra entity that joined during a timeout was taken for the first player movement. In 2,596 states (0.70%) the flag was still off after the plant. Of these, 1,880 are single states just after the plant, and 716 belong to 128 rounds in which the flag never turns on. Appendix E of the [paper](paper/CS2RB.pdf) gives the details of both checks.

## Known data faults

The faults below are in the released tables. For most uses the [cleaning steps](#cleaning-steps) are enough. The flags in `quality_flags.parquet` mark 12,389 corpus rounds (4.5%) and 2,358 holdout rounds (3.4%) with at least one fault. With the two columns marked †, which are in `plant_records.parquet`, it is 13,957 (5.1%) and 2,801 (4.1%). Faults without a flag of their own are not counted there. Each cell of the table gives the rounds, with all states of these rounds in brackets.

| Fault | Marked by | Corpus | Holdout | What to do |
|---|---|---:|---:|---|
| **The plant site is wrong** | `wrong_plant_site` | 5,305 (115,712) | 0 | Set `site_a` and `site_b` from `plant_site` |
| **The plant site is unknown** (`site_a` and `site_b` both 0 after the plant) | `plant_site` filled, `plant_site_checked` False | 69 (425 planted states) | 0 | Set `site_a` and `site_b` from `plant_site` |
| **Equipment is stored as 0 for both sides** although it is missing | `equipment_stored_as_zero` | 4,202 (73,443) | 1,137 (19,604) | Set the equipment to NaN and the buy class to −1 |
| **Equipment is several thousand dollars too high**, for one side or both | `equipment_value_too_high` | 613 (10,577) | 632 (11,203) | Set the equipment to NaN and the buy class to −1 |
| **No equipment record** | `equipment_missing` | 1,632 (20,701) | 409 (5,027) | Nothing, the values are already NaN and −1. `planted` is 0 in all of these rounds, also after a plant |
| **The recording starts late**, so `elapsed_s` is too low | `starts_after_freeze_end` | 1,612 (20,371) | 412 (5,055) | Drop the round if you use the clock |
| **The clock starts too early**, so `elapsed_s` is too high and the plant flag turns on too early | `clock_starts_too_early` | 22 (282) | 11 (101) | Drop the round |
| **The plant time is unknown**, so `planted`, `time_since_plant` and the site stay 0 | `plant_time_missing` † | 957 (13,961) | 224 (3,310) | Drop the round if you use the plant flag |
| **A round that ended by explosion or defusal has no planted state** | `plant_flag_missing` | 635 (8,988) | 180 (2,537) | Use `plant_time_missing` to find wrong flags. Most of the other marked rounds break off before a state could show the plant |
| **The recording of the round breaks off** before the decision | `recording_cut_short` † | 1,833 (27,508) | 515 (7,719) | Nothing for single states, the label is right. Do not take the last state for the end of the round |
| **Knife rounds** are stored as normal rounds, nearly always as round 1 | `knife_round` | 334 (1,720) | 55 (278) | Drop the round |
| **Second copies** of a round | `duplicate_copy` | 188 (3,011) | 61 (937) | Drop the round |
| **An extra entity is counted as a living player**, so the alive count, the health and the position features are wrong in some states | `extra_entity` | 164 (2,051) | 33 (332) | Drop the round |
| **The pistol flag marks a round that is not a pistol round** | no column | 865 (10,517) | 147 (1,873) | Drop the knife rounds, then use the equipment: in a pistol round neither side has more than about 6,500. Values that are 0, NaN or marked as too high say nothing |
| **The buy class does not fit** the equipment value or the pistol flag | no column | 260 (4,237) | 72 (1,270) | Compute the class again from the equipment value, as in the cleaning steps |
| **A plant completed after time ran out** is followed by states, although CT had already won | `planted` = 1 and `win_reason` = `time_ran_out` | 148 (163 planted states) | 34 (38 planted states) | Drop these states when you evaluate a model. The condition uses the outcome, so never apply it to live data |
| **States in the seconds after a defusal** | no column | 0.7% of the checked states | not checked | To test their effect, drop the last 10 s of each round: `tick > last_exported_tick - 640` |

The counts of missing plant flags, high equipment values, early clocks, recordings that break off, knife rounds, extra entities and wrong pistol flags are lower bounds, because the rules find only clear cases.

**Effect on the published results.** The main result of the paper is the difference in log loss between the selected set model and the selected aggregate model, both trained on all training matches. The set model is ahead by 0.98 × 10⁻³ on the test period (95% interval 0.11 to 1.86) and by 0.61 × 10⁻³ on the holdout (0.03 to 1.18).

- Removing all rounds marked in `quality_flags.parquet`, or one of the ten groups scored in Table E1 at a time, moves this difference by at most 0.07 × 10⁻³ on either period (Section 5.7 and Table E1).
- Dropping the last 10 s of each round moves it by 0.15 × 10⁻³ on the test period and 0.12 × 10⁻³ on the holdout, both in favour of the set model (Table B9). This takes out most states after a defusal, 114 of the 120 in the recordings that were checked. It also takes out every scored state that follows a plant completed after time ran out (21 in the test partition and 38 in the holdout).
- No check was made for the wrong pistol flags outside knife rounds, the buy classes that do not fit or the one test round with an unknown plant site. The same holds for the rounds marked only by the two columns with a † (241 in the test partition and 443 in the holdout).

All of this tests the evaluation only, because the models were still trained on the marked rounds.

### Cleaning steps

These steps correct the plant site, the equipment and the buy class. They then drop the rounds that are not ordinary play, repeat other rounds, or are known to have a wrong clock, plant flag or player count. Over all maps they drop 2,205 corpus rounds (0.8%) and, applied to the holdout, 530 of its rounds (0.8%).

The other faults of the table stay in the data, among them the wrong pistol flags with the buy class 0 that follows from them, and the 163 corpus and 38 holdout states that follow a plant completed after time ran out. No result in the paper uses this selection, so scores on cleaned data cannot be compared with the published ones. The code continues the example under [Getting started](#getting-started).

```python
key = ["demo_id", "round_num"]
flags = pd.read_parquet("evidence/quality_flags.parquet").drop(columns=["split", "map_name", "match_id", "states"])
plants = pd.read_parquet("evidence/plant_records.parquet").drop(columns="split")
clean = states.merge(flags, on=key, validate="many_to_one").merge(plants, on=key, validate="many_to_one")

known = (clean.planted == 1) & (clean.plant_site != "")
clean.loc[known, "site_a"] = (clean.plant_site == "a").astype("float32")
clean.loc[known, "site_b"] = (clean.plant_site == "b").astype("float32")

unusable = clean.equipment_stored_as_zero | clean.equipment_value_too_high
clean.loc[unusable, ["ct_equip", "t_equip"]] = float("nan")
for side in ["ct", "t"]:
    value = clean[f"{side}_equip"]
    buy = 1 + (value >= 5000) + (value >= 10000) + (value >= 20000)  # classes 1 to 4
    buy = buy.where(clean.is_pistol == 0, 0).where(value.notna(), -1)
    clean[f"{side}_buy"] = buy.astype("float32")

drop = ["knife_round", "duplicate_copy", "extra_entity", "starts_after_freeze_end", "clock_starts_too_early", "plant_time_missing"]
clean = clean[~clean[drop].any(axis=1)]
```

### More about the faults

**Plant site.** The site could be checked in 135,406 of the 135,581 corpus rounds that have a released state with `planted` = 1, and it is wrong in 3.9% of them, or 4.1% in training, 4.1% in validation and 2.8% in the test partition. Nuke has the highest share (6.9%). For most corpus recordings the site was inferred from where players stood. In later recordings, among them the whole holdout, it was taken from the bomb event, and none of the 34,149 holdout rounds that could be checked is wrong.

**Rounds that start late.** Of the 1,612 marked corpus rounds, 1,609 are the first round of a map, which is 12.6% of all first rounds. The recording begins when the round is already being played, so its clock starts too late. All but 4 of these rounds (3 in the holdout) have no equipment record either, and 912 of the 914 with a recorded plant have no plant time. Of the seven exceptions, five have a clock that starts too early and carry both marks, and in the other two, both knife rounds, the clock is right.

**Plant flag.** The flag is set from a plant time in seconds after the end of freeze time. This time is missing in 957 of the 146,905 corpus rounds with a recorded plant (which can also lie after the last released state) and in 224 of the 37,067 in the holdout, mostly in first rounds (912 and 212). In 921 and 213 of these rounds the record has no end of freeze time. In the other 36 and 11 the recorded plant lies before the end of freeze time, so it is not a plant of the live round. The states alone show a missing flag only where a round ended by explosion or defusal: in 635 of 81,660 corpus rounds, which is 11.8% of such first rounds and 0.3% of the later ones, and in 180 of 20,715 holdout rounds. The cause is a missing plant time in 396 of the 635 (holdout: 110 of the 180) and a recording that breaks off in 231 (holdout: 70). The exclusion rules use the flag as well. In rounds without a plant time, some states after the plant were therefore excluded as if there had been none, for example when all T players were dead.

**Recordings that break off.** At least 1,833 corpus rounds (0.67%) and 515 holdout rounds (0.75%) break off before the decision. When a timeout or pause is called during live play, the parser drops the rest of the round. All four such rounds among those checked against raw recordings had a call of this kind before the decision. The cause was not checked for the others.

**Equipment.** The zeros come from 198 corpus and 56 holdout recordings. A living team always carries something, and the lowest value above 0 is 1,000. In one more corpus round (recording 19176, round 2) only `t_equip` is 0, and no flag marks it. The values that are too high come from 27 recordings, all in training, and from 29 in the holdout. The buy classes that do not fit are in 117 corpus and 33 holdout recordings, nearly all joined from two files, where the class was assigned from the round number within each file.

**Round numbers and pistol rounds.** `round_num` counts knife rounds and rounds that were annulled and played again. As such, `is_pistol` is wrong in at least 3.4% of the 25,430 corpus rounds that carry it and in 2.3% of the 6,352 in the holdout, and the real pistol rounds of these recordings are not marked. In 500 of the 12,709 corpus recordings with a round 13, and in 90 of 3,175 in the holdout, a side has more than 15,000 of equipment in that round, so it cannot be a pistol round. The equipment separates pistol rounds from others clearly. In the rounds numbered 1 or 13, without knife rounds and unusable values, the side with more equipment has either at most 6,400 or at least 18,050.

**Extra entities.** The rule against more than five living entities works only while all five players are alive. Once a real player of the side has died, a coach who is still in the recording passes for a living player. This extra entity fills one of the player slots of the side, enters the distances, the spreads and the on-site count, and makes the alive count and the total health too high. It does so in at least 1,721 corpus states, 1 of them in the test partition, and in 283 holdout states.

**Copies.** Nine recordings are stored twice under different match IDs. The second copy, which is the marked one, is named first here:

- in training: 15165 of 15161, 15166 of 15162, 15167 of 15163, 16606 of 16587, 17934 of 17902
- in the test partition: 22001 of 21998
- in the holdout, copies of test recordings: 22568 of 22499, 22569 of 22500
- in the holdout, a copy of a holdout recording: 25521 of 25327

The training recordings 16252 and 19367 also hold their rounds twice (rounds 31 to 60 and 18 to 34 are the copies). The corpus therefore holds 12,736 distinct recordings from 5,722 matches, and the holdout adds 3,179 from 1,535. After the marked copies are dropped, 5,723 match IDs remain in the corpus, because the only recording of match 12453 (21998) is also stored under match 12454 (22001). No copy crosses from training into another partition or the holdout.

## Composition and coverage

The matches are those covered by HLTV.org, from international events to regional leagues and qualifiers, and most are below the top level of the game. By the HLTV ranking on the page of the match, both teams are in the top 100 in 23% of the corpus matches, at least one team is unranked in 25%, and 69% were played online. The median rank of a ranked team, counted once per match, is 106 in the corpus and 98 in the holdout.

| Share of recordings | Training | Validation | Test | Holdout |
|---|---:|---:|---:|---:|
| Both teams in the top 30 | 0.1% | 6.0% | 4.6% | 5.5% |
| Both teams in the top 50 | 3.6% | 10.2% | 9.4% | 10.7% |
| Both teams in the top 100 | 22.2% | 28.5% | 26.9% | 26.7% |
| At least one team unranked | 21.3% | 28.9% | 32.1% | 31.5% |
| Played online | 73.5% | 65.4% | 65.9% | 80.5% |

- **Matches between top teams are nearly absent before 11 June 2026.** Of the 361 matches between two top-30 teams in our match list from 22 January to 10 June, 4 are included, against 89 of 96 from 11 June to 18 August. Nearly all of the others had been processed with an earlier parser that kept no player positions. A model trained on the training partition has seen almost no play at the highest level.
- **Coverage is uneven over time.** The corpus includes 83.9% of the 15,160 maps in the match list from 22 January to 18 August 2026, counting only the seven maps of the benchmark. Fewer than half are included from 22 to 25 January (84 of 336), on 28 January (2 of 66), from 19 to 21 February (151 of 310), on 13 April (16 of 37) and from 6 to 11 July 2026 (2 of 173).
- **States lack some information.** They hold no money, weapons, armour, grenades or sound. The equipment value is not updated after the end of freeze time, and nothing is recorded between two samples.
- **One period.** The data show the game, teams and tactics of January to September 2026, across several game updates. The update of 8 July 2026, which took Overpass out of the map pool, also changed the damage of the bomb explosion. On the other six maps all training matches were played before it and all test and holdout matches after it, and its effect on the models was not examined.

The match list behind these counts is not released. The counts are in `results/v1_2/composition.json`, and Appendix E of the paper gives more of them.

## Splits, holdout and intended use

**Splits.** On each map, matches are ordered by date. Training holds the matches up to the 70th percentile of the match dates, validation those up to the 85th, and test the rest, so every test match of a map is later than all of its training and validation matches. The roles were fixed before any model of version 1.0 was fitted. They hold per map: 493 of the 5,725 matches have different roles on different maps, 17 of them training on one map and test on another. A model trained across maps therefore needs its own common partition.

The split is by match and not by team. In 50.2% of the test recordings and 43.8% of the holdout recordings both teams also play in the training matches of the same map, and in 11.4% and 13.7% neither does.

**Holdout.** The holdout contains every recording that we held on 26 September 2026 on Dust2, Mirage, Inferno, Ancient, Nuke and Anubis from matches played between 19 August and 25 September 2026 (last match start 18:45 UTC). This is 99% of what the match list holds for these six maps and that period. It uses the same extraction, bombsite centres and rules as the corpus, and rebuilding 350 random corpus recordings in the same way gave exactly the released rows (`results/holdout_gate.json`).

Use the holdout only for evaluation, never for training or model selection. It is no longer untouched. It was built after the main study of version 1.0 and first analysed under a protocol published beforehand ([benchmark/holdout_protocol.md](benchmark/holdout_protocol.md)). The corrected aggregate models of version 1.1 were scored on it later, under a protocol note of 29 November 2026 ([benchmark/v1_1/PROTOCOL_v1.1.md](benchmark/v1_1/PROTOCOL_v1.1.md)) that was not public at the time (Section 4.5 of the paper). The checks added in version 1.2 are post hoc, which means that they were added after the holdout results were known.

**Intended use.** The data are meant for research on models of round-win probability and on their use in reviewing rounds. A predicted probability is the assessment of a model. It does not measure the causal contribution of a player.

## Privacy, provenance and removal

The states contain in-game observations from professional matches that were broadcast in public. They hold no player names, SteamIDs or team names, and `match_id` and `demo_id` are internal numbers. However, start times, maps and round results are enough to match most recordings to public match pages, so the data should not be treated as anonymous with respect to teams or players.

The release contains only derived numeric features, sampled about every five seconds. It is less detailed than ESTA, an earlier public dataset of professional matches, which published parsed match files with player names and SteamIDs.

Players, teams and rights holders can ask for corrections or removal by opening an issue at https://github.com/williambishop-research/cs2rb. A change is made in a new version and recorded in the [changelog](CHANGELOG.md). Earlier versions stay in the archive.

## Versions

| Version | Data |
|---|---|
| 1.2 | Tables unchanged. Adds `evidence/quality_flags.parquet`, `evidence/plant_records.parquet` and this card |
| 1.1 | Tables unchanged |
| 1.0 (September 2026) | First release |

**Corrected in this card.** The card of versions 1.0 and 1.1 had these errors and gaps:

- It said that rounds are excluded when the end of freeze time was not observed. Only rounds without any observed movement are excluded, and rounds that start late are kept.
- It gave the share of missing equipment as 0.43% of states and left out the values stored as 0.
- It said that the order of the player slots carries no meaning.
- It called the cause of the missing plant flags unconfirmed outside the checked rounds, and said that some are missing because the plant came too close to the end of the round.
- It gave removed timeouts and pauses as the cause of irregular steps between states, and frames removed in freeze time as the cause of the one plant flag that turned on early.
- It said that extra entities are usually alive only in the first frames, that the bomb has exploded 40 s after the plant, and that `last_exported_tick` lies a few seconds after the decision in every round.
- It described the holdout as every recording of its period, and as analysed under a protocol published beforehand, which holds for the analysis of version 1.0 only.
- It said that earlier datasets of this kind also released only derived features.
- It did not mention wrong plant sites, copies, knife rounds or late starts, or how few matches between top teams the training partition holds.

**Before version 1.0.** An unreleased export of August 2026 (v0.1) was used for earlier drafts of the paper. Version 1.0 rebuilt every state from the same position files and reproduced the features of v0.1 within rounding, with three changes:

1. **Player slots.** The slots had been filled in SteamID order from everyone on a side. In 1,080 of the 12,742 recordings an entity that was not alive, usually a coach, took a slot and pushed out a living player, which affected 328,405 states.
2. **Bombsite centres.** They are now estimated from training recordings only.
3. **Exclusion rules.** Version 0.1 still contained states after the decision of the round.
