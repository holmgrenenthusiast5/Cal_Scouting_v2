# Recruiting outcomes v2

These are labels for the first destination season. Both scouting boards forecast the same outcomes. A recruit's prior possession count affects the predictors, never whether his destination outcome counts.

1. **In the Rotation** means played at least 35% of one available lineup spot's minutes at an ACC, Big Ten, Big 12 or SEC program. Power Four membership follows the destination season. For a 40-minute regulation game this is 14 minutes per scheduled game on average. We count all covered team games, including postseason and games the individual missed.
2. **Impact Player** means made that rotation and had full-season total RAPM strictly above the destination season's median among rated ACC rotation players. All ACC rotation players, including returners, set the benchmark.
3. **All-Conference Level Impact** means made that rotation and had full-season total RAPM at or above the 90th percentile of the same ACC reference group. This measures impact at an All-Conference level; an actual first- or second-team selection is a separate outcome.

The ACC reference is fixed across all four destination conferences because the recruiting question is about impact at Cal. Use that season's realized cutoffs to score historical outcomes. A forward forecast must estimate future thresholds using only data available as of its forecast date. Never supply the eventual cutoff as a preseason predictor.

Season-long availability is part of the scouting outcome. A confirmed arrival with zero minutes is 0/0/0 even following injury or redshirt. A below-rotation player is also 0/0/0 regardless of whether he has RAPM. A rotation player without a usable RAPM gets a 1 for rotation and unknown for both rating outcomes. A missing stat row alone cannot establish zero minutes.

## Scope and reproduction

Run `python outcomes/build.py` from the repository root using the project's pinned environment. player_seasons.csv is the frozen input and freeze.py shows preparation from the project's archived extracts. cutoffs.csv also evaluates 30% and 40% without changing the 35% cutoff. transfer_labels.csv includes observed moves across consecutive seasons by box-score ID plus individually confirmed nonparticipants listed in confirmed_zero.csv. These are retrospective outcome counts, not a scored model backtest.

Team minutes use the game-log sample. A team's player minutes divided by five give the duration, rounded to the nearest five-minute overtime increment. The denominator does not shrink when the player misses a game. Missing games in the source, including non-Division I games, are outside this calculation. The builder discards the legacy RAPM column and joins league-wide ratings by season and ID.

Roster coverage is incomplete, including identifiers that changed across roster vintages. roster_review.csv lists possible moves found by stable roster ID without an exact destination name/box match. They can be aliases, data gaps, departures or genuine zero-minute transfers. This file is a review queue and cannot give an exhaustive count of nonparticipants. A complete signing/arrival ledger and box coverage reconciliation are needed before treating the sample as all P4 transfers.

## Published forecasts

The [league-wide SportsDataverse release](https://github.com/sportsdataverse/ncaa-mbb-hoops-data/blob/main/docs/models/rapm.md) supplies the offensive and defensive ratings for both the inputs and the outcomes. In 2025–26, 133 rated ACC rotation players set thresholds of +2.41 and +7.24 total RAPM. The main board can still show historical Halo ratings. Its source switch does not change probabilities. Both boards retain the original possession screen and player pool. Source counts differ for some players, so the CSVs include both. Twelve unresolved identities have no forecast or external rating.

1. **Rotation** uses logistic regression. Prior minutes divided by all covered team games is one predictor. The label is whether the player later earned 35% of available minutes. We never forecast exact minutes. Other inputs include adjusted offensive and defensive box impact, usage, shots per 40 minutes, height in inches, share of games played, minutes per appearance in the final ten appearances minus the season average, log cumulative minutes since 2021–22 and a Division I skill estimate. One of 839 training records lacked height and was excluded from this stage. Both confirmed zero-minute failures remain.
2. **Impact** uses XGBoost among rotation players to estimate how often a player beats the ACC rotation median. Inputs include prior height, minutes per team game, adjusted box impact, usage, shooting efficiency, three-point and free-throw attempt rates, shots per 40, league ORAPM and DRAPM, log possession volume and prior team context (minutes-weighted adjusted box impact). Multiply by rotation probability to get the displayed chance.
3. **All-Conference Level** uses XGBoost among impact players with those inputs plus opponent-adjusted offensive and defensive rebounds, assists, turnovers, steals, blocks, fouls, free throws made and attempted per 40 minutes. Multiply by the displayed impact probability before rounding. All three probabilities rank using unrounded values.

Only real transfers into Power Four programs enter these three fits. Missing prior RAPM values in historical data follow learned XGBoost branches. A missing outcome is never treated as a failure by default. Two rotation transfers lacked verified destination ratings across all training years, including one in the evaluation years. Academic class was tested separately. We lacked reliable birthdates and did not substitute class for age.

## Division I development feature

Each prior season's adjusted rates are used to estimate next-season total SportsDataverse RAPM across returning players and transfers with at least 100 prior minutes and a linked subsequent rating. This auxiliary fit describes players who recorded subsequent ratings. It does not estimate the probability of playing. It is distinct from the staff-facing Skill Score percentile, which remains unchanged.

The first forecast uses 2,414 pairs ending in 2022–23. The pool expands through the season immediately before each forecast. The final fit has 9,543 player-season pairs, including repeat players. The inputs are listed in [skill_fit.csv](skill_fit.csv). The game-level adjustment estimates team and opponent effects with weighted ridge regression, holding out entire games across five folds. Subtract the opponent effect relative to the weighted average before aggregating by minutes. The auxiliary regression uses standardized ridge with penalty 100. The stored sums of cross-products of the intercept, predictors and outcome in skill_moments.json reproduce the fit without storing every game. The reported coefficients are on the original input scales.

## Checks and limitations

Train on 2023–24 arrivals to predict 2024–25, then train on both earlier classes to predict 2025–26. These seasons informed feature selection, so the results are development estimates. The selected model is called staged in [feature comparisons](comparison.csv). The broader inputs improved rotation. Height and the external ratings performed well for impact. Additional box detail helped rank high-end outcomes in the ACC. The small numbers of high-end outcomes make these rankings uncertain.

- [Release comparison](release_comparison.csv) scores frozen forecasts from commit 4da2cf4 and this release on identical players and new labels. The legacy_inputs experiment instead retrains with historical predictors on new labels. They answer different questions.
- [Forecasts](backtest.csv), [metrics](validation.csv) and [calibration](calibration.csv) cover 638 transfers, with 637 known impact outcomes. AUC gives half credit for ties. Lower Brier scores indicate smaller squared probability errors. Calibration groups use forecast percentiles within each sample. The limited group uses the external source's 250/750 screen on each side. It includes 78 players and overlaps with the ACC group. Keep the original board eligibility counts separate from this test.
- Results are mixed. For ACC transfers, rotation and All-Conference ranking improved while impact ranking changed little. Impact probability error rose slightly in the ACC. Power Four All-Conference AUC declined. The limited group averaged 59% rotation and 29% impact forecasts versus 49% and 21% observed. Only three reached All-Conference Level. Unresolved roster cases could bias probabilities upward.

## Rebuilding

Run the [full clean-clone command](../reproduce/README.md). It uses frozen inputs including sources.csv.gz and skill_moments.json. The legacy archive is needed for comparison only. To reconstruct those two inputs from upstream data, run python outcomes/sources.py DIRECTORY with these files, using the season ending year for YYYY.

- Save https://barttorvik.com/YYYY_all_advgames.json.gz as advYYYY.gz for 2022 through 2026.
- Save https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_rapm/ncaa_mbb_rapm_YYYY.csv.gz as rrYYYY.gz for 2023 through 2026.
- Save https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_player_box/ncaa_mbb_player_box_YYYY.csv.gz as player_boxYYYY.gz for 2023 through 2026.

The snapshot links box IDs to season-specific NCAA IDs. Exact game dates, field goals, threes and free throws made and attempted, plus minutes within 1.5, establish match votes. A school pair needs 35 matching lines. A player needs three matching dates and a lead of two dates over the next teammate candidate. Conflicting NCAA IDs are discarded. Independently audited links supplement these matches, with agreement required on overlap. These statistical checks cannot guarantee every identity. Changes in the upstream files can change future snapshots. The earlier prior.csv and minutes.csv can still be regenerated with prepare_features.py and exposure.py. The legacy O, D, volume and team_strength columns only enter comparison experiments.
