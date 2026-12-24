# Recruiting outcomes

These are labels for the first destination season. Both scouting boards display one Impact Player probability. Rotation is an internal step in calculating it. The research files retain both estimates for auditing. A recruit's prior possession count affects the predictors, never whether his destination outcome counts.

1. **In the Rotation** means played at least 35% of one available lineup spot's minutes at an ACC, Big Ten, Big 12 or SEC program. Power Four membership follows the destination season. For a 40-minute regulation game this is 14 minutes per scheduled game on average. We count all covered team games, including postseason and games the individual missed.
2. **Impact Player** means made that rotation and had full-season total RAPM strictly above the destination season's median among rated ACC rotation players. All ACC rotation players, including returners, set the benchmark.

The ACC reference is fixed across all four destination conferences because the recruiting question is about impact at Cal. Use that season's realized cutoffs to score historical outcomes. The classifiers learn from earlier outcomes. The future cutoff is never supplied as a predictor.

Season-long availability is part of the scouting outcome. A confirmed arrival with zero minutes is 0/0 even following injury or redshirt. A below-rotation player is also 0/0 regardless of whether he has RAPM. A rotation player without a usable RAPM gets a 1 for rotation and unknown for the impact outcome. A missing stat row alone cannot establish zero minutes.

## Scope and reproduction

Run `python outcomes/build.py` from the repository root using the project's pinned environment. player_seasons.csv is the frozen input and freeze.py shows preparation from the project's archived extracts. cutoffs.csv also evaluates 30% and 40% without changing the 35% cutoff. transfer_labels.csv includes observed moves across consecutive seasons by box-score ID plus individually confirmed nonparticipants listed in confirmed_zero.csv. These are retrospective outcome counts, not a scored model backtest.

Team minutes use the game-log sample. A team's player minutes divided by five give the duration, rounded to the nearest five-minute overtime increment. The denominator does not shrink when the player misses a game. Missing games in the source, including non-Division I games, are outside this calculation. The builder discards the legacy RAPM column and joins league-wide ratings by season and ID.

Roster coverage is incomplete, including identifiers that changed across roster vintages. roster_review.csv lists possible moves found by stable roster ID without an exact destination name/box match. They can be aliases, data gaps, departures or genuine zero-minute transfers. This file is a review queue and cannot give an exhaustive count of nonparticipants. A complete signing/arrival ledger and box coverage reconciliation are needed before treating the sample as all P4 transfers.

## Published forecasts

The [league-wide SportsDataverse release](https://github.com/sportsdataverse/ncaa-mbb-hoops-data/blob/main/docs/models/rapm.md) supplies the outcome benchmark. Both boards display the original pre-transfer O and D estimates used in the forecast. In 2025–26, 133 rated ACC rotation players set a median of +2.41 total RAPM. The main board can still show historical Halo ratings. Its source switch does not change probabilities. Both boards retain the original possession screen and player pool. Source counts differ for some players, so the CSVs include both. Twelve unresolved identities have no forecast or external rating.

1. **Rotation** uses logistic regression. Prior minutes divided by all covered team games is one predictor. The label is whether the player later earned 35% of available minutes. We never forecast exact minutes. The other two predictors are height and the Division I skill estimate. One of 1,143 training records lacked height, leaving 1,142 for this stage. Both confirmed zero-minute failures remain.
2. **Impact** uses XGBoost among rotation players to estimate how often a player beats the ACC rotation median. Inputs are height, minutes per team game, prior ORAPM and DRAPM, log possession volume and prior team strength (minutes-weighted adjusted box impact). Multiply by rotation probability to get the displayed chance.

Only real transfers into Power Four programs enter these two fits. Missing prior RAPM values in historical data follow learned XGBoost branches. A missing outcome is never treated as a failure by default. Two rotation transfers lacked verified destination ratings across all training years, including one in the evaluation years. Academic class was tested separately. We lacked reliable birthdates and did not substitute class for age.

## Six feature groups

The two stages share height and playing time. The Division I skill estimate, team strength, possession volume and the RAPM pair complete the six groups. Shooting and usage still inform the skill estimate. They no longer enter either stage separately.

Across 160 ACC transfers with known outcomes, Impact Player AUC increased from 0.770 to 0.787 and Brier score fell from 0.17765 to 0.17526. The new model averaged 37.2% against 31.3% observed. Across 637 Power Four transfers, AUC rose from 0.726 to 0.728 and Brier score increased from 0.20335 to 0.20366. These two classes informed feature selection. The ACC improvement remains uncertain.

## Division I development feature

Each prior season's adjusted rates are used to estimate next-season total SportsDataverse RAPM across returning players and transfers with at least 100 prior minutes and a linked subsequent rating. This auxiliary fit describes players who recorded subsequent ratings. It does not estimate the probability of playing. It is distinct from the staff-facing Skill Score percentile, which remains unchanged.

For the core 2023–24 onward data, the first forecast uses 2,414 pairs ending in 2022–23. The pool expands through the season immediately before each forecast. The final fit has 9,543 player-season pairs, including repeat players. The inputs are listed in [skill_fit.csv](skill_fit.csv). The game-level adjustment estimates team and opponent effects with weighted ridge regression, holding out entire games across five folds. Subtract the opponent effect relative to the weighted average before aggregating by minutes. The auxiliary regression uses standardized ridge with penalty 100. The stored sums of cross-products of the intercept, predictors and outcome in skill_moments.json reproduce the fit without storing every game. The reported coefficients are on the original input scales.

## Why retain our original RAPM?

We tested which prior-season ratings help predict the same independent outcome. For all candidates, the next-season benchmark is SportsDataverse total RAPM among ACC rotation players. We held the training years, transfer cases, rotation model, XGBoost settings, height, minutes, possession counts and team context fixed. Only the two direct prior-season rating inputs changed. The rotation probability did not change for any player. The auxiliary skill estimate still learns from historical SportsDataverse ratings in all three versions.

| Direct predictors | Power Four impact AUC | Power Four Brier | ACC impact AUC | ACC Brier |
|---|---:|---:|---:|---:|
| Original O and D | 0.7280 | 0.20366 | 0.7865 | 0.17526 |
| SportsDataverse O and D | 0.7276 | 0.20391 | 0.7704 | 0.17890 |
| Neither pair | 0.7289 | 0.20346 | 0.7682 | 0.17852 |

Higher AUC means better separation of successful and unsuccessful transfers. Lower Brier scores mean smaller squared probability errors. The original pair performed best for ACC transfers. Omitting direct RAPM narrowly led across the Power Four. In the original shorter training window, among 598 evaluated transfers with both prior rating pairs and known impact outcomes, refitting on complete cases also favored the original ratings, 0.708 versus 0.701 AUC.

The evidence supports retaining an existing predictor while concentrating development on player features. It does not establish that our estimator is generally superior. The paired Power Four AUC change versus external ratings was +0.00045 with a [95% interval](rapm_interval.csv) from −0.0168 to +0.0175. We resampled 68 destination schools with replacement 2,000 times, keeping both forecasts together. The interval describes uncertainty in the evaluated sample, excluding model retraining or feature selection uncertainty. These seasons informed model selection.

## Checks and limitations

The first evaluation class entered in 2024–25. Rotation trained on arrivals from 2021–22 through 2023–24. Conditional impact trained on 2023–24. Both added 2024–25 arrivals before testing 2025–26, then added 2025–26 for publication. Season IDs denote ending years. [Forecasts](backtest.csv), [metrics](validation.csv) and [calibration](calibration.csv) cover 638 transfers, including 637 known impact outcomes. Calibration groups use forecast percentiles within each sample. [RAPM comparison](release_comparison.csv) uses external_backtest.csv for the old columns and backtest.csv for the new columns, with identical rotation probabilities. The direct tests in [comparison.csv](comparison.csv) are six, six_external and six_without_pair. The complete suffix restricts the shorter-window analysis to both rating pairs.

### Previous model training window comparison

We held players, outcomes and evaluation seasons fixed. Each cell gives Rotation / Impact Player AUC. These seasons informed our choice, so the changes need confirmation on a fresh class.

| Transfer group | Both from 2023–24 (short_original_pair) | Rotation from 2021–22 (original_pair, previous release) | Also extend conditional impact to 2022–23 (long_impact) |
|---|---:|---:|---:|
| Power Four | .729 / .725 | .738 / .726 | .738 / .725 |
| ACC | .743 / .759 | .762 / .770 | .762 / .766 |
| Main by possession count | .677 / .686 | .686 / .690 | .686 / .690 |
| Limited by possession count | .707 / .777 | .720 / .755 | .720 / .729 |

Extending Rotation improved overall and ACC ranking and Brier scores for both outcomes. The Impact Player probability changes because it includes the chance of entering the rotation. The conditional model stayed fixed. Extending conditional impact as well increased Power Four and ACC impact Brier scores relative to the selected model. On the limited sample, impact Brier worsened from .1473 to .1492 with the published update.

The 78 limited-minute transfers are defined using SportsDataverse possession counts. With the six groups their mean impact forecast was 27.4% and 20.5% qualified. Published board membership still uses the original screen. Source coverage differs and 12 board players lack verified data. Incomplete zero-minute coverage may inflate forecasts.

### Earlier seasons

[Historical tests](historical_metrics.csv) and [player-level forecasts](historical_check.csv) report the training start year separately. The external model can be evaluated in four seasons. The original pair cannot be tested for 2022–23 because the archive lacks both inputs in the 2021–22 training class. With only 2022–23 used for training, 2023–24 impact AUC was 0.672 for our inputs and 0.675 for external ratings. This is a supplemental comparison. These legacy checks preserve their original training windows.

The frozen earlier.csv.gz contains pre-transfer features and observed labels for 2021–22 through 2023–24. For this retrospective check, we extended the same game-log and league-rating preparation back to 2019–20 and 2020–21 respectively. The earlier Big 12 excludes BYU, Cincinnati, Houston and UCF. Only observed moves with stable box IDs are recovered for the two earliest classes. One missing prior height excludes a 2023–24 case. The published rotation fit uses 165 arrivals from 2021–22 and 139 from 2022–23. The overlapping 2023–24 rows are excluded from the extension. All 165 lack the original pre-transfer O and D pair. The anonymous limited-history table cannot supply a verified ID join. Earlier skills and career minutes use frozen features with a longer source history. Rebuilding the older upstream features requires the original extracts. Coverage of nonparticipants is weaker in these two classes.

## Rebuilding

Run the [full clean-clone command](../reproduce/README.md). It uses frozen inputs including sources.csv.gz and skill_moments.json. The legacy archive is needed for comparison only. To reconstruct those two inputs from upstream data, run python outcomes/sources.py DIRECTORY with these files, using the season ending year for YYYY.

- Save https://barttorvik.com/YYYY_all_advgames.json.gz as advYYYY.gz for 2022 through 2026.
- Save https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_rapm/ncaa_mbb_rapm_YYYY.csv.gz as rrYYYY.gz for 2023 through 2026.
- Save https://github.com/sportsdataverse/sportsdataverse-data/releases/download/ncaa_mbb_player_box/ncaa_mbb_player_box_YYYY.csv.gz as player_boxYYYY.gz for 2023 through 2026.

The snapshot links box IDs to season-specific NCAA IDs. Exact game dates, field goals, threes and free throws made and attempted, plus minutes within 1.5, establish match votes. A school pair needs 35 matching lines. A player needs three matching dates and a lead of two dates over the next teammate candidate. Conflicting NCAA IDs are discarded. Independently audited links supplement these matches, with agreement required on overlap. These statistical checks cannot guarantee every identity. Changes in the upstream files can change future snapshots. The earlier prior.csv and minutes.csv can still be regenerated with prepare_features.py and exposure.py. The deployed model reads O and D from prior.csv for historical transfers and reproduce/inputs/scouting-*.csv for current prospects. Legacy volume and team_strength only enter comparison experiments. The historical prior files include recovered rows based on matching all seven pre-transfer adjusted statistics to a unique archive entry with no ID conflict. That linkage is weaker than an independently confirmed lineup match. The historical RAPM inputs are frozen estimates. The clean rebuild refits the probability models but does not reconstruct the old possession-level RAPM estimator.
