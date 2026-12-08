# Recruiting outcomes v1

These are labels for the first destination season. Both scouting boards should eventually forecast the same outcomes. A recruit's prior possession count affects the predictors, never whether his destination outcome counts.

1. **In the Rotation** — played at least 35% of one available lineup spot's minutes at an ACC, Big Ten, Big 12 or SEC program. Power Four membership follows the destination season. For a 40-minute regulation game this is 14 minutes per scheduled game on average. We count all covered team games, including postseason and games the individual missed.
2. **Impact Player** — made that rotation and had full-season total RAPM strictly above the destination season's median among rated ACC rotation players. All ACC rotation players, including returners, set the benchmark.
3. **All-Conference Level Impact** — made that rotation and had full-season total RAPM at or above the 90th percentile of the same ACC reference group. This measures impact at an All-Conference level; an actual first- or second-team selection is a separate outcome.

The ACC reference is fixed across all four destination conferences because the recruiting question is about impact at Cal. Use that season's realized cutoffs to score historical outcomes. A forward forecast must estimate future thresholds using only data available as of its forecast date. Never supply the eventual cutoff as a preseason predictor.

Season-long availability is part of the scouting outcome. A confirmed arrival with zero minutes is 0/0/0 even following injury or redshirt. A below-rotation player is also 0/0/0 regardless of whether he has RAPM. A rotation player without a usable RAPM gets a 1 for rotation and unknown for both rating outcomes. A missing stat row alone cannot establish zero minutes.

## Scope and reproduction

Run `python outcomes/build.py` from the repository root using the project's pinned environment. player_seasons.csv is the frozen input and freeze.py shows preparation from the project's archived extracts. cutoffs.csv also evaluates 30% and 40% without changing the v1 cutoff. transfer_labels.csv includes observed moves across consecutive seasons by box-score ID plus individually confirmed nonparticipants listed in confirmed_zero.csv. These are retrospective outcome counts, not a scored model backtest.

Team minutes use the game-log sample. A team's player minutes divided by five give the duration, rounded to the nearest five-minute overtime increment. The denominator does not shrink when the player misses a game. Missing games in the source, including non-Division I games, are outside this calculation. RAPM comes from the existing season-feature join; matches outside the earlier identity audit have not all been independently verified.

Roster coverage is incomplete, including identifiers that changed across roster vintages. roster_review.csv lists possible moves found by stable roster ID without an exact destination name/box match. They can be aliases, data gaps, departures or genuine zero-minute transfers. This file is a review queue and cannot give an exhaustive count of nonparticipants. A complete signing/arrival ledger and box coverage reconciliation are needed before treating the sample as all P4 transfers. The live forecasts still target the previous labels pending refitting and validation.
