# Skill Score | model and audit

## Which score is on the board?

Both the [main board](../coverage/main.csv) and the [limited-possession board](../coverage/limited.csv) use the position-specific model built by [fit.py](fit.py). It measures how closely a player's nine-skill profile resembles those of players in the top quarter of same-season total RAPM. A Skill Score of 90 means the player ranks ahead of roughly 90% of scored players on his board.

[The board builder](../coverage/check.py) matches the raw scores in [contributions.csv](results/contributions.csv) to verified player IDs. It ranks players separately on each board, assigns tied players their average rank and converts ranks to a rounded 1–99 scale. Players without a verified score display “Insufficient data.”

The [Rotation and Impact Player probabilities](../outcomes/README.md) and [average ACC skill projections](../context/README.md) are separate forecasts. Skill Score describes the player's current statistical profile.

## Reproduce the transparent fit

From the repository root with Python 3.11+, run:

    python -m venv .venv
    . .venv/bin/activate
    pip install -r skill_score/requirements.txt
    python skill_score/fit.py
    python skill_score/legacy.py

[fit.py](fit.py) uses the included frozen input table to generate three files.

- [weights.csv](results/weights.csv) reports each skill's fitted weight and repeatability by position.
- [contributions.csv](results/contributions.csv) contains the nine contributions, intercept and raw score from the full fit used by the live boards.
- [heldout.csv](results/heldout.csv) contains predictions for players at schools excluded from each training fold. Use these predictions to evaluate the model.

[legacy.py](legacy.py) requires Git history. It recovers archived scores and position labels for the audit. The board builder uses the legacy file for roster and position checks only. The original training matrix, penalty settings and fitted weights could not be recovered. The archived numerical scores do not determine today's percentiles.

To reproduce the published boards end to end, follow the [clean-clone instructions](../reproduce/README.md).

## Inputs and exclusions

prepare.py records how the frozen inputs were assembled from the project's archived 2025–26 game events, verified-game audit, measured Halo RAPM and ESPN roster extracts. Regenerating those upstream extracts requires the source archive. inputs.csv.gz is the versioned entry point for fitting. Each row is one Halo player ID and period. ESPN athlete IDs link positions; Halo player ID plus team links the measured RAPM. Only unique, consistent ID and team mappings with an identified ESPN G, F or C are included. Positions use the available 2026–27 roster snapshot, so coverage favors returning players. Only players with at least 250 verified trips on each side are eligible. A further 127 lacked a shooting denominator for at least one skill and were excluded. This limits coverage, especially among bigs who rarely attempt threes. No player receives a replacement average.

FT, 2P and 3P measure makes per attempt. AST, TOV, STL, BLK, OREB and DREB measure events per 40 box-score minutes. Each game’s numerator is adjusted for the opponent's allowance relative to the league in that period, estimated against other schools and shrunk by 50 league-average opportunities. The input contains corrected numerators and actual denominators. The event rates can reflect pace and team role. The split is before January 1 versus January 1 onward.

## How the fit works

Each skill becomes a percentile against training players at the same position, with ties given midrank. Each position gets a separate logistic regression. For each skill we measure the early-to-late Spearman rank correlation among training players observed in both periods. More repeatable skills receive a lighter ridge penalty. The feature multiplier is the square root of that correlation clipped to [0.05, 1]. The outcome fit determines the weight and sign. A repeatable skill can still receive little weight if it adds little alongside the other eight skills.

The contribution of each skill is its effective fitted weight times (within-position percentile on a 0–1 scale minus 0.5). Add the nine contributions and the intercept, then apply the logistic function. This estimates membership in the upper quarter of measured same-season RAPM in the eligible study sample. For Ryan Williams, assists contribute +0.827 log odds, two-point shooting +0.503 and defensive rebounding −0.499. The full fit yields a raw score of 0.618. The board then ranks that score against other scored players on his board to calculate his displayed percentile.

## What the test found

Each of five folds holds out whole schools. Percentile reference groups, repeatability, coefficients and the upper-quarter outcome cutoff are fitted on the other four folds. Opponent adjustment uses season box events across the league; RAPM is a shared full-season descriptive label. This is a same-season association check across schools. It cannot establish next-season transfer performance, causal effects or how readily a player can improve a skill.

Across 1,877 players, out-of-fold AUC was 0.721 versus 0.513 for the training-fold position base rate. AUC measures how often a top-quarter player outranks a player below the cutoff, giving half credit for ties. Within positions, AUC was 0.740 for 1,181 guards, 0.675 for 634 forwards and 0.747 for 62 bigs. The bigs estimate relies on a particularly small, selected sample.

Guard assist rate was more repeatable across the split (0.699) than three-point percentage (0.072), and had the largest positive guard coefficient (+2.229). Turnovers carried a negative guard weight (−1.392). For forwards, two-point percentage had a larger weight (+1.145) than steals (+0.281). For bigs, blocks were repeatable (0.627), while offensive rebounds received the largest fitted weight (+1.139). Free-throw shooting had almost zero conditional weight among forwards. These are conditional associations for this sample; the model does not assume one universal hierarchy of skills.
