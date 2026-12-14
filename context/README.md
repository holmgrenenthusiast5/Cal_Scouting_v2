# Step 3 · Projecting individual skills into an average ACC environment

[Player comparisons](players.csv) · [Detailed inputs and estimates](board.csv) · [Transfer tests](metrics.csv) · [Reliability](reliability.csv) · [Impact model experiment](impact_test.csv)

For each of the 1,069 verified prospects, we estimate the rate he would record the following season on a team with average ACC strength and pace, assuming he plays enough to measure it. These estimates do not use Cal's lineup or assume the player will earn a particular number of minutes. The published rotation and impact probabilities are unchanged.

For example, Jeremy Fears Jr. recorded 47.9% effective field goal percentage on 364 attempts. After adjusting for opponents and venue, the estimate was 49.5%. The reliability step gave that estimate 69% weight and the Division I baseline the remainder. The transfer model then estimated 48.3% for the average ACC setting, with usage falling from 24.5% to 22.9%. A player can maintain his shooting efficiency while taking a smaller share of the offense.

## What translated?

We tested four incoming ACC classes, 2022–23 through 2025–26. Each forecast used earlier transfers only. The table compares mean absolute error against carrying forward the prior raw rate. Percentage errors are percentage points. Assists and steals are per 100 estimated possessions. Reliability is the median of six within-season rank correlations between games through January 1 and later games, after adjusting each period independently.

| Rate | Reliability | Eligible moves | Prior rate error | Projection error | Error reduction |
|---|---:|---:|---:|---:|---:|
| Effective FG % | .329 | 193 | 5.61 | 4.57 | 18.5% |
| Two-point % | .444 | 186 | 6.03 | 5.29 | 12.3% |
| Three-point % | .117 | 161 | 6.83 | 4.60 | 32.6% |
| Free throw % | .483 | 188 | 7.98 | 6.81 | 14.7% |
| Three-point attempt share | .927 | 193 | 9.02 | 8.85 | 1.9% |
| Usage % | .828 | 203 | 4.47 | 3.33 | 25.5% |
| Turnover % | .542 | 196 | 3.33 | 2.98 | 10.6% |
| Assists per 100 | .770 | 203 | 1.21 | 1.10 | 8.8% |
| Steals per 100 | .488 | 203 | .56 | .49 | 13.0% |
| Offensive rebound % | .808 | 203 | 1.51 | 1.44 | 4.4% |

The most repeatable shooting measure was how often a player chose a three. Three-point accuracy varied considerably. Its lower forecast error mainly reflects pulling extreme results toward a typical percentage. A regression using only prior three-point percentage had similar error (4.57 points), and projected versus actual shooter rank correlation was only .121. The usage projection still averaged 1.14 points too high. Three-point attempt share averaged 3.06 points too low.

The full projections beat raw carry-forward on all ten rates. The contribution from game adjustment alone was small and mixed. Removing game adjustment changed effective FG error from 4.568 to 4.591, while assist error improved from 1.099 to 1.094. Removing destination context increased usage error from 3.331 to 3.450. The tests do not establish that every adjustment improves every statistic.

## How the calculation works

1. **Measure opportunities.** Effective FG credits a made three as 1.5 made field goals. Shooting percentages use attempts of the corresponding type. Three-point share divides attempts from three by total field goal attempts. Used plays are field goal attempts plus 0.44 times free throw attempts plus turnovers. Turnovers divide by used plays. Usage divides used plays by estimated team plays during the player's minutes. Offensive rebounds divide by estimated team misses during those minutes. For assists and steals we estimate team possessions as used plays less offensive rebounds, averaged across both teams where available. On-court opportunities are approximated by minutes divided by game length. These are box-score approximations.
2. **Adjust each game.** Split by date and unordered matchup into five folds. For each rate, estimate team, opponent and venue effects on the other four folds with weighted ridge regression. Game weights reflect opportunities. Subtract the opponent effect relative to the weighted Division I mean and remove the venue effect. Reaggregate by actual opportunities. Team usage mechanically averages 20% per player, so the usage model instead estimates deviations within low, middle and high usage roles (cutoffs 16% and 22%, set using other folds). When there is no prior role in the training folds, keep that game's usage unchanged.
3. **Estimate stability.** Use the per-period exposure minimums in reliability.csv. Each year, estimate per-opportunity noise from squared differences between split rates divided by the sum of inverse exposure counts. Divide average noise by the between-period covariance to get the equivalent opportunity count K. Use the median K available through that player's input season. An adjusted rate with N opportunities receives weight N/(N+K), with the remainder on the Division I opportunity-weighted average. With no attempts the corresponding projection stays blank. The weight is not a confidence probability.
4. **Translate the environment.** Fit a separate standardized ridge regression per statistic on consecutive-season Division I school changes. The target is the player's observed rate at his destination. Training weights increase with destination opportunities and level off using K. Inputs include stabilized performance and role, height, class group, minutes, prior team strength and pace, plus destination strength and pace from the year before the transfer. Strength approximates opponent-adjusted team scoring margin per 100 estimated possessions. Pace is estimated possessions per team game. The difference in team strength interacts with the player's rate and usage. At prediction time, substitute the equal-school average of the incoming ACC members' prior-year environments. For 2026–27 we assume the 2025–26 membership. The estimate represents a typical destination, not a causal effect of transferring.
5. **Check later transfers.** Link with persistent box IDs across seasons. Require a school change, at least 100 minutes each season, reported heights within three inches and sufficient destination opportunities for the rate. The first training class entered in 2021–22. See counts.csv for the expanding samples and backtest.csv for each tested case. These are conditional rate tests. Players who never played cannot supply a shooting or usage rate. They remain in the separate recruiting outcome study where verified. The 12 unverified board identities are excluded, and 73 players had no prior three-point attempts and seven had no free throws.

## What happened to the recruiting model?

We added the ten prior-information-only projections to the conditional Impact Player XGBoost model, keeping the rotation model and two recent evaluation classes fixed. ACC AUC rose from .7595 to .7636, but Brier score increased from .18096 to .18180. Across 637 Power Four transfers AUC fell from .7251 to .7203 and Brier score increased from .20394 to .20515. Lower Brier scores are better. Keep the projections as a separate scouting aid. These are exploratory comparisons on previously examined seasons.

## Reproduction

Use the pinned [Python environment](../reproduce/README.md) and run `python context/run.py` from the repository root. The script downloads the six Bart Torvik game logs from https://barttorvik.com/YYYY_all_advgames.json.gz, verifies the source hashes, fits the models, reproduces the published impact baseline in a temporary copy and verifies the eight output files. An optional directory argument caches adv2021.gz through adv2026.gz and the intermediate season.csv.gz. If upstream files change, the exact snapshots listed in inputs.sha256 are required. The model uses persistent IDs and the repo's verified board crosswalk. No paid API is required.

The design draws on [EvanMiya's player projections](https://evanmiya.com/how-it-works) and [PortalPoint's separation of player talent from destination fit](https://shanthg01.github.io/PortalPoint/#how-it-works). All calculations are specific to this project.
