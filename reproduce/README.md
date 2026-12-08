# Rebuild from a clean clone

Use a full Git clone and CPython 3.12 on Linux x86-64. From the repository root:

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r reproduce/requirements.txt
    .venv/bin/python reproduce/run.py

The final check compares SHA-256 hashes of the generated artifacts with the release manifest. The command exits nonzero on an error or mismatch. The versioned inputs require no API credentials. The Linux CPU wheel is pinned; other platforms and numerical libraries may produce slightly different floating-point bytes. The full history is needed for the legacy score export.

| Artifact | What the command rebuilds |
|---|---|
| Limited-board forecasts | Refits standardized ridge on season-to-season pairs, re-estimates the 915 out-of-year transfer errors, and regenerates the 413 published pairs of probabilities. The fitted coefficients, scaler, thresholds and errors are exported in generated/ridge.json. |
| Skill Score | Refits the position-specific models from the frozen skill table, writes their coefficients, held-out predictions and player contributions, and regenerates the board percentiles. |
| Historical evaluation | Recomputes all reported statistics and tie sensitivity using the frozen player-level forecasts and audited outcomes. |
| Published boards | Rebuilds staff CSVs, coverage counts and the JavaScript scores used by the site. All 656 main-board probability pairs are calculated from the refitted trees and historical errors. |
| Replacement XGBoost | Fits an independent main-board model and saves its trees, feature order, empirical errors, thresholds, scouting scores and walk-forward forecasts under generated/. |

## Scope and input provenance

The entry point starts with frozen model-ready data. It does not collect raw play-by-play, re-estimate upstream RAPM, rerun player identity matching or refit the lost production XGBoost estimator. coverage/historical/cases.csv, coverage/verified_ids.csv and the main-board probability archive are inputs. freeze.py documents extraction of the four new matrices from the upstream project extracts. It preserves player IDs, seasons, source feature values and row order. Each row of scouting is a verified current player. Each limited_history row is a player-season with its following-season RAPM and transfer indicator. transfer_history contains historical Division I transfers and the source-season opponent-adjusted features, with 2021–22 outcomes excluded. reference is the rated 2025–26 ACC field used for both cutoffs.

## Replacement model evaluation

The replacement fits total next-season RAPM using offensive and defensive RAPM, possession volume, prior team strength and seven opponent-adjusted box features. Fixed XGBoost settings, a single CPU thread and prior-season-only folds make the fit repeatable. In each fold the ACC residual distribution comes only from earlier out-of-year ACC forecasts. No missing feature is filled for a scored case. Three of the 179 identity-verified backtest cases lack complete replacement-model inputs, leaving 176 paired cases.

| Same 176 transfers | Archived main model | Replacement |
|---|---:|---:|
| Spearman rank correlation | 0.428 | 0.349 |
| Above Median AUC | 0.637 | 0.589 |
| All ACC Level Impact AUC | 0.831 | 0.734 |
| Above Median Brier score | 0.207 | 0.214 |
| All ACC Level Impact Brier score | 0.159 | 0.172 |

The rebuildable fit supplies the live main board. The original probability exports and their evaluation are retained as historical records. The runnable replacement does not reconstruct the historical estimator.
