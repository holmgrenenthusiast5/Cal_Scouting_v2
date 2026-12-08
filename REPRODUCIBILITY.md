# Reproducing the scouting release

The public main branch contains archived XGBoost predictions. The team’s separate reproducible-release Git bundle contains the training matrices, fit code, serialized replacement model, and release checks. A clean clone of that bundle can regenerate the release without API access. The original archived XGBoost estimator is unavailable.

With the team-provided Cal-scouting-release.bundle on Linux x86-64 and Python 3.12 installed:

    git clone -b reproducible-release Cal-scouting-release.bundle cal-scouting
    cd cal-scouting
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r reproduce/requirements.txt
    .venv/bin/python reproduce/run.py

Expected final message: Verified 17 release artifacts. The release was tested after deleting all 17 generated files. Its two scouting boards use freshly fitted models. The historical public board still uses its archived main-board forecast. The rebuild begins with frozen, model-ready player-season inputs. Upstream raw possession reconstruction and historical identity matching are outside this test.
