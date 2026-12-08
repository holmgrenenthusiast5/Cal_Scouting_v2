"""Build the frozen 2025–26 analysis table from the project's archived Halo/ESPN extracts."""
import argparse
from collections import defaultdict
from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd

SKILLS = ["FT", "2P", "3P", "AST", "TOV", "STL", "BLK", "OREB", "DREB"]
BASE = Path(__file__).resolve().parent


def prepare(root):
    games = {g["game"]: g for g in json.loads((root / "work/games.json").read_text())}
    labels = pd.read_csv(root / "deliver/all_player_estimates.csv").set_index("id")
    accepted = set(pd.read_csv(root / "deliver/game_audit.csv").query("retained > 0").game)
    roles = defaultdict(set)
    for path in (root / "work/er").glob("*.json"):
        for a in json.loads(path.read_text()).get("athletes", []):
            pos = a.get("position", {}).get("abbreviation")
            if pos in {"G", "F", "C"}:
                roles[a["id"]].add({"G":"Guard", "F":"Forward", "C":"Big"}[pos])
    rows = []
    seen = set()
    for path in sorted((root / "work/raw").glob("*.gz")):
        for obj in json.load(gzip.open(path)):
            game = obj["game"]
            if game in seen or game not in accepted:
                continue
            seen.add(game)
            meta, data = games[game], obj["data"]
            counts = defaultdict(lambda: np.zeros(12))
            for e in data["plays"]:
                k, kind = e.get("playerKey"), e["kind"]
                if kind in {"shot", "freeThrow"}:
                    if kind == "shot" and e.get("value") not in (2, 3):
                        continue
                    i = 0 if kind == "freeThrow" else e["value"] - 1
                    counts[k][i] += int(bool(e.get("made")))
                    counts[k][9+i] += 1
                elif kind in {"assist","turnover","steal","block","rebound"}:
                    i = {"assist":3,"turnover":4,"steal":5,"block":6,"rebound":7 if e.get("offensive") else 8}[kind]
                    counts[k][i] += 1
            for p in data["players"]:
                minutes = (p.get("boxSeconds") or 0) / 60
                if not minutes or not p.get("playerId"):
                    continue
                home = p["side"] == "home"
                rows.append([p["playerId"], p["key"], meta["ht" if home else "at"], meta["at" if home else "ht"],
                             meta["date"][:10], minutes, *counts[p["key"]]])
    assert seen == accepted
    d = pd.DataFrame(rows, columns=["id","espn","team","opp","date","minutes",*SKILLS,"FTA","2PA","3PA"])
    d["half"] = np.where(d.date < "2026-01-01", "early", "late")
    keys = ["half","id"]
    out = d.groupby(keys).minutes.sum().to_frame()
    for i, skill in enumerate(SKILLS):
        den = d[["FTA","2PA","3PA"][i]] if i < 3 else d.minutes / 40
        num = d[skill]
        def total(x, groups):
            return x.groupby([d[g] for g in groups]).transform("sum")
        # Opponent allowance against other teams, shrunk by 50 opportunities.
        pool = ["half"]
        league = total(num,pool) / total(den,pool)
        opp = ["half","opp"]
        matchup = [*opp,"team"]
        allowance = (total(num,opp)-total(num,matchup)+50*league)/(total(den,opp)-total(den,matchup)+50)
        corrected = num-den*(allowance-league)
        out[skill] = corrected.groupby([d[g] for g in keys]).sum()
        out[skill+"_den"] = den.groupby([d[g] for g in keys]).sum()
    identity = d[["id","espn","team"]].drop_duplicates()
    identity = identity[~identity.id.duplicated(False) & ~identity.espn.duplicated(False)].copy()
    identity["role"] = identity.espn.map(lambda k: next(iter(roles[k])) if len(roles[k])==1 else None)
    table = out.reset_index().merge(identity.dropna(),on="id",validate="many_to_one")
    table = table.merge(labels.reset_index()[["id","team","name","net_rapm","off_trips","def_trips"]],on=["id","team"],validate="many_to_one")
    table.query("off_trips >= 250 and def_trips >= 250").sort_values(keys).to_csv(BASE/"inputs.csv.gz",index=False,float_format="%.8g",compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("extract_root",type=Path)
    prepare(parser.parse_args().extract_root)
