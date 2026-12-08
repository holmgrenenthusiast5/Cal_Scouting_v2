"""Export the published lineage; run in a full Git clone (not a source zip)."""
import csv
import json
import subprocess
from pathlib import Path

base = Path(__file__).resolve().parent
old = subprocess.check_output(["git","show","aee2b70bae858bd07cccf5729a9a8b0d876c9953:index.html"],cwd=base,text=True)
profiles = json.JSONDecoder().raw_decode(old.split("const profiles=",1)[1])[0]
out = base/"results"
out.mkdir(exist_ok=True)
with (out/"legacy_scores.csv").open("w") as handle:
    writer = csv.writer(handle)
    writer.writerow(["board","published_name","position","archived_raw_score","published_board_percentile"])
    for board,filename,key in [("main","scouting-board.csv","Player"),("limited","limited-projections.csv","name")]:
        seen = set()
        with (base.parent/filename).open() as source:
            for row in csv.DictReader(source):
                name = row[key]
                if name in seen or name not in profiles:
                    raise ValueError(f"Unresolved archived display key: {name}")
                seen.add(name)
                role,raw = profiles[name]
                writer.writerow([board,name,role,raw,row["Skill Score percentile"]])
