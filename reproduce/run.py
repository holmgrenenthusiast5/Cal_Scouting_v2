"""Single clean-clone entry point. Run using the pinned Python environment."""
import os
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for script in ['outcomes/build.py','outcomes/forecast.py','outcomes/compare_release.py','reproduce/models.py','skill_score/fit.py','skill_score/legacy.py','coverage/check.py','coverage/historical/evaluate.py']:
    subprocess.run([sys.executable,script],cwd=root,env=env,check=True)
import hashlib
import json
manifest=json.loads((root/'reproduce/manifest.json').read_text())
for name,expected in manifest.items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
        raise SystemExit(f"Reproduction mismatch: {name}")
print(f"Verified {len(manifest)} release artifacts.")
