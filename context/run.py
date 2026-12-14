"""Run from a full clone using reproduce/requirements.txt. Optional directory argument for cached inputs."""
from pathlib import Path
import os,sys,tempfile,subprocess,hashlib
from urllib.request import urlopen

root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
with tempfile.TemporaryDirectory() as tmp:
    cache=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(tmp)
    cache.mkdir(exist_ok=True,parents=True)
    for line in (root/'inputs.sha256').read_text().splitlines():
        checksum,name=line.split()
        path=cache/name
        year=name[3:7]
        if not path.exists():
            with urlopen(f'https://barttorvik.com/{year}_all_advgames.json.gz',timeout=100) as source:
                raw=source.read()
            if hashlib.sha256(raw).hexdigest()!=checksum:
                raise ValueError(f'Upstream snapshot changed for {year}. Supply the matching file.')
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
            raise ValueError(f'Input mismatch for {year}. Supply the matching file.')
    for script in ['games.py','project.py','test_impact.py']:
        subprocess.run([sys.executable,str(root/script),str(cache)],check=True,env=env)
    for line in (root/'outputs.sha256').read_text().splitlines():
        checksum,name=line.split()
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=checksum:
            raise ValueError(f'Output mismatch for {name}')
    print('Verified all Step 3 outputs.')
