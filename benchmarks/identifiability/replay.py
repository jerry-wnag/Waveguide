"""Extract archived observations and compare the recomputed scores to published ones."""
import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path, help='New output directory outside this repository')
args = parser.parse_args()
dest = args.directory.resolve()
dest.mkdir(parents=True, exist_ok=False)
for path in sorted((root/'evidence').glob('*.zip')):
    with zipfile.ZipFile(path) as data:
        data.extractall(dest)
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'

def run(folder, script):
    subprocess.run([sys.executable,script],cwd=dest/folder,check=True)

def check(folder, filename, reference):
    a=pd.read_csv(dest/folder/filename)
    b=pd.read_csv(root/'results'/reference)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-9,atol=1e-11)
    print('Verified',reference,flush=True)

for folder, ref in [('bench','abc_avg'),('plug','plug'),('oracle','oracle'),('repr','repr'),('repr/hold','hold')]:
    run(folder,'score.py')
    check(folder,'abc_avg.csv' if folder=='bench' else 'means.csv',ref+'.csv')
    if folder=='bench':
        check(folder,'mpi_main.csv','mpi_main.csv')
    if folder=='oracle':
        run(folder,'check.py')
run('repr','contrast.py')
for filename in ['score.py','summary.py','extra.py','verify.py']:
    run('WG_cross',filename)
check('WG_cross','wire_summary.csv','wire_summary.csv')
check('WG_cross','summary.csv','summary.csv')
run('WGtest','analyze.py')
check('WGtest','summary.csv','promotion.csv')
run('.', 'auditWG/check.py')
run('WG_owner','report.py')
check('WG_owner','summary.csv','owner.csv')
os.environ['PYTHONPATH']=str(root.parents[1])+os.pathsep+os.environ.get('PYTHONPATH','')
run('science','bridge/summary.py')
check('science/bridge','summary.csv','WG_bridge_summary.csv')
run('WG_gap','score.py')
check('WG_gap','summary.csv','gap.csv')
check('WG_gap','certificates.csv','certificates.csv')
print('Replay complete')
