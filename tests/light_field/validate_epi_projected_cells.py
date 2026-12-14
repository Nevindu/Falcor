"""Private D: build and compute-only validation of fixed projected-cell EPIDirect."""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import validate_epi_representative_cells as base


def main(run, test_only):
    registration = run.parent if run.name == 'validation' else run
    if run.drive.upper() != 'D:' or not (registration/'benchmark-registration.json').is_file():
        raise ValueError('Use an allocated existing D: run')
    base.write(run/'protocol.json', dict(rendering=False, rendererBenchmark=False,
        mode='Fixed 2x2 projected-cell gather', calibration='66-view Go, both view orders',
        projectedViewRadii=[1, 2, 3, 4], includeOwnViewForRadii=[3, 4], excludeReceiver=True, cellSizes=[0, 7, 1, 32],
        membershipCases=131072, frequencyDraws=65536,
        oracle='Exhaustive cell-center footprint membership on CPU; GPU selection and ignored-band/determinism checks',
        selection='Uniform subset without replacement, partial Fisher-Yates; invalid slots on underfill',
        gates='Existing geometry rejection remains after selection without refill',
        oldBand='Ignored by this mode; changes proposal support', timingsMeasured=False))
    if not test_only:
        base.build(run)
        manifest=base.ROOT/'docs/light_field/EPIDIRECT_PROJECTED_CELLS.md'
        extra=[Path(__file__), manifest]
        m=base.json.loads((run/'manifest.json').read_text())
        for p in extra:
            dst=run/'sources-after'/p.relative_to(base.ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dst);m['sourceHashes'][str(p.relative_to(base.ROOT))]=base.sha(p)
        base.write(run/'manifest.json',m)
    # Baseline suite also supplies Go calibration files and checks the old exact
    # representative selector, whose shared table builder gained a no-mask path.
    if (run/'baseline-completion.json').exists():
        (run/'baseline-completion.json').rename(run/f'baseline-completion-{time.time_ns()}.json')
    base.test(run)
    (run/'completion.json').rename(run/'baseline-completion.json')
    env=dict(os.environ,FALCOR_DEVMODE='0',LF_NOMINAL_OUT=str(run),TEMP=str(run/'scratch'),TMP=str(run/'scratch'))
    for key in ('LF_NOMINAL_TILES','LF_NOMINAL_MASK_TILE','LF_NOMINAL_STREAMED','LF_NOMINAL_FAST'):
        env.pop(key,None)
    passed=[]
    for name in ('LightFieldEPIProjectedOptions','LightFieldEPIProjectedCells','LightFieldEPIProjectedProductionCompile'):
        args=[str(run/'runtime/FalcorTest.exe'),'--test-case',name]
        if not name.endswith('Options'):args+=['--device-type','d3d12']
        print('RUN',name,flush=True)
        p=subprocess.run(args,cwd=base.ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,timeout=3600,creationflags=subprocess.CREATE_NO_WINDOW)
        (run/(name+'.log')).write_text(p.stdout,encoding='utf-8')
        if p.returncode or '[  PASSED  ] 1 test.' not in p.stdout or '(Error)' in p.stdout:
            print(p.stdout[-12000:],flush=True);raise RuntimeError(name)
        passed.append(name);print('PASS',name,flush=True)
    base.write(run/'completion.json',dict(complete=True,rendering=False,passed=passed,
        baseline=base.json.loads((run/'baseline-completion.json').read_text()),
        membershipCases=131072,frequencyDraws=65536,timingsMeasured=False,imagesCompared=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--test-only',action='store_true')
    a=p.parse_args();main(a.run.resolve(),a.test_only)
