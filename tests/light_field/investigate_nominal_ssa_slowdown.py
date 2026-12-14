"""Matched replay of saved SSA runtimes. Private D: diagnostics only."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, traceback
import benchmark_cornell_ssa_nominal_csr as prior
import numpy as np
b=prior.b
OLD=prior.CONTINUOUS
NEW=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z')
OUT=None
ARMS=('old-continuous','current-continuous','current-nominal')

def config(arm,phase):
    src=OLD/'epidirect/quality/settings.json' if arm=='old-continuous' else NEW/'ssa/quality/settings.json'
    c=b.read(src)
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,seeds=[prior.SEEDS[0]] if phase=='quality' else [])
    lf=c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'),neighborDiagnosticSamples=0,measureReuseSuccess=False,profileReuseStages=phase=='profile')
    if arm=='current-continuous':
        lf.update(interlacedViewMode='Continuous',epiDirectNominal=False,epiDirectCellEnumeration=True)
    return c

def prepare():
    if (OUT/'prepared.json').exists():return
    b.idle()
    assert shutil.disk_usage(OUT).free>8*2**30
    for tag,source in [('old',OLD),('current',NEW)]:
        shutil.copytree(source/'runtime',OUT/('runtime-'+tag),ignore=b.IGNORE)
    for name in ('cornell_box.pyscene','calibration.json','worker.py'):
        shutil.copy2(NEW/name,OUT/name)
    shutil.copy2(__file__,OUT/'controller.py')
    b.write(OUT/'manifest.json',dict(camera=b.read(NEW/'manifest.json')['camera'],
        sourceRuns=dict(old=str(OLD),current=str(NEW)),runtimeHashes={tag:b.hashes(OUT/('runtime-'+tag)) for tag in ('old','current')},
        workerSHA256=b.sha(OUT/'worker.py'),sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),calibrationSHA256=b.sha(OUT/'calibration.json')))
    b.write(OUT/'protocol.json',dict(purpose='Explain nominal SSA slowdown with matched code and camera controls; no new PT or reference renders.',
        arms=ARMS,timing='Three rotated independent processes, original profiler-off2s preconditioning24warmup16fenced frames.',
        profiles='Separate GPU per-round captures, plus profiler-off before/after and profiler-on walltimes.',
        quality='One saved seed perarm, image bitwise comparisons against corresponding saved captures; saved references unchanged.',
        fixed='Fully diffuse Cornell native1440x2560;1tree;S6S6A6;6bounces;Point;18.409167mm/view; commonRGB reuse; primary emission separate/DI reused; temporaloff/repurposingoff.',
        selectors='Continuous verified cell enumeration versus DiscreteNominal exact CSR; defaultband V4,Ry1,Rx8.'))
    b.write(OUT/'prepared.json',dict(complete=True))

def run(arm,phase,label=None):
    label=label or phase
    destination=f'{arm}/{label}'
    if not (OUT/destination/'completion.json').exists():
        b.idle()
        text=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.gr,power.draw','--format=csv,noheader,nounits'],text=True).strip()
        b.write(OUT/(destination+'-gpu-before.json'),dict(raw=text))
        assert float(text.split(',')[0])<=10,'External GPU activity; do not stop unrelated work'
    return b.launch(destination,config(arm,phase),OUT/('runtime-old' if arm=='old-continuous' else 'runtime-current'))

def analyze():
    result={}
    prior.band.OUT=OUT
    for arm in ARMS:
        values=[float(np.median(b.read(OUT/arm/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        wall=b.read(OUT/arm/'profile/wall-times.json')
        captures=b.read(OUT/arm/'quality/samples.json')
        refFolder=NEW/'ssa/quality' if arm=='current-nominal' else OLD/'epidirect/quality'
        old=b.read(refFolder/'samples.json')[0]
        a=b.rgb(OUT/arm/'quality'/captures[0]['image']);z=b.rgb(refFolder/old['image'])
        profile=b.read(OUT/arm/'profile/profile.json')
        gpu={k:float(np.median(v['records'])) for k,v in profile['events'].items() if k.endswith('/gpu_time') and len(k.split('/'))<8}
        result[arm]=dict(frameMs=float(np.median(values)),processMedians=values,profileWallMedians={k:float(np.median(wall[k])) for k in ('beforeMs','profiledMs','afterMs')},
            roundProfile=prior.band.stages(arm),gpuEvents=gpu,quality=dict(referenceCapture=str(refFolder/old['image']),bitwise=np.array_equal(a.view('u4'),z.view('u4')),maxAbsoluteDifference=float(np.max(abs(a-z)))))
    b.write(OUT/'results.json',result)
    print(json.dumps(result,indent=2),flush=True)

def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--analyze-only',action='store_true');args=p.parse_args()
    OUT=args.out.resolve();assert OUT.drive.upper()=='D:' and OUT.exists()
    b.OUT=OUT;b.subset=prior.band.effective_subset
    scratch=OUT/'scratch';scratch.mkdir(exist_ok=True);os.environ['TEMP']=os.environ['TMP']=str(scratch)
    try:
        if not args.analyze_only:
            prepare()
            for i in range(3):
                for arm in ARMS[i:]+ARMS[:i]:run(arm,'timing',f'timing-{i}')
            for arm in ARMS:
                run(arm,'profile');run(arm,'quality')
        analyze();b.write(OUT/'replay-completion.json',dict(complete=True))
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
