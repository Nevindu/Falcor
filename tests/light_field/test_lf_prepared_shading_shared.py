"""Second prepared-hit probe: one shared transport body instead of an early-return branch."""
import os, shutil, subprocess
from pathlib import Path
import numpy as np
import test_lf_prepared_shading as t

FIRST=t.OUT
t.OUT=FIRST/'shared'
ROOT=t.ROOT; OUT=t.OUT; d=t.d
SHIFT='shaders/ReSTIRPathTracing/Shift.slang'
original_launch=t.launch

def prepare():
    if (OUT/'manifest.json').exists():return
    OUT.mkdir(parents=True,exist_ok=True)
    m=d.read(FIRST/'manifest.json')
    for rel,h in m['runtimeHashes'].items():assert d.sha(FIRST/'runtime'/rel)==h,rel
    shutil.copytree(FIRST/'runtime',OUT/'runtime',ignore=d.j.b.IGNORE)
    shutil.copy2(FIRST/'worker.py',OUT/'worker.py')
    for kind,folder in [('baseline',FIRST/'runtime/shaders/ReSTIRPathTracing'),('prepared',ROOT/'Source/Modules/ReSTIRPathTracing')]:
        shutil.copy2(folder/'LFShift.slang',OUT/(kind+'.slang'))
        shutil.copy2(folder/'Shift.slang',OUT/(kind+'-Shift.slang'))
    for case in ['point','gaussian','reconnection','glass','native']:
        # Baseline shader bytes, configuration and validation process are identical.
        shutil.copytree(FIRST/f'{case}/quality/baseline-0',OUT/f'{case}/quality/baseline-0')
    m.update(status='prepared',variant='shared transport body',baselineQualitySource=str(FIRST),
        baselineSHA256=d.sha(OUT/'baseline.slang'),preparedSHA256=d.sha(OUT/'prepared.slang'),
        preparedShiftSHA256=d.sha(OUT/'prepared-Shift.slang'))
    d.write(OUT/'manifest.json',m)
    shutil.copy2(__file__,OUT/Path(__file__).name)
    shutil.copy2(Path(t.__file__),OUT/Path(t.__file__).name)

def launch(kind,case,phase,repeat=0):
    shutil.copy2(OUT/(kind+'-Shift.slang'),OUT/'runtime'/SHIFT)
    return original_launch(kind,case,phase,repeat)

def single_view():
    c=d.read(ROOT/'build/single-view-separate-di-1tree/20261013/validation/reuse-native/settings.json')
    c['dimensions']=[144,256];c['options']['samplesPerPixel']=4
    c['options']['reSTIRPathTracingOptions']['shiftMapping']='Hybrid'
    worker=OUT/'single-view-worker.py'
    shutil.copy2(ROOT/'tests/light_field/render_single_view_equal_time.py',worker)
    for kind in ['baseline','prepared']:
        f=OUT/'single-view'/kind
        if (f/'completion.json').exists():assert d.read(f/'settings.json')==c;continue
        assert not f.exists()
        shutil.copy2(OUT/(kind+'-Shift.slang'),OUT/'runtime'/SHIFT)
        shutil.copy2(OUT/(kind+'.slang'),OUT/'runtime'/t.SHADER)
        f.mkdir(parents=True);d.write(f/'settings.json',c)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
        env.update(SV_EQUAL_TIME_OUTPUT=str(f),SV_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
        print('START single-view',kind,flush=True)
        with (f/'process.log').open('w') as log:
            p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(worker)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        assert p.returncode==0 and (f/'completion.json').exists(),f
        assert '(Error)' not in (f/'process.log').read_text(errors='replace')
        d.j.b.subset(d.read(f/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    a=OUT/'single-view/baseline';b=OUT/'single-view/prepared';rows=[]
    for x,y in zip(d.read(a/'samples.json'),d.read(b/'samples.json')):
        ix=d.rgb(a/x['image']);iy=d.rgb(b/y['image'])
        assert x['seed']==y['seed'] and np.isfinite(iy).all() and np.any(iy>0)
        assert np.array_equal(ix.view('u1'),iy.view('u1'))
        rows.append(dict(seed=x['seed'],imageBitwise=True))
    d.write(OUT/'single-view/parity.json',rows)
    print('SINGLE VIEW PARITY PASS',flush=True)

if __name__=='__main__':
    prepare()
    try:
        for case in ['point','gaussian','reconnection','glass','native']:
            launch('prepared',case,'quality')
            t.compare(case)
        for rep,order in enumerate([['baseline','prepared'],['prepared','baseline']]):
            for kind in order:launch(kind,'native','profile',rep)
        t.report()
        single_view()
    finally:
        shutil.copy2(OUT/'baseline.slang',OUT/'runtime'/t.SHADER)
        shutil.copy2(OUT/'baseline-Shift.slang',OUT/'runtime'/SHIFT)
