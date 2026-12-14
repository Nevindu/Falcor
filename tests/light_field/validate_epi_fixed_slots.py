"""Validate production 3/6-slot EPI selection against the former heap. No PT runs."""
import argparse,copy,os,shutil,statistics as st,subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT=d.ROOT;SOURCE=d.OUT;OUT=ROOT/'build/epi-fixed-slots/20261014'
DEPLOY=ROOT/'build/windows-ninja-msvc/bin/Release'
SHADER='shaders/ReSTIRPathTracing/LFEPISelector.slang'

COMPACT='''
                # Retain exact hashes instead of 1.2 GB of regenerated sidecars per seed.
                import hashlib
                row['sidecarHashes'] = {}
                for suffix in ('.reservoirs.bin', '.primary-emission.f32'):
                    p = Path(row['neighbors']['path'] + suffix)
                    assert p.resolve().parent == out.resolve() and p.name.startswith('neighbors-')
                    h = hashlib.sha256()
                    with p.open('rb') as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(chunk)
                    row['sidecarHashes'][suffix] = dict(sha256=h.hexdigest(), bytes=p.stat().st_size)
                    p.unlink()
'''

def prepare():
    if (OUT/'manifest.json').exists():return
    assert shutil.disk_usage(OUT).free>16*(1<<30)
    for n in ['Falcor.dll','plugins/PathTracer.dll']:
        assert d.sha(DEPLOY/n)==d.sha(SOURCE/'runtime'/n),(n,'runtime differs')
    shutil.copytree(SOURCE/'runtime',OUT/'runtime',ignore=d.j.b.IGNORE)
    shutil.copy2(SOURCE/'runtime'/SHADER,OUT/'baseline.slang')
    source=ROOT/'Source/Modules/ReSTIRPathTracing/LFEPISelector.slang'
    assert d.sha(source)==d.sha(DEPLOY/SHADER)
    shutil.copy2(source,OUT/'production.slang')
    worker=(SOURCE/'worker.py').read_text(encoding='utf-8')
    anchor="                row['neighbors'] = renderer.writeLightFieldNeighborSelections(str(out/f'neighbors-{i:02d}.u32'))"
    assert worker.count(anchor)==1
    worker=worker.replace(anchor,anchor+COMPACT)
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    d.write(OUT/'manifest.json',dict(scope=__doc__,status='prepared',source=str(SOURCE),
        baselineSHA256=d.sha(OUT/'baseline.slang'),productionSHA256=d.sha(OUT/'production.slang'),
        runtimeHashes={str(p.relative_to(OUT/'runtime')):d.sha(p) for p in d.j.b.files(OUT/'runtime')}))

def config(slots,rounds,phase,small=False):
    c=d.cfg('lf-epi-uniform',rounds,phase)
    c['options']['lightFieldOptions']['epiNeighbors']=slots
    c['seeds']=d.SEEDS[:2] if small else d.SEEDS
    if small:c['dimensions']=[144,256]
    if phase=='profile':c['seeds']=[]
    return c

def launch(kind,slots,rounds,phase,repeat=0,small=False):
    label=f'{"small" if small else phase}/{kind}-k{slots}-r{rounds}-{repeat}'
    folder=OUT/label;c=config(slots,rounds,phase,small)
    if (folder/'completion.json').exists():
        assert d.read(folder/'settings.json')==c;return folder
    assert not folder.exists(),folder
    assert shutil.disk_usage(OUT).free>12*(1<<30)
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'another GPU test is running'
    shutil.copy2(OUT/(kind+'.slang'),OUT/'runtime'/SHADER)
    folder.mkdir(parents=True);d.write(folder/'settings.json',c)
    d.write(folder/'shader-hash.json',dict(sha256=d.sha(OUT/'runtime'/SHADER)))
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    print('START',label,flush=True);d.write(OUT/'progress.json',dict(active=label))
    with (folder/'process.log').open('w') as f:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace')
    d.j.b.subset(d.read(folder/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    if phase=='profile':
        w=d.read(folder/'wall-times.json');p=d.read(folder/'profile.json');assert p['frame_count']==32
        gpu={k:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')}
        a=dict(kind=kind,slots=slots,rounds=rounds,frameMs=st.median(w['beforeMs']+w['afterMs']),gpuMs=gpu,
            preselectionMs=next(v for k,v in gpu.items() if k.endswith('/LF weighted neighbor preselection/gpu_time')))
        d.write(folder/'analysis.json',a);print('RESULT',slots,kind,a['frameMs'],a['preselectionMs'],flush=True)
    return folder

def compare(slots,rounds,small=False):
    prefix='small' if small else 'quality'
    a=OUT/f'{prefix}/baseline-k{slots}-r{rounds}-0'
    b=OUT/f'{prefix}/production-k{slots}-r{rounds}-0'
    rows=[]
    for x,y in zip(d.read(a/'samples.json'),d.read(b/'samples.json')):
        assert x['seed']==y['seed']
        equal=np.array_equal(d.rgb(a/x['image']),d.rgb(b/y['image']))
        ids=(a/Path(x['neighbors']['path']).name).read_bytes()==(b/Path(y['neighbors']['path']).name).read_bytes()
        banks=x['sidecarHashes']==y['sidecarHashes']
        assert equal and ids and banks,(slots,rounds,x['seed'],equal,ids,banks)
        rows.append(dict(seed=x['seed'],imageBitwiseEqual=equal,neighborIDsBitwiseEqual=ids,reservoirAndEmissionBitwiseEqual=banks))
    assert len(rows)==(2 if small else 8)
    d.write(OUT/f'{prefix}/equivalence-k{slots}-r{rounds}.json',rows)
    print('PARITY',slots,rounds,len(rows),'small' if small else 'native',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['small','quality','profile']);a=p.parse_args()
    prepare()
    try:
        if a.phase=='profile':
            for rep,order in enumerate([['baseline','production'],['production','baseline']]):
                for slots in [3,6]:
                    for kind in order:launch(kind,slots,3,'profile',rep)
        else:
            for slots in [3,6]:
                for rounds in ([1,2,3] if a.phase=='small' else [3]):
                    for kind in ['baseline','production']:launch(kind,slots,rounds,'quality',small=a.phase=='small')
                    compare(slots,rounds,small=a.phase=='small')
    finally:
        shutil.copy2(OUT/'production.slang',OUT/'runtime'/SHADER)

if __name__=='__main__':main()
