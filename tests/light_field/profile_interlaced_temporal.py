"""Full moving-camera temporal GPU profile; no new PT matching/reference renders."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_interlaced_temporal_motion as c

OUT=c.OUT.parent/'temporal-pass-profile'
TAIL=r'''
assert cfg['phase']=='profile'
def trajectory(seed,profile=False,images=False):
    pose(0);renderer.reset();times=[];captures=[]
    for frame in range(37 if profile else 36):
        if profile and frame==4:m.profiler.start_capture(33)
        times.append(estimate(frame_seed(seed,frame),offset(frame)))
        if images and frame in [4,35]:
            captures.append(dict(frame=frame,image=capture(f'validation-frame-{frame}')))
    if profile:
        p=m.profiler.end_capture();assert p['frame_count']==32,p['frame_count']
        save('profile.json',p)
    if images:save('validation.json',captures)
    return times
seed=cfg['seeds'][0]
started=time.perf_counter();i=0
while time.perf_counter()-started<2 or i<24:
    estimate(700000+7919*i,1+i%24);i+=1
before=trajectory(seed)
m.profiler.enabled=True
for i in range(12):estimate(800000+7919*i,1+i%12)
profiled=trajectory(seed,profile=True)
m.profiler.enabled=False
after=trajectory(seed)
save('timing.json',dict(beforeMs=before[4:],afterMs=after[4:],profiledMs=profiled[4:36],
    note='Fenced wall time. Profile capture invokes frames4..36; delayed GPU records correspond to frames4..35. No image capture or stats readback during timing.'))
if cfg['validateImages']:trajectory(seed,images=True)
save('statistics-after-timing.json',renderer.readLightFieldStatistics())
save('completion.json',dict(complete=True))
print('TEMPORAL_PROFILE_DONE',cfg['sceneName'],cfg['arm'],cfg['split'],flush=True);exit()
'''


def prepare():
    c.prepare()
    path=OUT/'manifest.json'
    if path.exists():
        m=c.b.read(path)
        for scene in c.SOURCES:assert c.b.hashes(OUT/('runtime-'+scene))==m['runtimeHashes'][scene]
        assert c.b.sha(OUT/'worker.py')==m['workerSHA256']
        return
    assert shutil.disk_usage(OUT).free>12*2**30
    prefix=(c.ROOT/'tests/light_field/render_interlaced_temporal_motion.py').read_text().split('\nif reference:\n    pose(',1)[0]
    worker=prefix+'\n'+TAIL;compile(worker,'temporal-profile-worker','exec')
    (OUT/'worker.py').write_text(worker)
    runtimes={}
    for scene in c.SOURCES:
        dst=OUT/('runtime-'+scene)
        shutil.copytree(c.OUT/('runtime-'+scene),dst,ignore=c.b.IGNORE)
        shutil.copy2(c.b.DEPLOY/'plugins/PathTracer.dll',dst/'plugins/PathTracer.dll')
        shutil.copy2(c.ROOT/'Source/Modules/ReSTIRPathTracing/LFTemporal.cs.slang',dst/'shaders/ReSTIRPathTracing/LFTemporal.cs.slang')
        runtimes[scene]=c.b.hashes(dst)
        parent_hashes=c.b.hashes(c.OUT/('runtime-'+scene))
        differences={k for k,v in runtimes[scene].items() if parent_hashes.get(k)!=v}
        assert differences=={'plugins\\PathTracer.dll','shaders\\ReSTIRPathTracing\\LFTemporal.cs.slang'},differences
    (OUT/'campaign').mkdir(exist_ok=True)
    shutil.copy2(c.OUT/'campaign/coffee-camera-right-validated.json',OUT/'campaign/coffee-camera-right-validated.json')
    c.b.write(path,dict(runtimeHashes=runtimes,workerSHA256=c.b.sha(OUT/'worker.py'),
        parentCampaign=str(c.OUT),settings='Identical native Continuous Point, one-tree S6/S6/A6, common RGB targets, separated primary emission, DI reused; horizontal camera-right motion 1mm/frame.',
        protocol='Two processes per scene/mode. Each has profiler-off before/after 32 moving frames and a 32-frame GPU capture. Repeat0 validates frames4/35 bitwise against parent campaign seed0. Repeat1 reverses mode order. No PT/reference renders.',
        split='Diagnostic only: localization, lookup, load/queue, forward, reverse, merge. Extra dispatches, coordinate storage, and scanning the shift queue twice perturb timing. Compare against combined production dispatches.'))


def run(scene,arm,split,repeat):
    label=('split' if split else 'combined')+f'-{repeat}'
    folder=OUT/'campaign'/scene/arm/label
    cfg=c.config(scene,arm,'profile');cfg['seeds']=[c.SEEDS[repeat]]
    cfg.update(split=split,validateImages=repeat==0)
    cfg['options']['lightFieldOptions']['profileReuseStages']=True
    if not (folder/'completion.json').exists():
        assert not folder.exists(),f'Inspect incomplete profile: {folder}'
        folder.mkdir(parents=True);c.b.write(folder/'settings.json',cfg)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
        env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),
            LF_TEMPORAL_PROFILE_SPLIT='1' if split else '0',FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
        print('RUN',scene,arm,label,flush=True);c.b.write(OUT/'progress.json',dict(active=f'{scene}/{arm}/{label}'))
        start=time.perf_counter()
        with (folder/'process.log').open('w') as log:
            p=subprocess.run([str(OUT/('runtime-'+scene)/'Mogwai.exe'),'--headless','--device-type','d3d12',
                '--script',str(OUT/'worker.py')],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        c.b.write(folder/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
        assert p.returncode==0 and (folder/'completion.json').exists(),folder
        assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    else:assert c.b.read(folder/'settings.json')==cfg
    if repeat==0:
        original=c.OUT/'campaign'/scene/arm/'quality'
        old=c.b.read(original/'trajectories.json')[0]['frames'];checks=[]
        for row in c.b.read(folder/'validation.json'):
            ref=next(x for x in old if x['frame']==row['frame'])
            a=c.b.rgb(folder/row['image']);b=c.b.rgb(original/ref['image'])
            different=int(np.count_nonzero(a.view('u4')!=b.view('u4')))
            checks.append(dict(frame=row['frame'],differentComponents=different,maxAbsDifference=float(np.max(abs(a-b)))))
        c.b.write(folder/'image-parity.json',checks)
        assert all(x['differentComponents']==0 for x in checks),(scene,arm,split,checks)


def main():
    prepare()
    arms=[('off',False),('profile18',False),('profile18',True),('sa30',False),('sa30',True)]
    for repeat in range(2):
        for scene in (list(c.SOURCES) if repeat==0 else list(c.SOURCES)[::-1]):
            for arm,split in (arms if repeat==0 else arms[::-1]):run(scene,arm,split,repeat)
    prepare()
    c.b.write(OUT/'progress.json',dict(complete=True,active=None))
    print('TEMPORAL_PROFILES_COMPLETE',flush=True)


if __name__=='__main__':main()
