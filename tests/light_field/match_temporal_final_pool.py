"""Fresh matched-frame PT controls for selected production chains only."""
import argparse, os, subprocess, time
import numpy as np
import experiment_temporal_final_pool as e
import report_temporal_final_pool as report
c=e.c;OUT=e.OUT

def launch(scene,spp,phase,repeat=0):
    label=f'pt{spp}-{phase}'+(f'-{repeat}' if phase=='timing' else '')
    folder=OUT/'campaign'/scene/label
    if (folder/'completion.json').exists():return folder
    assert not folder.exists(),folder
    folder.mkdir(parents=True)
    cfg=c.config(scene,'pt',phase,spp=spp)
    cfg['seeds']=[810000000+104729*repeat] if phase=='timing' else e.SEEDS
    c.b.write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/('runtime-'+scene)/'Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(c.ROOT/'tests/light_field/render_interlaced_temporal_motion.py')],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    print('PT_DONE',scene,spp,phase,repeat,flush=True)
    return folder

def timing(scene,n):
    values=[]
    for repeat in range(3):
        f=launch(scene,n,'timing',repeat)
        values.append(float(np.median(c.b.read(f/'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(values)),processMedians=values)

def match(scene,kind):
    path=OUT/'campaign'/scene/('matched-'+kind+'.json')
    if path.exists():return c.b.read(path)
    budget=report.timing(scene,kind);assert budget and len(budget['processMedians'])==3
    old=c.b.read(c.OUT/'campaign'/scene/'matching.json')['pt']
    counts=sorted(map(int,old));n0,n1=counts[0],counts[-1]
    slope=(old[str(n1)]['ms']-old[str(n0)]['ms'])/(n1-n0);intercept=old[str(n0)]['ms']-slope*n0
    n=max(1,int((budget['ms']-intercept)/slope));pts={}
    for attempt in range(12):
        for k in [n,n+1]:
            if k not in pts:pts[k]=timing(scene,k)
        if pts[n]['ms']<=budget['ms']<pts[n+1]['ms']:break
        n+=1 if pts[n+1]['ms']<=budget['ms'] else -1
        assert n>=1
    else:raise RuntimeError('Timing bracket unstable')
    f=launch(scene,n,'quality');runs=c.b.read(f/'trajectories.json');frames=c.b.read(f/'metrics.json') if (f/'metrics.json').exists() else {}
    for frame in [4,35]:
        refpath=c.OUT/'campaign'/scene/'references'/f'frame-{frame}-65536.npy'
        if str(frame) in frames:
            assert frames[str(frame)]['referenceSHA256']==c.b.sha(refpath)
            continue
        ref=np.load(refpath).astype('f8');den=ref+.01*ref.mean();rows=[]
        for run in runs:
            row=next(r for r in run['frames'] if r['frame']==frame);image=f/row['image']
            rgb=c.b.rgb(image).astype('f8');err=rgb-ref
            rows.append(dict(seed=run['seed'],RMSE=float(np.sqrt(np.mean(err*err))),
                relRMSE=float(np.sqrt(np.mean((err/den)**2))),MAPE=float(np.mean(abs(err)/den))))
        mean={k:float(np.mean([r[k] for r in rows])) for k in c.KEYS}
        frames[str(frame)]=dict(reference=str(refpath),referenceSHA256=c.b.sha(refpath),perSeedMetrics=rows,meanMetrics=mean,
            timeError={k:pts[n]['ms']*mean[k]**2 for k in c.KEYS})
    c.b.write(f/'metrics.json',frames)
    result=dict(scene=scene,kind=kind,budget=budget,matchedSPP=n,ptTimings=pts,frames=frames,
        note='Largest integer PT SPP within median time budget; adjacent higher SPP timed. 16 paired native trajectories and matching saved65536SPP references, physical-channel metrics. No temporal accumulation in PT.')
    c.b.write(path,result)
    # Retain seed0 images for inspection, discard only this campaign's extra captures after scoring.
    for run in runs[1:]:
        for row in run['frames']:
            if 'image' in row and (f/row['image']).exists():e.remove_owned(f/row['image'])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=list(c.SOURCES),required=True);p.add_argument('--kind',required=True);a=p.parse_args()
    match(a.scene,a.kind)
