"""Frozen one-tree LF component, reuse-depth and stage-cost diagnostics."""
import copy,json,os,shutil,subprocess,time
from pathlib import Path
import numpy as np
import benchmark_lf_joint_primary_equal_time as j
from profile_lf_singleview_disk import PROTOCOL

ROOT=j.ROOT; SOURCE=j.OUT; OUT=ROOT/'build/lf-joint-gap/20261014'
read,write,sha,rgb=j.read,j.write,j.sha,j.rgb
SEEDS=j.b.SEEDS
ARMS=['lf-disk','lf-epi-uniform']

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():return
    assert shutil.disk_usage(OUT).free>100*(1<<30)
    for rel,digest in read(SOURCE/'manifest.json')['frozenHashes'].items():assert sha(SOURCE/rel)==digest,rel
    shutil.copytree(SOURCE/'runtime',OUT/'runtime',ignore=j.b.IGNORE)
    worker=(SOURCE/'lf-worker.py').read_text()
    worker=worker.replace("if cfg['phase'] == 'timing':",PROTOCOL.replace('CAPTURE_CODE',"save('validation.json',dict(image=capture('validation')))") )
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    shader=OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'
    shutil.copy2(shader,OUT/'original-LFReuse.slang')
    write(OUT/'manifest.json',dict(source=str(SOURCE),seeds=SEEDS,
        sourceManifestSHA256=sha(SOURCE/'manifest.json'),runtimeHashes={str(p.relative_to(OUT/'runtime')):sha(p) for p in j.b.files(OUT/'runtime')},
        scope='Native full LF, one tree, Hybrid, retained primary emission, DI reused. Eight paired seeds. R0 is a diagnostic gather bypass, not a timed zero-reuse method. R1/R2 are actual shorter runs; neighbor-prefix checks establish comparability. Components classify final selected path length without altering the estimator. Ancestry is a seed/length proxy, not a collision-free path ID.',status='prepared'))

def launch(label,cfg,initial=False,shader=None):
    folder=OUT/label
    if (folder/'completion.json').exists():assert read(folder/'settings.json')==cfg;return folder
    assert not folder.exists(),folder
    assert shutil.disk_usage(OUT).free>12*(1<<30)
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip()
    s=shader if shader is not None else (OUT/'original-LFReuse.slang').read_text()
    if initial:
        old='    uint id = gBatchBase + local, channel = reuseTargetChannel(id);'
        assert s.count(old)==1
        s=s.replace(old,old+'\n    if (gParams.seed != 0u) { gOutput[id] = gCentral[id]; return; } // Untimed initial-state probe')
    (OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang').write_text(s,encoding='utf-8')
    folder.mkdir(parents=True);write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    print('Running '+label,flush=True);write(OUT/'progress.json',dict(active=label))
    with (folder/'process.log').open('w') as f:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    j.b.subset(read(folder/'effective-properties.json'),{k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace')
    return folder

def cfg(arm,rounds,phase):
    c=copy.deepcopy(read(SOURCE/'configs.json')[arm]);c.update(phase=phase,seeds=SEEDS)
    c['options']['lightFieldOptions'].update(rounds=max(1,rounds),neighborDiagnosticSamples=8192 if phase=='quality' else 0,
        measureReuseSuccess=phase=='quality',profileReuseStages=phase=='profile')
    return c

def data(folder,row):
    n=row['neighbors'];p=folder/Path(n['path']).name
    r=np.memmap(str(p)+'.reservoirs.bin',dtype='<f4',mode='r').reshape(-1,n['reservoirStride']//4)
    retained=np.memmap(str(p)+'.primary-emission.f32',dtype='<f4',mode='r').reshape(-1,4)
    return p,r,retained

def summarize(folder,arm,depth):
    if (folder/'analysis.json').exists():return
    ref=np.load(read(SOURCE/'references.json')['lf']['path']).reshape(-1).astype('f8');eps=.01*ref.mean()
    ids=np.arange(len(ref));ch=ids%3
    sums={k:np.zeros_like(ref) for k in ['D','I','F']};mom=dict(D2=0.,I2=0.,F2=0.,DI=0.)
    rows=[]
    archived={r['seed']:r for r in read(SOURCE/f'quality/{arm}/samples.json')}
    for row in read(folder/'samples.json'):
        p,r,retained=data(folder,row);f=rgb(folder/row['image']).reshape(-1).astype('f8')
        value=r[ids,6+ch].astype('f8')*r[:,5].astype('f8')
        expected=(retained[ids,ch].astype('f8')+value).astype('f4')
        assert np.array_equal(expected,f),float(abs(expected-f).max())
        if depth==3:assert np.array_equal(f,rgb(SOURCE/f'quality/{arm}'/archived[row['seed']]['image']).reshape(-1))
        flags=r[:,9].view('u4');ind=np.where((flags&255)>0,value,0.)
        direct=f-ind
        for k,x in [('D',direct),('I',ind),('F',f)]:sums[k]+=x;mom[k+'2']+=float(np.mean(x*x))
        mom['DI']+=float(np.mean(direct*ind))
        e=f-ref
        rows.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/(ref+eps))**2))),MAPE=float(np.mean(abs(e)/(ref+eps))),
            statistics=row['statistics'],oracleBitwise=True,historicalReplay=depth==3,
            weightQuantiles=list(map(float,np.quantile(r[:,5],[.5,.9,.99,.999,1])))))
    n=len(rows);v={k:(mom[k+'2']-float(np.mean(sums[k]*sums[k]))/n)/(n-1) for k in sums}
    cov=(mom['DI']-float(np.mean(sums['D']*sums['I']))/n)/(n-1)
    assert np.isclose(v['F'],v['D']+v['I']+2*cov,rtol=1e-9,atol=1e-10)
    write(folder/'analysis.json',dict(depth=depth,arm=arm,rows=rows,variance=v,covariance=cov,
        fullMeanImageMSE=float(np.mean((sums['F']/n-ref)**2)),mean={k:float(np.mean([r[k] for r in rows])) for k in ['RMSE','relRMSE','MAPE']},
        scope='Direct includes retained primary emission and selected pathLength==0. Indirect selected pathLength>0. Partition includes reservoir-selection randomness; covariance is essential.'))

def ancestry():
    results=[]
    for arm in ARMS:
        full=read(OUT/f'quality/{arm}-r3/samples.json')
        for depth in [1,2,3]:
            here=OUT/f'quality/{arm}-r{depth}';prior=OUT/f'quality/{arm}-r{depth-1}' if depth>1 else OUT/'quality/initial'
            for row,prev,fr in zip(read(here/'samples.json'),read(prior/'samples.json'),full):
                p,r,_=data(here,row);pp,rprev,_=data(prior,prev);nf=row['neighbors']
                selected=np.fromfile(p,'<u4').reshape(depth,nf['sampleCount'],nf['slots'])
                fullids=np.fromfile(OUT/f'quality/{arm}-r3'/Path(fr['neighbors']['path']).name,'<u4').reshape(3,nf['sampleCount'],nf['slots'])
                assert np.array_equal(selected,fullids[:depth]),(arm,depth,'prefix differs')
                src=selected[-1];valid=src!=0xffffffff;safe=np.where(valid,src,0)
                # Initial RNG seed and path-length/NEE bits identify a path ancestry proxy.
                ru=rprev.view('u4');keys=ru[safe,10].astype('u8')<<32 | (ru[safe,9].astype('u8')&0x3ffff)
                active=valid&(rprev[safe,5]>0);keys[~active]=np.iinfo('u8').max
                keys.sort(axis=1);unique=((keys[:,1:]!=keys[:,:-1])&(keys[:,1:]!=np.iinfo('u8').max)).sum(axis=1)+(keys[:,0]!=np.iinfo('u8').max)
                results.append(dict(arm=arm,depth=depth,seed=row['seed'],selected=float(valid.sum(axis=1).mean()),active=float(active.sum(axis=1).mean()),distinctAncestryProxy=float(unique.mean()),prefixEqual=True))
    write(OUT/'ancestry.json',results)

def main():
    prepare()
    for arm,depth in [(a,3) for a in ARMS]+[('lf-disk',0)]+[(a,d) for d in [1,2] for a in ARMS]:
        label='quality/initial' if depth==0 else f'quality/{arm}-r{depth}'
        f=launch(label,cfg(arm,depth,'quality'),initial=depth==0);summarize(f,arm,depth)
    ancestry()
    for repeat in range(2):
        for depth in [1,2,3]:
            for arm in (ARMS if repeat==0 else ARMS[::-1]):launch(f'profile/{arm}-r{depth}-{repeat}',cfg(arm,depth,'profile'))
    shutil.copy2(OUT/'original-LFReuse.slang',OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang')
    m=read(OUT/'manifest.json')
    for rel,d in m['runtimeHashes'].items():assert sha(OUT/'runtime'/rel)==d,rel
    m['status']='complete';m['runtimeRestored']=True;write(OUT/'manifest.json',m)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
