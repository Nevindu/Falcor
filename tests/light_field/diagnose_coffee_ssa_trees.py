"""Replay-conditioned error-tail comparison for the one/four-tree CoffeeMaker control."""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_trees as bench
import diagnose_coffee_ssa_transport as p

b=bench.b
OUT=bench.OUT/'transport'


def capture():
    b.idle();OUT.mkdir(parents=True,exist_ok=True);b.OUT=OUT
    original=b.read(p.OUT/'manifest.json')
    assert b.hashes(p.OUT/'runtime')==original['runtimeHashes']
    shutil.copy2(p.OUT/'worker.py',OUT/'worker.py')
    b.write(OUT/'manifest.json',dict(camera=original['camera'],runtime=str(p.OUT/'runtime'),runtimeHashes=original['runtimeHashes'],
        parentRich=str(p.OUT),recordLayout=original,trees=4,controllerSHA256=b.sha(__file__)))
    q=bench.cfg('t4');q.update(seeds=p.SEEDS,richProbe=True)
    q['options']['lightFieldOptions'].update(neighborDiagnosticSamples=p.REQUESTED,measureReuseSuccess=True)
    f=b.launch('rich',q,runtime=p.OUT/'runtime')
    rows=b.read(f/'samples.json');control=b.read(bench.OUT/'t4/quality/samples.json')[:2]
    old=dict(np.load(p.OUT/'records.npz'));hs=[];ds=[];checks=[]
    for i,(r,c) in enumerate(zip(rows,control)):
        assert r['seed']==c['seed']==p.SEEDS[i]
        assert np.array_equal(b.rgb(f/r['image']).view('u4'),b.rgb(bench.OUT/'t4/quality'/c['image']).view('u4'))
        h,d=p.decode(r['neighbors']['path'],r['neighbors'])
        assert np.array_equal(d['sourceID'],old['donor_sourceID'][i]),'Coverage differs from one-tree rich probe'
        assert np.array_equal(h['materialID'],old['target_materialID'][i])
        hs.append(h);ds.append(d);checks.append(dict(seed=r['seed'],imageParity=True,neighborIDsSameAsOneTree=True,materialIDsSame=True))
    np.savez_compressed(OUT/'records.npz',**{'target_'+k:np.stack([h[k] for h in hs]) for k in hs[0]},**{'donor_'+k:np.stack([d[k] for d in ds]) for k in ds[0]})
    b.write(OUT/'validation.json',dict(passed=True,checks=checks,sampledTargets=len(hs[0]['targetID'][0])))


def analyze(cohorts_only=False):
    result=b.read(bench.OUT/'results.json');ref=np.load(result['reference']['path']);den=ref+.01*ref.mean()
    rng=np.random.default_rng(20261103);bootstrap=rng.integers(0,8,(20000,8))
    material=np.load(p.OUT/'primary-material-plus-one.npy').reshape(-1)
    names={m['index']+1:m['name'] for m in b.read(p.OUT/'validation.json')['materials']}
    # Full-image tails: exactly the same reference and physical-channel convention.
    tails=b.read(bench.OUT/'tails.json') if cohorts_only else {}
    for arm in (() if cohorts_only else result['arms']):
        f=Path(result['arms'][arm]['folder']);rows=b.read(f/'samples.json')[:8]
        metrics=[];mean=np.zeros_like(ref);m2=np.zeros_like(ref);materials={name:[] for name in names.values()}
        for i,row in enumerate(rows):
            im=b.rgb(f/row['image']).astype('f8');delta=im-mean;mean+=delta/(i+1);m2+=delta*(im-mean)
            e=im-ref;ae=abs(e);se=e*e;rel=ae/den;sortedSE=np.sort(se.ravel());sortedRel=np.sort((rel*rel).ravel());n=se.size
            tail=dict(seed=row['seed'],medianAbsolute=float(np.median(ae)),p999Absolute=float(np.quantile(ae,.999)),
                p999Relative=float(np.quantile(rel,.999)),meanMSE=float(se.mean()),
                worst1PercentMSE=float(sortedSE[-int(n*.01):].sum()/sortedSE.sum()),
                worst01PercentMSE=float(sortedSE[-int(n*.001):].sum()/sortedSE.sum()),
                worst1PercentRelMSE=float(sortedRel[-int(n*.01):].sum()/sortedRel.sum()))
            metrics.append(tail)
            for mid,name in names.items():
                m=material==mid;materials[name].append(dict(MSE=float(se.reshape(-1)[m].mean()),
                    relMSE=float((rel*rel).reshape(-1)[m].mean()),MAPE=float(rel.reshape(-1)[m].mean())))
        summary={k:float(np.mean([x[k] for x in metrics])) for k in metrics[0] if k!='seed'}
        tails[arm]=dict(perSeed=metrics,mean=summary,meanVariance=float((m2/7).mean()),meanImageMSE=float(np.mean((mean-ref)**2)),
            materials={name:{k:float(np.mean([x[k] for x in rows])) for k in rows[0]} for name,rows in materials.items()})
        print('Tails',arm,summary,flush=True)
        b.write(bench.OUT/'tails.json',tails)
    paired={}
    for k in ('p999Absolute','p999Relative','meanMSE','worst1PercentMSE','worst01PercentMSE'):
        x=np.array([r[k] for r in tails['t4']['perSeed']]);y=np.array([r[k] for r in tails['t1']['perSeed']])
        paired[k]=dict(changePercent=float(100*(x.mean()/y.mean()-1)),bootstrap95=np.quantile(100*(x[bootstrap].mean(1)/y[bootstrap].mean(1)-1),[.025,.975]).tolist())
    b.write(bench.OUT/'tails-comparison.json',paired)
    assert b.read(OUT/'validation.json')['passed']
    rec={arm:dict(np.load((p.OUT if arm=='t1' else OUT)/'records.npz')) for arm in ('t1','t4')}
    ids=rec['t1']['target_targetID'][0,-1].astype('i8');rflat=ref.reshape(-1);denflat=den.reshape(-1)
    masks={};components={};reconstruction={}
    for arm,data in rec.items():
        selected=data['donor_sourceID'][:,-1]!=0xffffffff;count=selected.sum(-1)
        J=data['donor_jacobian'][:,-1].astype('f8');cf=np.stack([data['target_central'+k][:,-1] for k in 'RGB'],-1).astype('f8')
        f=np.stack([data['donor_shifted'+k][:,-1] for k in 'RGB'],-1).astype('f8');ch=ids%3
        f=np.take_along_axis(f,np.broadcast_to(ch[None,:,None,None],f.shape[:-1]+(1,)),-1)[...,0]
        cf=np.take_along_axis(cf,np.broadcast_to(ch[None,:,None],cf.shape[:-1]+(1,)),-1)[...,0]
        inc=f*J*data['donor_sourceWeight'][:,-1]*data['donor_forwardMIS'][:,-1]*data['donor_correction'][:,-1]/(count[...,None]+1)
        inc=np.where(selected & (J>0),inc,0)
        canonical=cf*data['target_centralWeight'][:,-1]*data['target_centralMIS'][:,-1]/(count+1)
        terms=np.concatenate((inc,canonical[...,None]),-1)
        flags=np.concatenate((data['donor_rcVertexLength'][:,-1],data['target_rcVertexLength'][:,-1,:,None]),-1)
        masks[arm]={'replay':np.any((flags>1)&(terms>0),-1),'fullReplay':np.any((flags==255)&(terms>0),-1)}
        components[arm]=terms
        fpath=(p.OUT if arm=='t1' else OUT)/'rich';rows=b.read(fpath/'samples.json')
        diff=[]
        for i,row in enumerate(rows):
            actual=np.memmap(row['neighbors']['path']+'.conditional-channel.f32',dtype='<f4',mode='r')[ids]
            diff.append(float(abs(terms[i].sum(-1)-actual).max()));assert np.allclose(terms[i].sum(-1),actual,rtol=2e-5,atol=1e-6)
        reconstruction[arm]=diff
    errors={}
    for arm in ('t1','t4'):
        folder=Path(result['arms'][arm]['folder']);rows=b.read(folder/'samples.json')[:2]
        errors[arm]=np.stack([b.rgb(folder/r['image']).reshape(-1)[ids] for r in rows]).astype('f8')-rflat[ids]
    pairedCohorts={}
    for mid,name in names.items():
        mm=np.broadcast_to(material[ids][None,:]==mid,errors['t1'].shape)
        if not mm.any():continue
        entries={}
        for arm in ('t1','t4'):
            for category,mask in masks[arm].items():
                for state,ms in [('present',mask),('absent',~mask)]:
                    cohort=mm&ms
                    if not cohort.any():continue
                    entries[arm+' '+category+' '+state]=dict(populationFraction=float(cohort.sum()/mm.sum()),
                        RMSE={a:float(np.sqrt(np.mean(errors[a][cohort]**2))) for a in errors},
                        MSEshare={a:float(np.sum(errors[a][cohort]**2)/np.sum(errors[a][mm]**2)) if np.sum(errors[a][mm]**2)>0 else None for a in errors})
        # Fixed membership is necessary to avoid confusing changed cohorts with a gain.
        for category in ('replay','fullReplay'):
            for lab,cohort in [('both',mm&masks['t1'][category]&masks['t4'][category]),
                ('either',mm&(masks['t1'][category]|masks['t4'][category]))]:
                if cohort.any():entries[category+' '+lab]=dict(populationFraction=float(cohort.sum()/mm.sum()),
                    RMSE={a:float(np.sqrt(np.mean(errors[a][cohort]**2))) for a in errors})
        pairedCohorts[name]=entries
    b.write(bench.OUT/'replay-cohorts.json',dict(reconstructionMaxAbs=reconstruction,materials=pairedCohorts,
        limitations='Two seeds and2244 fixed systematic targets. Replay flags classify participating paths, not all BSDF events. Conditional associations are not causal decomposition. Both arms scored on each fixed cohort as well as their own dynamic cohorts.'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');ap.add_argument('--cohorts-only',action='store_true');a=ap.parse_args()
    if a.run:capture()
    elif not a.analyze:ap.error('Explicit --run or --analyze required')
    analyze(a.cohorts_only)

if __name__=='__main__':main()
