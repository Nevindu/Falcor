"""Untimed full-quilt tails/component covariance and sampled shift outcomes."""
import argparse, json, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import benchmark_uv_reconnection_ablation as campaign
import diagnose_uv_glossy_replay_component as component
import diagnose_textured_ssa_categories as cat
from analyze_uv_glossy_ssa_error import tails
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,rgb,sha

Y=campaign.p.W

def select(e,original,mode):
    s=original.decode()
    if mode=='records':s=cat.instrument(s)
    else:
        s=component.instrument(s,'replay' if mode=='own' else mode)
        if mode=='own':
            s=s.replace('if (source.pathFlags.rcVertexLength() == 255) uvReplaySum +=',
                        'if (false) uvReplaySum +=')
    (e.runtime/component.REUSE).write_text(s)
    (e.out/f'diagnostics/{mode}-LFReuse.cs.slang').write_bytes((e.runtime/component.REUSE).read_bytes())
    e.expected=runtime_hashes(e.runtime)
    write(e.out/f'diagnostics/runtime-{mode}.json',e.expected)

def render(e,label,seeds,diag=False,capture=True):
    c=e.cfg('SSA','diagnostics' if diag else 'quality',seeds=seeds)
    c['captureHDR']=capture
    if diag:c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=65300,measureReuseSuccess=True,validateTransport=False)
    return e.launch('diagnostics/'+label,c)

def records(e,scores):
    dest=e.out/'diagnostics/records';dest.mkdir(exist_ok=True,parents=True)
    headers=[];slots=[];checks=[]
    for label,seeds,capture in [('smoke',campaign.SEEDS[:1],True),('rest',campaign.SEEDS[1:],False)]:
        folder=render(e,'records/'+label,seeds,True,capture)
        for row in read(folder/'samples.json'):
            old=next(r for r in scores['SSA']['perSeed'] if r['seed']==row['seed'])
            h,d=cat.decode(row);im=rgb(old['source']['path'])
            if capture:assert np.array_equal(im,rgb(folder/row['image']))
            own=np.stack([h['centralR'],h['centralG'],h['centralB']],-1).astype('f8')*h['centralWeight'][...,None]*h['centralMIS'][...,None]
            neighbors=np.stack([d['shiftedR'],d['shiftedG'],d['shiftedB']],-1).astype('f8')
            neighbors*=(d['jacobian'].astype('f8')*d['sourceWeight']*d['correction']*d['forwardMIS'])[...,None]
            pred=(own+neighbors.sum(-2))/7
            emitter=component.emitter_mask().ravel()[cat.ids()]
            q=im.reshape(-1,3)[cat.ids()]
            assert np.allclose(pred[-1][~emitter],q[~emitter],rtol=2e-5,atol=2e-6)
            headers.append(h);slots.append(d);checks.append(dict(seed=row['seed'],fullHDRParity=capture,sampledParity=True))
    h={k:np.stack([r[k] for r in headers]) for k in headers[0]};d={k:np.stack([r[k] for r in slots]) for k in slots[0]}
    np.savez_compressed(dest/'records.npz',seeds=campaign.SEEDS,targetIDs=cat.ids(),**{'h_'+k:v for k,v in h.items()},**{'d_'+k:v for k,v in d.items()})
    rows=[]
    for r in range(3):
        for b,name in enumerate(['regular','light','fullReplay']):
            eligible=(d['sourceID'][:,r]!=0xffffffff)&(d['sourceWeight'][:,r]>0)&(d['branch'][:,r]==b)
            success=eligible&(d['jacobian'][:,r]>0)&((d['shiftedR'][:,r]+d['shiftedG'][:,r]+d['shiftedB'][:,r])>0)
            rows.append(dict(round=r+1,category=name,activeSlots=int(eligible.sum()),positiveShifts=int(success.sum()),
                rejectedJ=int((eligible&(d['jacobian'][:,r]<=0)).sum()),positiveJZeroRadiance=int((eligible&(d['jacobian'][:,r]>0)&~success).sum()),
                reversePositive=int((eligible&(d['reverseHat'][:,r]>0)).sum())))
    write(dest/'summary.json',dict(rows=rows,parity=checks,targetsPerSeed=cat.COUNT,seeds=16,
        scope='One hashed target per6200-ID stratum. Descriptive sampled rates only; not whole-frame tail variance.',
        meanCentralMISPerRound=h['centralMIS'].mean(axis=(0,2)).tolist()))

def full_tails(e,scores):
    ref,noise,mask=campaign.p.refs(e);active=(ref@Y>1e-7)&~mask
    ans={}
    for arm in ['SSA','PT-'+str(read(e.out/'matching.json')['spp'])]:
        accum=np.zeros_like(ref);sq=np.zeros(2);per=[]
        for row in scores[arm]['perSeed']:
            im=rgb(row['source']['path']).astype('f8');im[mask]=0;err=im-ref
            accum+=err;sq+=[np.mean(err*err),np.mean((err@Y)**2)]
            per.append(dict(seed=row['seed'],RGB=tails(np.mean(err*err,axis=-1),active),Rec709=tails((err@Y)**2,active)))
        n=len(per);variance=(sq-n*np.array([np.mean((accum/n)**2),np.mean(((accum/n)@Y)**2)]))/(n-1)
        ans[arm]=dict(variance=dict(zip(['RGB','Rec709'],variance.tolist())),perSeed=per,
            pooledErrorShare={key:{str(f):float(np.mean([r[key][str(f)]['fullMSEContribution'] for r in per])/scores[arm]['means'][key]) for f in [.0001,.001,.01]} for key in ['RGB','Rec709']})
    write(e.out/'diagnostics/tails.json',dict(arms=ans,referenceFingerprint=sha(e.out/'reference-provenance.json'),definition='Whole quilt seed variance; top per-image pixel errors among non-emissive active reference pixels, independently ranked per method. No clamping.'))

def finish_analysis(e,dest,scores,seeds):
    (dest/'analysis').mkdir(exist_ok=True)
    proxy=SimpleNamespace(out=dest,seeds=seeds,scores=scores,pt='PT-'+str(read(e.out/'matching.json')['spp']),progress=e.progress)
    oldsource=component.SOURCE;component.SOURCE=e.out
    try:
        if not (dest/'analysis/summary.json').exists():component.analyze(proxy)
    finally:component.SOURCE=oldsource
    summary=read(dest/'analysis/summary.json')
    summary['provisional']=bool(read(dest/'full-validation.json')['failures']) or read(e.out/'validation.json')['provisional']
    write(dest/'analysis/summary.json',summary)
    if not (dest/'tails.json').exists():full_tails(e,scores)
    write(dest/'completion.json',dict(complete=True,component=True,ownVsNeighbor=True,sampledShiftOutcomes=True,fullQuiltTails=True))

def run(root):
    campaign.p.SEEDS=campaign.SEEDS
    for name,trees,rough,foot in read(root/'matrix-plan.json')['arms']:
        e=campaign.Experiment(root,name,trees,rough,foot)
        dest=e.out/'diagnostics';dest.mkdir(exist_ok=True)
        if (dest/'completion.json').exists() and read(dest/'completion.json').get('fullQuiltTails'):continue
        original=(e.runtime/component.REUSE).read_bytes();scores=read(e.out/'analysis/full-scores.json')['arms']
        seeds=campaign.SEEDS
        if all((dest/x).exists() for x in ['full-validation.json','own-vs-neighbor.json','records/summary.json','parity.json']):
            finish_analysis(e,dest,scores,seeds);continue
        old=rgb(scores['SSA']['perSeed'][0]['source']['path']);mask=component.emitter_mask()
        try:
            select(e,original,'total');f=render(e,'total-smoke',seeds[:1]);r=read(f/'samples.json')[0]
            assert np.array_equal(old,rgb(f/r['image']))
            select(e,original,'replay');f=render(e,'component',seeds);c=rgb(f/read(f/'samples.json')[0]['image']).astype('f8')
            select(e,original,'complement');f=render(e,'complement-smoke',seeds[:1]);z=rgb(f/read(f/'samples.json')[0]['image']).astype('f8')
            for im in [old,c,z]:im[mask]=0
            assert np.allclose(c+z,old,rtol=2e-5,atol=2e-6)
            write(dest/'parity.json',dict(totalHDRBitwise=True,componentComplementPassed=True))
            select(e,original,'own');render(e,'own-component',seeds)
            # All sixteen full-frame own components, compared with combined rc255 contribution.
            meanO=meanC=meanF=None;crossO=0.;crossC=0.;rows=[]
            for o,crow,frow in zip(read(dest/'own-component/samples.json'),read(dest/'component/samples.json'),scores['SSA']['perSeed']):
                own=rgb(dest/'own-component'/o['image']).astype('f8');comp=rgb(dest/'component'/crow['image']).astype('f8');full=rgb(frow['source']['path']).astype('f8')
                for im in [own,comp,full]:im[mask]=0
                assert np.all(own<=comp+2e-6+2e-5*np.abs(comp))
                oy=own@Y;cy=comp@Y;fy=full@Y
                if meanO is None:meanO=np.zeros_like(oy);meanC=np.zeros_like(cy);meanF=np.zeros_like(fy)
                meanO+=oy;meanC+=cy;meanF+=fy;crossO+=np.mean(oy*fy);crossC+=np.mean(cy*fy)
                rows.append(dict(seed=o['seed'],meanOwnReplayY=float(oy.mean()),meanNeighborReplayY=float((cy-oy).mean()),maxOwnReplayY=float(oy.max()),maxNeighborReplayY=float((cy-oy).max())))
            n=len(rows);ownCov=(crossO-n*np.mean((meanO/n)*(meanF/n)))/(n-1);totalCov=(crossC-n*np.mean((meanC/n)*(meanF/n)))/(n-1)
            write(dest/'own-vs-neighbor.json',dict(perSeed=rows,Rec709OwnCovarianceAllocation=float(ownCov),Rec709NeighborCovarianceAllocation=float(totalCov-ownCov),
                definition='Whole-quilt covariance across16seeds with final output; rc255 final-round central contribution versus shifted neighbors. Central may contain a path acquired in an earlier round; this is not original-path ancestry. Accounting, not causal removal benefit.'))
            select(e,original,'records');records(e,scores)
        finally:
            (e.runtime/component.REUSE).write_bytes(original);e.expected=e.manifest['runtimeHashes'];e.check_runtime()
        cfg=e.cfg('SSA','validation',seeds=seeds[:1]);cfg['captureHDR']=False
        cfg['options']['lightFieldOptions'].update(validateTransport=True,neighborDiagnosticSamples=0,measureReuseSuccess=True)
        validation=e.launch('diagnostics/full-validation-v2',cfg)
        vr=read(validation/'samples.json')[0]['statistics']
        write(dest/'full-validation.json',dict(seed=seeds[0],failures={k:vr[k] for k in campaign.p.b.FAILURES if vr[k]},
            tolerancesUnchanged=True,scope='One full4092x4092 quilt; additional to two small validation seeds.'))
        finish_analysis(e,dest,scores,seeds)
    shutil.copy2(__file__,root/'diagnostic-controller.py')
    write(root/'diagnostics-completion.json',dict(complete=True,arms=5,seeds=16))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out.resolve())
