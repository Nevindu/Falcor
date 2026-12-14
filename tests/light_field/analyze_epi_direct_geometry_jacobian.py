"""Analyze actual GPU geometry and transport records; never launches rendering."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
ROOT=next(p/'Falcor' for p in Path(__file__).resolve().parents if (p/'Falcor/tests/light_field').is_dir())
sys.path.insert(0,str(ROOT/'tests/light_field'))
from analyze_diffuse_gate_coverage import calibrated_view

OUT=ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'


def distribution(values):
    a=np.asarray(values,dtype='f8').ravel();f=a[np.isfinite(a)]
    if not len(f):return dict(count=len(a),finite=0,mean=None)
    return dict(count=len(a),finite=len(f),mean=float(f.mean()),
                **dict(zip(['min','p01','p05','p50','p95','p99','max'],
                           map(float,np.percentile(f,[0,1,5,50,95,99,100])))))


def fraction(n,d):return float(np.count_nonzero(n&d)/np.count_nonzero(d)) if np.any(d) else None
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')


def main():
    assert read(OUT/'validation.json')['passed']
    raw=dict(np.load(OUT/'records.npz'))
    h={k[7:]:v for k,v in raw.items() if k.startswith('target_')}
    d={k[6:]:v for k,v in raw.items() if k.startswith('donor_')}
    ids=d['sourceID'];target=h['targetID']
    pos=np.stack([d[k] for k in ['px','py','pz']],-1).astype('f8')
    normal=np.stack([d[k] for k in ['nx','ny','nz']],-1).astype('f8')
    tp=np.stack([h[k] for k in ['px','py','pz']],-1).astype('f8')
    tn=np.stack([h[k] for k in ['nx','ny','nz']],-1).astype('f8')
    selected=ids!=0xffffffff
    targethit=np.sum(tn*tn,-1)>.5
    sourcehit=np.sum(normal*normal,-1)>.5
    emitter=targethit&(abs(tp[...,1]-.549)<1e-5)&(tn[...,1]<-.99)&(abs(tp[...,0])<.06501)&(abs(tp[...,2])<.06501)
    surface=targethit&~emitter
    delta=pos-tp[...,None,:]
    distance=np.linalg.norm(delta,axis=-1)
    dot=np.sum(normal*tn[...,None,:],axis=-1)
    planeDistance=abs(np.sum(delta*tn[...,None,:],axis=-1))
    same=selected&sourcehit&targethit[...,None]&(dot>.999)&(planeDistance<1e-5)
    hit=selected&sourcehit&targethit[...,None]
    active=selected&(d['sourceWeight']>0)
    J=d['jacobian'].astype('f8');reverseJ=d['reverseJacobian'].astype('f8')
    positive=active&(J>0)&np.isfinite(J)
    reverseActive=selected&(h['centralWeight'][...,None]>0)
    dv=d['view'].astype('f8')-h['view'][...,None]
    dx=((ids.astype('i8')%4320)-(target.astype('i8')%4320)[...,None])/3
    dy=(ids.astype('i8')//4320)-(target.astype('i8')//4320)[...,None]
    residual=dx-h['shear'][...,None].astype('f8')*dv
    # Owning channel is the physical measurement. Do not combine interlaced RGB into luminance.
    shifted=np.stack([d['shifted'+k] for k in 'RGB'],-1).astype('f8')
    channel=np.broadcast_to((target%3)[...,None],ids.shape)
    scalar=np.take_along_axis(shifted,channel[...,None],axis=-1)[...,0]
    contributing=positive&(scalar>0)&(d['forwardMIS']>0)&(d['correction']>0)
    count=selected.sum(-1)
    contribution=scalar*J*d['sourceWeight']*d['forwardMIS']*d['correction']/(count[...,None]+1)
    assert np.all(np.isfinite(contribution))
    # Independent checks on recorded guide values and the declared exact band.
    profile=read(OUT/'calibration.json')
    targetView=calibrated_view(target,profile)
    donorView=calibrated_view(np.where(selected,ids,0),profile)
    assert np.array_equal(targetView.view('u4'),h['view'].view('u4'))
    assert np.array_equal(donorView[selected].view('u4'),d['view'][selected].view('u4'))
    band=selected&targethit[...,None]
    support=(abs(dv)<=4+2e-5)&(abs(dy)<=1)&(abs(residual)<=8+2e-4)
    assert np.all(support[band]),('support',np.count_nonzero(band&~support))
    assert not np.any(selected&(ids==target[...,None]))
    ordered=np.sort(ids,axis=-1)
    assert not np.any((ordered[...,1:]==ordered[...,:-1])&(ordered[...,1:]!=0xffffffff))
    # Point-mode guide geometry is fixed across seeds and reuse rounds.
    for k in ['targetID','px','py','pz','nx','ny','nz','view','shear']:
        assert np.all(h[k]==h[k][0,0]),('static geometry',k)
    # Validate GPU position is on its own analytical point ray, not the target ray.
    camera=read(OUT/'manifest.json')['camera'];origin=np.array(camera['position'])
    F=2560*camera['focalLength']/camera['frameHeight']
    def rays(address,view):
        displacement=view.astype('f8')*profile['camera']['viewSpacing']
        o=np.broadcast_to(origin,address.shape+(3,)).copy();o[...,0]+=displacement
        x=((address.astype('i8')%4320)+.5)/3
        y=address.astype('i8')//4320+.5
        direction=np.stack([(x-720)/F-displacement/1.2,-(y-1280)/F,-np.ones_like(x)],-1)
        return o,direction
    to,td=rays(target,h['view']);so,sd=rays(np.where(selected,ids,0),d['view'])
    def ray_error(p,o,di):
        t=np.sum((p-o)*di,-1)/np.sum(di*di,-1)
        return np.linalg.norm(p-o-t[...,None]*di,axis=-1)
    te=ray_error(tp,to,td)[targethit];se=ray_error(pos,so,sd)[selected&sourcehit]
    assert max(te.max(),se.max())<1e-5
    # One logical horizontal pixel footprint on the target tangent plane, from the donor view.
    endpoints=[]
    numerator=np.sum((tp[...,None,:]-so)*tn[...,None,:],-1)
    with np.errstate(divide='ignore',invalid='ignore'):
        for off in [-.5,.5]:
            direction=sd.copy();direction[...,0]+=off/F
            t=numerator/np.sum(direction*tn[...,None,:],-1)
            endpoints.append(so+t[...,None]*direction)
        footprint=np.linalg.norm(endpoints[1]-endpoints[0],axis=-1)
        normalized=distance/footprint
    base=selected&surface[...,None]

    def summarize(mask):
        m=base&mask;hi=m&hit;sa=m&same;ac=m&active;po=m&positive;ra=m&reverseActive
        rp=ra&(reverseJ>0)&np.isfinite(reverseJ)
        total=float(contribution[m].sum())
        return dict(selected=int(m.sum()),active=int(ac.sum()),
            donorMissFraction=fraction(~sourcehit,m),sameTangentPlaneFraction=fraction(same,m),
            distanceMM=distribution(distance[hi]*1000),samePlaneDistanceMM=distribution(distance[sa]*1000),
            differentPlaneDistanceMM=distribution(distance[hi&~same]*1000),
            samePlaneDistanceInPixels=distribution(normalized[sa]),
            over1cmFractionAmongHits=fraction(distance>.01,hi),
            absViewGap=distribution(abs(dv[m])),absEPIResidualPixels=distribution(abs(residual[m])),
            absRowGap=distribution(abs(dy[m])),normalDot=distribution(dot[hi]),
            activeFraction=fraction(active,m),positiveJGivenActive=fraction(positive,ac),
            contributingGivenActive=fraction(contributing,ac),zeroJAmongActive=int((ac&(J==0)).sum()),
            nonfiniteJ=int((ac&~np.isfinite(J)).sum()),positiveJ=distribution(J[po]),
            outsideHalfToTwoGivenPositive=fraction((J<.5)|(J>2),po),
            aboveTenGivenPositive=fraction(J>10,po),reversePositiveGivenActive=fraction(rp,ra),
            reversePositiveJ=distribution(reverseJ[rp]),
            reconnectionGeometryFactor=distribution(d['reconnectionJacobian'][po]),
            summedOwningChannelIncomingContribution=total,
            incomingContributionFromJAbove10=float(contribution[m&(J>10)].sum()/total) if total>0 else None)

    seeds=read(OUT/'manifest.json')['seeds']
    result=dict(settings=read(OUT/'manifest.json')['settings'],seeds=seeds,
        sampledTargets=target.shape[-1],nonEmitterSurfaceTargets=int(surface[0,0].sum()),
        targetMisses=int((~targethit[0,0]).sum()),emitterTargets=int(emitter[0,0].sum()),
        validation=dict(imageAndIDs=read(OUT/'validation.json'),calibratedViewsBitwise=True,
                        selfOrDuplicateIDs=0,outOfBandSurfaceSelections=0,staticPrimaryGeometry=True,
                        targetRayDistanceMeters=distribution(te),donorRayDistanceMeters=distribution(se)),
        interpretation=dict(geometry='Actual GPU initial-primary-hit position and shading normal; zero normal denotes miss.',
            samePlane='Normal dot > .999 and target tangent-plane distance < 0.01 mm; a geometric same-plane proxy, not recorded primitive identity.',
            J='Recorded complete forward source-to-target shift Jacobian after rejection. A failed/inactive shift is returned as J=0; pre-rejection Jacobian and reason are not recorded.',
            reverseJ='Independent reverse target-to-source shift of the target reservoir; NOT generally the reciprocal of the forward shift of the donor reservoir.',
            reconnection='Stored shifted.reconnectionJacobian is a destination geometry factor, not the full shift ratio.',
            weighting='All selected slots, not only the eventual merge winner. Contribution uses target owning channel, not interlaced luminance.',
            sampling='Eight seeds on the same systematic spatial target cohort. Slots and rounds are correlated; no independent-slot confidence claim.',
            timing='Instrumentation/readback runs are untimed diagnostics; no frame-speed or matched-PT/error comparison.'),
        pooled=summarize(np.ones(ids.shape,bool)),rounds=[])
    for r in range(3):
        mask=np.zeros(ids.shape,bool);mask[:,r]=True
        per=[]
        for i,seed in enumerate(seeds):
            sm=np.zeros(ids.shape,bool);sm[i,r]=True
            per.append(dict(seed=seed,**summarize(sm)))
        cohorts={name:summarize(mask&cohort) for name,cohort in {
            'same_tangent_plane':same,'different_plane':hit&~same,'donor_miss':~sourcehit,
            'same_plane_under_1mm':same&(distance<=.001),'same_plane_over_1mm':same&(distance>.001),
            'distance_under_1cm':hit&(distance<=.01),'distance_over_1cm':hit&(distance>.01)}.items()}
        result['rounds'].append(dict(round=r+1,summary=summarize(mask),cohorts=cohorts,
            meanFilledSlots=float(selected[:,r].sum(-1).mean()),
            meanFilledSlotsSurface=float(selected[:,r].sum(-1)[:,surface[0,0]].mean()),
            perSeed=per,byViewGap={f'{lo}-{hi}':summarize(mask&(abs(dv)>=lo)&(abs(dv)<hi))
                                   for lo,hi in [(0,.5),(.5,1),(1,2),(2,3),(3,4.0001)]},
            byDistanceMM={f'{lo}-{hi}':summarize(mask&hit&(distance*1000>=lo)&(distance*1000<hi))
                          for lo,hi in [(0,1),(1,2),(2,5),(5,10),(10,50),(50,1000)]}))
    result['findings']=[
        'The selected neighborhood stays locally close for most targets even at the current full view spacing: about 98.2% of donor slots share the target tangent plane, and all sampled non-emitter surface targets fill six slots in every seed and round.',
        'The approximately 1.7% different-plane donors form a long-distance tail (median 264–266 mm). Their active forward shifts have positive Jacobians only about 57–59% of the time, compared with 99.75–99.76% for same-plane donors.',
        'Typical positive full shift Jacobians are near one (roughly 0.90–1.08 across the 1st–99th percentiles). Only about 0.47–0.49% lie outside [0.5,2]. This does not support widespread Jacobian distortion as the dominant problem in this sampled configuration.',
        'Active donor reservoirs increase from 75.43% of selected slots in round one to 93.26% and 97.40%. Positive-J percentages are conditional on these active donors, not on all six selected slots.',
        'Rare large Jacobians remain: forward maxima are 42.59, 21.39 and 11.46. Their aggregate MIS-weighted incoming owning-channel contribution is at most 0.0254% in any round in this sample. That is not a bound on variance or on unsampled outliers.',
        'This is a geometry/transport diagnostic, not an equal-time quality result. It does not establish a PT win, nor isolate neighbor diversity or reservoir correlation.'
    ]
    result['perSeedRanges']={str(rr['round']):{key:[min(f(s) for s in rr['perSeed']),max(f(s) for s in rr['perSeed'])]
        for key,f in {'medianDistanceMM':lambda s:s['distanceMM']['p50'],
                      'samePlaneFraction':lambda s:s['sameTangentPlaneFraction'],
                      'positiveJGivenActive':lambda s:s['positiveJGivenActive']}.items()} for rr in result['rounds']}
    # Keep a human-readable, exact-address sample of the largest distances/J.
    examples=[]
    for name,metric,mask in [('distance',distance,base&hit),('forwardJ',J,base&positive)]:
        flat=np.flatnonzero(mask);order=flat[np.argsort(metric.ravel()[flat])[-30:][::-1]]
        for ix in order:
            i,r,t,k=np.unravel_index(ix,ids.shape)
            examples.append(dict(sortBy=name,seed=seeds[i],round=r+1,slot=k+1,
                targetID=int(target[i,r,t]),sourceID=int(ids[i,r,t,k]),
                targetX=int(target[i,r,t]%4320//3),targetY=int(target[i,r,t]//4320),targetChannel=int(target[i,r,t]%3),
                sourceX=int(ids[i,r,t,k]%4320//3),sourceY=int(ids[i,r,t,k]//4320),sourceChannel=int(ids[i,r,t,k]%3),
                targetPosition=tp[i,r,t].tolist(),sourcePosition=pos[i,r,t,k].tolist(),
                distanceMM=float(distance[i,r,t,k]*1000),samePlane=bool(same[i,r,t,k]),
                viewGap=float(dv[i,r,t,k]),epiResidualPixels=float(residual[i,r,t,k]),
                forwardJ=float(J[i,r,t,k]),reverseJ=float(reverseJ[i,r,t,k])))
    write(OUT/'examples.json',examples)
    sources=[OUT/'records.npz',OUT/'config.json',OUT/'calibration.json',OUT/'cornell_box.pyscene',
             OUT/'probe-runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang',
             OUT/'probe-runtime/shaders/ReSTIRPathTracing/LFEPIDirect.slang',
             OUT/'probe-runtime/shaders/ReSTIRPathTracing/LFShift.slang',
             OUT/'probe-runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang',
             OUT/'probe-runtime/plugins/PathTracer.dll',Path(__file__).resolve(),
             ROOT.parent/'output/quilt-angular-geometry-jacobian/analyze.py',
             ROOT.parent/'output/quilt-angular-geometry-jacobian/results.json']
    result['sourceSHA256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write(OUT/'results.json',result)
    lines=['# Optimized EPIDirect: full-spacing primary-hit geometry and shift Jacobians','',result['settings'],'',
           f"Eight seeds; {result['sampledTargets']:,} fixed sampled targets, including {result['nonEmitterSurfaceTargets']:,} non-emitter surface targets. All three rounds captured. No normal/depth gate. No PT benchmark.",'',
           'Primary positions and normals are recorded from the GPU. Every instrumented image and selected ID matches its control bitwise. Round-bank continuity, calibrated views and band support pass; positions lie on the corresponding point rays within 0.01 mm.','',
           '| Round | Surface selected slots | Mean filled / 6 | Donor misses | Same tangent plane | Hit distance median / p95 / p99 (mm) | Positive J among active | Positive J p01 / median / p99 | J outside [0.5, 2] |',
           '|---|---:|---:|---:|---:|---|---:|---|---:|']
    for rr in result['rounds']:
        s=rr['summary'];di=s['distanceMM'];j=s['positiveJ']
        lines.append(f"| {rr['round']} | {s['selected']:,} | {rr['meanFilledSlotsSurface']:.4f} | {100*s['donorMissFraction']:.3f}% | {100*s['sameTangentPlaneFraction']:.3f}% | {di['p50']:.3f} / {di['p95']:.3f} / {di['p99']:.3f} | {100*s['positiveJGivenActive']:.3f}% | {j['p01']:.4f} / {j['p50']:.4f} / {j['p99']:.4f} | {100*s['outsideHalfToTwoGivenPositive']:.3f}% |")
    lines+=['','## Same-plane versus different-plane donors','',
            '| Round | Cohort | Slots | Distance median / p95 (mm) | Positive J / active | J p01 / median / p99 |','|---|---|---:|---|---:|---|']
    for rr in result['rounds']:
        for name in ['same_tangent_plane','different_plane','donor_miss']:
            s=rr['cohorts'][name];di=s['distanceMM'];j=s['positiveJ']
            ds='—' if not di['finite'] else f"{di['p50']:.3f} / {di['p95']:.3f}"
            js='—' if not j['finite'] else f"{j['p01']:.4f} / {j['p50']:.4f} / {j['p99']:.4f}"
            rate='—' if s['positiveJGivenActive'] is None else f"{100*s['positiveJGivenActive']:.3f}%"
            lines.append(f"| {rr['round']} | {name} | {s['selected']:,} | {ds} | {rate} | {js} |")
    lines+=['','## Findings','']+['- '+s for s in result['findings']]
    lines+=['','## Across-seed variation','',
            'These are observed eight-seed ranges, not confidence intervals; primary target positions are the same in every seed.','',
            '| Round | Median distance range (mm) | Same-plane fraction range | Positive J / active range |',
            '|---|---|---|---|']
    for r,s in result['perSeedRanges'].items():
        lines.append('| '+r+' | '+'–'.join(f'{v:.4f}' for v in s['medianDistanceMM'])+' | '+
                     '–'.join(f'{v*100:.3f}%' for v in s['samePlaneFraction'])+' | '+
                     '–'.join(f'{v*100:.3f}%' for v in s['positiveJGivenActive'])+' |')
    lines+=['','## Interpretation and limits','']+[f'- **{k}:** {v}' for k,v in result['interpretation'].items()]
    lines+=['','## Saved data','',
            '- `records.npz`: every sampled target/donor position, normal, ID, view, full forward/reverse Jacobian and transport/MIS state; axes `[seed,round,target,slot]` for donor arrays, `[seed,round,target]` for targets.',
            '- `results.json`: pooled, per-round, per-seed, view-gap, distance and surface-cohort summaries.',
            '- `examples.json`: exact addresses and positions of the 30 largest distances and 30 largest forward Jacobians.',
            '- `validation.json`, `manifest.json`, `config.json`, raw `probes/` and ID controls preserve provenance and parity evidence.',
            '- `capture.py` and `analyze.py` reproduce the capture and offline analysis. Only private runtime shaders were instrumented.',
            '', 'The quilt script was used as the diagnostic template. Its analytical geometry, quilt layout and third-round-only sample are not pooled with these actual-GPU, interlaced measurements.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    # Standard plotting tools for exportable scientific figures.
    os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for r in range(3):
        mask=base[:,r]&hit[:,r]
        v=np.sort(distance[:,r][mask]*1000)
        axes[0].plot(v,np.arange(1,len(v)+1)/len(v),label=f'Round {r+1}')
        v=np.sort(J[:,r][base[:,r]&positive[:,r]])
        axes[1].plot(v,np.arange(1,len(v)+1)/len(v),label=f'Round {r+1}')
    for ax in axes[:2]:ax.set_xscale('log');ax.set_ylabel('Cumulative fraction');ax.grid(alpha=.25);ax.legend()
    axes[0].set_xlabel('GPU primary-hit distance (mm)');axes[1].set_xlabel('Positive forward shift Jacobian')
    mask=base&hit&positive
    axes[2].hexbin(distance[mask]*1000,J[mask],gridsize=55,xscale='log',yscale='log',bins='log',mincnt=1)
    axes[2].set_xlabel('GPU primary-hit distance (mm)');axes[2].set_ylabel('Positive forward Jacobian')
    fig.suptitle('Optimized EPIDirect · 18.409 mm/view · diffuse Cornell · 8 seeds · gate OFF')
    fig.savefig(OUT/'geometry-jacobians.png',dpi=160)
    m=read(OUT/'manifest.json');m['status']='complete';m['analysisValidationPassed']=True
    write(OUT/'manifest.json',m)
    print('Complete: '+str(OUT/'REPORT.md'))


if __name__=='__main__':
    import shutil
    if Path(__file__).resolve()!=OUT/'analyze.py':shutil.copy2(__file__,OUT/'analyze.py')
    main()
