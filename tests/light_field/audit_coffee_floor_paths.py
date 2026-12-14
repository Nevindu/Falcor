"""Private targeted path audit, original CoffeeMaker materials/SSA/RNG unchanged."""
import argparse
import copy
import shutil
from pathlib import Path
import numpy as np
import benchmark_coffee_ssa_trees as bench
import diagnose_coffee_ssa_transport as rich
import replay_coffee_ssa_failures as audit

b=bench.b
OUT=bench.OUT/'floor-path-audit'
BASE=bench.BASE
RUNTIME=BASE/'runtime'
SEEDS=rich.SEEDS
RW=168
AW=64
TOTAL=RW+7*AW
REVERSE_AUDIT=False

def targets():
    mat=np.load(rich.OUT/'primary-material-plus-one.npy').reshape(-1)
    floor=np.flatnonzero(mat==5)
    ref=np.load(bench.OUT/'reference-32768.npy').reshape(-1).astype('f8')
    cohorts={};ids=set()
    for i,row in enumerate(b.read(bench.OUT/'t4/quality/samples.json')[:2]):
        im=b.rgb(bench.OUT/'t4/quality'/row['image']).reshape(-1).astype('f8')
        se=(im[floor]-ref[floor])**2
        top=floor[np.argsort(se)[-64:][::-1]]
        cohorts[str(row['seed'])]=dict(topIDs=top.tolist(),floorSSE=float(se.sum()),top64SSE=float(se[np.argsort(se)[-64:]].sum()))
        ids.update(top.tolist())
    controls=np.random.default_rng(20261101).choice(floor,128,replace=False)
    ids.update(controls.tolist())
    return dict(ids=sorted(ids),cohorts=cohorts,randomFloorControls=controls.tolist(),selection='64 largest floor squared errors in each of two saved four-tree seeds, plus128 uniform floor controls. Tail cohort is intentionally selected and not a population estimator.')

def trace_code(t):
    f=audit.extract(t,'TraceReplayedPath')
    f=rich.once(f,'float3 TraceReplayedPath(', 'float3 coffeeTraceReplay(')
    f=rich.once(f,'float3 explicitPrimaryOrigin = float3(0), bool useExplicitPrimaryOrigin = false)',
        'float3 explicitPrimaryOrigin, bool useExplicitPrimaryOrigin, out CoffeePathLog log)')
    f=rich.once(f,'    if (!dstPrimaryHit.isValid()) return 0.f;', '    log = {};\n    if (!dstPrimaryHit.isValid()) return 0.f;')
    f=rich.once(f,'    bool valid = generateScatterRayRandomReplay(dstPrimarySd, mi, path);',
        '    bool valid = generateScatterRayRandomReplay(dstPrimarySd, mi, path);\n    coffeeLogEvent(log, path, dstPrimaryHit);')
    f=rich.once(f,'            handleHitReplayPath(path, vq);',
        '            HitInfo coffeeHit=path.hit;\n            handleHitReplayPath(path, vq);\n            coffeeLogEvent(log,path,coffeeHit);')
    f=rich.once(f,'            handleMissReplayPath(path);','            handleMissReplayPath(path);\n            coffeeLogEvent(log,path,HitInfo());')
    f=rich.once(f,'    return L;', '    log.terminal = uint(shouldConnect) | (uint(readyToConnect)<<1) | (uint(terminateWithMiss)<<2) | (uint(nonInvertable)<<3);\n    return L;')
    helper='''
struct CoffeePathLog { uint count; uint terminal; uint events[8]; };
void coffeeLogEvent(inout CoffeePathLog log, PathState path, HitInfo hit)
{
    uint material=hit.isValid() && hit.getType()==HitType::Triangle ? gScene.getMaterialID(hit.getTriangleHit().instanceID)+1u : 0u;
    uint ev=material | (uint(path.isSpecular())<<8) | (uint(path.isDelta())<<9) | (uint(path.isTransmission())<<10) | (uint(path.isActive())<<11) | (path.getVertexIndex()<<16);
    if(log.count<8u) log.events[log.count]=ev;
    log.count++;
}
'''
    return t+'\n'+helper+f+'\n'

def lf_code(t):
    t=audit.audit_lf(t)
    # Only the newly appended audit copy changes.
    start=t.index('PathReservoir coffeeAuditLFPathAt(')
    original,f=t[:start],t[start:]
    f=rich.once(f,'out uint why, out float4 measures)', 'out uint why, out float4 measures, out CoffeePathLog log)')
    f=rich.once(f,'    why = 0u; measures = 0.f;', '    why = 0u; measures = 0.f; log = {};')
    f=rich.once(f,'TraceReplayedPath(hit, sd,', 'coffeeTraceReplay(hit, sd,')
    f=rich.once(f,'previousScene, ray.origin, true);','previousScene, ray.origin, true, log);')
    return original+f

def reuse_code(t,ids):
    t='import HybridShiftTraceRays;\n'+t
    t=rich.instrument_reuse(t)
    start=t.index('bool epiProbeRecordBase(');end=t.index('\n#endif',start)
    # Ascending explicit targets; bounded binary search, no RNG consumption.
    helper='static const uint kCoffeeTargets[%d] = {%s};\n'%(len(ids),','.join(str(v)+'u' for v in ids))
    helper+='''bool epiProbeRecordBase(uint id, out uint base)
{
    base=0u; uint lo=0u, hi=%du;
    while(lo<hi) { uint mid=(lo+hi)/2u; if(kCoffeeTargets[mid]<id) lo=mid+1u; else hi=mid; }
    if(lo>=%du || kCoffeeTargets[lo]!=id) return false;
    uint roundWords=gNeighborDiagnosticCount*kLFCandidateSlots;
    if((lo+1u)*%du>roundWords) return false;
    base=gRound*roundWords+lo*%du;
    return true;
}'''%(len(ids),len(ids),TOTAL,TOTAL)
    t=t[:start]+helper+t[end:]
    # Shift diagnostics occupy their own area, preserved by rich header clearing.
    writer='''
void coffeeSaveAudit(uint p, PathReservoir source, PathReservoir shifted, uint destination, float J)
{
    uint fw, iw; float4 fm, im; float fj, ij; CoffeePathLog fl, il;
    PathReservoir forward=coffeeAuditLFPathAt(gLF,gReSTIR,gParams,source,destination,gLF.center(destination),source.lfSample.filterZ,false,fj,true,false,fw,fm,fl);
    PathReservoir inverse=coffeeAuditLFPathAt(gLF,gReSTIR,gParams,shifted,source.lfSample.targetID,gLF.center(source.lfSample.targetID),source.lfSample.filterZ,false,ij,true,false,iw,im,il);
    for(uint k=0;k<64u;++k) gNeighborDiagnostic[p+k]=0u;
    gNeighborDiagnostic[p]=0x464c4f52u;
    gNeighborDiagnostic[p+1]=asuint(J); gNeighborDiagnostic[p+2]=asuint(fj); gNeighborDiagnostic[p+3]=asuint(ij);
    gNeighborDiagnostic[p+4]=fw; gNeighborDiagnostic[p+5]=iw;
    gNeighborDiagnostic[p+6]=uint(asuint(J)==asuint(fj) && all(asuint(shifted.integrand)==asuint(forward.integrand)));
    gNeighborDiagnostic[p+7]=source.lfSample.targetID;
    gNeighborDiagnostic[p+8]=fl.count; gNeighborDiagnostic[p+9]=fl.terminal;
    gNeighborDiagnostic[p+10]=il.count; gNeighborDiagnostic[p+11]=il.terminal;
    for(uint k=0;k<8u;++k) { gNeighborDiagnostic[p+12+k]=fl.events[k]; gNeighborDiagnostic[p+20+k]=il.events[k]; }
    for(uint k=0;k<4u;++k) {gNeighborDiagnostic[p+28+k]=asuint(fm[k]);gNeighborDiagnostic[p+32+k]=asuint(im[k]);}
    for(uint k=0;k<3u;++k) {gNeighborDiagnostic[p+36+k]=asuint(inverse.integrand[k]);gNeighborDiagnostic[p+39+k]=asuint(forward.integrand[k]);}
}
'''
    t=rich.once(t,'void validateReuseShift(',writer+'\nvoid validateReuseShift(')
    marker='    validateReuseShift(source, shifted, reusePhysicalTarget(sourceID), reusePhysicalTarget(destinationID), J);'
    code='''
#if LF_CAPTURE_NEIGHBORS
    uint coffeeBase;
    if(!reverse && epiProbeRecordBase(destinationID,coffeeBase))
        coffeeSaveAudit(coffeeBase+168u+(pair%%kLFCandidateSlots)*64u, source,shifted,destinationID,J);
#endif
'''.replace('%%','%')
    if REVERSE_AUDIT:
        code+='''
#if LF_CAPTURE_NEIGHBORS
    if(reverse && epiProbeRecordBase(centralID,coffeeBase))
        coffeeSaveAudit(coffeeBase+168u+(7u+pair%kLFCandidateSlots)*64u, source,shifted,destinationID,J);
#endif
'''
    t=rich.once(t,marker,marker+code)
    marker='    gOutput[id] = result;'
    code='''
#if LF_CAPTURE_NEIGHBORS
    if(epiProbeCapture) {
        coffeeSaveAudit(epiProbeBase+168u+6u*64u,central,central,id,1.f);
        gNeighborDiagnostic[epiProbeBase+168u+6u*64u+42u]=result.initRandomSeed;
        gNeighborDiagnostic[epiProbeBase+168u+6u*64u+43u]=result.pathFlags.flags;
    }
#endif
'''
    return rich.once(t,marker,code+marker)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        m=b.read(OUT/'manifest.json');assert b.hashes(OUT/'runtime')==m['runtimeHashes'];return
    b.idle();assert shutil.disk_usage(OUT).free>10*2**30
    meta=targets();b.write(OUT/'targets.json',meta)
    old=b.read(BASE/'manifest.json');assert b.hashes(RUNTIME)==old['runtimeHashes']
    shutil.copytree(RUNTIME,OUT/'runtime',ignore=b.IGNORE)
    for name,fun in [('HybridShiftTraceRays.slang',trace_code),('Shift.slang',audit.audit_shift),('LFShift.slang',lf_code),('LFReuse.cs.slang',lambda t:reuse_code(t,meta['ids']))]:
        path=OUT/'runtime/shaders/ReSTIRPathTracing'/name;path.write_text(fun(path.read_text()))
    shutil.copy2(rich.OUT/'worker.py',OUT/'worker.py')
    b.write(OUT/'manifest.json',dict(camera=old['camera'],runtimeHashes=b.hashes(OUT/'runtime'),parentRuntimeHashes=old['runtimeHashes'],targetIDs=meta['ids'],recordWords=TOTAL,seeds=SEEDS,
        eventEncoding='low8=materialID+1 or0 miss; bit8 specular,9 delta,10 transmission,11 active; high16 vertexIndex. Flags after processing; inactive terminal hit need not have scattered. rc=255 full replay sentinel.',
        limits='Two seeds; targeted outlier cohort plus128 random floor targets. Untimed diagnostic shader; original renderer and saved runtime untouched.'))

def run():
    b.OUT=OUT;prepare()
    for arm in ('t4','t1'):
        q=bench.cfg(arm);q.update(seeds=SEEDS,richProbe=True)
        q['options']['lightFieldOptions'].update(neighborDiagnosticSamples=rich.REQUESTED,measureReuseSuccess=True)
        f=b.launch(arm,q,runtime=OUT/'runtime')
        rows=b.read(f/'samples.json');saved=BASE/'ssa/quality' if arm=='t1' else bench.OUT/'t4/quality'
        controls=b.read(saved/'samples.json')[:2];arrays=[]
        for r,c in zip(rows,controls):
            assert r['seed']==c['seed']
            assert np.array_equal(b.rgb(f/r['image']).view('u4'),b.rgb(saved/c['image']).view('u4')),'RGB changed'
            n=len(b.read(OUT/'targets.json')['ids']);cap=r['neighbors']['sampleCount']*6
            raw=np.fromfile(r['neighbors']['path'],dtype='<u4').reshape(3,cap)[:,:n*TOTAL].reshape(3,n,TOTAL)
            assert np.all(raw[:,:,0]==rich.probe.MAGIC)
            assert np.all(raw[:,:,1]==b.read(OUT/'targets.json')['ids'])
            arrays.append(raw.copy())
        np.savez_compressed(OUT/(arm+'-records.npz'),raw=np.stack(arrays))
    b.write(OUT/'validation.json',dict(passed=True,imageBitwiseParity=True,arms=['t1','t4'],seeds=SEEDS))

def analyze():
    meta=b.read(OUT/'targets.json');ids=np.array(meta['ids']);n=len(ids)
    ref=np.load(bench.OUT/'reference-32768.npy').reshape(-1).astype('f8')
    result={};detail=[]
    cal=b.read(BASE/'calibration.json')['optics']
    def views(address):
        x=address%(1440*3);y=address//(1440*3)
        ty=(3*y.astype('f8')*np.float32(cal['tanTilt'])).astype('f4')
        sm=(x.astype('f8')+ty.astype('f8')).astype('f4')
        num=(sm.astype('f8')-np.float32(cal['offset'])).astype('f4')
        raw=(num.astype('f8')/np.float32(cal['lineCount'])).astype('f4')
        scaled=((raw-np.floor(raw)).astype('f8')*66).astype('f4')
        return (scaled-33)*(-1 if cal['reverseViews'] else 1)
    for arm in ('t4','t1'):
        raw=np.load(OUT/(arm+'-records.npz'))['raw']
        h=raw[...,:24];d=raw[...,24:168].reshape(2,3,n,6,24)
        a=raw[...,168:168+7*64].reshape(2,3,n,7,64)
        f=lambda x:x.copy().view('<f4').astype('f8')
        valid=d[...,0]!=0xffffffff;cnt=valid.sum(-1)
        sf=f(d[...,8:11]);cf=f(h[...,4:7]);ch=np.broadcast_to(ids[None,None,:,None,None]%3,(2,3,n,6,1))
        physical=np.take_along_axis(sf,ch,-1)[...,0]
        central=np.take_along_axis(cf,np.broadcast_to(ids[None,None,:,None]%3,(2,3,n,1)),-1)[...,0]
        terms=physical*f(d[...,7])*f(d[...,3])*f(d[...,12])*f(d[...,13])/(cnt[...,None]+1)
        terms=np.where(valid,terms,0)
        own=central*f(h[...,2])*f(h[...,9])/(cnt+1)
        terms=np.concatenate((terms,own[...,None]),-1)
        seeds=np.concatenate((d[...,1],h[...,7,None]),-1)
        flags=np.concatenate((d[...,2],h[...,8,None]),-1)
        rc=(flags>>8)&255
        final=terms[:,-1];total=final.sum(-1);pos=final>0
        saved=BASE/'ssa/quality' if arm=='t1' else bench.OUT/'t4/quality'
        rows=b.read(saved/'samples.json')[:2]
        img=np.stack([b.rgb(saved/r['image']).reshape(-1)[ids] for r in rows])
        assert np.allclose(total,img,rtol=3e-5,atol=1e-6),float(abs(total-img).max())
        audited=valid & (f(d[...,7])>0)
        assert np.all(a[:,:,:,:6,0][audited]==0x464c4f52)
        fwmatch=a[:,:,:,:6,6][audited]
        stats=dict(reconstructionMaxAbs=float(abs(total-img).max()),forwardAuditBitwiseFraction=float(fwmatch.mean()),groups={})
        tv=views(ids);assert np.array_equal(tv,f(h[0,0,:,22]).astype('f4'))
        sv=views(np.where(valid,d[...,0],0));delta=abs(sv-tv[None,None,:,None])
        stats['selectedViewOffsets']=[dict(round=rd+1,mean=float(delta[:,rd][valid[:,rd]].mean()),p95=float(np.quantile(delta[:,rd][valid[:,rd]],.95)),maximum=float(delta[:,rd][valid[:,rd]].max())) for rd in range(3)]
        for label,mask in [('fourTreeTop64',np.array([np.isin(ids,meta['cohorts'][str(s)]['topIDs']) for s in SEEDS])),
                           ('randomFloor',np.broadcast_to(np.isin(ids,meta['randomFloorControls']),(2,n)))]:
            t=final[mask];p=t>0;aa=a[:,-1][mask];ss=seeds[:,-1][mask];ff=flags[:,-1][mask]
            replay=((ff>>8)&255)>1
            firstevent=aa[...,12];spec=(firstevent&(1<<8))!=0;delta=(firstevent&(1<<9))!=0
            trans=(firstevent&(1<<10))!=0
            invj=f(aa[...,3]);fj=f(aa[...,1]);bad=(invj<=0)&p
            error=img[mask]-np.broadcast_to(ref[ids],img.shape)[mask]
            unique=[];groupsESS=[];rawESS=[];largest=[]
            for ts,ps,ks in zip(t,p,ss):
                vals=[ts[(ks==key)&ps].sum() for key in np.unique(ks[ps])]
                unique.append(len(vals));s=sum(vals)
                groupsESS.append(s*s/sum(v*v for v in vals) if s>0 else 0)
                rawESS.append(ts.sum()**2/np.sum(ts*ts) if np.any(ps) else 0)
                largest.append(max(vals)/s if s>0 else 0)
            data=dict(count=int(mask.sum()),RMSE=float(np.sqrt(np.mean(error**2))),positiveTermsMean=float(p.sum(-1).mean()),
                distinctSeedMean=float(np.mean(unique)),termESSMean=float(np.mean(rawESS)),seedGroupedESSMean=float(np.mean(groupsESS)),
                largestSeedFractionMedian=float(np.median(largest)),replayContributionFraction=float(t[replay].sum()/t.sum()),
                primarySpecularReplayContributionFraction=float(t[replay&spec].sum()/t.sum()),
                primaryDeltaReplayContributionFraction=float(t[replay&delta].sum()/t.sum()),
                primaryTransmissionReplayContributionFraction=float(t[replay&trans].sum()/t.sum()),
                failedInversePositiveTerms=int(bad.sum()),failedInverseContributionFraction=float(t[bad].sum()/t.sum()),
                successfulInverseJProductP99=float(np.quantile((fj*invj)[p&(invj>0)],.99)),
                fullReplayContributionFraction=float(t[((ff>>8)&255)==255].sum()/t.sum()))
            materials={}
            for mid,name in [(1,'blackPlastic'),(2,'glass'),(3,'orangePlastic'),(4,'metal'),(5,'floor'),(6,'emitter')]:
                ev=aa[...,13:20];hit=np.any((ev&255)==mid,-1)&replay
                materials[name]=float(t[hit].sum()/t.sum())
            data['replayVisitedMaterialContributionFraction']=materials
            # Retention explains whether MIS can average away the canonical.
            centralCoefficient=(f(h[:,-1,:,9])/(cnt[:,-1]+1))[mask]
            centralSeeds=h[...,7]
            data['canonicalCoefficientMedian']=float(np.median(centralCoefficient))
            data['canonicalCoefficientMean']=float(centralCoefficient.mean())
            data['canonicalSurvivedBothSpatialRoundsFraction']=float(((centralSeeds[:,0]==centralSeeds[:,1])&(centralSeeds[:,1]==centralSeeds[:,2]))[mask].mean())
            data['dominantCanonicalFraction']=float((np.argmax(t,-1)==6).mean())
            if REVERSE_AUDIT:
                rev=raw[...,168+7*64:].reshape(2,3,n,6,64)
                rr=rev[:,-1][mask];vv=valid[:,-1][mask]
                have=vv&(rr[...,0]==0x464c4f52)
                why=rr[...,4];zero=have&(f(rr[...,1])<=0)
                data['reverseFailedFraction']=float(zero.sum()/have.sum())
                data['reverseForwardCopyBitwiseFraction']=float(rr[...,6][have].mean())
                data['reverseFailureReasons']={name:int(((why&bit)!=0)[zero].sum()) for bit,name in audit.REASONS.items()}
                data['reverseNonzeroJZeroTargetCount']=int((have&(f(rr[...,1])>0)&(f(d[:,-1,...,11])[mask]<=0)).sum())
                data['reverseFailuresByRound']=[]
                for rd in range(3):
                    rr=rev[:,rd][mask];vv=valid[:,rd][mask];have=vv&(rr[...,0]==0x464c4f52)
                    zero=have&(f(rr[...,1])<=0)
                    data['reverseFailuresByRound'].append(dict(round=rd+1,failedFraction=float(zero.sum()/have.sum()),
                        reasons={name:int(((rr[...,4]&bit)!=0)[zero].sum()) for bit,name in audit.REASONS.items()}))
            stats['groups'][label]=data
        for si,seed in enumerate(SEEDS):
            for id in meta['cohorts'][str(seed)]['topIDs'][:12]:
                ti=int(np.searchsorted(ids,id));pieces=[]
                for slot in np.argsort(final[si,ti])[::-1]:
                    if final[si,ti,slot]<=0:continue
                    aa=a[si,-1,ti,slot];events=[]
                    for ev in aa[12:12+min(int(aa[8]),8)]:
                        events.append(dict(materialID=int(ev&255)-1,specular=bool(ev&256),delta=bool(ev&512),transmission=bool(ev&1024),active=bool(ev&2048),vertex=int(ev>>16)))
                    pieces.append(dict(slot=int(slot),sourceID=int(d[si,-1,ti,slot,0]) if slot<6 else int(id),seed=int(seeds[si,-1,ti,slot]),rc=int(rc[si,-1,ti,slot]),
                        contribution=float(final[si,ti,slot]),J=float(f(aa[1:2])[0]),inverseJ=float(f(aa[3:4])[0]),inverseReasons=[v for k,v in audit.REASONS.items() if int(aa[5])&k],events=events))
                detail.append(dict(arm=arm,seed=seed,targetID=int(id),x=int(id//3%1440),y=int(id//(1440*3)),channel=int(id%3),reference=float(ref[id]),image=float(img[si,ti]),terms=pieces))
        result[arm]=stats
    r1=np.load(OUT/'t1-records.npz')['raw'];r4=np.load(OUT/'t4-records.npz')['raw']
    indices=[24+24*i for i in range(6)]
    assert np.array_equal(r1[...,indices],r4[...,indices])
    result['selectedIDsIdenticalAcrossTreeCounts']=True
    result['limits']='Two seeds,128 selected top-error cases and128 uniform floor controls. Seed grouping is a local ancestry proxy, not a proof of complete shared path identity. Replay event bits after processing; terminal event may retain prior scatter flags. Contribution shares overlap for material visits. Positive-forward inverse checks plus canonical identity; reverse mode additionally audits canonical-to-neighbour maps for this cohort, not the entire frame. Top-error membership is defined using four-tree images, so comparing one-tree errors on this cohort is selection-biased.'
    b.write(OUT/'analysis.json',result);b.write(OUT/'dominant-paths.json',detail)
    print(__import__('json').dumps(result,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--reverse',action='store_true');a=p.parse_args()
    if a.reverse:
        OUT=bench.OUT/'floor-path-audit-reverse';TOTAL=RW+13*AW;REVERSE_AUDIT=True
    if not(a.run or a.analyze):p.error('Explicit --run or --analyze required')
    if a.run:run()
    analyze()
