"""Untimed private CoffeeMaker SSA transport/material probe; explicit --run only.

Preserves the production render, SSA gates, neighbour order and RNG. Rich records
use the existing bounded diagnostic allocation. A full first-hit material map
is carried in the unused alpha of the retained-primary-light buffer; RGB is
unchanged and exact saved-image parity is required.
"""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_rgb as coffee
import epi_transport_probe as probe

b=coffee.b
ROOT=coffee.ROOT
PARENT=coffee.OUT
OUT=ROOT.parent/'output/coffeemaker-ssa-investigation/transport'
REUSE='shaders/ReSTIRPathTracing/LFReuse.cs.slang'
TRACER='shaders/RenderPasses/PathTracer/PathTracer.slang'
N=1440*2560*3
REQUESTED=65300
HOST_STRIDE=(N+REQUESTED-1)//REQUESTED
if HOST_STRIDE%3==0:HOST_STRIDE+=1
STRIDE=HOST_STRIDE*29
HW,SW,RW=24,24,168
SEEDS=coffee.SEEDS[:2]
HEADER=probe.HEADER.copy()
HEADER[15]=('materialID','u4')
HEADER += [(n,'f4') for n in ('px','py','pz','nx','ny','nz','view','shear')]
DONOR=probe.DONOR + [(n,'f4') for n in ('px','py','pz','nx','ny','nz')]+[('materialID','u4'),('reverseJacobian','f4')]


def once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new)


def instrument_reuse(source):
    old=probe.RECORD_WORDS;probe.RECORD_WORDS=RW
    try:text=probe.instrument(source,stride=STRIDE)
    finally:probe.RECORD_WORDS=old
    text=text.replace('16u + 16u * slot','24u + 24u * slot')
    helper='''uint coffeeProbeMaterial(uint id)
{
    HitInfo hit = HitInfo(gReSTIR.lfPointPrimaryHits[gReSTIR.lfPrimaryHitIndex(id)]);
    return hit.isValid() && hit.getType() == HitType::Triangle ?
        gScene.getMaterialID(hit.getTriangleHit().instanceID) : 0xffffffffu;
}

'''
    text=once(text,'uint reusePhysicalTarget(uint storageID)',helper+'uint reusePhysicalTarget(uint storageID)')
    marker='gNeighborDiagnostic[epiProbeBase + 8u] = central.pathFlags.flags;'
    extra='\n        gNeighborDiagnostic[epiProbeBase + 15u] = coffeeProbeMaterial(id);\n        LFCompatibilityHit th = gCompatibilityHits[id];\n'
    values=['th.positionW.x','th.positionW.y','th.positionW.z','th.normalW.x','th.normalW.y','th.normalW.z',
            'gReSTIR.lfEPIPrimaryGuide[id].z','gReSTIR.lfEPIPrimaryGuide[id].w']
    for i,v in enumerate(values):extra+=f'        gNeighborDiagnostic[epiProbeBase + {16+i}u] = asuint({v});\n'
    text=once(text,marker,marker+extra)
    marker='gNeighborDiagnostic[p + 15u] = asuint(source.M);'
    extra='\n            LFCompatibilityHit sh = gCompatibilityHits[candidate.x];\n'
    for i,v in enumerate(['sh.positionW.x','sh.positionW.y','sh.positionW.z','sh.normalW.x','sh.normalW.y','sh.normalW.z']):
        extra+=f'            gNeighborDiagnostic[p + {16+i}u] = asuint({v});\n'
    extra+='            gNeighborDiagnostic[p + 22u] = coffeeProbeMaterial(candidate.x);\n'
    extra+='            gNeighborDiagnostic[p + 23u] = candidate.w;\n'
    text=once(text,marker,marker+extra)
    marker='gCandidates[pair].z = asuint(lfTarget(shifted.integrand, gFreshSources ? PathRISState::initialTargetChannel(destinationID) : reuseTargetChannel(destinationID)) * J);'
    text=once(text,marker,marker+'\n        gCandidates[pair].w = asuint(J); // PRIVATE: actual reverse-shift Jacobian')
    # Count-zero paths preserve their output and must still yield complete records.
    marker='        gOutput[id] = central;'
    extra='\n#if LF_CAPTURE_NEIGHBORS\n        if (epiProbeCapture) {\n'
    extra+='            gNeighborDiagnostic[epiProbeBase + 9u] = asuint(1.f);\n'
    for i,v in enumerate(['central.weight','central.integrand.r','central.integrand.g','central.integrand.b','central.M']):
        extra+=f'            gNeighborDiagnostic[epiProbeBase + {10+i}u] = asuint({v});\n'
    extra+='        }\n#endif\n'
    text=once(text,marker,marker+extra)
    return text


def instrument_tracer(source):
    marker='        lfTargetColor[id] = float4(accumulated + color / float(kSamplesPerPixel), 1.f);'
    replacement='''        // PRIVATE DIAGNOSTIC: only alpha changes; all renderer reads use xyz.
#if USE_RESTIRPT && LF_CACHE_POINT_PRIMARY_HITS
        HitInfo coffeePrimaryHit = HitInfo(restirpt.lfPointPrimaryHits[restirpt.lfPrimaryHitIndex(id)]);
        uint coffeeMaterialPlusOne = coffeePrimaryHit.isValid() && coffeePrimaryHit.getType() == HitType::Triangle ?
            gScene.getMaterialID(coffeePrimaryHit.getTriangleHit().instanceID) + 1u : 0u;
        lfTargetColor[id] = float4(accumulated + color / float(kSamplesPerPixel), float(coffeeMaterialPlusOne));
#else
        lfTargetColor[id] = float4(accumulated + color / float(kSamplesPerPixel), 1.f);
#endif'''
    return once(source,marker,replacement)


def config(rich):
    c=copy.deepcopy(b.read(PARENT/'ssa/quality/settings.json'))
    c.update(phase='quality',seeds=SEEDS,richProbe=rich)
    c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=REQUESTED,measureReuseSuccess=True)
    return c


def prepare():
    if (OUT/'manifest.json').exists():
        meta=b.read(OUT/'manifest.json')
        assert b.hashes(OUT/'runtime')==meta['runtimeHashes']
        assert b.sha(OUT/'worker.py')==meta['workerSHA256']
        return
    b.idle();OUT.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(OUT).free>10*2**30
    parent=b.read(PARENT/'manifest.json')
    assert b.hashes(PARENT/'runtime')==parent['runtimeHashes']
    shutil.copytree(PARENT/'runtime',OUT/'runtime',ignore=b.IGNORE)
    (OUT/'runtime'/REUSE).write_text(instrument_reuse((PARENT/'runtime'/REUSE).read_text()))
    (OUT/'runtime'/TRACER).write_text(instrument_tracer((PARENT/'runtime'/TRACER).read_text()))
    worker=(PARENT/'worker.py').read_text()
    worker=once(worker,"dict(name=mat.name,type=str(mat.type),emissive=mat.emissive,", "dict(index=index,name=mat.name,type=str(mat.type),emissive=mat.emissive,")
    worker=once(worker,"['.reservoirs.bin','.compat-target.f32','.compat-source.f32','.epi-guide.f32']",
        "['.reservoirs.bin'] + (['.compat-target.f32','.compat-source.f32','.epi-guide.f32'] if cfg.get('richProbe',False) else [])")
    (OUT/'worker.py').write_text(worker)
    b.write(OUT/'manifest.json',dict(camera=parent['camera'],seeds=SEEDS,parent=str(PARENT),
        parentRuntimeHashes=parent['runtimeHashes'],runtimeHashes=b.hashes(OUT/'runtime'),workerSHA256=b.sha(OUT/'worker.py'),
        settings='Exact saved CoffeeMaker SSA settings; diagnostics only; S gate ON/A gate OFF unchanged; no RNG changes',
        targetCount=N,hostRequestedSamples=REQUESTED,expectedHostStride=HOST_STRIDE,richStride=STRIDE,
        richSampledTargets=(N+STRIDE-1)//STRIDE,recordWords=RW,headerWords=HW,slotWords=SW,header=HEADER,donor=DONOR,
        fullMaterialMap='Primary-emission buffer alpha contains float(materialID+1);0=miss. RGB untouched. Map IDs to indexed material-audit.json.',
        limits='Host allows <=65536 requested scalar neighbour samples; rich168-word records reduce actual cohort to ~2244 targets. Full material map covers all11,059,200 physical targets.',
        noTiming=True,controllerSHA256=b.sha(__file__)))
    shutil.copy2(__file__,OUT/'capture.py')


def decode(path,meta):
    count=(N+STRIDE-1)//STRIDE;capacity=meta['sampleCount']*6
    assert meta['sampleStride']==HOST_STRIDE and count*RW<=capacity
    a=np.fromfile(path,dtype='<u4').reshape(3,capacity)[:,:count*RW].reshape(3,count,RW)
    assert np.all(a[:,:,0]==probe.MAGIC)
    assert np.all(a[:,:,1]==np.arange(count,dtype='u4')*STRIDE)
    def fields(data,spec):
        return {n:data[...,i].copy().view('<f4' if kind=='f4' else '<u4') for i,(n,kind) in enumerate(spec)}
    h=fields(a[:,:,:HW],HEADER);d=fields(a[:,:,HW:].reshape(3,count,6,SW),DONOR)
    for old,new in [('centralWeight','resultWeight'),('centralM','resultM'),('centralR','resultR'),('centralG','resultG'),('centralB','resultB')]:
        assert np.array_equal(h[old][1:],h[new][:-1]),('round-bank continuity',old)
    for prefix,f in [('target',h),('donor',d)]:
        flags=f['centralFlags'] if prefix=='target' else f['sourceFlags']
        f['pathLength']=(flags&255).astype('u4');f['rcVertexLength']=((flags>>8)&255).astype('u4')
    return h,d


def finish():
    saved=b.read(PARENT/'ssa/quality/samples.json')[:2]
    controls=b.read(OUT/'id-control/samples.json');rich=b.read(OUT/'rich/samples.json')
    assert len(saved)==len(controls)==len(rich)==2
    hs=[];ds=[];checks=[];fullmap=None
    for i,(s,c,r) in enumerate(zip(saved,controls,rich)):
        assert s['seed']==c['seed']==r['seed']==SEEDS[i]
        orig=b.rgb(PARENT/'ssa/quality'/s['image'])
        assert np.array_equal(orig.view('u4'),b.rgb(OUT/'id-control'/c['image']).view('u4'))
        assert np.array_equal(orig.view('u4'),b.rgb(OUT/'rich'/r['image']).view('u4'))
        h,d=decode(r['neighbors']['path'],r['neighbors'])
        ctrl=np.fromfile(c['neighbors']['path'],dtype='<u4').reshape(3,c['neighbors']['sampleCount'],6)
        targets=h['targetID'][0];assert np.all(targets%HOST_STRIDE==0)
        assert np.array_equal(ctrl[:,targets//HOST_STRIDE,:],d['sourceID'])
        emission=np.fromfile(r['neighbors']['path']+'.primary-emission.f32',dtype='<f4').reshape(N,4)
        mapping=emission[:,3];assert np.all(np.isfinite(mapping)) and np.all(mapping==np.round(mapping))
        mapping=mapping.astype('u1')
        mats=b.read(OUT/'rich/material-audit.json')
        assert mapping.max()<=len(mats)
        assert np.array_equal(np.where(mapping[targets]>0,mapping[targets].astype('u4')-1,0xffffffff),h['materialID'][0])
        valid=d['sourceID']!=0xffffffff
        assert np.array_equal(mapping[d['sourceID'][valid]].astype('u4')-1,d['materialID'][valid])
        if fullmap is None:fullmap=mapping
        else:assert np.array_equal(fullmap,mapping),'Point first-hit material map changed across seeds'
        checks.append(dict(seed=s['seed'],imageMatchesSavedBitwise=True,selectedIDsMatchBitwise=True,roundBankContinuity=True,materialMapMatchesSampledHits=True))
        hs.append(h);ds.append(d)
    np.save(OUT/'primary-material-plus-one.npy',fullmap.reshape(2560,1440,3))
    np.savez_compressed(OUT/'records.npz',**{'target_'+k:np.stack([h[k] for h in hs]) for k in hs[0]},
        **{'donor_'+k:np.stack([d[k] for d in ds]) for k in ds[0]})
    b.write(OUT/'validation.json',dict(passed=True,checks=checks,sampledTargets=len(hs[0]['targetID'][0]),
        fullMaterialMap=str(OUT/'primary-material-plus-one.npy'),materials=b.read(OUT/'rich/material-audit.json')))
    b.status('CoffeeMaker transport/material diagnostic complete',checks=checks)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--prepare',action='store_true');ap.add_argument('--check-shader',action='store_true');ap.add_argument('--analyze',action='store_true');a=ap.parse_args();b.OUT=OUT
    if a.check_shader:
        instrument_reuse((PARENT/'runtime'/REUSE).read_text());instrument_tracer((PARENT/'runtime'/TRACER).read_text());print('All exact shader edit anchors checked; no files changed, no renderer launched.');return
    if a.analyze:finish();return
    if not(a.run or a.prepare):ap.error('Explicit --prepare or --run required')
    prepare()
    if not a.run:return
    b.launch('id-control',config(False),runtime=PARENT/'runtime')
    b.launch('rich',config(True),runtime=OUT/'runtime')
    finish()


if __name__=='__main__':main()
