"""Explicit, untimed native EPIDirect geometry/transport capture. Private runtimes only."""
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT = next(p/'Falcor' for p in Path(__file__).resolve().parents if (p/'Falcor/tests/light_field').is_dir())
sys.path.insert(0,str(ROOT/'tests/light_field'))
import benchmark_lf_baseline_ablation as b
import epi_transport_probe as probe

OUT = ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
PARENT = ROOT/'build/lf-diffuse-gate-coverage/20261028-t1-r3-k6'
PROFILE = ROOT/'build/lf-baseline-ablation/20261021-continuous/profiles/full.json'
REL = 'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
STRIDE = 4883
HW, SW, RW = 24, 24, 168
N = 1440*2560*3
HEADER = probe.HEADER + [(n,'f4') for n in ['px','py','pz','nx','ny','nz','view','shear']]
DONOR = probe.DONOR + [(n,'f4') for n in ['px','py','pz','nx','ny','nz','view','reverseJacobian']]
b.OUT=OUT
b.ROOT=ROOT


def once(s,a,z):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,z)


def instrument(s):
    # Rich transport is the same post-shift/pre-merge hook as the quilt audit.
    old=probe.RECORD_WORDS
    probe.RECORD_WORDS=RW
    try:s=probe.instrument(s,stride=STRIDE)
    finally:probe.RECORD_WORDS=old
    s=s.replace('16u + 16u * slot','24u + 24u * slot')
    s=once(s,'#if LF_SINGLEVIEW_GEOMETRY || LF_EPI_GEOMETRY_GATE',
           '#if 0 // PRIVATE: allocate initial-hit geometry, NEVER apply a gate')
    marker='gNeighborDiagnostic[epiProbeBase + 8u] = central.pathFlags.flags;'
    extra='\n        LFCompatibilityHit th = gCompatibilityHits[id];\n'
    for i,v in enumerate(['th.positionW.x','th.positionW.y','th.positionW.z',
                          'th.normalW.x','th.normalW.y','th.normalW.z',
                          'gReSTIR.lfEPIPrimaryGuide[id].z','gReSTIR.lfEPIPrimaryGuide[id].w']):
        extra+=f'        gNeighborDiagnostic[epiProbeBase + {16+i}u] = asuint({v});\n'
    s=once(s,marker,marker+extra)
    marker='gNeighborDiagnostic[p + 15u] = asuint(source.M);'
    extra='\n            LFCompatibilityHit sh = gCompatibilityHits[candidate.x];\n'
    for i,v in enumerate(['sh.positionW.x','sh.positionW.y','sh.positionW.z',
                          'sh.normalW.x','sh.normalW.y','sh.normalW.z',
                          'gReSTIR.lfEPIPrimaryGuide[candidate.x].z','asfloat(candidate.w)']):
        extra+=f'            gNeighborDiagnostic[p + {16+i}u] = asuint({v});\n'
    s=once(s,marker,marker+extra)
    marker='gCandidates[pair].z = asuint(lfTarget(shifted.integrand, gFreshSources ? PathRISState::initialTargetChannel(destinationID) : reuseTargetChannel(destinationID)) * J);'
    s=once(s,marker,marker+'\n        gCandidates[pair].w = asuint(J); // PRIVATE reverse full-shift Jacobian')
    # Empty neighborhoods bypass merge; still serialize their actual output.
    marker='if (count == 0) { gOutput[id] = central; return; }'
    extra='if (count == 0) {\n#if LF_CAPTURE_NEIGHBORS\n        if (epiProbeCapture) {\n'
    for i,v in enumerate(['central.weight','central.integrand.r','central.integrand.g',
                          'central.integrand.b','central.M']):
        extra+=f'            gNeighborDiagnostic[epiProbeBase + {10+i}u] = asuint({v});\n'
    extra+='        }\n#endif\n        gOutput[id] = central; return; }'
    return once(s,marker,extra)


def prepare():
    if (OUT/'manifest.json').exists():return
    b.idle()
    assert shutil.disk_usage(ROOT).free > 10*2**30
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ['runtime','probe-runtime']:
        shutil.copytree(PARENT/'runtime',OUT/name,ignore=b.IGNORE)
    original=(OUT/'runtime'/REL).read_text()
    # ID-only control uses the same target cohort, with unchanged rendering.
    control=original.replace('id % gNeighborDiagnosticStride == 0u',f'id % {STRIDE}u == 0u')
    control=control.replace('uint sample = id / gNeighborDiagnosticStride;',f'uint sample = id / {STRIDE}u;')
    assert control!=original
    (OUT/'runtime'/REL).write_text(control)
    (OUT/'probe-runtime'/REL).write_text(instrument(original))
    shutil.copy2(PROFILE,OUT/'calibration.json')
    shutil.copy2(PARENT/'cornell_box.pyscene',OUT/'cornell_box.pyscene')
    worker=(PARENT/'worker.py').read_text()
    # Generic host sidecars decode the uint buffer as ordinary selected IDs.
    # That interpretation is invalid for the custom records: discard them.
    worker=once(worker,"['.reservoirs.bin','.primary-emission.f32']",
                "['.reservoirs.bin','.primary-emission.f32','.compat-target.f32','.compat-source.f32','.epi-guide.f32']")
    (OUT/'worker.py').write_text(worker)
    c=copy.deepcopy(b.read(PARENT/'configs.json')['69p696mm/cells-off'])
    c.update(scene=str(OUT/'cornell_box.pyscene'),seeds=b.SEEDS,phase='quality')
    lf=c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'),neighborDiagnosticSamples=65300,
              measureReuseSuccess=True,epiGeometryGate=False)
    assert c['options']['samplesPerPixel']==1 and lf['rounds']==3 and lf['epiNeighbors']==6
    assert lf['epiDirectCellEnumeration'] and not lf['epiDirectEnumeration']
    b.write(OUT/'config.json',c)
    profile=b.read(OUT/'calibration.json')
    assert profile['camera']['viewSpacing']==.018409167
    b.write(OUT/'manifest.json',dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
        camera=b.read(PARENT/'manifest.json')['camera'],seeds=b.SEEDS,
        settings='Falcor 9; fully diffuse Cornell + emission-only light; native 1440x2560 Continuous Point; '
                 '18.409167 mm/view, 1215.005022 mm continuous total span; 1 tree, 3 rounds, 6 neighbors; '
                 'Hybrid; repurposing OFF; temporal OFF; primary emission separate, DI reused; '
                 'optimized EPIDirect uniform, V=4 views, Rx=8 pixels, Ry=1 row; actual gate OFF.',
        geometryCapture='Probe sets epiGeometryGate=true ONLY to allocate/store initial-hit geometry; private shader removes rejection. Control has flag false. All images and sampled IDs must match bitwise.',
        diagnostics='GPU primary-hit world positions/shading normals, continuous views and target disparity; full forward and reverse shift Jacobians, stored reconnection factor, transport/MIS/source states for all 3 rounds.',
        sampling=dict(targetCount=N,stride=STRIDE,sampledTargets=(N+STRIDE-1)//STRIDE,
                      headerWords=HW,slotWords=SW,recordWords=RW,header=HEADER,donor=DONOR),
        referenceAnalysis=str(ROOT.parent/'output/quilt-angular-geometry-jacobian/analyze.py'),
        shaderHashes={n:b.sha(OUT/n/REL) for n in ['runtime','probe-runtime']},
        calibrationSHA256=b.sha(OUT/'calibration.json'),sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),
        parentPluginSHA256=b.sha(PARENT/'runtime/plugins/PathTracer.dll'),
        productionPluginSHA256=b.sha(b.DEPLOY/'plugins/PathTracer.dll'),
        noPT=True,noTimingBenchmark=True))
    if Path(__file__).resolve()!=OUT/'capture.py':shutil.copy2(__file__,OUT/'capture.py')


def decode(path,meta):
    count=(N+STRIDE-1)//STRIDE
    capacity=meta['sampleCount']*6
    assert count*RW<=capacity and meta['rounds']==3 and meta['targetCount']==N
    raw=np.fromfile(path,dtype='<u4').reshape(3,capacity)
    data=raw[:,:count*RW].reshape(3,count,RW)
    assert np.all(data[:,:,0]==probe.MAGIC)
    assert np.all(data[:,:,1]==np.arange(count,dtype='u4')*STRIDE)
    def fields(a,spec):
        return {n:a[...,i].copy().view('<f4' if k=='f4' else '<u4') for i,(n,k) in enumerate(spec)}
    h=fields(data[:,:,:HW],HEADER)
    d=fields(data[:,:,HW:].reshape(3,count,6,SW),DONOR)
    for a,z in [('centralWeight','resultWeight'),('centralM','resultM'),('centralR','resultR'),('centralG','resultG'),('centralB','resultB')]:
        assert np.array_equal(h[a][1:],h[z][:-1]),('bank continuity',a)
    return h,d


def main():
    prepare()
    c=b.read(OUT/'config.json')
    plain=copy.deepcopy(c);plain['seeds']=[b.SEEDS[0]]
    plain['options']['lightFieldOptions']['neighborDiagnosticSamples']=0
    plain['options']['lightFieldOptions']['measureReuseSuccess']=False
    plainfolder=b.launch('plain-control',plain,runtime=PARENT/'runtime')
    control=b.launch('id-control',c)
    pc=copy.deepcopy(c);pc['options']['lightFieldOptions']['epiGeometryGate']=True
    recorded=b.launch('probes',pc,runtime=OUT/'probe-runtime')
    ordinary=b.read(plainfolder/'samples.json')[0]
    controls=b.read(control/'samples.json');samples=b.read(recorded/'samples.json')
    assert np.array_equal(b.rgb(plainfolder/ordinary['image']).view('u4'),b.rgb(control/controls[0]['image']).view('u4'))
    checks=[];allh=[];alld=[]
    for i,(a,z) in enumerate(zip(controls,samples)):
        assert a['seed']==z['seed']
        assert np.array_equal(b.rgb(control/a['image']).view('u4'),b.rgb(recorded/z['image']).view('u4')),('image',i)
        h,d=decode(recorded/f'neighbors-{i:02d}.u32',z['neighbors'])
        ids=np.fromfile(control/f'neighbors-{i:02d}.u32',dtype='<u4').reshape(3,a['neighbors']['sampleCount'],6)[:,:h['targetID'].shape[1]]
        assert np.array_equal(ids,d['sourceID']),('selected IDs',i)
        checks.append(dict(seed=a['seed'],imageBitwise=True,selectedIDsBitwise=True,roundBankContinuity=True))
        allh.append(h);alld.append(d)
    np.savez_compressed(OUT/'records.npz',**{'target_'+k:np.stack([h[k] for h in allh]) for k in allh[0]},
                        **{'donor_'+k:np.stack([d[k] for d in alld]) for k in alld[0]})
    b.write(OUT/'validation.json',dict(passed=True,plainControlBitwise=True,checks=checks))
    m=b.read(OUT/'manifest.json');m.update(status='captured',completedUTC=datetime.now(timezone.utc).isoformat())
    assert b.sha(b.DEPLOY/'plugins/PathTracer.dll')==m['productionPluginSHA256']
    b.write(OUT/'manifest.json',m)
    b.status('Complete: eight-seed capture, images and selected IDs bitwise validated')


if __name__=='__main__':main()
