"""Private untimed branch/outcome and conditional-contribution probe; explicit renderer task."""
import argparse,copy,os,shutil
from pathlib import Path
import numpy as np
import benchmark_quilt_view_ablation as b
import epi_transport_probe as probe
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE

ROOT=b.ROOT;N=4092**2;STRIDE=6200;RW=136;HW=16;SW=20;COUNT=(N+STRIDE-1)//STRIDE
RUNS={'diffuse':Path('D:/Falcor9-Benchmarks/cornell-textured-diffuse-ssa8-matched-pt/20261108T215620145451Z'),
      'glossy':Path('D:/Falcor9-Benchmarks/cornell-textured-glossy-ssa8-matched-pt/20261108T224353371292Z')}
REUSE='shaders/ReSTIRPathTracing/LFReuse.cs.slang'
SLOT=probe.DONOR+[('reverseJ','f4'),('branch','u4'),('reserved18','u4'),('reserved19','u4')]
SEEDS=[27182819+104729*i for i in range(16)]

def once(s,a,b):assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def ids():
    k=np.arange(COUNT,dtype='u8');h=((k*1664525+1013904223)&0xffffffff);h^=h>>16
    return np.minimum(k*STRIDE+h%STRIDE,N-1).astype('u4')

def instrument(s):
    s=once(s,'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * LF_REUSE_SLOTS + i] = source;',
           'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;')
    old=probe.RECORD_WORDS;probe.RECORD_WORDS=RW
    try:s=probe.instrument(s,stride=STRIDE)
    finally:probe.RECORD_WORDS=old
    s=s.replace('16u + 16u * slot','16u + 20u * slot')
    s=once(s,f'    if (id % {STRIDE}u != 0u) return false;\n    uint sample = id / {STRIDE}u;',f'''    uint sample = id / {STRIDE}u;
    uint h = sample * 1664525u + 1013904223u; h ^= h >> 16u;
    uint selectedID = min(sample * {STRIDE}u + h % {STRIDE}u, gLF.targetCount() - 1u);
    if (id != selectedID) return false;''')
    marker='gCandidates[pair].z = asuint(lfTarget(shifted.integrand, gFreshSources ? PathRISState::initialTargetChannel(destinationID) : reuseTargetChannel(destinationID)) * J);'
    s=once(s,marker,marker+'\n        gCandidates[pair].w = asuint(J); // Private diagnostic only; unused by estimator.')
    marker='gNeighborDiagnostic[p + 15u] = asuint(source.M);'
    s=once(s,marker,marker+'''\n            gNeighborDiagnostic[p + 16u] = candidate.w;
            gNeighborDiagnostic[p + 17u] = source.pathFlags.rcVertexLength() == 255 ? 2u :
                (source.pathFlags.rcVertexLength() == source.pathFlags.pathLength() + 1 ? 1u : 0u);''')
    return s

class Experiment:
    def __init__(self,out):
        self.out=out;assert out.drive.upper()=='D:' and out.exists();parent=RUNS['glossy']
        if not (out/'manifest.json').exists():
            assert shutil.disk_usage(out).free>8*2**30
            original=read(parent/'manifest.json')['runtimeHashes'];assert runtime_hashes(parent/'runtime')==original
            assert read(RUNS['diffuse']/'manifest.json')['runtimeHashes']==original
            shutil.copytree(parent/'runtime',out/'runtime',ignore=IGNORE)
            shutil.copytree(parent/'scenes',out/'scenes');shutil.copy2(parent/'calibration.json',out/'calibration.json')
            p=out/'runtime'/REUSE;p.write_text(instrument(p.read_text()))
            shutil.copy2(parent/'worker.py',out/'worker.py');(out/'scratch').mkdir();(out/'analysis').mkdir()
            write(out/'plan.json',dict(sceneKinds=list(RUNS),sourceRuns=RUNS,seeds=SEEDS,dimensions=[4092,4092],schedule='SSA',rounds=3,trees=1,neighbors=6,support=8,radius=10,decoupled=True,temporal=False,
                probe='Fixed one hashed target per6200-ID stratum;2701 targets, all3 rounds,6 slots,forward and reverse. Not exhaustive population counts.',
                classification='0 regular rc<length+1;1 light rc=length+1;2 full replay rc=255. Separate active input,positive output,J-zero rejection,positive-J zero-radiance outcome,invalid neighbor.',
                variance='Reconstruct final decoupled contributions by own/regular/light/replay; seed covariance allocation Cov(category,total). This accounts for variance, not causal intervention.',
                parity='First full HDR bitwise against saved original; sampled final colors all16 seeds; round-bank continuity; no RNG changes',
                timing='Untimed diagnostics; elapsed diagnostic time is not performance evidence',reference='Reuse saved native references and original matched PT captures',provisional='Strict glossy transport failures remain; no transport/tolerance edits'))
            write(out/'manifest.json',dict(parentRuntimeHashes=original,runtimeHashes=runtime_hashes(out/'runtime'),workerSHA256=sha(out/'worker.py'),controllerSHA256=sha(Path(__file__)),header=probe.HEADER,slot=SLOT,targetCount=N,stride=STRIDE,recordWords=RW,records=COUNT))
            shutil.copy2(__file__,out/'capture.py')
        self.manifest=read(out/'manifest.json');b.DEPLOY=out/'runtime'
        os.environ.update(TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    def progress(self,s):print(s,flush=True);write(self.out/'progress.json',dict(message=s))
    def check_runtime(self):
        assert runtime_hashes(self.out/'runtime')==self.manifest['runtimeHashes']
        assert sha(self.out/'worker.py')==self.manifest['workerSHA256']
    def cfg(self,scene,seeds):
        c=copy.deepcopy(read(RUNS[scene]/'quality/SSA/settings.json'));c.update(phase='diagnostics',seeds=seeds,captureHDR=True)
        c['scene']=str(self.out/f'scenes/cornell_{scene}_textured.pyscene')
        c['options']['lightFieldOptions'].update(calibrationProfile=str(self.out/'calibration.json'),neighborDiagnosticSamples=65300,measureReuseSuccess=True,validateTransport=False,profileReuseStages=False)
        return c
    def launch(self,label,c):return b.Campaign.launch(self,label,c)

def fields(a,spec):return {n:a[...,i].copy().view('<f4' if t=='f4' else '<u4') for i,(n,t) in enumerate(spec)}
def decode(row):
    m=row['neighbors'];capacity=m['sampleCount']*6;assert COUNT*RW<=capacity
    arr=np.fromfile(m['path'],dtype='<u4').reshape(3,capacity)[:,:COUNT*RW].reshape(3,COUNT,RW)
    assert np.all(arr[:,:,0]==probe.MAGIC)
    assert np.all(arr[:,:,1]==ids())
    h=fields(arr[:,:,:HW],probe.HEADER);d=fields(arr[:,:,HW:].reshape(3,COUNT,6,SW),SLOT)
    for a,z in [('centralWeight','resultWeight'),('centralM','resultM'),('centralR','resultR'),('centralG','resultG'),('centralB','resultB')]:
        assert np.array_equal(h[a][1:],h[z][:-1]),('round bank',a)
    return h,d

def finish_scene(e,scene):
    prior=read(RUNS[scene]/'analysis/full-scores.json')['arms']['SSA']['perSeed'];headers=[];slots=[];checks=[]
    for label in ['smoke','rest']:
        f=e.out/scene/label
        for row in read(f/'samples.json'):
            p=next(x for x in prior if x['seed']==row['seed']);h,d=decode(row)
            old=rgb(p['source']['path']);q=old.reshape(-1,3)[ids()]
            if 'image' in row:assert np.array_equal(old,rgb(f/row['image'])),'Full HDR parity failed'
            # Match renderer float operation order only approximately in CPU double reconstruction.
            own=np.stack([h['centralR'],h['centralG'],h['centralB']],-1)*h['centralWeight'][...,None]*h['centralMIS'][...,None]
            fwd=np.stack([d['shiftedR'],d['shiftedG'],d['shiftedB']],-1)
            fwd*= (d['jacobian']*d['sourceWeight']*d['correction']*d['forwardMIS'])[...,None]
            reconstructed=(own+fwd.sum(-2))/7
            emitter=np.load(ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(-1)[ids()]
            err=np.abs(reconstructed[-1][~emitter]-q[~emitter]);assert np.allclose(reconstructed[-1][~emitter],q[~emitter],rtol=2e-5,atol=2e-6),err.max()
            checks.append(dict(seed=row['seed'],fullHDRBitwise=('image' in row),sampleMaxAbsError=float(err.max()),sampleParity=True,roundBankContinuity=True))
            headers.append(h);slots.append(d)
    np.savez_compressed(e.out/'analysis'/f'{scene}-records.npz',targetIDs=ids(),seeds=SEEDS,**{'h_'+k:np.stack([h[k] for h in headers]) for k in headers[0]},**{'d_'+k:np.stack([d[k] for d in slots]) for k in slots[0]})
    write(e.out/'analysis'/f'{scene}-parity.json',checks)

def run(e):
    for scene in RUNS:
        e.launch(f'{scene}/smoke',e.cfg(scene,SEEDS[:1]))
        row=read(e.out/scene/'smoke/samples.json')[0];decode(row)
        old=read(RUNS[scene]/'analysis/full-scores.json')['arms']['SSA']['perSeed'][0]
        assert np.array_equal(rgb(old['source']['path']),rgb(e.out/scene/'smoke'/row['image'])),'Instrumented smoke changed image'
        e.progress(scene+' smoke parity passed')
    for scene in RUNS:
        e.launch(f'{scene}/rest',e.cfg(scene,SEEDS[1:]));finish_scene(e,scene);e.progress(scene+' all16 diagnostic seeds verified')
    write(e.out/'capture-completion.json',dict(complete=True,scenes=list(RUNS),seeds=16,recordsPerSeed=COUNT,noProductionChanges=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();run(Experiment(args.out.resolve()))
