"""Glossy Cornell SSA8 versus integer-SPP time-matched PT."""
import argparse,copy,shutil,sys,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_pure_epi import runtime_hashes
from prepare_quilt_count_decoupled import SEEDS
from single_view_equal_time import read,write,sha,rgb
ROOT=base.ROOT
PRIOR=ROOT/'build/lf-quilt-glossy/20261029-r020-reference'
OUT=PRIOR.parent/'20261029-r020-ssa8-matched-pt';A=OUT/'analysis';RUNTIME=PRIOR/'runtime'
LAMBERT=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled'
ANALYZER=Path(__file__).with_name('analyze_quilt_glossy_ssa.py')

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists() and shutil.disk_usage(ROOT).free>8*2**30
    expected=read(PRIOR/'manifest.json')['runtimeHashes'];assert runtime_hashes(RUNTIME)==expected
    OUT.mkdir(parents=True);A.mkdir()
    for n in ['worker.py','cornell_box.pyscene','calibration.json','native-device-camera.json']:shutil.copy2(PRIOR/n,OUT/n)
    for n in ['pairs.npz','pairs.json']:shutil.copy2(LAMBERT/'analysis'/n,A/n)
    plan=dict(scene='Glossy Cornell; all non-light surfaces StandardMaterial GGX+Disney diffuse, roughness0.20, metallic0, IOR1.5; emission-only light',
        dimensions=[4092,4092],views=66,spacingMeters=.018409167,schedule='SSA',angularOtherViewSupport=8,
        neighborsEveryRound=6,spatialRadius=10,trees=1,rounds=3,decoupledShading=True,temporal=False,denoising=False,accumulation=False,
        primaryEmissionSeparated=True,bounces=6,shift='Hybrid',qualitySeeds=SEEDS,
        validation='Strict reduced transport with unchanged tolerances, coupled/decoupled target-luminance conservation; native PT64 parity with existing glossy smoke. No new production/runtime edits.',
        reference='Reuse original glossy4096-spp capture as half0; render independent4096-spp half1. Audit disjoint seeds. Pilot RGB reference-noise/RMSE threshold4.5%; refine to16k/32k if needed. Final primary gate5%. No reference-noise subtraction.',
        matching='Timing-only pilot budget and PT search, then three rotated processes for SSA/PT n/PT n+1 before and after quality. Largest integer under budget, adjacent higher integer sensitivity. At most5 bracket corrections, CV and drift<=5%.',
        timing='2s preconditioning,24warmup,16fenced complete frames/process. No captures/profiling/statistics readback.',
        metrics='Full-quilt per-frame linear RGB MSE primary, Rec709 secondary.16 paired seeds, three pairwise comparisons times two metrics in one Bonferroni family of6, t(15). Reference-half sensitivity; time*MSE.',
        retention='Preserve existing glossy preview and diffuse benchmarks. Retain first HDR per method and all metrics/compact samples; new scratch quality HDRs deleted only after scoring. New reference batches retained.')
    write(OUT/'plan.json',plan)
    refmeta=read(PRIOR/'reference/reference.json');ref=PRIOR/'reference'/refmeta['image']
    m=dict(runtimeHashes=expected,inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']},
        originalReference=dict(path=str(ref),sha256=sha(ref),spp=4096),parentManifestSHA256=sha(PRIOR/'manifest.json'))
    write(OUT/'manifest.json',m);return m

class Experiment:
    def __init__(self):self.out=OUT;self.manifest=prepare()
    def progress(self,msg):print(msg,flush=True);write(OUT/'progress.json',dict(message=msg,timeUTC=datetime.now(timezone.utc).isoformat()))
    def check_runtime(self):
        assert runtime_hashes(RUNTIME)==self.manifest['runtimeHashes']
        for n,h in self.manifest['inputs'].items():assert sha(OUT/n)==h
    def cfg(self,arm,phase,spp=1,seeds=None,small=False,decoupled=True):
        c=copy.deepcopy(read(LAMBERT/'timing/SSA/0/settings.json'));pt=arm!='SSA'
        c.update(arm=arm,method='pt' if pt else 'reuse',phase=phase,seeds=SEEDS if seeds is None else seeds,
            scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092]);c.pop('schedule',None)
        o=c['options'];o.update(samplesPerPixel=spp,fixedSeed=900000,useReSTIRPT=not pt)
        o['reSTIRPathTracingOptions'].update(useDecoupledShading=decoupled and not pt,useTemporalResampling=False)
        lf=o['lightFieldOptions'];lf.update(calibrationProfile=str(OUT/'calibration.json'),validateTransport=phase=='validation' and not pt)
        if pt:lf.update(neighbors='None',rounds=1,quiltViewCount=0)
        else:assert spp==1 and lf['quiltViewCount']==5 and lf['rounds']==3
        return c
    def launch(self,label,cfg):base.DEPLOY=RUNTIME;return base.Campaign.launch(self,label,cfg)
    def measure(self,label,arm,n):
        f=self.launch(label,self.cfg(arm,'timing',n,[]));return base.summarize([read(f/'timing.json')['samplesMs']])
    def rotation(self,label,n):
        arms=[('SSA',1),('pt',n),('next',n+1)];runs={k:[] for k,_ in arms}
        for r in range(3):
            for key,spp in arms[r:]+arms[:r]:
                f=self.launch(f'{label}/{key}/{r}',self.cfg('SSA' if key=='SSA' else f'PT-{spp}','timing',spp,[]));runs[key].append(read(f/'timing.json')['samplesMs'])
        result={k:base.summarize(v) for k,v in runs.items()}
        assert all(v['processMedianCV']<=.05 for v in result.values()),('Timing unstable',result)
        return result

def validate(e):
    if (OUT/'validation.json').exists():return
    f=e.launch('validation/SSA',e.cfg('SSA','validation',seeds=[713,714],small=True))
    failures=[]
    for row in read(f/'samples.json'):
        s=row['statistics'];failures.append({k:s[k] for k in base.FAILURES if s[k]})
        assert s['reuseInverseTests']>0 and s['temporalDomains']==0 and s['reuseCandidateSlots']==6
    write(OUT/'transport-check.json',dict(passed=not any(failures),failures=failures))
    # Preserve failing checks: benchmark the current implementation provisionally,
    # without changing the transport code or relaxing its acceptance tolerances.
    g=e.launch('diagnosis/coupled',e.cfg('SSA','validation',seeds=[713,714],small=True,decoupled=False))
    scalar=[]
    for x,y in zip(read(f/'samples.json'),read(g/'samples.json')):
        on=rgb(f/x['image']).astype('f8')@[.299,.587,.114];off=rgb(g/y['image']).astype('f8')@[.299,.587,.114]
        scalar.append(dict(passed=bool(np.allclose(on,off,rtol=5e-5,atol=2e-5)),maxAbsoluteDifference=float(abs(on-off).max())))
    f=e.launch('parity/PT64',e.cfg('PT-64','quality',64,[310000007]));p=f/read(f/'samples.json')[0]['image']
    old=PRIOR/'smoke'/read(PRIOR/'smoke/samples.json')[0]['image'];assert np.array_equal(rgb(p),rgb(old))
    controls={name:[{k:r['statistics'][k] for k in ['identityTests','identityFailures','repeatedIdentityFailures','reuseInverseTests','reuseInverseFailures','reuseIdentityFailures']} for r in read(OUT/f'diagnosis/{name}/samples.json')] for name in ['no-reuse','cache-off','coupled']}
    write(OUT/'validation.json',dict(passed=not any(failures) and all(v['passed'] for v in scalar),
        status='provisional-current-implementation',strictTransport=not any(failures),transportFailures=failures,
        scalarConservation=scalar,nativePT64Parity=True,tolerancesUnchanged=True,controls=controls,
        limitation='Strict identity and inverse transport fail on glossy materials; initial identity failures also reproduce with reuse disabled. Measurements characterize this implementation but do not validate its estimator.'))

def analysis(*args):subprocess.run([sys.executable,str(ANALYZER),*args],cwd=ROOT,check=True)

def reference(e,refine=False):
    p=OUT/'reference-level.json'
    if not p.exists():
        f=e.launch('reference/half1/batch0',e.cfg('PT-64','reference',64,[2500000000+7919*i for i in range(64)]))
        write(p,dict(spp=8192,halves=[[str(PRIOR/'reference')],[str(f)]]))
    elif refine:
        level=read(p);count=len(level['halves'][0]);assert level['spp']<32768
        for h in range(2):
            for b in range(count,2*count):
                f=e.launch(f'reference/half{h}/batch{b}',e.cfg('PT-64','reference',64,[2000000000+500000000*h+1000000*b+7919*i for i in range(64)]))
                level['halves'][h].append(str(f))
        level['spp']*=2;write(p,level)
    analysis('--prepare')

def compact(e,arm,n,seeds,label):
    c=e.cfg(arm,'quality',n,seeds);c.update(compactQuality=True,analysisPython=sys.executable,analyzer=str(ANALYZER))
    e.launch(label,c)

def quality(e,n):
    reference(e)
    arms=[('SSA',1),(f'PT-{n}',n),(f'PT-{n+1}',n+1)]
    for arm,spp in arms:compact(e,arm,spp,SEEDS[:1],'pilot/'+arm)
    analysis('--pilot-gate',str(n))
    while not read(A/'pilot-gate.json')['passed']:
        e.progress('Refining glossy reference to satisfy pilot noise gate')
        reference(e,True);analysis('--rescore');analysis('--pilot-gate',str(n))
    for arm,spp in arms:
        if all((A/f'captures/{arm}/{s}.json').exists() for s in SEEDS):continue
        compact(e,arm,spp,SEEDS[1:],'quality/'+arm)

def run(e):
    validate(e)
    if not (OUT/'pre-calibration.json').exists():
        target=e.measure('timing/pilot-SSA','SSA',1);n=28;trials={}
        def pt(spp):
            if spp not in trials:
                trials[spp]=e.measure(f'timing/pilot-PT-{spp}',f'PT-{spp}',spp);write(OUT/'pilot-timings.json',dict(SSA=target,pt=trials))
            return trials[spp]['medianMs']
        for _ in range(12):
            t=pt(n)
            if t>target['medianMs']:n=max(1,min(n-1,int(n*target['medianMs']/t)))
            elif pt(n+1)<=target['medianMs']:n=max(n+1,int(n*target['medianMs']/t))
            else:break
            assert 1<=n<128
        else:raise RuntimeError('Pilot search failed')
        attempts=[]
        for i in range(5):
            t=e.rotation(f'timing/pre-{i}',n);attempts.append(dict(spp=n,timing=t));write(OUT/'pre-attempts.json',attempts)
            if t['pt']['medianMs']<=t['SSA']['medianMs']<t['next']['medianMs']:break
            n+=-1 if t['pt']['medianMs']>t['SSA']['medianMs'] else 1
        else:raise RuntimeError('Pre bracket unstable')
        write(OUT/'pre-calibration.json',dict(spp=n,timing=t))
    pre=read(OUT/'pre-calibration.json');n=pre['spp']
    if not (OUT/'matching.json').exists():
        attempts=[]
        for i in range(5):
            quality(e,n);t=e.rotation(f'timing/post-{i}',n);drift=abs(t['SSA']['medianMs']/pre['timing']['SSA']['medianMs']-1)
            attempts.append(dict(spp=n,timing=t,drift=drift));write(OUT/'post-attempts.json',attempts);assert drift<=.05
            if t['pt']['medianMs']<=t['SSA']['medianMs']<t['next']['medianMs']:break
            n+=-1 if t['pt']['medianMs']>t['SSA']['medianMs'] else 1
        else:raise RuntimeError('Post bracket unstable')
        write(OUT/'matching.json',dict(spp=n,nextSpp=n+1,timing=t,SSAFrameDriftFraction=drift,utilizationPercent=100*t['pt']['medianMs']/t['SSA']['medianMs'],unusedMs=t['SSA']['medianMs']-t['pt']['medianMs']))
    analysis('--report');e.check_runtime()
    for src in [Path(__file__),ANALYZER,Path(__file__).with_name('analyze_quilt_count_decoupled.py')]:shutil.copy2(src,OUT/src.name)
    from analyze_quilt_count_decoupled import safe_unlink
    for name in ['reference.npy','noise.npy']:
        if (A/'cache'/name).exists():safe_unlink(A/'cache'/name,A/'cache')
    discarded=[]
    for p in (A/'captures').glob('*/*.json'):
        record=read(p);src=Path(record['source']['path'])
        if record['seed']!=SEEDS[0] and src.resolve().is_relative_to((OUT/'quality').resolve()) and src.exists():
            assert sha(src)==record['source']['sha256'];discarded.append(record['source']);safe_unlink(src,OUT/'quality')
    write(OUT/'scratch-capture-cleanup.json',dict(files=discarded,bytes=sum(r['bytes'] for r in discarded),preservedExistingArtifacts=True))
    write(OUT/'completion.json',dict(complete=True,status='provisional-current-implementation',report=str(A/'report.html')));e.progress('Provisional glossy SSA matched-time PT benchmark complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','run'],default='run');args=p.parse_args();e=Experiment()
    if args.phase=='validate':validate(e)
    elif args.phase=='run':run(e)
