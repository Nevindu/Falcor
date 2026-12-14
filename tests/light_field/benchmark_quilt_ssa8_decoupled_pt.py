"""Non-temporal one-tree SSA-8 with decoupled shading versus matched-time PT.

Reuse the validated qualitative runtime, archived PT captures and reference.
No production/runtime edits; all new captures and timings have separate paths.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb

ROOT = base.ROOT
BASE = ROOT/'build/lf-quilt-lambertian-support/20261028'
OLD = BASE/'ssa8-matched-pt'
COUPLED = BASE/'ssa-support/quality/SSA-8'
QUAL = ROOT/'build/lf-quilt-qualitative/20261029-ssa8-decoupled'
RUNTIME = QUAL/'runtime'
OUT = ROOT/'build/lf-quilt-lambertian-support/20261029/ssa8-decoupled-matched-pt'
SEEDS = [27182819+104729*i for i in range(16)]
ANALYZER = Path(__file__).with_name('analyze_quilt_ssa8_decoupled_pt.py')


def prepare():
    if (OUT/'manifest.json').exists(): return read(OUT/'manifest.json')
    assert not OUT.exists(), 'Incomplete preparation retained.'
    assert shutil.disk_usage(ROOT).free > 12*2**30
    q = read(QUAL/'manifest.json')
    for name, digest in q['hashes'].items(): assert sha(RUNTIME/name) == digest
    assert sha(QUAL/'cornell_box.pyscene') == sha(OLD/'cornell_box.pyscene')
    assert sha(QUAL/'calibration.json') == sha(OLD/'calibration.json')
    OUT.mkdir(parents=True)
    for name in ['cornell_box.pyscene','calibration.json','worker.py']:
        shutil.copy2(OLD/name, OUT/name)
    plan = dict(scene='Fully Lambertian Cornell, emission-only light [85,60,20]',
        dimensions=[4092,4092], views=66, spacingMeters=.018409167, schedule='SSA',
        spatialRadius=10, angularOtherViewSupport=8, neighborsPerRound=6, rounds=3,
        trees=1, filter='Point', shift='Hybrid', temporal=False, accumulation=False,
        decoupledShading=True, primaryEmissionSeparated=True, seeds=SEEDS,
        runtimePolicy='Reuse the verified isolated qualitative runtime; verify hashes before and after workers.',
        validation='Strict reduced-resolution transport; native first-seed coupled SSA and PT26/PT27 bitwise parity against archives; fixed scene/camera/material audit. Full seedwise reservoir-target conservation checked in analysis.',
        timing='2 s preconditioning, 24 warmup, 16 fenced complete frames per process; three rotated repetitions of decoupled SSA, coupled SSA, PT n and PT n+1 before and after quality. No captures, profiling or statistics readback during timing.',
        matching='Largest currently measured integer PT SPP under SSA-decoupled frame budget, adjacent SPP above. Choose SPP from timing only; require process-median CV and pre/post SSA drift <=5%. Bounded five bracket adjustments per phase; retain attempts.',
        quality='16 paired seeds, primary emission removed with the existing fixed emitter mask. Primary metric linear RGB MSE; Rec709 luminance secondary. Reservoir Y601 diagnostic. One joint Bonferroni family of four paired t(15) contrasts: on vs matched PT and on vs coupled, for RGB and Rec709. Upper PT and reference halves are sensitivity controls.',
        reuse='Reuse the already-rendered first decoupled seed, all 16 coupled SSA seeds, all saved PT26/PT27 seeds when applicable, and original 16384-spp independent reference halves; verify hashes. Render only missing decoupled seeds or newly required PT SPP.',
        reference='Reuse 16384 spp. Preserve the original primary RGB reference-noise gate: estimated noise RMSE <=5% of method RMSE. If needed, extend independent halves once to 32768 spp, retaining all old batches. No headline noise subtraction. Report luminance reference-noise fraction and half-reference sensitivity separately.',
        storage='Retain new quality HDRs and metadata; do not copy existing reference or PT captures. About 2.1 GiB for fifteen new SSA images, plus any newly required PT/reference data.')
    write(OUT/'plan.json', plan)
    m = dict(createdUTC=datetime.now(timezone.utc).isoformat(), runtime=str(RUNTIME),
        runtimeHashes=runtime_hashes(RUNTIME), qualitativeManifestSHA256=sha(QUAL/'manifest.json'),
        oldBenchmarkManifestSHA256=sha(OLD/'manifest.json'),
        inputs={name:sha(OUT/name) for name in ['cornell_box.pyscene','calibration.json','worker.py','plan.json']},
        controllerSHA256=sha(Path(__file__)))
    write(OUT/'manifest.json',m)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    shutil.copy2(OLD/'reference-level.json',OUT/'reference-level.json')
    return m


class Experiment:
    def __init__(self,m): self.out=OUT; self.manifest=m
    def check_runtime(self):
        assert runtime_hashes(RUNTIME) == self.manifest['runtimeHashes'], 'Runtime changed during benchmark'
        for name,digest in self.manifest['inputs'].items(): assert sha(OUT/name)==digest
    def progress(self,message):
        print(message,flush=True)
        write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))
    def cfg(self,arm,phase,spp=1,seeds=None,small=False):
        c=copy.deepcopy(read(QUAL/'settings.json'))
        c.pop('seed',None)
        c.update(method='pt' if arm=='pt' else 'reuse',arm=arm,phase=phase,
            scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092],
            seeds=SEEDS if seeds is None else seeds,warmup=24,measured=16)
        o=c['options'];o.update(samplesPerPixel=spp,fixedSeed=900000,useReSTIRPT=arm!='pt')
        o['reSTIRPathTracingOptions'].update(useDecoupledShading=arm=='decoupled',useTemporalResampling=False)
        o['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),
            validateTransport=phase=='validation' and arm!='pt',neighborDiagnosticSamples=0,measureReuseSuccess=False)
        if arm=='pt':o['lightFieldOptions'].update(neighbors='None',rounds=1,quiltViewCount=0,quiltPureEPI=False)
        else:assert spp==1
        return c
    def launch(self,label,cfg):
        base.DEPLOY=RUNTIME
        return base.Campaign.launch(self,label,cfg)
    def measure(self,label,arm,spp=1,repeats=1):
        runs=[]
        for i in range(repeats):
            f=self.launch(f'{label}/{i}',self.cfg(arm,'timing',spp,[]))
            runs.append(read(f/'timing.json')['samplesMs'])
        return base.summarize(runs)
    def rotation(self,label,spp):
        arms=[('decoupled',1),('coupled',1),('pt',spp),('next',spp+1)]
        runs={a:[] for a,_ in arms}
        for repeat in range(3):
            for arm,n in arms[repeat:]+arms[:repeat]:
                f=self.launch(f'{label}/{arm}/{repeat}',self.cfg('pt' if arm=='next' else arm,'timing',n,[]))
                runs[arm].append(read(f/'timing.json')['samplesMs'])
        result={arm:base.summarize(v) for arm,v in runs.items()}
        assert all(v['processMedianCV']<=.05 for v in result.values()), ('Unstable timing',label,result)
        return result


def validate(e):
    if (OUT/'validation.json').exists():return
    checks=[]
    for arm in ['decoupled','coupled']:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',seeds=[713,714],small=True))
        for row in read(f/'samples.json'):
            s=row['statistics']
            assert all(s[k]==0 for k in base.FAILURES) and s['reuseInverseTests']>0
            assert s['temporalDomains']==0 and s['reuseCandidateSlots']==6
        checks.append(dict(arm=arm,strictTransportPassed=True))
    for arm,n,old in [('coupled',1,COUPLED),('pt',26,OLD/'quality/PT-26'),('pt',27,OLD/'quality/PT-27')]:
        f=e.launch(f'parity/{arm}-{n}',e.cfg(arm,'quality',n,SEEDS[:1]))
        before=old/read(old/'samples.json')[0]['image']
        after=f/read(f/'samples.json')[0]['image']
        assert np.array_equal(rgb(before),rgb(after)), ('Native archived HDR parity failed',arm,n)
        checks.append(dict(arm=arm,spp=n,nativeFirstSeedBitwiseHDRParity=True,archived=str(before),fresh=str(after)))
    assert read(OUT/'native-device-camera.json') == read(OLD/'native-device-camera.json')
    write(OUT/'validation.json',dict(passed=True,checks=checks,unchangedTransportTolerances=True))


def fit(e):
    if (OUT/'pre-calibration.json').exists():return read(OUT/'pre-calibration.json')
    target=e.measure('timing/pilot-decoupled','decoupled',repeats=3)
    trials={}
    def pt(n):
        if n not in trials:
            trials[n]=e.measure(f'timing/pilot-pt-{n}','pt',n)
            write(OUT/'pilot.json',dict(decoupled=target,pt=trials))
        return trials[n]['medianMs']
    n=26
    for _ in range(128):
        if pt(n)>target['medianMs']:n-=1
        elif pt(n+1)<=target['medianMs']:n+=1
        else:break
        assert 1<=n<128
    attempts=[]
    for attempt in range(5):
        timing=e.rotation(f'timing/pre-{attempt}',n)
        attempts.append(dict(spp=n,timing=timing))
        write(OUT/'pre-attempts.json',attempts)
        if timing['pt']['medianMs']<=timing['decoupled']['medianMs']<timing['next']['medianMs']:break
        n+=-1 if timing['pt']['medianMs']>timing['decoupled']['medianMs'] else 1
        assert 1<=n<128
    else:raise RuntimeError('Timing bracket did not stabilize')
    result=dict(spp=n,timing=timing,attempts=attempts)
    write(OUT/'pre-calibration.json',result)
    e.progress(f'Pre-quality bracket: PT {n}/{n+1} spp; SSA decoupled {timing["decoupled"]["medianMs"]:.3f} ms')
    return result


def records(folder):
    return [dict(path=str(folder/r['image']),sha256=sha(folder/r['image']),seed=r['seed']) for r in read(folder/'samples.json')]


def quality(e,pre):
    if (OUT/'matching.json').exists():return read(OUT/'matching.json')
    if not (OUT/'quality-sources.json').exists():
        f=e.launch('quality/decoupled-seeds-1-15',e.cfg('decoupled','quality',seeds=SEEDS[1:]))
        q=read(QUAL/'capture.json');assert q['seed']==SEEDS[0]
        first=QUAL/q['image']
        sources=dict(decoupled=[dict(path=str(first),sha256=sha(first),seed=q['seed'])]+records(f),coupled=records(COUPLED))
        old=read(OLD/'analysis/scores.json')
        assert sources['coupled']==old['arms']['reuse']['inputs']
        for n in [26,27]:
            saved=records(OLD/f'quality/PT-{n}')
            assert saved==old['arms']['pt' if n==26 else 'next']['inputs']
            sources[f'PT-{n}']=saved
        write(OUT/'quality-sources.json',sources)
    sources=read(OUT/'quality-sources.json')
    n=pre['spp'];attempts=[]
    for attempt in range(5):
        for spp in [n,n+1]:
            key=f'PT-{spp}'
            if key not in sources:
                f=e.launch('quality/'+key,e.cfg('pt','quality',spp))
                sources[key]=records(f);write(OUT/'quality-sources.json',sources)
        timing=e.rotation(f'timing/post-{attempt}',n)
        drift=abs(timing['decoupled']['medianMs']/pre['timing']['decoupled']['medianMs']-1)
        attempts.append(dict(spp=n,timing=timing,drift=drift));write(OUT/'post-attempts.json',attempts)
        assert drift<=.05, ('Decoupled timing drift',drift)
        if timing['pt']['medianMs']<=timing['decoupled']['medianMs']<timing['next']['medianMs']:break
        n+=-1 if timing['pt']['medianMs']>timing['decoupled']['medianMs'] else 1
        assert 1<=n<128
    else:raise RuntimeError('Post-quality bracket did not stabilize')
    result=dict(spp=n,nextSpp=n+1,timing=timing,attempts=attempts,SSAFrameDriftFraction=drift,
        utilizationPercent=100*timing['pt']['medianMs']/timing['decoupled']['medianMs'],
        unusedMs=timing['decoupled']['medianMs']-timing['pt']['medianMs'],
        qualityKeys=dict(decoupled='decoupled',coupled='coupled',pt=f'PT-{n}',next=f'PT-{n+1}'))
    write(OUT/'matching.json',result)
    e.progress(f'Final timing bracket: PT {n}/{n+1} spp; SSA decoupled {timing["decoupled"]["medianMs"]:.3f} ms')
    return result


def analyze(e):
    for refinement in range(2):
        subprocess.run([sys.executable,str(ANALYZER),'--phase','score'],cwd=ROOT,check=True)
        if read(OUT/'analysis/scores.json')['referenceNoisePassed']:break
        level=read(OUT/'reference-level.json')
        assert level['spp']==16384, 'Primary reference-noise gate still fails at 32768 spp'
        e.progress('Extending reference to 32768 spp to retain the original RGB reference-noise gate')
        for h in range(2):
            for b in range(8,16):
                seeds=[1000000000+100000000*h+10000000*b+104729*i for i in range(16)]
                f=e.launch(f'reference/half{h}/batch{b}',e.cfg('pt','reference',64,seeds))
                level['halves'][h].append(str(f))
        level['spp']=32768;write(OUT/'reference-level.json',level)
    else:raise RuntimeError('Reference gate failed')
    subprocess.run([sys.executable,str(ANALYZER),'--phase','report'],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['prepare','validate','timing','run'],default='run')
    args=parser.parse_args();e=Experiment(prepare())
    if args.phase=='prepare':return
    validate(e)
    if args.phase=='validate':return
    pre=fit(e)
    if args.phase=='timing':return
    quality(e,pre);analyze(e);e.check_runtime()
    write(OUT/'completion.json',dict(complete=True,timeUTC=datetime.now(timezone.utc).isoformat(),
        report=str(OUT/'analysis/report.html'),controllerSHA256=sha(Path(__file__)),analyzerSHA256=sha(ANALYZER)))
    e.progress('SSA-8 decoupled matched-time PT benchmark complete')


if __name__=='__main__':main()
