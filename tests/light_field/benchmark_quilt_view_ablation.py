"""Native quilt EPI disk view-window ablation. Resume completed, audited workers.

Run with the analysis Python (numpy, OpenEXR, matplotlib), not Falcor's Python.
The renderer is hashed before/after each worker; production files are not edited.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import statistics as st
import subprocess
import os
import time
import numpy as np
from single_view_equal_time import read, write, sha, rgb, exr, subset

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
WORKER = Path(__file__).with_name('render_quilt_view_ablation.py')
SEEDS = [27182819 + 104729 * i for i in range(8)]
ARMS = ['quilt8', 'quilt32', 'quilt66']
FAILURES = ['identityFailures', 'inverseFailures', 'repeatedIdentityFailures',
            'reuseInverseFailures', 'reuseIdentityFailures', 'rejectedDeltaConnectionFailures']


def provenance():
    paths = [DEPLOY / p for p in ('Mogwai.exe', 'Falcor.dll', 'plugins/PathTracer.dll', 'plugins/AccumulatePass.dll')]
    for folder, dest in [('Source/Modules/ReSTIRPathTracing', 'ReSTIRPathTracing'),
                         ('Source/RenderPasses/PathTracer', 'RenderPasses/PathTracer')]:
        for p in (ROOT / folder).glob('*'):
            if p.suffix in ('.cpp', '.h', '.slang'):
                paths.append(p)
            if p.suffix == '.slang':
                deployed = DEPLOY / 'shaders' / dest / p.name
                assert sha(p) == sha(deployed), f'Source/deployed mismatch: {p}'
                paths.append(deployed)
    for rel in ['Rendering/Materials/IsotropicGGX.slang', 'Rendering/Materials/BSDFs/SpecularMicrofacet.slang',
                'Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang']:
        p, q = ROOT / 'Source/Falcor' / rel, DEPLOY / 'shaders' / rel
        assert sha(p) == sha(q), p
        paths.extend([p, q])
    paths += [ROOT/'media/test_scenes/cornell_box.pyscene', ROOT/'data/light_field/looking_glass_go.json', WORKER]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def summarize(runs):
    medians = [st.median(x) for x in runs]
    return dict(medianMs=st.median(medians), p90Ms=float(np.percentile(sum(runs, []), 90)),
                processMediansMs=medians, processMedianCV=st.pstdev(medians)/st.mean(medians),
                samplesMs=runs)


class Campaign:
    def __init__(self, out):
        self.out = out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        if not (self.out/'manifest.json').exists():
            assert shutil.disk_usage(self.out).free > 7*2**30
            for name, src in [('cornell_box.pyscene', ROOT/'media/test_scenes/cornell_box.pyscene'),
                              ('calibration.json', ROOT/'data/light_field/looking_glass_go.json'),
                              ('worker.py', WORKER)]:
                shutil.copy2(src, self.out/name)
            write(self.out/'manifest.json', dict(status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(),
                  rendererHashes=provenance(), workerHash=sha(WORKER), dimensions=[4092,4092], tile=[372,682],
                  seeds=SEEDS, radius=10, views=[8,32,66], proposals=6, rounds=1,
                  temporal=False, shift='Hybrid', filter='Point', referenceInitialSPP=2048,
                  referenceNoiseGate=.05, referenceBatchSPP=1024,
                  timing='Synchronized whole-quilt frame latency; 2 s preconditioning, 24 warmup, 16 measured, three rotating repetitions. No captures, profiler, or statistics readback.',
                  metrics='Full RGB linear HDR. RMSE and relRMSE, denominator R + .01*mean(R). Eight paired seeds, plus per-view errors. No noise subtraction.',
                  runtime=str(DEPLOY), runtimePolicy='Existing runtime, checked against manifest before and after every worker.'))
        self.manifest = read(self.out/'manifest.json')
        assert self.manifest['workerHash'] == sha(WORKER) == sha(self.out/'worker.py')
        self.check_runtime()

    def progress(self, message):
        print(message, flush=True)
        write(self.out/'progress.json', dict(message=message, updatedUTC=datetime.now(timezone.utc).isoformat()))

    def check_runtime(self):
        assert provenance() == self.manifest['rendererHashes'], 'Renderer changed during benchmark'

    def cfg(self, arm, phase, spp=1, seeds=None, small=False):
        reuse = arm != 'pt'
        options = dict(samplesPerPixel=spp, fixedSeed=900000, tracePassMode='MinimalPayload',
            useReSTIRPT=reuse, useSER=False, maxSurfaceBounces=6, maxDiffuseBounces=6,
            maxSpecularBounces=6, maxTransmissionBounces=6, useRussianRoulette=True,
            emissiveSampler='Power', colorFormat='RGBA32F',
            reSTIRPathTracingOptions=dict(shiftMapping='Hybrid', sampleDI=True,
                useAreaReservoirs=False, useTemporalResampling=False),
            lightFieldOptions=dict(representation='Quilt', filter='Point',
                calibrationProfile=str(self.out/'calibration.json'), repurposing=False,
                neighbors='QuiltEPIDisk' if reuse else 'None', quiltViewCount=int(arm[5:]) if reuse else 0,
                spatialRadius=10., rounds=1, reuseSchedule='Direct', initialRISTarget='Luminance',
                separatePrimaryEmission=False, cachePointPrimaryHits=True,
                validateTransport=phase=='validation' and reuse,
                neighborDiagnosticSamples=4096 if phase=='diagnostics' else 0,
                measureReuseSuccess=phase=='diagnostics', profileReuseStages=False))
        return dict(method='reuse' if reuse else 'pt', arm=arm, phase=phase, options=options,
                    scene=str(self.out/'cornell_box.pyscene'), dimensions=[352,192] if small else [4092,4092],
                    seeds=SEEDS if seeds is None else seeds, warmup=24, measured=16)

    def launch(self, label, cfg):
        folder = self.out/label
        if not (folder/'completion.json').exists():
            assert not folder.exists(), f'Incomplete worker retained: {folder}'
            assert shutil.disk_usage(self.out).free > 2*2**30, 'Low disk space before capture'
            busy = subprocess.run(['powershell','-NoProfile','-Command',
                '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
            assert not busy.stdout.strip(), 'Another Falcor render is active'
            self.check_runtime()
            folder.mkdir(parents=True)
            write(folder/'settings.json', cfg)
            self.progress('Running '+label)
            env={k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_EQUAL_TIME'))}
            env.update(LF_EQUAL_TIME_OUTPUT=str(folder), LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),
                       FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
            begin=time.perf_counter()
            with (folder/'process.log').open('w') as log:
                p=subprocess.run([str(DEPLOY/'Mogwai.exe'),'--headless','--device-type','d3d12',
                    '--script',str(self.out/'worker.py')], cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, timeout=7200)
            write(folder/'process-result.json', dict(exitCode=p.returncode, seconds=time.perf_counter()-begin))
            assert p.returncode==0 and (folder/'completion.json').exists(), 'Worker failed: '+str(folder)
            self.check_runtime()
        assert read(folder/'settings.json') == cfg
        subset(read(folder/'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
        assert '(Error)' not in (folder/'process.log').read_text(errors='replace'), folder
        obs=read(folder/'configuration.json')
        assert obs['dimensions']==cfg['dimensions'] and not obs['profilerEnabled']
        if cfg['dimensions']==[4092,4092]:
            audit = dict(camera=obs['camera'], device=read(folder/'device.json'))
            if (self.out/'native-device-camera.json').exists():
                assert audit==read(self.out/'native-device-camera.json')
            else:
                write(self.out/'native-device-camera.json',audit)
        return folder

    def validate(self):
        if (self.out/'validation.json').exists(): return
        checks=[]
        for arm in ARMS:
            f=self.launch('validation/'+arm,self.cfg(arm,'validation',seeds=[713,714,715],small=True))
            for row in read(f/'samples.json'):
                stats=row['statistics']
                assert all(stats[k]==0 for k in FAILURES), (arm,stats)
                assert stats['reuseInverseTests']>0 and stats['temporalDomains']==0
                rgb(f/row['image'],[352,192])
            checks.append(dict(arm=arm,strictTransportPassed=True))
        seeds=[61000001,62000003]
        f=self.launch('validation/pt-raw',self.cfg('pt','quality',64,seeds,True))
        images=[rgb(f/r['image']).astype('f8') for r in read(f/'samples.json')]
        g=self.launch('validation/pt-average',self.cfg('pt','reference',64,seeds,True))
        average=rgb(g/read(g/'reference.json')['image'])
        expected=(images[0]+images[1])/2
        assert np.allclose(average,expected,rtol=2e-7,atol=1e-7)
        write(self.out/'validation.json',dict(passed=True,checks=checks,
              accumulatorMaxError=float(np.max(abs(average-expected)))))

    def timing(self, arm, spp=1):
        name=arm if arm!='pt' else f'pt{spp}'
        runs=[]
        for i in range(3):
            f=self.launch(f'timing/{name}/{i}',self.cfg(arm,'timing',spp,seeds=[]))
            row=read(f/'timing.json')
            assert len(row['samplesMs'])==16 and not row['statisticsReadback']
            runs.append(row['samplesMs'])
        return summarize(runs)

    def measure(self):
        # Rotate reuse variants; querying timing() below reuses these audited runs.
        for i in range(3):
            order=ARMS[i:]+ARMS[:i]
            for arm in order:
                self.launch(f'timing/{arm}/{i}',self.cfg(arm,'timing',seeds=[]))
        timings={a:self.timing(a) for a in ARMS}
        pts={}
        def pt(n):
            if n not in pts: pts[n]=self.timing('pt',n)
            return pts[n]['medianMs']
        pilot=8
        pilot_ms=pt(pilot)
        matching={}
        for arm in ARMS:
            target=timings[arm]['medianMs']
            n=max(1,min(127,int(pilot*target/pilot_ms)))
            for _ in range(128):
                if pt(n)>target:
                    if n==1: raise RuntimeError('PT 1 spp exceeds reuse timing')
                    n-=1
                elif pt(n+1)<=target:
                    n+=1
                    assert n<128
                else: break
            else: raise RuntimeError('PT matching did not converge')
            matching[arm]=dict(spp=n,ptMs=pt(n),nextSpp=n+1,nextMs=pt(n+1),
                reuseMs=target,unusedTimeFraction=1-pt(n)/target)
        write(self.out/'timings.json',dict(reuse=timings,pt=pts,matching=matching))
        return matching

    def diagnostics(self):
        result={}
        for arm in ARMS:
            f=self.launch('diagnostics/'+arm,self.cfg(arm,'diagnostics',seeds=SEEDS[:3]))
            rows=[]
            for i,r in enumerate(read(f/'samples.json')):
                meta=r['neighbors']
                assert meta['slots']==6 and meta['rounds']==1
                x=np.fromfile(f/f'neighbors-{i:02d}.u32',dtype='<u4').reshape(meta['sampleCount'],6)
                valid=x!=meta['invalidId']
                assert np.all(x[valid]<4092*4092)
                target=np.arange(meta['sampleCount'])*meta['sampleStride']
                own=(5-(target//4092)//682)*11+(target%4092)//372
                ids=np.where(valid,x,0)
                views=(5-(ids//4092)//682)*11+(ids%4092)//372
                n=int(arm[5:]); first=np.clip(own.astype('i8')-n//2,0,66-n)
                assert np.all(((views>=first[:,None]) & (views<first[:,None]+n))[valid])
                s=r['statistics']
                assert s['temporalDomains']==0 and s['reuseSuccessMeasured']
                rows.append(dict(seed=r['seed'],validProposalFraction=float(valid.mean()),
                    selfProposalFraction=float(((x==target[:,None]) & valid).mean()),
                    forwardShifts=s['reuseForwardShifts'],forwardPositive=s['reuseForwardPositive'],
                    reverseShifts=s['reuseReverseShifts'],reversePositive=s['reuseReversePositive'],
                    forwardPositiveFraction=s['reuseForwardPositive']/max(1,s['reuseForwardShifts']),
                    statistics=s))
            result[arm]=rows
        write(self.out/'diagnostics.json',result)

    def quality(self, matching):
        for arm in ARMS:
            self.launch('quality/'+arm,self.cfg(arm,'quality'))
        for spp in sorted({v['spp'] for v in matching.values()}):
            self.launch(f'quality/pt{spp}',self.cfg('pt','quality',spp))

    def reference(self, batches):
        sums=[]; total_ms=0
        for half in range(2):
            acc=np.zeros((4092,4092,3),dtype='f8')
            for batch in range(batches):
                seeds=[100000000+half*100000000+batch*4000000+104729*j for j in range(16)]
                f=self.launch(f'reference/half{half}/batch{batch}',self.cfg('pt','reference',64,seeds))
                r=read(f/'reference.json');assert r['spp']==1024
                acc+=rgb(f/r['image'],[4092,4092])
                total_ms+=r['renderMs']
            sums.append(acc/batches)
        reference=(sums[0]+sums[1])*.5
        noise=(sums[0]-sums[1])*.5
        epsilon=.01*float(reference.mean())
        exr(self.out/'reference.exr',reference)
        noise_metrics=score_error(noise,reference,epsilon)
        write(self.out/'reference.json',dict(spp=2048*batches,batchesPerHalf=batches,
            renderSeconds=total_ms/1000,epsilon=epsilon,noise=noise_metrics,
            estimate='reference=(A+B)/2; noise=(A-B)/2, independent equal-SPP halves',
            image='reference.exr',sha256=sha(self.out/'reference.exr')))
        return reference, epsilon, noise_metrics

    def score(self, reference, epsilon):
        result={}
        for folder in sorted((self.out/'quality').iterdir()):
            samples=[]
            for row in read(folder/'samples.json'):
                image=rgb(folder/row['image'],[4092,4092])
                error=image.astype('f8')-reference
                samples.append(dict(seed=row['seed'],image=str((folder/row['image']).relative_to(self.out)),
                    sha256=sha(folder/row['image']),**score_error(error,reference,epsilon)))
            result[folder.name]=dict(samples=samples,
                RMSE=st.mean(x['RMSE'] for x in samples),relRMSE=st.mean(x['relRMSE'] for x in samples),
                perViewRMSE=np.mean([x['perViewRMSE'] for x in samples],axis=0).tolist())
        write(self.out/'quality-metrics.json',result)
        return result

    def run(self):
        self.validate()
        matching=self.measure()
        self.diagnostics()
        self.quality(matching)
        batches=1
        while True:
            reference,epsilon,noise=self.reference(batches)
            scores=self.score(reference,epsilon)
            fractions={k:noise[k]/min(r[k] for r in scores.values()) for k in ('RMSE','relRMSE')}
            write(self.out/'reference-noise-check.json',dict(spp=2048*batches,fractions=fractions,
                  passed=all(x<=.05 for x in fractions.values())))
            if all(x<=.05 for x in fractions.values()):break
            self.progress('Extending PT reference: noise fractions '+str(fractions))
            batches*=2
            assert batches<=32, 'Reference convergence needs investigation'
        self.check_runtime()
        self.manifest.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat())
        write(self.out/'manifest.json',self.manifest)
        self.progress('Rendering and scoring complete')


def score_error(error,reference,epsilon):
    # Tile rows in the EXR are top-to-bottom; calibrated view 0 is bottom-left.
    squared=error*error
    per=[]
    for view in range(66):
        y=(5-view//11)*682;x=(view%11)*372
        per.append(float(np.sqrt(squared[y:y+682,x:x+372].mean())))
    return dict(RMSE=float(np.sqrt(squared.mean())),
                relRMSE=float(np.sqrt(np.mean((error/(reference+epsilon))**2))),perViewRMSE=per)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=['prepare','validate','measure','diagnostics','run'],default='run')
    args=parser.parse_args()
    campaign=Campaign(args.output)
    if args.stage!='prepare':getattr(campaign,args.stage)()
