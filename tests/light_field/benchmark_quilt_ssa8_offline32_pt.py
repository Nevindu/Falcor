"""Five-second offline, 32-tree initial RIS, three-round SSA-8 versus PT."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_ssa8_matched_pt import OUT as PREVIOUS
from benchmark_quilt_lambertian_support import OUT as ORIGINAL, Experiment as LambertianExperiment
from benchmark_quilt_ssa_support import SEEDS
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb

OUT=ORIGINAL/'ssa8-offline5s-32tree'
RUNTIME=PREVIOUS/'runtime'
ANALYZER=Path(__file__).with_name('analyze_quilt_ssa8_offline32_pt.py')

OFFLINE_WORKER='''elif cfg['phase'] == 'offline':
    # Fixed frame counts are selected from timing only. No sample-dependent
    # stopping and no capture/statistics readback inside the measured interval.
    for i in range(8): estimate(1900000 + 7919*i)
    rows=[]
    for index,seed in enumerate(cfg['seeds']):
        device.wait()
        begin=time.perf_counter()
        accumulator.reset()
        frame_seeds=[]
        for j in range(cfg['frames']):
            frame_seed=(seed + 15485863*j) % 4294967296
            frame_seeds.append(frame_seed)
            renderer.fixedSeed=frame_seed
            m.renderFrame()
            device.wait()
        elapsed=1000*(time.perf_counter()-begin)
        rows.append(dict(seed=seed,frameSeeds=frame_seeds,frames=cfg['frames'],
            initialSamplesPerPixel=cfg['frames']*cfg['options']['samplesPerPixel'],
            elapsedMs=elapsed,image=capture(f'sample-{index:02d}')))
        save('samples.json',rows)
        print('OFFLINE_CAPTURE',cfg['arm'],index,elapsed,flush=True)
'''


def prepare():
    if (OUT/'manifest.json').exists(): return read(OUT/'manifest.json')
    assert not OUT.exists()
    assert shutil.disk_usage(base.ROOT).free>15*2**30
    expected=read(PREVIOUS/'manifest.json')['runtimeHashes']
    assert runtime_hashes(RUNTIME)==expected
    OUT.mkdir()
    for name in ['cornell_box.pyscene','calibration.json']: shutil.copy2(PREVIOUS/name,OUT/name)
    worker=(PREVIOUS/'worker.py').read_text()
    worker=worker.replace("reference = cfg['phase'] == 'reference'", "reference = cfg['phase'] == 'reference'\naccumulate = reference or cfg['phase'] in ('offline','timing')")
    worker=worker.replace('if reference:\n','if accumulate:\n',1)
    worker=worker.replace("accumulation='Double' if reference else 'None'", "accumulation='Double' if accumulate else 'None'")
    worker=worker.replace('elif reference:\n',OFFLINE_WORKER+'elif reference:\n',1)
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    plan=dict(scope='Five-second offline SSA-8 with 32-tree initial RIS versus time-budgeted conventional PT.',
        reuse=dict(initialTreesPerPixelPerFrame=32,schedule='SSA',rounds=3,neighborsPerRound=6,spatialRadius=10,otherViewSupport=8),
        shared=dict(scene='Fully Lambertian Cornell; emission-only light',dimensions=[4092,4092],views=66,spacingMeters=.018409167,
            filter='Point',shift='Hybrid',bounces=6,RR=True,NEE=True,MIS=True,temporal=False,separatePrimaryEmission=True,accumulation='Double'),
        seeds=SEEDS,budgetMs=5000,
        matching='Calibrate SSA32 and PT32/64/128 with three rotated processes, each 24 warmup and 16 fenced frames including double accumulation. Select PT batch size maximizing floor(5000/medianFrameMs)*spp. Fix integer frame counts before quality, with no quality-dependent or runtime-dependent stopping. Report actual five-second realization times and utilization; no padding or interpolation. If mean realized time differs by more than 3% from the other arm or exceeds 5 s by more than 2%, retain captures and recalibrate before scoring.',
        quality='16 independent paired seed blocks; fresh seed per accumulated frame. One primary paired two-sided 95% t(15) difference in whole-quilt linear RGB MSE. Double accumulation and CPU frame/fence/reset overhead are timed; compilation/setup/capture/readback are excluded. Run four blocks of four seeds with alternating arm order.',
        reference='Start at existing 16384 spp and refine to at least 65536 spp with independent 8192-spp batches. Continue doubling if estimated reference noise exceeds 5% of either method MSE, up to 524288 spp. This is a 5%-of-MSE gate, explicitly distinct from the previous single-frame 5%-of-RMSE gate. Report reference noise and both independent half-reference comparisons. Raw MSE is primary; noise-subtracted MSE is a secondary sensitivity estimate, never used to choose rendering work.',
        validation='Exact previous frozen Falcor 9 runtime, no shader edits. Verify 32-tree effective settings, strict small-resolution transport, repeated-seed determinism, double accumulation against raw-frame arithmetic mean, light/camera/device audit and capture finiteness. Never change renderer transport tolerances.')
    write(OUT/'plan.json',plan)
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),runtime=str(RUNTIME),runtimeHashes=expected,
        previousManifestSHA256=sha(PREVIOUS/'manifest.json'),
        inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']},controllerSHA256=sha(Path(__file__)))
    write(OUT/'manifest.json',m);shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    return m


class Experiment(LambertianExperiment):
    def __init__(self,m): self.out=OUT;self.manifest=m
    def check_runtime(self):
        assert runtime_hashes(RUNTIME)==self.manifest['runtimeHashes']
        for name,digest in self.manifest['inputs'].items(): assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        base.DEPLOY=RUNTIME
        return base.Campaign.launch(self,label,cfg)
    def cfg(self,arm,phase,spp=32,seeds=None,small=False):
        c=super().cfg('spatial_r10' if arm=='SSA-8' else 'pt',phase,spp,seeds=SEEDS if seeds is None else seeds,small=small)
        c['arm']=arm
        if arm=='SSA-8':
            assert spp==32
            c['options']['lightFieldOptions'].update(rounds=3,quiltViewCount=9,quiltPureEPI=False)
        return c
    def progress(self,message):
        print(message,flush=True);write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))


def validation(e):
    if (OUT/'validation.json').exists(): return
    checks=[]
    for arm in ['SSA-8','PT']:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation' if arm=='SSA-8' else 'quality',32,[713,714,713],True))
        rows=read(f/'samples.json');images=[rgb(f/r['image'],[352,192]).astype('f8') for r in rows]
        assert np.array_equal(images[0],images[2])
        if arm=='SSA-8':
            for row in rows:
                s=row['statistics'];assert all(s[k]==0 for k in base.FAILURES),(arm,s)
                assert s['reuseInverseTests']>0 and s['reuseCandidateSlots']==6 and s['temporalDomains']==0
        g=e.launch('validation/accumulate-'+arm,e.cfg(arm,'reference',32,[713,714],True))
        accumulated=rgb(g/read(g/'reference.json')['image'],[352,192])
        expected=(images[0]+images[1])/2
        assert np.allclose(accumulated,expected,rtol=2e-7,atol=1e-7)
        checks.append(dict(arm=arm,deterministic=True,accumulatorMaxAbsoluteError=float(np.max(abs(accumulated-expected)))))
    write(OUT/'validation.json',dict(passed=True,strict32TreeTransportPassed=True,transportTolerancesUnchanged=True,checks=checks))


def calibrate(e,attempt):
    path=OUT/f'calibration-{attempt}.json'
    if path.exists():return read(path)
    arms=[('SSA-8',32),('PT',32),('PT',64),('PT',128)];runs={f'{a}-{s}':[] for a,s in arms}
    for r in range(3):
        for arm,spp in arms[r:]+arms[:r]:
            f=e.launch(f'timing-{attempt}/{arm}-{spp}/{r}',e.cfg(arm,'timing',spp,[]))
            runs[f'{arm}-{spp}'].append(read(f/'timing.json')['samplesMs'])
    timings={key:base.summarize(values) for key,values in runs.items()}
    for t in timings.values():assert t['processMedianCV']<=.05,t
    frames={key:int(5000/t['medianMs']) for key,t in timings.items()};assert min(frames.values())>0
    spp=max([32,64,128],key=lambda n:(frames[f'PT-{n}']*n,-n))
    result=dict(attempt=attempt,timings=timings,ptSPP=spp,frames={'SSA-8':frames['SSA-8-32'],'PT':frames[f'PT-{spp}']},
        predictedMs={'SSA-8':frames['SSA-8-32']*timings['SSA-8-32']['medianMs'],'PT':frames[f'PT-{spp}']*timings[f'PT-{spp}']['medianMs']},
        ptAttainableSPP={str(n):frames[f'PT-{n}']*n for n in [32,64,128]})
    write(path,result);return result


def quality(e,cal):
    roots={arm:[] for arm in ['SSA-8','PT']}
    for block in range(4):
        order=['SSA-8','PT'] if block%2==0 else ['PT','SSA-8']
        for arm in order:
            spp=32 if arm=='SSA-8' else cal['ptSPP']
            cfg=e.cfg(arm,'offline',spp,SEEDS[block*4:block*4+4]);cfg['frames']=cal['frames'][arm]
            f=e.launch(f'quality-{cal["attempt"]}/{arm}/block{block}',cfg);roots[arm].append(str(f))
    times={a:[r['elapsedMs'] for f in folders for r in read(Path(f)/'samples.json')] for a,folders in roots.items()}
    means={a:float(np.mean(v)) for a,v in times.items()}
    accepted=max(means.values())<=5100 and max(means.values())/min(means.values())<=1.03
    result=dict(calibration=cal,qualitySources=roots,timesMs=times,meanMs=means,accepted=accepted)
    write(OUT/f'matching-{cal["attempt"]}.json',result)
    if accepted:write(OUT/'matching.json',result)
    return accepted


def extend_reference(e,target):
    p=OUT/'reference-level.json'
    level=read(p) if p.exists() else read(PREVIOUS/'reference-level.json')
    assert target>=level['spp'] and (target-level['spp'])%16384==0
    count=(target-level['spp'])//16384
    for h in range(2):
        for j in range(count):
            index=(level['spp']//16384-1)+j
            seeds=[(2400000000+100000000*h+1000000*index+104729*i)%4294967296 for i in range(64)]
            f=e.launch(f'reference/half{h}/batch{index}',e.cfg('PT','reference',128,seeds))
            assert read(f/'reference.json')['spp']==8192
            level['halves'][h].append(str(f))
    level['spp']=target;write(p,level)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','timing','run'],default='run');args=p.parse_args()
    e=Experiment(prepare())
    if args.phase=='prepare':return
    validation(e)
    if args.phase=='validate':return
    if not (OUT/'matching.json').exists():
        for attempt in range(3):
            cal=calibrate(e,attempt)
            if args.phase=='timing':return
            if quality(e,cal):break
        else:raise RuntimeError('Offline timing mismatch persists; retained all captures.')
    if not (OUT/'reference-level.json').exists():extend_reference(e,65536)
    while True:
        subprocess.run([sys.executable,str(ANALYZER),'--phase','score'],cwd=base.ROOT,check=True)
        if read(OUT/'analysis/scores.json')['referenceNoisePassed']:break
        level=read(OUT/'reference-level.json');assert level['spp']<524288
        e.progress(f'Refining offline PT reference to {2*level["spp"]} spp')
        extend_reference(e,2*level['spp'])
    subprocess.run([sys.executable,str(ANALYZER),'--phase','report'],cwd=base.ROOT,check=True)
    e.check_runtime()
    write(OUT/'completion.json',dict(complete=True,timeUTC=datetime.now(timezone.utc).isoformat(),report=str(OUT/'analysis/report.html'),
        controllerSHA256=sha(Path(__file__)),analyzerSHA256=sha(ANALYZER)))
    e.progress('Five-second 32-tree SSA-8 versus PT complete')


if __name__=='__main__':main()
