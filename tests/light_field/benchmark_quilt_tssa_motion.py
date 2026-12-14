"""One-tree Point quilt TSSA-8 moving-camera, matched-frame PT campaign."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_lambertian_support import OUT as ORIGINAL, Experiment as LambertianExperiment
from benchmark_quilt_ssa8_matched_pt import OUT as PREVIOUS
from benchmark_quilt_ssa_support import SEEDS
from benchmark_quilt_pure_epi import runtime_hashes
from gris_32_tree_equal_time import select_pt_spp
from single_view_equal_time import read, write, sha, rgb

OUT=ORIGINAL/'tssa8-motion-1tree'
RUNTIME=PREVIOUS/'runtime'
WORKER=Path(__file__).with_name('render_quilt_tssa_motion.py')
SCORER=Path(__file__).with_name('analyze_quilt_tssa_motion.py')
PRIMARY=[45,60,75,90,105,119]
CHECKPOINTS=[0,1,4,15,29,30,31,45,60,75,90,105,119,120,121,135,149]
ARMS=['TSSA-8','TSSS','PT']
def offset(frame): return min(90,max(0,frame-29))
POSES=sorted({offset(f) for f in CHECKPOINTS})

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists() and shutil.disk_usage(base.ROOT).free>65*2**30
    expected=read(PREVIOUS/'manifest.json')['runtimeHashes'];assert runtime_hashes(RUNTIME)==expected
    OUT.mkdir()
    for name in ['cornell_box.pyscene','calibration.json']:shutil.copy2(PREVIOUS/name,OUT/name)
    shutil.copy2(WORKER,OUT/'worker.py')
    plan=dict(scope='Equal render time per displayed frame, not a five-second offline accumulated image.',
        shared=dict(scene='Fully Lambertian Cornell, emission-only light [85,60,20]',dimensions=[4092,4092],views=66,
            spacingMeters=.018409167,filter='Point',bounces=6,RR=True,NEE=True,MIS=True,primaryEmissionSeparated=True),
        reuse=dict(initialTrees=1,rounds=3,neighborsPerRound=6,spatialRadius=10,angularOtherViewSupport=8,
            temporal='One nearest previous pixel in the same view; FP32 per-view motion',history='Final post-spatial/angular reservoir',
            maxHistoryLength=20,historyCapMeaning='Reservoir confidence M, not independent historical frames',shift='Hybrid',dynamicScene=False),
        arms=ARMS,seeds=SEEDS,trajectory=dict(frames=150,nominalHz=30,firstMovingFrame=30,lastMovingFrame=119,
            millimetersPerFrame=1,totalTranslationMillimeters=90,positionAndTargetTranslateTogether=True,axis='camera right (+world X)'),
        primaryCheckpoints=PRIMARY,allCheckpoints=CHECKPOINTS,
        timing='Full renderFrame plus GPU fence; includes camera update, motion generation, initial RIS, T, SSA and resolve. Fixed camera-pose sequence. Warm disposable frames then reset reservoir history before frame 0. Three rotated clean capture-free trajectories per setting; primary timing is median of per-process mean over frames 30..119. Record whole-trajectory cost, all per-frame times and p95. No image averaging, denoising, diagnostic readbacks or capture in timing workers.',
        matching='PT integer SPP selected using timing only, largest measured mean <= TSSA mean; verify successor exceeds it before and after quality. Target approximately 2% gap, report exact discrete gap. Recalibrate and recapture PT if the final bracket changes materially. TSSS is a fixed-one-tree control with its own measured cost, not automatically time matched.',
        quality='16 paired independent trajectories. Reset history only between trajectories. Average six primary checkpoint linear-RGB MSEs within each trajectory, then compare across 16 trajectories. Paired t(15), conservative Bonferroni family of two contrasts (TSSA vs PT and TSSA vs TSSS). Transient curves and regions are descriptive. Separate primary emission using each reference pose mask.',
        reference='Reuse existing accepted 65536-spp reference for x=0. New poses start at 16384 spp, independent equal halves. First seed is retained at all checkpoints to assess/refine reference adequacy before streaming others; require estimated noise <=0.7% of the smallest first-seed MSE at each pose, and <=1% of every final arm/checkpoint mean MSE. Refine independent references if necessary; primary raw MSE retains reference noise. Record half-reference sensitivity. Reference adequacy never changes estimator settings.',
        retention='Retain all six primary checkpoints for every seed/method and all checkpoints of seed zero. Additional transient images are scored with the external CPU scorer then removed from this new output folder; retain per-image hashes, scores and reference hashes. References, reports, settings and statistics retained. No old artifacts removed.',
        validation='Frozen runtime hash checks; small strict transport sequence; moving-camera history retention, cold/reset behavior, deterministic repeated trajectory, finite emission-separated outputs; native separate diagnostic trajectories with statistics and selected motion-vector readbacks. Strict renderer tolerances unchanged.')
    write(OUT/'plan.json',plan)
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),runtime=str(RUNTIME),runtimeHashes=expected,
        inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']},
        controllerSHA256=sha(Path(__file__)),parent=str(PREVIOUS))
    write(OUT/'manifest.json',m);shutil.copy2(Path(__file__),OUT/Path(__file__).name);return m

class Experiment(LambertianExperiment):
    def __init__(self,m):self.out=OUT;self.manifest=m
    def check_runtime(self):
        assert runtime_hashes(RUNTIME)==self.manifest['runtimeHashes']
        for name,digest in self.manifest['inputs'].items():assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        base.DEPLOY=RUNTIME;return base.Campaign.launch(self,label,cfg)
    def progress(self,message):
        print(message,flush=True);write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))
    def cfg(self,arm,phase,spp=1,seeds=None,small=False,**extra):
        reuse=arm!='PT'
        c=super().cfg('spatial_r10' if reuse else 'pt',phase,spp,seeds=SEEDS if seeds is None else seeds,small=small)
        c.update(arm=arm,checkpoints=CHECKPOINTS,primaryCheckpoints=PRIMARY,analysisPython=sys.executable,scorer=str(SCORER),campaign=str(OUT))
        c['options']['reSTIRPathTracingOptions'].update(useTemporalResampling=reuse,temporalUpdateForDynamicScene=False,maxHistoryLength=20)
        if reuse:
            assert spp==1
            c['options']['lightFieldOptions'].update(rounds=3,quiltViewCount=9 if arm=='TSSA-8' else 1,quiltPureEPI=False)
        c['options']['lightFieldOptions']['validateTransport']=phase=='validation' and reuse
        c.update(extra);return c

def validation(e):
    if (OUT/'validation.json').exists():return
    result=[]
    for arm in ['TSSA-8','TSSS']:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',seeds=[713,713],small=True))
        runs=read(f/'trajectories.json');assert len(runs)==2
        for run in runs:
            for row in run['frames']:
                s=row['statistics'];assert all(s[k]==0 for k in base.FAILURES),(arm,row['frame'],s)
                assert s['freshPaths']==s['targets'] and s['reuseCandidateSlots']==6
                assert s['reuseInverseTests']>0 and s['identityTests']>0
                assert s['temporalDomains']==0 if row['frame']==0 else s['temporalDomains']>0
                assert s['quiltMotionVectorFormat']=='RG32Float'
                base_x=read(f/'configuration.json')['camera']['position'][0]
                assert abs(row['cameraPosition'][0]-base_x-offset(row['frame'])*.001)<1e-6
        for a,b in zip(runs[0]['frames'],runs[1]['frames']):assert np.array_equal(rgb(f/a['image']),rgb(f/b['image']))
        result.append(dict(arm=arm,strictTransportPassed=True,repeatedTrajectoryBitwise=True,historyRetainedDuringMotion=True))
    write(OUT/'validation.json',dict(passed=True,unchangedTransportTolerances=True,checks=result))

def time_summary(paths):
    rows=[read(Path(p)/'timing.json') for p in paths]
    means=[float(np.mean(r['samplesMs'][30:120])) for r in rows]
    return dict(meanMotionMs=float(np.median(means)),processMotionMeansMs=means,
        processMeanCV=float(np.std(means)/np.mean(means)),p95MotionMs=float(np.percentile([v for r in rows for v in r['samplesMs'][30:120]],95)),
        meanTrajectorySeconds=float(np.mean([sum(r['samplesMs'])/1000 for r in rows])),perFrameMs=[r['samplesMs'] for r in rows],paths=[str(p) for p in paths])

def measure(e,label,arm,spp=1,repeats=1):
    return time_summary([e.launch(f'{label}/{i}',e.cfg(arm,'timing',spp,[],timingSeed=810000000+1234567*i)) for i in range(repeats)])

def rotation(e,label,spp):
    arms=[('reuse','TSSA-8',1),('pt','PT',spp),('next','PT',spp+1),('spatial','TSSS',1)];paths={k:[] for k,_,_ in arms}
    for r in range(3):
        for key,arm,n in arms[r:]+arms[:r]:paths[key].append(e.launch(f'{label}/{key}/{r}',e.cfg(arm,'timing',n,[],timingSeed=910000000+1234567*r)))
    result={k:time_summary(v) for k,v in paths.items()}
    assert all(v['processMeanCV']<=.05 for v in result.values()),result
    return result

def calibrate(e):
    p=OUT/'pre-calibration.json'
    if p.exists():return read(p)
    t=measure(e,'timing/initial-TSSA','TSSA-8',repeats=3);tested={}
    def pt(spp):
        if spp not in tested:
            tested[spp]=measure(e,f'timing/search-PT-{spp}','PT',spp)
            write(OUT/'pilot-timings.json',dict(reuse=t,pt=tested))
        return dict(robustMedianMs=tested[spp]['meanMotionMs'])
    fitted=select_pt_spp(t['meanMotionMs'],pt,max_spp=128);spp=fitted['ptSpp'];attempts=[]
    for i in range(3):
        timing=rotation(e,f'timing/pre-{i}',spp);attempts.append(dict(spp=spp,timing=timing))
        if timing['pt']['meanMotionMs']<=timing['reuse']['meanMotionMs']<timing['next']['meanMotionMs']:break
        spp+=-1 if timing['pt']['meanMotionMs']>timing['reuse']['meanMotionMs'] else 1
    else:raise RuntimeError('Motion timing bracket failed; attempts retained')
    result=dict(spp=spp,timing=timing,attempts=attempts);write(p,result);return result


def ensure_reference(e,mm,minimum=16384):
    from analyze_quilt_tssa_motion import cache_reference
    folder=OUT/f'reference/pose-{mm:03d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'level.json'
    if not path.exists():
        level=read(ORIGINAL/'ssa8-offline5s-32tree/reference-level.json') if mm==0 else dict(spp=0,halves=[[],[]])
        write(path,level)
    level=read(path)
    while level['spp']<minimum:
        add=max(8192,level['spp']//2);batch=len(level['halves'][0])
        for half in range(2):
            seeds=[(3200000000+mm*1000000+half*300000+batch*10000+104729*j)%4294967296 for j in range(add//128)]
            label=f'reference/pose-{mm:03d}/half{half}/batch{batch}'
            f=e.launch(label,e.cfg('PT','reference',128,seeds,poseMM=mm))
            meta=read(f/'reference.json');assert meta['spp']==add and meta['poseMM']==mm
            level['halves'][half].append(str(f))
        level['spp']+=2*add;write(path,level)
    e.progress(f'Preparing {level["spp"]}-spp reference cache at {mm} mm')
    return cache_reference(mm)


def quality(e,spp):
    from analyze_quilt_tssa_motion import score_sources,gate
    srcpath=OUT/'quality-sources.json'
    sources=read(srcpath) if srcpath.exists() else {a:[] for a in ARMS}
    def one(label,arm,seeds,stream,retain):
        cfg=e.cfg(arm,'quality',spp if arm=='PT' else 1,seeds,streamScore=stream,retainAll=retain)
        f=e.launch(label,cfg)
        if str(f) not in sources[arm]:sources[arm].append(str(f));write(srcpath,sources)
    for arm in ARMS:one('quality/pilot/'+arm,arm,SEEDS[:1],False,True)
    for attempt in range(4):
        rows=score_sources();failed=gate(rows,pilot=True)
        if not failed:break
        for mm in failed:
            current=read(OUT/f'reference/pose-{mm:03d}/level.json')['spp'];ensure_reference(e,mm,current*2)
    else:raise RuntimeError('Reference adequacy did not converge; all pilot images retained')
    write(OUT/'reference-accepted.json',dict(passed=True,poses={str(mm):read(OUT/f'reference/pose-{mm:03d}/cache.json') for mm in POSES}))
    for block,start in enumerate(range(1,len(SEEDS),3)):
        for arm in ARMS[block%3:]+ARMS[:block%3]:
            assert shutil.disk_usage(OUT).free>7*2**30,'Insufficient disk reserve for next quality block'
            one(f'quality/block-{block:02d}/{arm}',arm,SEEDS[start:start+3],True,False)
    rows=score_sources(final=True);failed=gate(rows)
    assert not failed,('Final reference gate failed; retained primary images can be rescored, transient replay needed',failed)


def run(e,cal):
    from analyze_quilt_tssa_motion import A,report
    A.mkdir(exist_ok=True)
    assert read(OUT/'native-device-camera.json')==read(ORIGINAL/'ssa8-offline5s-32tree/native-device-camera.json')
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    write(OUT/'execution-scripts.json',dict(controllerSHA256=sha(Path(__file__)),analyzerSHA256=sha(SCORER),
        workerSHA256=sha(OUT/'worker.py'),cameraDriverCorrection='Copy pybind camera vectors into independent float3 values; invalid validation archived. No accepted measurements use the old driver.'))
    for mm in POSES:ensure_reference(e,mm)
    quality(e,cal['spp'])
    for arm in ['TSSA-8','TSSS']:
        e.launch('diagnostics/'+arm,e.cfg(arm,'diagnostics',seeds=SEEDS[:1]))
    post=rotation(e,'timing/post',cal['spp'])
    # A failed post bracket is preserved for timing-only investigation rather
    # than relabeling the PT images or comparing an interpolated estimate.
    result=dict(spp=cal['spp'],timing=post,pre=cal['timing'],
        bracketPassed=post['pt']['meanMotionMs']<=post['reuse']['meanMotionMs']<post['next']['meanMotionMs'],
        utilizationPercent=100*post['pt']['meanMotionMs']/post['reuse']['meanMotionMs'],
        driftPercent={a:100*(post[a]['meanMotionMs']/cal['timing'][a]['meanMotionMs']-1) for a in post})
    write(OUT/'matching.json',result)
    assert result['bracketPassed'],'Post-quality PT bracket changed; timing-only recalibration needed'
    assert max(abs(v) for v in result['driftPercent'].values())<5,'Timing drift exceeds 5%'
    report();e.check_runtime()
    write(OUT/'completion.json',dict(complete=True,finishedUTC=datetime.now(timezone.utc).isoformat()))
    e.progress('Moving-camera TSSA benchmark and report complete')

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','timing','run'],default='run');args=p.parse_args()
    e=Experiment(prepare())
    if args.phase=='prepare':return
    validation(e)
    if args.phase=='validate':return
    cal=calibrate(e)
    if args.phase=='timing':return
    run(e,cal)

if __name__=='__main__':main()
