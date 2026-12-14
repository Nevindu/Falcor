"""Fresh integer-SPP matched-time PT versus the validated three-round SSA-8."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_lambertian_support import OUT as ORIGINAL, Experiment as LambertianExperiment
from benchmark_quilt_ssa_support import OUT as PARENT, SEEDS
from benchmark_quilt_pure_epi import runtime_hashes
from gris_32_tree_equal_time import select_pt_spp
from single_view_equal_time import read, write, sha, rgb, IGNORE

OUT=ORIGINAL/'ssa8-matched-pt'
ANALYZER=Path(__file__).with_name('analyze_quilt_ssa8_matched_pt.py')


def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists(), 'Retain incomplete preparation for inspection.'
    assert shutil.disk_usage(base.ROOT).free>15*2**30
    expected=read(PARENT/'manifest.json')['runtimeHashes']['runtime']
    assert runtime_hashes(PARENT/'runtime')==expected
    OUT.mkdir();shutil.copytree(PARENT/'runtime',OUT/'runtime',ignore=IGNORE)
    assert runtime_hashes(OUT/'runtime')==expected
    for name in ['worker.py','cornell_box.pyscene','calibration.json']:shutil.copy2(PARENT/name,OUT/name)
    plan=dict(scope='SSA-8 three-round reuse versus conventional PT within the same frame-time budget; next-integer PT is a timing-sensitivity control.',
        reuse=dict(schedule='SSA',rounds=3,spatialRadius=10,otherViewSupport=8,neighborsPerRound=6,initialTrees=1),
        shared=dict(scene='Fully Lambertian Cornell with emission-only light',dimensions=[4092,4092],views=66,
            spacingMeters=.018409167,filter='Point',bounces=6,RR=True,NEE=True,MIS=True,temporal=False,primaryEmissionSeparated=True),
        qualitySeeds=SEEDS,reuseImages=str(PARENT/'quality/SSA-8'),
        qualityReuse='Use all 16 existing SSA-8 captures, checking hashes, frozen runtime identity and fresh first-seed bitwise HDR parity.',
        timing='2 s preconditioning, 24 warmup, 16 fenced complete frames per process. Initial SSA budget has three processes; pilot PT search uses one process per SPP. Confirm SSA/PT/PT-next in three rotated processes each before and after quality. No captures/profiling/readbacks during timing.',
        matching='Largest measured integer PT SPP under the SSA budget, adjacent SPP over. Timing only, never quality, determines the bracket. Allow up to three bracket adjustments before and three after quality; retain all attempts. Require final process-median CV <=5% and drift <=5%. Report utilization and discretization gap; do not call an interpolated MSE a rendered equal-time result.',
        quality='16 raw native HDR outputs at matched PT SPP and its successor. Primary metric: per-frame whole-quilt linear RGB MSE after subtracting deterministic primary emission. One paired two-sided 95% t(15) SSA-minus-matched-PT contrast. Successor, geometry regions, per-view MSE and time*MSE are descriptive sensitivity results.',
        reference='Start with the existing four 1024-spp batches (4096 spp total), two independent halves. Require estimated reference-noise RMSE <=5% of each measured method RMSE. If necessary double reference SPP with new independent PT batches, up to 32768 spp; never overwrite earlier reference data. No noise subtraction.',
        validation='Unmodified private SSA runtime; fresh SSA image parity, strict reduced-resolution transport check, deterministic PT smoke and primary-emission checks, effective settings/device/camera audit. Production and interlaced code unchanged.')
    write(OUT/'plan.json',plan)
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),parent=str(PARENT),parentManifestSHA256=sha(PARENT/'manifest.json'),
        runtimeHashes=expected,inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']},
        controllerSHA256=sha(Path(__file__)),reuseSourceQualityMetadataSHA256=sha(PARENT/'quality/SSA-8/samples.json'))
    write(OUT/'manifest.json',m);(OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return m


class Experiment(LambertianExperiment):
    def __init__(self,m):self.out=OUT;self.manifest=m
    def check_runtime(self):
        assert runtime_hashes(OUT/'runtime')==self.manifest['runtimeHashes']
        for name,digest in self.manifest['inputs'].items():assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        base.DEPLOY=OUT/'runtime';return base.Campaign.launch(self,label,cfg)
    def cfg(self,arm,phase,spp=1,seeds=None,small=False):
        c=super().cfg('spatial_r10' if arm=='SSA-8' else 'pt',phase,spp,seeds=SEEDS if seeds is None else seeds,small=small)
        c['arm']=arm
        if arm=='SSA-8':
            assert spp==1
            c['options']['lightFieldOptions'].update(rounds=3,quiltViewCount=9,quiltPureEPI=False)
        return c
    def progress(self,message):
        print(message,flush=True);write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))
    def measure(self,label,arm,spp=1,repeats=1):
        data=[]
        for r in range(repeats):
            f=self.launch(f'{label}/{r}',self.cfg(arm,'timing',spp,[]));data.append(read(f/'timing.json')['samplesMs'])
        value=base.summarize(data);value['robustMedianMs']=value['medianMs'];value['spp']=spp;return value
    def rotation(self,label,spp):
        arms=[('reuse','SSA-8',1),('pt','PT',spp),('next','PT',spp+1)];runs={k:[] for k,_,_ in arms}
        for r in range(3):
            for key,arm,n in arms[r:]+arms[:r]:
                f=self.launch(f'{label}/{key}/{r}',self.cfg(arm,'timing',n,[]));runs[key].append(read(f/'timing.json')['samplesMs'])
        data={k:base.summarize(v) for k,v in runs.items()}
        for v in data.values():assert v['processMedianCV']<=.05,('Unstable timing',label,v)
        return data
    def quality(self,spp):return self.launch(f'quality/PT-{spp}',self.cfg('PT','quality',spp))


def validation(e):
    f=e.launch('parity/SSA-8',e.cfg('SSA-8','quality',seeds=SEEDS[:1]));old=PARENT/'quality/SSA-8'
    assert np.array_equal(rgb(f/read(f/'samples.json')[0]['image']),rgb(old/read(old/'samples.json')[0]['image']))
    f=e.launch('validation/SSA-8',e.cfg('SSA-8','validation',seeds=[713,714],small=True))
    for row in read(f/'samples.json'):
        s=row['statistics'];assert all(s[k]==0 for k in base.FAILURES) and s['reuseInverseTests']>0
        assert s['reuseCandidateSlots']==6 and s['temporalDomains']==0
    f=e.launch('validation/PT',e.cfg('PT','quality',4,seeds=[713,714,713],small=True));rows=read(f/'samples.json')
    assert np.array_equal(rgb(f/rows[0]['image']),rgb(f/rows[2]['image']))
    for row in rows:rgb(f/row['image'],[352,192])
    write(OUT/'validation.json',dict(freshSSA8BitwiseHDRParity=True,strictTransportPassed=True,
        unchangedTolerances=True,ptDeterministicRepeat=True))


def fit(e):
    if (OUT/'pre-calibration.json').exists():return read(OUT/'pre-calibration.json')
    target=e.measure('timing/initial-SSA','SSA-8',repeats=3);tested={}
    def pt(spp):
        if spp not in tested:
            tested[spp]=e.measure(f'timing/search-PT-{spp}','PT',spp)
            write(OUT/'pilot-timings.json',dict(reuse=target,pt=tested))
        return tested[spp]
    initial=select_pt_spp(target['medianMs'],pt,max_spp=128);spp=initial['ptSpp'];attempts=[]
    write(OUT/'initial-selection.json',initial)
    for attempt in range(3):
        t=e.rotation(f'timing/pre-{attempt}',spp);attempts.append(dict(spp=spp,timing=t))
        if t['pt']['medianMs']<=t['reuse']['medianMs']<t['next']['medianMs']:break
        spp+= -1 if t['pt']['medianMs']>t['reuse']['medianMs'] else 1
        assert 1<=spp<128
    else:raise RuntimeError('Pre-quality timing bracket did not stabilize; attempts retained.')
    result=dict(spp=spp,timing=t,attempts=attempts);write(OUT/'pre-calibration.json',result);return result


def capture_and_confirm(e,pre):
    if (OUT/'matching.json').exists():return read(OUT/'matching.json')
    spp=pre['spp'];attempts=[]
    for attempt in range(3):
        e.quality(spp);e.quality(spp+1)
        t=e.rotation(f'timing/post-{attempt}',spp);attempts.append(dict(spp=spp,timing=t))
        drift=abs(t['reuse']['medianMs']/pre['timing']['reuse']['medianMs']-1)
        assert drift<=.05,('SSA timing drift',drift)
        if t['pt']['medianMs']<=t['reuse']['medianMs']<t['next']['medianMs']:break
        spp+= -1 if t['pt']['medianMs']>t['reuse']['medianMs'] else 1
        assert 1<=spp<128
    else:raise RuntimeError('Post-quality timing bracket did not stabilize; attempts retained.')
    result=dict(spp=spp,nextSpp=spp+1,timing=t,attempts=attempts,SSAFrameDriftFraction=drift,
        utilizationPercent=100*t['pt']['medianMs']/t['reuse']['medianMs'],unusedMs=t['reuse']['medianMs']-t['pt']['medianMs'],
        nextExceedsBudget=True,qualitySources=dict(reuse=str(PARENT/'quality/SSA-8'),pt=str(OUT/f'quality/PT-{spp}'),next=str(OUT/f'quality/PT-{spp+1}')))
    write(OUT/'matching.json',result);return result


def reference_and_analysis(e):
    p=OUT/'reference-level.json'
    if not p.exists():
        halves=[[str(ORIGINAL/f'reference/half{h}/batch{b}') for b in range(2)] for h in range(2)]
        write(p,dict(spp=4096,halves=halves,originalReferenceSPP=4096))
    for refinement in range(4):
        subprocess.run([sys.executable,str(ANALYZER),'--phase','score'],cwd=base.ROOT,check=True)
        if read(OUT/'analysis/scores.json')['referenceNoisePassed']:break
        level=read(p);assert level['spp']<32768,'Reference-noise gate still failed at 32768 spp'
        count=len(level['halves'][0]);assert count==len(level['halves'][1])
        e.progress(f'Refining PT reference from {level["spp"]} to {level["spp"]*2} spp for the 5% noise gate')
        for h in range(2):
            for b in range(count,2*count):
                seeds=[1000000000+100000000*h+10000000*b+104729*i for i in range(16)]
                f=e.launch(f'reference/half{h}/batch{b}',e.cfg('PT','reference',64,seeds))
                level['halves'][h].append(str(f))
        level['spp']*=2;write(p,level)
    else:raise RuntimeError('Reference refinement failed')
    subprocess.run([sys.executable,str(ANALYZER),'--phase','report'],cwd=base.ROOT,check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','timing','run'],default='run');args=p.parse_args()
    e=Experiment(prepare())
    if args.phase=='prepare':return
    validation(e)
    if args.phase=='validate':return
    pre=fit(e)
    if args.phase=='timing':return
    capture_and_confirm(e,pre);reference_and_analysis(e);e.check_runtime()
    write(OUT/'completion.json',dict(complete=True,timeUTC=datetime.now(timezone.utc).isoformat(),report=str(OUT/'analysis/report.html'),
        controllerSHA256=sha(Path(__file__)),analyzerSHA256=sha(ANALYZER)))
    e.progress('SSA-8 versus matched-time PT complete')


if __name__=='__main__':main()
