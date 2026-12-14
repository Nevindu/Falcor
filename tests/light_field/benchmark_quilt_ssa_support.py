"""Fixed-six-neighbor SSA support sweep using the validated private E1 runtime."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_lambertian_support import OUT as ORIGINAL
from benchmark_quilt_epi8_extension import EPI8Experiment
from benchmark_quilt_schedules import OUT as PARENT, SHADER, NEW as OLD
from benchmark_quilt_round3 import read_rounds, check_stats
from benchmark_quilt_donor_correlation import SEEDS
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

OUT=ORIGINAL/'ssa-support'
SUPPORTS=[6,8,12,16,32,65]
ARMS=['SSS']+[f'SSA-{n}' for n in SUPPORTS]
NEW='''    // PRIVATE SSA support benchmark. viewCount now carries N+1, or 1 for SSS.
    // The first two spatial passes are independent of the angular support.
    LFQuiltDisk scheduledDisk = gQuiltDisk;
    scheduledDisk.pureEPI = gRound == 2u && gQuiltDisk.viewCount > 1u;
    scheduledDisk.viewCount = scheduledDisk.pureEPI ? gQuiltDisk.viewCount : 1u;
    scheduledDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, groups);'''


def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists(), 'Keep incomplete preparation for inspection.'
    assert len(SEEDS)==16 and shutil.disk_usage(base.ROOT).free>30*2**30
    expected=read(PARENT/'manifest.json')['runtimeHashes'];OUT.mkdir()
    changes={};hashes={}
    for name in ['runtime','probe-runtime']:
        before=runtime_hashes(PARENT/name);assert before==expected[name]
        shutil.copytree(PARENT/name,OUT/name,ignore=IGNORE)
        file=OUT/name/SHADER;source=file.read_text(encoding='utf-8');assert source.count(OLD)==1
        file.write_text(source.replace(OLD,NEW),encoding='utf-8')
        after=runtime_hashes(OUT/name);changes[name]=[k for k in after if before.get(k)!=after[k]]
        assert changes[name]==[str(SHADER)];hashes[name]=after
    for name in ['worker.py','cornell_box.pyscene','calibration.json']:shutil.copy2(PARENT/name,OUT/name)
    plan=dict(arms=ARMS,angularOtherViewSupport=SUPPORTS,schedule='SSA, SSS control',
        spatialRadius=10,neighborsPerRound=6,rounds=3,initialTreesPerPixel=1,
        temporalReuse=False,primaryEmissionSeparated=True,shift='Hybrid',filter='Point',
        dimensions=[4092,4092],tile=[372,682],views=66,adjacentSpacingMeters=.018409167,
        scene='Seven Lambertian reflectors; emission-only light [85,60,20]',
        qualitySeeds=SEEDS,probeSeeds=SEEDS,reference=str(ORIGINAL/'reference.exr'),
        referenceSHA256=sha(ORIGINAL/'reference.exr'),referenceSPP=4096,
        primary='Whole-quilt emission-separated linear RGB MSE. All 21 pairwise differences among seven arms form one Bonferroni t(15) 95% family. Regions and geometry diagnostics are exploratory.',
        plateau=dict(margin=.01,definition='Smallest tested N for which every larger tested support is ruled out as improving MSE by at least 1%. For each wider arm W and smaller arm B, test paired values MSE(W)-0.99*MSE(B); all 15 comparisons use Bonferroni one-sided 95% t(15) lower bounds. Require every relevant lower bound > 0. A nonsignificant ordinary difference is not a plateau.'),
        timing='Three rotated processes per arm; 2 s preconditioning, 24 warmup, 16 fenced complete frames. Capture, profiling and statistics readback disabled. Median of process medians.',
        covariance='16 seeds, fixed target cohorts, all three rounds. Source, shifted-before-MIS, and weighted neighbors; full seven-term variance accounting. Verify sampled SS reservoir state and both spatial rounds bitwise across support arms.',
        outputCorrelation='16 seeds, archived geometry-fixed EPI pairs at lags 1,2,4,8,16,32,65 and within-view lags 1,2,4,8,16,32; seed-centered luminance and RGB. Exploratory 95% seed-jackknife intervals.',
        diagnostics='Actual support, eligible counts, selected absolute view offsets, in-bounds and positive-shift rates, source/shifted/weighted variance, own selection share, fixed same-plane/all65-in-bounds/disparity cohorts. Never refill after shift failure.',
        scope='Fixed six neighbors; changing support only. No geometry gate, material or transport change. Existing centered/clamped window within the complete in-bounds interval. Fewer slots only if fewer than six other eligible views exist.',
        privateControl='Only in these runtimes: quiltViewCount=N+1 for SSA; 1 for SSS. Both first passes force spatial count 1. Only round 3 selects EPI for N>0. Interlaced and production code unchanged.')
    write(OUT/'plan.json',plan)
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),parent=str(PARENT),parentManifestSHA256=sha(PARENT/'manifest.json'),
        runtimeHashes=hashes,changes=changes,inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']},
        controllerSHA256=sha(Path(__file__)),shaderPatch=dict(before=OLD,after=NEW))
    write(OUT/'manifest.json',m);(OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes());return m


class Experiment(EPI8Experiment):
    def __init__(self,m):self.out=OUT;self.manifest=m;self.runtime='runtime'
    def check_runtime(self):
        assert runtime_hashes(OUT/self.runtime)==self.manifest['runtimeHashes'][self.runtime]
        for name,digest in self.manifest['inputs'].items():assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        self.runtime='probe-runtime' if cfg.get('richProbe') else 'runtime';base.DEPLOY=OUT/self.runtime
        return base.Campaign.launch(self,label,cfg)
    def cfg(self,arm,phase,seeds=None,small=False):
        assert arm in ARMS
        c=super().cfg('spatial_r10',phase,seeds=SEEDS if seeds is None else seeds,small=small)
        c['arm']=arm;c['options']['lightFieldOptions'].update(rounds=3,quiltPureEPI=False,
            quiltViewCount=1 if arm=='SSS' else int(arm.split('-')[1])+1)
        return c
    def progress(self,message):
        print(message,flush=True);write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))


def validation(e):
    parity=[]
    for arm,oldarm in [('SSS','SSS'),('SSA-8','SSA')]:
        f=e.launch('parity/'+arm,e.cfg(arm,'quality',SEEDS[:1]));old=PARENT/'quality'/oldarm
        assert np.array_equal(rgb(f/read(f/'samples.json')[0]['image']),rgb(old/read(old/'samples.json')[0]['image']))
        parity.append(dict(arm=arm,legacy=str(old),bitwiseHDRParity=True))
    write(OUT/'parity.json',parity)
    checks=[]
    for arm in ARMS:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True));rows=read(f/'samples.json');check_stats(rows)
        for row in rows:
            assert all(row['statistics'][k]==0 for k in base.FAILURES),(arm,row['statistics'])
            assert row['statistics']['reuseInverseTests']>0
        checks.append(dict(arm=arm,strictTransportPassed=True,unchangedTolerances=True));write(OUT/'validation.json',checks)


def quality(e):
    checks=[]
    for arm in ARMS:
        f=e.launch('quality/'+arm,e.cfg(arm,'quality'))
        if arm in ['SSS','SSA-8']:
            old=PARENT/'quality'/('SSS' if arm=='SSS' else 'SSA')
            for a,b in zip(read(f/'samples.json'),read(old/'samples.json')):
                assert a['seed']==b['seed'] and np.array_equal(rgb(f/a['image']),rgb(old/b['image']))
            checks.append(dict(arm=arm,seeds=SEEDS[:8],bitwiseHDRParity=True));write(OUT/'quality-parity.json',checks)


def timing(e):
    for rep in range(3):
        shift=[0,3,5][rep]
        for arm in ARMS[shift:]+ARMS[:shift]:e.launch(f'timing/{arm}/{rep}',e.cfg(arm,'timing',[]))
    write(OUT/'timings.json',{a:base.summarize([read(OUT/f'timing/{a}/{r}/timing.json')['samplesMs'] for r in range(3)]) for a in ARMS})


def probes(e):
    checks=[];baseline=None
    for arm in ARMS:
        f=e.launch('neighbors/'+arm,e.cfg(arm,'diagnostics',SEEDS[:2]));check_stats(read(f/'samples.json'),True)
        c=e.cfg(arm,'diagnostics');c.update(richProbe=True,captureHDR=True)
        f=e.launch('probes/'+arm,c);rows=read(f/'samples.json');check_stats(rows,True)
        q=OUT/'quality'/arm;assert np.array_equal(rgb(f/rows[0]['image']),rgb(q/read(q/'samples.json')[0]['image']))
        sampled=[]
        for i,row in enumerate(rows):
            rr=read_rounds(f/f'neighbors-{i:02d}.u32',row['neighbors']);sampled.append(rr)
            if baseline is not None:
                for r in [0,1]:
                    for j in [0,1]:
                        for k in rr[r][j]:assert np.array_equal(rr[r][j][k],baseline[i][r][j][k]),(arm,i,r,k,'Spatial pass differs')
                for k in ['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']:
                    assert np.array_equal(rr[2][0][k],baseline[i][2][0][k]),(arm,i,k,'SS input differs')
        if baseline is None:baseline=sampled
        checks.append(dict(arm=arm,bitwiseProbeHDRParity=True,roundBankContinuity=True,sampledSSInputBitwiseParity=True,
            targetCount=len(sampled[0][0][0]['targetID']),probeFrames=len(rows)));write(OUT/'probe-parity.json',checks)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','quality','timing','probes','all'],default='all');args=p.parse_args()
    e=Experiment(prepare())
    for phase,fn in [('validate',validation),('quality',quality),('timing',timing),('probes',probes)]:
        if args.phase in [phase,'all']:fn(e)
    if args.phase=='all':
        write(OUT/'render-completion.json',dict(complete=True,qualityFrames=16*len(ARMS),timingProcesses=3*len(ARMS),richProbeFrames=16*len(ARMS),referenceReused=True))
        e.progress('SSA support sweep: renders, timings and diagnostics complete')


if __name__=='__main__':main()
