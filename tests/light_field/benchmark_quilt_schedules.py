"""Frozen R10 / EPI-8 pass-schedule benchmark; never edits production runtime."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_lambertian_support import OUT as ORIGINAL
from benchmark_quilt_epi8_extension import EPI8Experiment
from benchmark_quilt_round3 import read_rounds, check_stats
from benchmark_quilt_donor_correlation import SEEDS as PROBE_SEEDS
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

ROOT=base.ROOT
OUT=ORIGINAL/'schedule-e1'
ARMS=['SSS','ASS','SAS','SSA']
PREFIXES=['S','A','SS','AS','SA']+ARMS
SEEDS=base.SEEDS
SHADER=Path('shaders/ReSTIRPathTracing/LFReuse.cs.slang')
OLD='    gQuiltDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, groups);'
NEW='''    // PRIVATE E1 benchmark: viewCount carries 1 + the angular-round bit mask.
    // Existing S=R10 and A=EPI-8 selectors and RNG streams are unchanged.
    uint scheduleMask = gQuiltDisk.viewCount - 1u;
    LFQuiltDisk scheduledDisk = gQuiltDisk;
    scheduledDisk.pureEPI = ((scheduleMask >> gRound) & 1u) != 0u;
    scheduledDisk.viewCount = scheduledDisk.pureEPI ? 9u : 1u;
    scheduledDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, groups);'''


def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists(), 'Keep incomplete preparation for inspection.'
    assert shutil.disk_usage(ROOT).free>20*2**30
    parent=ORIGINAL/'round3'
    expected=read(parent/'private-build.json')['runtimeHashes']
    OUT.mkdir()
    changes={};hashes={}
    for name in ['runtime','probe-runtime']:
        before=runtime_hashes(parent/name);assert before==expected[name]
        shutil.copytree(parent/name,OUT/name,ignore=IGNORE)
        file=OUT/name/SHADER;source=file.read_text(encoding='utf-8')
        assert source.count(OLD)==1
        file.write_text(source.replace(OLD,NEW),encoding='utf-8')
        after=runtime_hashes(OUT/name)
        changes[name]=[k for k in after if before.get(k)!=after[k]]
        assert changes[name]==[str(SHADER)],changes[name]
        hashes[name]=after
    for name in ['worker.py','cornell_box.pyscene','calibration.json']:
        shutil.copy2(ORIGINAL/name,OUT/name)
    plan=dict(arms=ARMS,prefixes=PREFIXES,spatialRadius=10,angularOtherViewSupport=8,
        neighborsPerRound=6,initialTreesPerPixel=1,temporalReuse=False,
        primaryEmissionSeparated=True,shift='Hybrid',filter='Point',
        dimensions=[4092,4092],tile=[372,682],views=66,adjacentSpacingMeters=.018409167,
        scene='Seven Lambertian reflectors; emission-only light [85,60,20]',
        qualitySeeds=SEEDS,probeSeeds=PROBE_SEEDS,
        reference=str(ORIGINAL/'reference.exr'),referenceSHA256=sha(ORIGINAL/'reference.exr'),referenceSPP=4096,
        primary='Final three-round full-quilt RGB MSE; three paired contrasts versus SSS, Bonferroni t(7) simultaneous 95% intervals. Intermediate rounds and regions exploratory.',
        timing='Three rotated processes per unique prefix; 2 s preconditioning, 24 warmup and 16 fenced complete frames. No captures/profiling/diagnostic readback. Median of process medians.',
        covariance='16 rich-probe seeds at all three rounds; per-target seed centering; six incoming contributions and full seven-component covariance including own/neighbor terms.',
        outputCorrelation='Eight quality seeds, same archived geometry pairs; adjacent EPI views and adjacent within-view pixels. Six final-round arm-versus-SSS contrasts with seed jackknife intervals.',
        scope='Fixed initial-path and per-round neighbor budgets, not an equal-time comparison. S=existing Falcor disk sequence R10; A=existing distinct-view in-bounds capped EPI-8.',
        privateControl='Only in these frozen runtimes quiltViewCount=1+sum((schedule[r]==A)<<r); local selector converts each round to S(viewCount1,purefalse) or A(viewCount9,puretrue). Production settings retain their original meaning.',
        scheduleMasks={a:sum((c=='A')<<r for r,c in enumerate(a)) for a in PREFIXES})
    write(OUT/'plan.json',plan)
    manifest=dict(createdUTC=datetime.now(timezone.utc).isoformat(),parent=str(parent),
        parentBuildSHA256=sha(parent/'private-build.json'),runtimeHashes=hashes,changes=changes,
        inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']},
        controllerSHA256=sha(Path(__file__)),shaderPatch=dict(before=OLD,after=NEW))
    write(OUT/'manifest.json',manifest)
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return manifest


class Experiment(EPI8Experiment):
    def __init__(self,m):self.out=OUT;self.manifest=m;self.runtime='runtime'
    def check_runtime(self):
        assert runtime_hashes(OUT/self.runtime)==self.manifest['runtimeHashes'][self.runtime]
        for name,digest in self.manifest['inputs'].items():assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        self.runtime='probe-runtime' if cfg.get('richProbe') else 'runtime'
        base.DEPLOY=OUT/self.runtime
        return base.Campaign.launch(self,label,cfg)
    def cfg(self,schedule,phase,seeds=None,small=False):
        assert 1<=len(schedule)<=3 and set(schedule)<=set('SA')
        c=super().cfg('spatial_r10',phase,seeds=seeds,small=small)
        c.update(arm=schedule,schedule=schedule)
        c['options']['lightFieldOptions'].update(rounds=len(schedule),quiltPureEPI=False,
            quiltViewCount=1+sum((ch=='A')<<r for r,ch in enumerate(schedule)))
        return c
    def progress(self,message):
        print(message,flush=True)
        write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))


def validation(e):
    checks=[]
    for schedule,legacy in [('SSS',ORIGINAL/'round3/quality/spatial_r10'),
                            ('AAA',ORIGINAL/'round3/quality/epi_8'),
                            ('S',ORIGINAL/'quality/spatial_r10'),
                            ('A',ORIGINAL/'epi8-extension/quality/epi_8')]:
        f=e.launch('parity/'+schedule,e.cfg(schedule,'quality',SEEDS[:1]))
        got=rgb(f/read(f/'samples.json')[0]['image'])
        old=rgb(legacy/read(legacy/'samples.json')[0]['image'])
        assert np.array_equal(got,old),(schedule,'Frozen image parity')
        checks.append(dict(schedule=schedule,legacy=str(legacy),bitwiseHDRParity=True))
        write(OUT/'parity.json',checks)
    transport=[]
    for arm in ARMS:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True))
        rows=read(f/'samples.json');check_stats(rows)
        for row in rows:
            assert all(row['statistics'][k]==0 for k in base.FAILURES),(arm,row['statistics'])
            assert row['statistics']['reuseInverseTests']>0
        transport.append(dict(arm=arm,strictTransportPassed=True,unchangedTolerances=True))
    write(OUT/'validation.json',transport)


def quality(e):
    for prefix in PREFIXES:
        f=e.launch('quality/'+prefix,e.cfg(prefix,'quality'))
        if prefix=='SSS':
            old=ORIGINAL/'round3/quality/spatial_r10'
            for a,b in zip(read(f/'samples.json'),read(old/'samples.json')):
                assert a['seed']==b['seed']
                assert np.array_equal(rgb(f/a['image']),rgb(old/b['image']))
            write(OUT/'sss-quality-parity.json',dict(seeds=SEEDS,bitwiseHDRParity=True))


def timing(e):
    for rep in range(3):
        order=PREFIXES[rep:]+PREFIXES[:rep]
        for prefix in order:e.launch(f'timing/{prefix}/{rep}',e.cfg(prefix,'timing',[]))
    write(OUT/'timings.json',{a:base.summarize([read(OUT/f'timing/{a}/{r}/timing.json')['samplesMs'] for r in range(3)]) for a in PREFIXES})


def probes(e):
    checks=[]
    for arm in ARMS:
        f=e.launch('neighbors/'+arm,e.cfg(arm,'diagnostics',SEEDS[:2]))
        check_stats(read(f/'samples.json'),True)
        c=e.cfg(arm,'diagnostics',PROBE_SEEDS);c.update(richProbe=True,captureHDR=True)
        f=e.launch('probes/'+arm,c);rows=read(f/'samples.json');check_stats(rows,True)
        q=OUT/'quality'/arm
        assert np.array_equal(rgb(f/rows[0]['image']),rgb(q/read(q/'samples.json')[0]['image']))
        for i,row in enumerate(rows):read_rounds(f/f'neighbors-{i:02d}.u32',row['neighbors'])
        checks.append(dict(arm=arm,bitwiseProbeHDRParity=True,roundBankContinuity=True,probeFrames=len(rows)))
        write(OUT/'probe-parity.json',checks)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','quality','timing','probes','all'],default='all');args=p.parse_args()
    m=prepare();e=Experiment(m)
    for phase,fn in [('validate',validation),('quality',quality),('timing',timing),('probes',probes)]:
        if args.phase in [phase,'all']:fn(e)
    if args.phase=='all':
        write(OUT/'render-completion.json',dict(complete=True,qualityFrames=8*len(PREFIXES),
            timingProcesses=3*len(PREFIXES),richProbeFrames=16*len(ARMS),referenceReused=True))
        e.progress('E1 schedule renders, intermediate outputs, timing and probes complete')


if __name__=='__main__':main()
