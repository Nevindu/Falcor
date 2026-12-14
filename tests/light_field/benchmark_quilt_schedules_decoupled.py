"""Decoupled SSS/ASS/SAS/SSA ordering with six neighbors and EPI support eight."""
import argparse,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import benchmark_quilt_count_decoupled as campaign
import analyze_quilt_count_decoupled as analysis
from prepare_quilt_count_decoupled import ROOT,BASE,SEEDS
from single_view_equal_time import read,write,sha,rgb,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes

PRIOR=ROOT/'build/lf-quilt-lambertian-support/20261029/angular-support-decoupled'
OUT=PRIOR.parent/'schedule-decoupled'
A=OUT/'analysis';HERE=Path(__file__).parent
ARMS={'SSS':(0,6),'ASS':(8,6),'SAS':(8,6),'SSA':(8,6)}
NEW_ARMS=['ASS','SAS'];REUSED={'SSS':'SSS','SSA':'SSA-8-6'}
SHADER=Path('shaders/ReSTIRPathTracing/LFReuse.cs.slang')
OLD='''    scheduledDisk.pureEPI = gRound == 2u && gQuiltDisk.viewCount > 1u;
    scheduledDisk.viewCount = scheduledDisk.pureEPI ? gQuiltDisk.viewCount : 1u;'''
NEW='''    // PRIVATE ordering experiment: viewCount = 1 + angular-round bitmask.
    uint angularRoundMask = gQuiltDisk.viewCount - 1u;
    scheduledDisk.pureEPI = ((angularRoundMask >> gRound) & 1u) != 0u;
    scheduledDisk.viewCount = scheduledDisk.pureEPI ? 9u : 1u;'''

def bind():
    campaign.OUT=OUT;campaign.ARMS=ARMS;campaign.ANALYZER=HERE/'analyze_quilt_schedules_decoupled.py'
    analysis.OUT=OUT;analysis.A=A;analysis.CACHE=A/'cache';analysis.ARMS=ARMS
    from analyze_quilt_schedules import paired
    analysis.paired=lambda a,b,contrasts=6:paired(a,b,6)

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists(),'Incomplete setup retained'
    assert read(PRIOR/'completion.json')['complete']
    expected=read(PRIOR/'manifest.json')['runtimeHashes'];OUT.mkdir(parents=True);A.mkdir()
    hashes={};changes={}
    for name in ['runtime','probe-runtime']:
        assert runtime_hashes(PRIOR/name)==expected[name]
        shutil.copytree(PRIOR/name,OUT/name,ignore=IGNORE)
        p=OUT/name/SHADER;s=p.read_text(encoding='utf-8');assert s.count(OLD)==1
        p.write_text(s.replace(OLD,NEW),encoding='utf-8')
        hashes[name]=runtime_hashes(OUT/name)
        changes[name]=[k for k,v in hashes[name].items() if expected[name].get(k)!=v]
        assert changes[name]==[str(SHADER)]
    for name in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json','private-build.json']:
        shutil.copy2(PRIOR/name,OUT/name)
    for name in ['pairs.npz','pairs.json']:shutil.copy2(PRIOR/'analysis'/name,A/name)
    for arm,old in REUSED.items():
        shutil.copytree(PRIOR/'analysis/samples'/old,A/'samples'/arm)
        for seed in SEEDS:
            r=read(PRIOR/f'analysis/captures/{old}/{seed}.json');r.update(arm=arm,reusedFrom=str(PRIOR/f'analysis/captures/{old}/{seed}.json'))
            write(A/f'captures/{arm}/{seed}.json',r)
        (OUT/'probes'/arm).mkdir(parents=True)
        for name in ['compact-probes.json','image-parity.json']:shutil.copy2(PRIOR/'probes'/old/name,OUT/'probes'/arm/name)
        shutil.copy2(PRIOR/'analysis'/f'output-correlation-{old}.json',A/f'output-correlation-{arm}.json')
    plan=dict(createdUTC=datetime.now(timezone.utc).isoformat(),arms=list(ARMS),newQuality=NEW_ARMS,reusedQuality=REUSED,
        decoupledShading=True,initialTrees=1,rounds=3,spatialNeighbors=6,angularNeighbors=6,spatialRadius=10,angularOtherViewSupport=8,
        dimensions=[4092,4092],views=66,spacingMeters=.018409167,temporal=False,accumulation=False,denoising=False,
        scene='Fully Lambertian Cornell, emission-only light',primaryEmissionSeparated=True,seeds=SEEDS,referenceSPP=32768,
        metrics='Full-quilt individual-frame linear RGB and Rec709 MSE/RMSE, time times MSE. Reservoir target Y601 diagnostic. Six pairwise comparisons per metric use Bonferroni t(15); reference-half sensitivity. No reference-noise subtraction.',
        timing='All four schedules freshly timed in three rotated processes,2s precondition,24warmup,16fenced frames; capture/profiling/diagnostic readbacks off; CV<=5%.',
        validation='Strict reduced transport for all four. Coupled/decoupled scalar conservation for ASS/SAS. Native SSS/SSA bitwise parity with retained captures. Probes verify initial reservoirs, round banks, per-round S/A selection and final RGB closure.',
        retention='One representative HDR per new arm; remaining new HDRs scored, hashed and compacted before removal. Delete only old schedule-e1/quality EXRs after preserving small previews; reports, metrics and references retained.',
        privatePatch=dict(before=OLD,after=NEW,control='quiltViewCount=1+sum((schedule[r]==A)<<r). Selector locally sets viewCount9 for angular or1 for spatial. All host round counts remain6. Production and interlaced rendering unchanged.'))
    write(OUT/'plan.json',plan)
    m=dict(parent=str(PRIOR),parentManifestSHA256=sha(PRIOR/'manifest.json'),runtimeHashes=hashes,changes=changes,
           inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']})
    write(OUT/'manifest.json',m);return m

class Experiment(campaign.Experiment):
    def __init__(self):self.out=OUT;self.manifest=prepare();self.runtime='runtime'
    def cfg(self,arm,phase,seeds=None,small=False,decoupled=True):
        c=super().cfg(arm,phase,seeds,small,decoupled)
        c['schedule']=arm
        c['options']['lightFieldOptions']['quiltViewCount']=1+sum((ch=='A')<<i for i,ch in enumerate(arm))
        return c

def validate(e):
    if (OUT/'validation.json').exists():return
    checks=[]
    for arm in ARMS:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True))
        for row in read(f/'samples.json'):
            st=row['statistics'];assert all(st[k]==0 for k in campaign.base.FAILURES),(arm,st)
            assert st['reuseInverseTests']>0 and st['temporalDomains']==0
        checks.append(dict(arm=arm,strictTransportPassed=True))
    for arm in NEW_ARMS:
        f=e.launch('validation/'+arm+'-coupled',e.cfg(arm,'validation',[713,714],True,False))
        for x,y in zip(read(OUT/f'validation/{arm}/samples.json'),read(f/'samples.json')):
            p=rgb(OUT/'validation'/arm/x['image']).astype('f8');q=rgb(f/y['image']).astype('f8')
            assert np.allclose(p@[.299,.587,.114],q@[.299,.587,.114],rtol=5e-5,atol=2e-5)
            assert all(y['statistics'][k]==0 for k in campaign.base.FAILURES)
        checks.append(dict(arm=arm,scalarConservation=True))
    for arm in REUSED:
        f=e.launch('parity/'+arm,e.cfg(arm,'quality',SEEDS[:1]))
        p=f/read(f/'samples.json')[0]['image'];old=read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']
        assert np.array_equal(rgb(p),rgb(Path(old['path']))),(arm,'Parity failed')
        checks.append(dict(arm=arm,nativeBitwiseParity=True,source=old['path'],freshSHA256=sha(p)))
    write(OUT/'validation.json',dict(passed=True,checks=checks,tolerancesUnchanged=True))

def quality(e):
    if (OUT/'quality-complete.json').exists():return
    campaign.analysis('--prepare')
    for arm in NEW_ARMS:
        campaign.compact(e,arm,'pilot/'+arm,SEEDS[:1]);campaign.compact(e,arm,'quality/'+arm,SEEDS[1:])
    campaign.analysis('--quality-summary')
    write(OUT/'quality-complete.json',dict(complete=True,newFrames=32,reusedFrames=32))

def timing(e):
    if (OUT/'timings.json').exists():return
    arms=list(ARMS)
    for rep in range(3):
        order=arms[rep:]+arms[:rep]
        for arm in order:e.launch(f'timing/{arm}/{rep}',e.cfg(arm,'timing',[]))
    r={a:campaign.base.summarize([read(OUT/f'timing/{a}/{i}/timing.json')['samplesMs'] for i in range(3)]) for a in arms}
    assert all(v['processMedianCV']<=.05 for v in r.values()),'Timing unstable'
    write(OUT/'timings.json',r)

def probes(e):
    if (OUT/'probes-complete.json').exists():return
    for arm in NEW_ARMS:
        f=e.launch('probes/'+arm,e.cfg(arm,'diagnostics'))
        if (f/'image-parity.json').exists():continue
        p=f/read(f/'samples.json')[0]['image'];old=read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']
        assert np.array_equal(rgb(p),rgb(Path(old['path'])))
        assert not list(f.glob('*.reservoirs.bin'))
        campaign.analysis('--compact-probes',arm)
        write(f/'image-parity.json',dict(bitwiseParity=True,source=old['path'],duplicateSHA256=sha(p)))
        analysis.safe_unlink(p,OUT/'probes')
    write(OUT/'probes-complete.json',dict(complete=True,newFrames=32,reusedFrames=32))

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',default='all',choices=['prepare','validate','quality','timing','probes','report','all']);args=p.parse_args()
    bind();e=Experiment()
    for name,fn in [('validate',validate),('quality',quality),('timing',timing),('probes',probes)]:
        if args.phase in [name,'all']:fn(e)
    if args.phase in ['report','all']:
        campaign.analysis('--report');e.check_runtime()
        for name in ['benchmark_quilt_schedules_decoupled.py','analyze_quilt_schedules_decoupled.py','benchmark_quilt_count_decoupled.py','analyze_quilt_count_decoupled.py']:
            shutil.copy2(HERE/name,OUT/name)
        for name in ['reference.npy','noise.npy']:
            if (A/'cache'/name).exists():analysis.safe_unlink(A/'cache'/name,A/'cache')
        write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html')))
        e.progress('Decoupled schedule ordering benchmark complete')

if __name__=='__main__':main()
