"""Extend the validated decoupled SSA campaign; never alter archived run data."""
import argparse, copy, shutil, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import benchmark_quilt_count_decoupled as campaign
import analyze_quilt_count_decoupled as analysis
from prepare_quilt_count_decoupled import OUT as PRIOR, BASE, ROOT, ARMS as OLD_ARMS, SEEDS
from single_view_equal_time import read, write, sha, rgb, IGNORE
from benchmark_quilt_pure_epi import runtime_hashes

OUT=ROOT/'build/lf-quilt-lambertian-support/20261029/angular-support-decoupled'
NEW_ARMS={f'SSA-{n}-6':(n,6) for n in [6,12,16,32,65]}
ARMS={**OLD_ARMS,**NEW_ARMS}
SUPPORT=[f'SSA-{n}-6' for n in [6,8,12,16,32,65]]
A=OUT/'analysis'
HERE=Path(__file__).parent

def bind():
    campaign.OUT=OUT;campaign.ARMS=ARMS
    campaign.ANALYZER=HERE/'analyze_quilt_support_decoupled.py'
    analysis.OUT=OUT;analysis.ARMS=ARMS;analysis.A=A;analysis.CACHE=A/'cache'
    # The extended consolidated family contains 12 configurations, hence 66 contrasts.
    from analyze_quilt_schedules import paired
    analysis.paired=lambda a,b,contrasts=66: paired(a,b,66)

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists(), 'Incomplete preparation retained for inspection'
    assert read(PRIOR/'completion.json')['complete'] and read(PRIOR/'validation.json')['passed']
    expected=read(PRIOR/'manifest.json')['runtimeHashes']
    OUT.mkdir(parents=True);A.mkdir()
    for kind in ['runtime','probe-runtime']:
        assert runtime_hashes(PRIOR/kind)==expected[kind]
        shutil.copytree(PRIOR/kind,OUT/kind,ignore=IGNORE)
        assert runtime_hashes(OUT/kind)==expected[kind]
    for name in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','private-build.json','native-device-camera.json']:
        shutil.copy2(PRIOR/name,OUT/name)
    for name in ['pairs.npz','pairs.json']:
        shutil.copy2(PRIOR/'analysis'/name,A/name)
    provenance={}
    for arm in OLD_ARMS:
        for directory in ['captures','samples']:
            shutil.copytree(PRIOR/'analysis'/directory/arm,A/directory/arm)
        # Small manifests refer to immutable compressed probes in the previous campaign.
        dest=OUT/'probes'/arm;dest.mkdir(parents=True)
        for name in ['compact-probes.json','image-parity.json']:
            shutil.copy2(PRIOR/'probes'/arm/name,dest/name)
        shutil.copy2(PRIOR/'analysis'/f'output-correlation-{arm}.json',A/f'output-correlation-{arm}.json')
        provenance[arm]=dict(quality='reused all 16 seed scores and compact samples',source=str(PRIOR),
                            referenceFingerprint=sha(PRIOR/'reference-level.json'))
    write(OUT/'reuse.json',provenance)
    plan=dict(createdUTC=datetime.now(timezone.utc).isoformat(),newArms=NEW_ARMS,reusedArms=OLD_ARMS,
        scene='Fully Lambertian Cornell; emission-only light',dimensions=[4092,4092],views=66,spacingMeters=.018409167,
        trees=1,schedule='S S A; SSS control',spatialNeighbors=6,spatialRadius=10,angularNeighborsForSupportSweep=6,
        decoupledShading=True,temporal=False,accumulation=False,denoising=False,primaryEmissionSeparated=True,
        seeds=SEEDS,referenceSPP=32768,reference='Reuse exact audited independent halves from previous decoupled campaign',
        quality='Render only N=6,12,16,32,65 at K=6. Reuse all seven previous decoupled configurations, including N8/K6 without quality rerender.',
        metrics='Full-quilt linear RGB and Rec709 MSE/RMSE; time multiplied by both MSE metrics. Y601 diagnostic retained. RGB primary; luminance secondary. Full-quilt denominator, emission mask fixed.',
        statistics='21 Bonferroni paired t(15) comparisons for SSS plus six fixed-K supports; consolidated 12-arm family uses66. Compare reference halves. No reference-noise subtraction.',
        timing='Fresh three-process timing for new support arms plus SSS and8/6 timing-only bridges; all other timings reused, explicitly dated. 2s precondition,24warmup,16fenced frames per process; CV<=5%.',
        probes='Same 2045 target probes and fixed output-correlation pairs as prior experiment. Verify first two spatial rounds, SS inputs, distinct angular neighbors, underfilled slots, weighted RGB closure and probe image parity.',
        retention='One full first-seed HDR per new arm; score/hash/save compact pixel samples before deleting other new HDRs. Remove superseded coupled ssa-support/quality EXRs only; preserve reports, metrics, references and preview images.',
        consolidation='One report for fixed-six support sweep and variable-neighbor ablations; legacy coupled results linked separately, never mixed into decoupled statistics.')
    write(OUT/'plan.json',plan)
    m=dict(parent=str(PRIOR),parentManifestSHA256=sha(PRIOR/'manifest.json'),runtimeHashes=expected,
           inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']})
    write(OUT/'manifest.json',m)
    return m

class Experiment(campaign.Experiment):
    def __init__(self):self.out=OUT;self.manifest=prepare();self.runtime='runtime'

def validate(e):
    if (OUT/'validation.json').exists():return
    checks=[]
    for arm in NEW_ARMS:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True))
        for row in read(f/'samples.json'):
            s=row['statistics'];assert all(s[k]==0 for k in campaign.base.FAILURES),(arm,s)
            assert s['reuseInverseTests']>0 and s['temporalDomains']==0
        checks.append(dict(arm=arm,strictTransportPassed=True))
    write(OUT/'validation.json',dict(passed=True,newChecks=checks,unchangedRuntimeHashes=True,
        reusedValidation=str(PRIOR/'validation.json'),unchangedTolerances=True))

def quality(e):
    if (OUT/'quality-complete.json').exists():return
    campaign.analysis('--prepare')
    for arm in NEW_ARMS:
        campaign.compact(e,arm,'pilot/'+arm,SEEDS[:1])
        campaign.compact(e,arm,'quality/'+arm,SEEDS[1:])
    campaign.analysis('--quality-summary')
    write(OUT/'quality-complete.json',dict(complete=True,newFrames=80,reusedFrames=112))

def timing(e):
    if (OUT/'timings.json').exists():return
    arms=['SSS','SSA-8-6',*NEW_ARMS]
    result=copy.deepcopy(read(PRIOR/'timings.json'))
    for rep in range(3):
        shift=[0,3,5][rep]
        for arm in arms[shift:]+arms[:shift]:e.launch(f'timing/{arm}/{rep}',e.cfg(arm,'timing',[]))
    for arm in arms:
        result[arm]=campaign.base.summarize([read(OUT/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)])
        assert result[arm]['processMedianCV']<=.05,(arm,'Unstable timing')
    bridge={a:dict(oldMs=read(PRIOR/'timings.json')[a]['medianMs'],newMs=result[a]['medianMs']) for a in ['SSS','SSA-8-6']}
    for a,v in bridge.items():v['relativeDrift']=v['newMs']/v['oldMs']-1
    write(OUT/'timing-bridge.json',bridge)
    # If timing changed materially, refresh the remaining controls for a fair consolidated table.
    refresh=any(abs(v['relativeDrift'])>.05 for v in bridge.values())
    if refresh:
        for arm in [a for a in OLD_ARMS if a not in arms]:
            for rep in range(3):e.launch(f'timing/{arm}/{rep}',e.cfg(arm,'timing',[]))
            result[arm]=campaign.base.summarize([read(OUT/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)])
            assert result[arm]['processMedianCV']<=.05
    write(OUT/'timing-provenance.json',{a:dict(source=str(OUT if a in arms or refresh else PRIOR),fresh=a in arms or refresh) for a in ARMS})
    write(OUT/'timings.json',result)

def probes(e):
    if (OUT/'probes-complete.json').exists():return
    for arm in NEW_ARMS:
        f=e.launch('probes/'+arm,e.cfg(arm,'diagnostics'))
        if (f/'image-parity.json').exists():continue
        row=read(f/'samples.json')[0];old=read(A/f'captures/{arm}/{SEEDS[0]}.json')
        p=f/row['image'];assert np.array_equal(rgb(p),rgb(Path(old['source']['path'])))
        assert not list(f.glob('*.reservoirs.bin'))
        campaign.analysis('--compact-probes',arm)
        write(f/'image-parity.json',dict(bitwiseParity=True,duplicateSHA256=sha(p),retainedImage=old['source']['path']))
        analysis.safe_unlink(p,OUT/'probes')
    write(OUT/'probes-complete.json',dict(complete=True,newProbeFrames=80,reusedProbeFrames=112))

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',default='all',choices=['prepare','validate','quality','timing','probes','report','all']);args=p.parse_args()
    bind();e=Experiment()
    for name,fn in [('validate',validate),('quality',quality),('timing',timing),('probes',probes)]:
        if args.phase in [name,'all']:fn(e)
    if args.phase in ['report','all']:
        campaign.analysis('--report');e.check_runtime()
        for name in ['benchmark_quilt_support_decoupled.py','analyze_quilt_support_decoupled.py','benchmark_quilt_count_decoupled.py','analyze_quilt_count_decoupled.py']:
            shutil.copy2(HERE/name,OUT/name)
        for name in ['reference.npy','noise.npy']:
            if (A/'cache'/name).exists():analysis.safe_unlink(A/'cache'/name,A/'cache')
        write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html')))
        e.progress('Consolidated decoupled angular support benchmark complete')

if __name__=='__main__':main()
