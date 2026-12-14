"""Quick SAA/SSAA extension with 16 paired seeds and reused SSA/reference."""
import argparse,shutil
from pathlib import Path
from datetime import datetime,timezone
import benchmark_quilt_schedules_decoupled as previous
import benchmark_quilt_count_decoupled as campaign
import analyze_quilt_count_decoupled as core
from prepare_quilt_count_decoupled import ROOT,BASE,SEEDS
from single_view_equal_time import read,write,sha,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes

PRIOR=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled'
OUT=PRIOR.parent/'double-angular-decoupled';A=OUT/'analysis';HERE=Path(__file__).parent
ARMS={'SSA':(8,6),'SAA':(8,6),'SSAA':(8,6)};NEW_ARMS=['SAA','SSAA']

def bind():
    previous.OUT=OUT;previous.A=A;previous.ARMS=ARMS;previous.NEW_ARMS=NEW_ARMS;previous.REUSED={'SSA':'SSA'}
    campaign.OUT=OUT;campaign.ARMS=ARMS;campaign.ANALYZER=HERE/'analyze_quilt_double_angular.py'
    core.OUT=OUT;core.A=A;core.CACHE=A/'cache';core.ARMS=ARMS
    from analyze_quilt_schedules import paired
    core.paired=lambda a,b,contrasts=3:paired(a,b,3)

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists(),'Incomplete preparation retained'
    assert read(PRIOR/'completion.json')['complete'];OUT.mkdir(parents=True);A.mkdir()
    expected=read(PRIOR/'manifest.json')['runtimeHashes']
    for name in ['runtime','probe-runtime']:
        assert runtime_hashes(PRIOR/name)==expected[name]
        shutil.copytree(PRIOR/name,OUT/name,ignore=IGNORE)
        assert runtime_hashes(OUT/name)==expected[name]
    for name in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json','private-build.json']:
        shutil.copy2(PRIOR/name,OUT/name)
    for name in ['pairs.npz','pairs.json','output-correlation-SSA.json']:shutil.copy2(PRIOR/'analysis'/name,A/name)
    for name in ['samples','captures']:shutil.copytree(PRIOR/'analysis'/name/'SSA',A/name/'SSA')
    (OUT/'probes/SSA').mkdir(parents=True)
    for name in ['compact-probes.json','image-parity.json']:shutil.copy2(PRIOR/'probes/SSA'/name,OUT/'probes/SSA'/name)
    plan=dict(createdUTC=datetime.now(timezone.utc).isoformat(),arms={a:len(a) for a in ARMS},newQuality=NEW_ARMS,reusedQuality=['SSA'],
        scene='Fully Lambertian Cornell, emission-only light',dimensions=[4092,4092],views=66,spacingMeters=.018409167,
        trees=1,decoupledShading=True,temporal=False,accumulation=False,denoising=False,primaryEmissionSeparated=True,
        neighborsEveryRound=6,spatialRadius=10,angularOtherViewSupport=8,seeds=SEEDS,referenceSPP=32768,
        runtime='Exact existing private schedule-mask runtime, no shader or production changes. Four-round quilt dispatch and final-round shading already supported.',
        design='SAA vs SSA changes the middle pass at fixed three-round budget. SSAA vs SSA adds a fourth angular round: higher work, not equal candidate budget. Report cost and time*MSE, not a measured equal-time comparison.',
        metrics='Linear HDR full-quilt RGB/Rec709 MSE/RMSE and time*MSE. Three paired comparisons per metric, Bonferroni t(15). Independent reference halves; no reference-noise subtraction.',
        correlation='16 paired seeds. Incoming source, shifted-before-MIS and weighted neighbor correlation at every round; fixed interior surface cohort. Output same-plane angular lags1,2,4,8 and within-view lags1,4,10; per-location seed centering and jackknife intervals. Variance-equivalent neighbor count is not literal independent-path count.',
        validation='Strict reduced transport, scalar conservation for both new arms, native SSA image parity. Dynamic 3/4-round compact probes. Initial paths, shared spatial prefixes, SSA-to-SSAA first-three-round reservoir parity, bank continuity, correct six-neighbor S/A selection and final decoupled RGB closure.',
        timing='Fresh three rotated processes per schedule,2s precondition,24warmup,16fenced frames; no captures/profiling/readbacks; CV<=5%.',
        storage='Reuse reference and SSA data. Keep one new full HDR per arm, all metrics and compact samples/probes; delete only new scratch HDRs after scoring. No old benchmark deletion requested.')
    write(OUT/'plan.json',plan)
    m=dict(parent=str(PRIOR),parentManifestSHA256=sha(PRIOR/'manifest.json'),runtimeHashes=expected,
           inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']})
    write(OUT/'manifest.json',m);return m

class Experiment(previous.Experiment):
    def __init__(self):self.out=OUT;self.manifest=prepare();self.runtime='runtime'
    def cfg(self,arm,phase,seeds=None,small=False,decoupled=True):
        c=super().cfg(arm,phase,seeds,small,decoupled)
        c['options']['lightFieldOptions']['rounds']=len(arm)
        return c

def quality(e):
    if (OUT/'quality-complete.json').exists():return
    campaign.analysis('--prepare')
    for arm in NEW_ARMS:
        campaign.compact(e,arm,'pilot/'+arm,SEEDS[:1]);campaign.compact(e,arm,'quality/'+arm,SEEDS[1:])
    campaign.analysis('--quality-summary')
    write(OUT/'quality-complete.json',dict(complete=True,newFrames=32,reusedFrames=16))

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',default='all',choices=['prepare','validate','quality','timing','probes','report','all']);args=p.parse_args()
    bind();e=Experiment()
    for name,fn in [('validate',previous.validate),('quality',quality),('timing',previous.timing),('probes',previous.probes)]:
        if args.phase in [name,'all']:fn(e)
    if (OUT/'probes-complete.json').exists():write(OUT/'probes-complete.json',dict(complete=True,newFrames=32,reusedFrames=16,rounds={a:len(a) for a in ARMS}))
    if args.phase in ['report','all']:
        campaign.analysis('--report');e.check_runtime()
        for name in ['benchmark_quilt_double_angular.py','analyze_quilt_double_angular.py','benchmark_quilt_schedules_decoupled.py','analyze_quilt_schedules_decoupled.py','benchmark_quilt_count_decoupled.py','analyze_quilt_count_decoupled.py']:
            shutil.copy2(HERE/name,OUT/name)
        for name in ['reference.npy','noise.npy']:
            if (A/'cache'/name).exists():core.safe_unlink(A/'cache'/name,A/'cache')
        write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html')))
        e.progress('SAA/SSAA decoupled benchmark complete')

if __name__=='__main__':main()
