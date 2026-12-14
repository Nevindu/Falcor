"""Isolated causal controls for quilt RGB selection; no production changes."""
import argparse
from pathlib import Path
from datetime import datetime,timezone
import shutil
import numpy as np
import benchmark_quilt_tssa_motion as motion
import benchmark_quilt_view_ablation as base
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb

INV=motion.OUT/'analysis/red-speckle-investigation'
OUT=INV/'controls'

class Probe(motion.Experiment):
    def __init__(self):
        self.out=OUT;self.runtime=motion.RUNTIME
        OUT.mkdir(parents=True,exist_ok=True)
        for name in ['worker.py','cornell_box.pyscene','calibration.json']:
            if not (OUT/name).exists():shutil.copy2(motion.OUT/name,OUT/name)
            assert sha(OUT/name)==sha(motion.OUT/name)
        self.parent=read(motion.OUT/'manifest.json')
        if not (OUT/'plan.json').exists():
            write(OUT/'plan.json',dict(createdUTC=datetime.now(timezone.utc).isoformat(),
                referenceCampaign=str(motion.OUT),qualitySeeds=motion.SEEDS[:8],checkpoint=90,
                scope='Causal diagnostics at native resolution and frame90; not a newly optimized equal-time benchmark.',
                controls=['Archived TSSA/TSSS/PT31 frame90','TSSA same-seed replay','TSSA sampleDI=false',
                    'PT1','Initial luminance-RIS1 without reuse','Private final-round conditional RGB expectation'],
                trajectory='Identical complete 150-frame sequence. Capture only frame90 (+61mm). All first8 seeds paired.',
                conditional='Preserve original selected reservoirs and RNG/history; shade conditional RGB mean only after last round.',
                timing='Separate clean three-repeat150-frame trajectories for baseline and DI-out/conditional only; no profiling or captures.',
                storage='Retain controls only; old artifacts unchanged. No reservoir state dumps at native resolution.'))
        self.inputs={name:sha(OUT/name) for name in ['worker.py','cornell_box.pyscene','calibration.json','plan.json']}
        write(OUT/'script-provenance.json',dict(scriptSHA256=sha(Path(__file__)),runtime=str(self.runtime),inputs=self.inputs))
    def check_runtime(self):
        if self.runtime==motion.RUNTIME:expected=self.parent['runtimeHashes']
        else:expected=read(INV/'conditional-runtime-manifest.json')['runtimeHashes']
        assert runtime_hashes(self.runtime)==expected
        for name,digest in self.inputs.items():assert sha(OUT/name)==digest
    def progress(self,message):
        print(message,flush=True);write(OUT/'progress.json',dict(message=message,timeUTC=datetime.now(timezone.utc).isoformat()))
    def launch(self,label,cfg):
        self.runtime=Path(read(INV/'conditional-runtime-manifest.json')['runtime']) if cfg.get('conditionalRGB') else motion.RUNTIME
        base.DEPLOY=self.runtime
        return base.Campaign.launch(self,label,cfg)
    def config(self,variant,phase='quality',seeds=None,small=False):
        reuse=not variant.startswith('PT')
        spp=1 if reuse else int(variant[2:])
        c=super().cfg('TSSA-8' if reuse else 'PT',phase,spp,motion.SEEDS[:8] if seeds is None else seeds,small,
            streamScore=False,retainAll=True,checkpoints=[90],primaryCheckpoints=[90])
        c.update(variant=variant,conditionalRGB=variant=='conditional',campaign=str(OUT))
        o=c['options']
        if variant=='DI-out':o['reSTIRPathTracingOptions']['sampleDI']=False
        if variant=='RIS1':
            o['reSTIRPathTracingOptions']['useTemporalResampling']=False
            o['lightFieldOptions'].update(neighbors='None',rounds=1,quiltViewCount=1,neighborDiagnosticSamples=0)
        return c

def validate_di(e):
    p=OUT/'validation-di.json'
    if p.exists():return
    f=e.launch('validation/DI-out',e.config('DI-out','validation',[713,713],True))
    runs=read(f/'trajectories.json')
    for run in runs:
        for row in run['frames']:
            s=row['statistics'];assert all(s[k]==0 for k in base.FAILURES)
            assert s['reuseInverseTests']>0 and s['freshPaths']==s['targets']
    for a,b in zip(runs[0]['frames'],runs[1]['frames']):assert np.array_equal(rgb(f/a['image']),rgb(f/b['image']))
    write(p,dict(strictTransportPassed=True,repeatedTrajectoryBitwise=True))

def replay(e):
    f=e.launch('validation/baseline-native',e.config('baseline',seeds=motion.SEEDS[:1]))
    row=read(f/'trajectories.json')[0]['frames'][0]
    original=next(r for r in read(motion.OUT/'analysis/scores.json') if r['arm']=='TSSA-8' and r['seed']==motion.SEEDS[0] and r['frame']==90)
    assert sha(Path(original['path']))==original['sha256']
    assert np.array_equal(rgb(f/row['image']),rgb(Path(original['path'])))
    write(OUT/'replay.json',dict(nativeBaselineBitwise=True,image=str(f/row['image']),original=original['path']))

def conditional(e):
    manifest=INV/'conditional-runtime-manifest.json';assert manifest.exists(),'Private runtime not prepared'
    f=e.launch('validation/conditional',e.config('conditional','validation',[713,713],True))
    runs=read(f/'trajectories.json')
    original=read(motion.OUT/'validation/TSSA-8/trajectories.json')
    maxima=[];coeff=np.array([.299,.587,.114])
    for a,b in zip(runs[0]['frames'],original[0]['frames']):
        assert all(a['statistics'][k]==0 for k in base.FAILURES)
        assert a['statistics']==b['statistics'],'Private shading changed counters/history behavior'
        x=rgb(f/a['image']).astype('f8');y=rgb(motion.OUT/'validation/TSSA-8'/b['image']).astype('f8')
        dx=x@coeff;dy=y@coeff
        assert np.allclose(dx,dy,rtol=5e-5,atol=2e-5),(a['frame'],float(abs(dx-dy).max()))
        maxima.append(float(abs(dx-dy).max()))
    for a,b in zip(runs[0]['frames'],runs[1]['frames']):assert np.array_equal(rgb(f/a['image']),rgb(f/b['image']))
    write(OUT/'conditional-validation.json',dict(strictTransportPassed=True,statisticsIdentical=True,
        repeatedTrajectoryBitwise=True,shaderYMaxAbsDifferences=maxima,rendererTransportTolerancesUnchanged=True))
    return e.launch('quality/conditional',e.config('conditional'))

def timing(e):
    # Run only once external CPU image analysis has completed.
    variants=['baseline','DI-out','conditional','PT31','PT32'];paths={v:[] for v in variants}
    write(OUT/'timing-extension.json',dict(recordedUTC=datetime.now(timezone.utc).isoformat(),variants=variants,
        rationale='Conditional RGB reduced error in the prespecified diagnostic. Add contemporaneous PT31/PT32 timing to test its budget without selecting PT sample counts from quality results.',
        rule='Measure all three rotated repeats. If PT31<=conditional<PT32, retained original PT31 quality is the integer-spp under-budget comparison. Otherwise extend PT timing and render the newly matched PT sample count before any equal-time claim. One-checkpoint eight-seed diagnostic remains distinct from the original full16seed trajectory benchmark.'))
    for repeat in range(3):
        for v in variants[repeat:]+variants[:repeat]:
            cfg=e.config(v,'timing',[]);cfg['timingSeed']=910000000+repeat*1234567
            paths[v].append(e.launch(f'timing/{v}/{repeat}',cfg))
    write(OUT/'timing-summary.json',{v:motion.time_summary(p) for v,p in paths.items()})

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['existing-controls','conditional','timing'],required=True);args=p.parse_args();e=Probe()
    if args.phase=='existing-controls':
        validate_di(e);replay(e)
        for variant in ['DI-out','PT1','RIS1']:e.launch('quality/'+variant,e.config(variant))
    elif args.phase=='conditional':conditional(e)
    else:timing(e)

if __name__=='__main__':main()
