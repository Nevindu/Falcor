"""SSA angular support / count experiment; compact 16-seed captures."""
import argparse,copy,json,shutil,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import benchmark_quilt_view_ablation as base
from single_view_equal_time import read,write,sha,rgb
from benchmark_quilt_pure_epi import runtime_hashes
from prepare_quilt_count_decoupled import OUT,PREVIOUS,BASE,QUAL,ROOT,ARMS,SEEDS,STRIDE,RECORD_WORDS

HERE=Path(__file__).parent
ANALYZER=HERE/'analyze_quilt_count_decoupled.py'

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    build=read(OUT/'private-build.json')
    worker=(PREVIOUS/'worker.py').read_text()
    worker=worker.replace('import time\n','import time\nimport subprocess\n')
    worker=worker.replace("else:\n    rows = []",'''else:
    compact = None
    if cfg.get('compactQuality'):
        compact = subprocess.Popen([cfg['analysisPython'], cfg['analyzer'], '--server'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    rows = []''')
    marker="            row['image'] = capture(f'sample-{i:02d}')"
    assert worker.count(marker)==1
    worker=worker.replace(marker,marker+'''
            if compact:
                message=dict(image=str(out/row['image']), seed=seed, arm=cfg['arm'], retain=seed==cfg['firstSeed'], allowDelete=True)
                compact.stdin.write(json.dumps(message)+'\\n');compact.stdin.flush()
                reply=compact.stdout.readline()
                assert reply, 'Compact analyzer terminated before acknowledging capture'
                row['compact']=json.loads(reply)
                assert row['compact']['ok'],row['compact']''')
    marker="        save('samples.json', rows)\nsave('completion.json'"
    assert worker.count(marker)==1
    worker=worker.replace(marker,"        save('samples.json', rows)\n    if compact:\n        compact.stdin.close()\n        assert compact.wait()==0\nsave('completion.json'")
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    plan=dict(arms=ARMS,decoupled=True,schedule='SSA or SSS control',spatialPassNeighbors=6,spatialRadius=10,
        initialTrees=1,rounds=3,temporal=False,dimensions=[4092,4092],views=66,spacingMeters=.018409167,
        scene='Fully Lambertian Cornell; emission-only light',primaryEmissionSeparated=True,seeds=SEEDS,
        selection='N counts other views. Existing centered/clamped in-bounds window. K distinct samples without replacement. Nearest-window tie convention unchanged (N=1 favors previous view unless bounds require next). No visibility refill or same-view fallback. Missing geometric slots preserve requested-K compensation.',
        validation='All arms strict reduced transport. K=1/8 coupled-vs-decoupled scalar conservation. Native 8/6 bitwise parity against saved decoupled. Compact probes reconstruct final RGB and preserve both S rounds bitwise across all arms.',
        metrics='Full-quilt individual-frame linear RGB MSE/RMSE primary; Rec709 luminance secondary. Fixed emission mask. All 21 paired comparisons in each metric use Bonferroni t(15). Independent reference halves; no noise subtraction.',
        contrasts='1/1 vs8/1: support at K1. 8/1 vs8/6 vs8/8: count at N8. 1/1->2/2->4/4->8/8 changes both. SSS is six spatial neighbors in all rounds.',
        diminishingReturns='For 8/6->8/8, use predeclared 1% RGB MSE practical margin, paired one-sided 95% bound. Time x MSE and error/time frontier are descriptive, not measured equal-time averaging.',
        timing='Three rotated processes per arm; 2 s preconditioning, 24 warmup, 16 fenced frames. No captures/probes/statistics. Median of process medians; CV<=5%; rerun only unstable attempts.',
        reuse='16k reference and all 16 saved decoupled 8/6 captures after parity. Fresh timing for every arm. No new matched PT arms.',
        reference='Pilot all new first-seed frames with 16k reference. If any pilot reference noise/RGB RMSE exceeds4.75%, refine to32k before remaining seeds. Final primary gate5%. Keep independent halves and all original batches.',
        compact='One retained full HDR per new arm; every discarded new capture first gets hashed/scored and a saved compact output sample. Keep per-seed metrics, views, pair samples, rich 2045-target probes. Never delete archived files.',
        correlation='Fixed deterministic subset of existing same-plane pixel pairs at angular lags1,2,4,8 and within-view lags1,4,10. 16 seeds, per-location centering and seed-jackknife intervals. Incoming neighbors use fixed geometry cohort and include zero contributions; K1 pair correlation is undefined.',
        storage='Expected retained 2-3GiB plus temporary0.75GiB analysis reference cache,0.5GiB build backup, and up to2.1GiB reference refinement. No full reservoir dumps.')
    write(OUT/'plan.json',plan)
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),runtimeHashes=build['runtimeHashes'],
        buildSHA256=sha(OUT/'private-build.json'),previousManifestSHA256=sha(PREVIOUS/'manifest.json'),
        inputs={n:sha(OUT/n) for n in ['plan.json','worker.py','cornell_box.pyscene','calibration.json']})
    write(OUT/'manifest.json',m)
    shutil.copy2(PREVIOUS/'reference-level.json',OUT/'reference-level.json')
    return m

class Experiment:
    def __init__(self):self.out=OUT;self.manifest=prepare();self.runtime='runtime'
    def check_runtime(self):
        assert runtime_hashes(OUT/self.runtime)==self.manifest['runtimeHashes'][self.runtime]
        for n,h in self.manifest['inputs'].items():assert sha(OUT/n)==h
    def progress(self,msg):
        print(msg,flush=True);write(OUT/'progress.json',dict(message=msg,timeUTC=datetime.now(timezone.utc).isoformat()))
    def cfg(self,arm,phase,seeds=None,small=False,decoupled=True):
        n,k=ARMS[arm];c=copy.deepcopy(read(QUAL/'settings.json'));c.pop('seed',None)
        c.update(arm=arm,method='reuse',phase=phase,scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092],
            seeds=SEEDS if seeds is None else seeds,warmup=24,measured=16,firstSeed=SEEDS[0])
        o=c['options'];o['reSTIRPathTracingOptions'].update(useDecoupledShading=decoupled,useTemporalResampling=False)
        o['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),quiltViewCount=n+1,spatialNeighbors=6,angularNeighbors=k,
            validateTransport=phase=='validation',neighborDiagnosticSamples=65300 if phase=='diagnostics' else 0,measureReuseSuccess=phase=='diagnostics')
        if phase=='diagnostics':c.update(richProbe=True,captureHDR=True)
        return c
    def launch(self,label,c):
        self.runtime='probe-runtime' if c.get('richProbe') else 'runtime';base.DEPLOY=OUT/self.runtime
        return base.Campaign.launch(self,label,c)

def validate(e):
    if (OUT/'validation.json').exists():return
    checks=[]
    for arm in ARMS:
        f=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True))
        for r in read(f/'samples.json'):
            s=r['statistics'];assert all(s[k]==0 for k in base.FAILURES),(arm,s)
            assert s['reuseInverseTests']>0 and s['temporalDomains']==0
        checks.append(dict(arm=arm,strictTransportPassed=True))
    for arm in ['SSA-1-1','SSA-8-8']:
        f=e.launch('validation/'+arm+'-coupled',e.cfg(arm,'validation',[713,714],True,False))
        on=OUT/'validation'/arm
        for a,b in zip(read(on/'samples.json'),read(f/'samples.json')):
            x=rgb(on/a['image']).astype('f8');y=rgb(f/b['image']).astype('f8')
            assert np.allclose(x@[.299,.587,.114],y@[.299,.587,.114],rtol=5e-5,atol=2e-5)
            assert all(b['statistics'][k]==0 for k in base.FAILURES)
        checks.append(dict(arm=arm,coupledScalarConservation=True))
    f=e.launch('parity/SSA-8-6',e.cfg('SSA-8-6','quality',SEEDS[:1]))
    a=f/read(f/'samples.json')[0]['image'];q=read(QUAL/'capture.json');b=QUAL/q['image']
    assert np.array_equal(rgb(a),rgb(b)),'Native K6 parity failed'
    assert read(OUT/'native-device-camera.json')==read(PREVIOUS/'native-device-camera.json')
    checks.append(dict(arm='SSA-8-6',nativeBitwiseParity=True,archived=str(b),fresh=str(a)))
    write(OUT/'validation.json',dict(passed=True,checks=checks,tolerancesUnchanged=True))
    e.progress('Count validation and native 8/6 parity passed')

def analysis(*args):subprocess.run([sys.executable,str(ANALYZER),*args],cwd=ROOT,check=True)

def compact(e,arm,label,seeds):
    c=e.cfg(arm,'quality',seeds);c.update(compactQuality=True,analysisPython=sys.executable,analyzer=str(ANALYZER))
    return e.launch(label,c)

def quality(e):
    if (OUT/'quality-complete.json').exists():return
    analysis('--prepare')
    for arm in ARMS:
        if arm!='SSA-8-6':compact(e,arm,'pilot/'+arm,SEEDS[:1])
    analysis('--reuse')
    if not (OUT/'reference-decision.json').exists():
        pilots=[read(OUT/f'analysis/captures/{arm}/{SEEDS[0]}.json') for arm in ARMS]
        ratio=max(np.sqrt(r['metrics']['RGB']['noise']/r['metrics']['RGB']['mse']) for r in pilots)
        write(OUT/'reference-decision.json',dict(maxPilotNoiseFraction=float(ratio),refine=bool(ratio>.0475),threshold=.0475))
    if read(OUT/'reference-decision.json')['refine'] and read(OUT/'reference-level.json')['spp']==16384:
        e.progress('Refining reused reference to32k before remaining quality captures')
        level=read(OUT/'reference-level.json')
        for h in range(2):
            for b in range(8,16):
                c=e.cfg('SSA-8-6','reference',[3000000000+200000000*h+10000000*(b-8)+104729*i for i in range(16)])
                c['method']='pt';c['options'].update(useReSTIRPT=False,samplesPerPixel=64)
                c['options']['lightFieldOptions'].update(neighbors='None',rounds=1,validateTransport=False)
                f=e.launch(f'reference/half{h}/batch{b}',c);level['halves'][h].append(str(f))
        level['spp']=32768;write(OUT/'reference-level.json',level)
        analysis('--prepare');analysis('--rescore-pilots');analysis('--reuse')
    for arm in ARMS:
        if arm!='SSA-8-6':compact(e,arm,'quality/'+arm,SEEDS[1:])
    write(OUT/'quality-complete.json',dict(complete=True,seeds=SEEDS,arms=ARMS))
    analysis('--quality-summary')

def timing(e):
    if (OUT/'timings.json').exists():return
    arms=list(ARMS);result={}
    for rep in range(3):
        shift=[0,3,5][rep]
        for arm in arms[shift:]+arms[:shift]:e.launch(f'timing/{arm}/{rep}',e.cfg(arm,'timing',[]))
    for arm in arms:
        result[arm]=base.summarize([read(OUT/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)])
        assert result[arm]['processMedianCV']<=.05,(arm,'Timing unstable')
    write(OUT/'timings.json',result)

def probes(e):
    if (OUT/'probes-complete.json').exists():return
    for arm in ARMS:
        c=e.cfg(arm,'diagnostics');f=e.launch('probes/'+arm,c)
        if (f/'image-parity.json').exists() and (f/'compact-probes.json').exists():continue
        sample=read(f/'samples.json')[0];before=read(OUT/f'analysis/captures/{arm}/{SEEDS[0]}.json')
        assert np.array_equal(rgb(f/sample['image']),rgb(Path(before['source']['path']))),(arm,'Probe parity')
        assert not list(f.glob('*.reservoirs.bin')),'Unexpected large dump'
        analysis('--compact-probes',arm)
        duplicate=(f/sample['image']).resolve()
        assert duplicate.is_relative_to((OUT/'probes').resolve())
        write(f/'image-parity.json',dict(bitwiseParity=True,duplicateSHA256=sha(duplicate),retainedImage=before['source']['path']))
        duplicate.unlink()
    write(OUT/'probes-complete.json',dict(complete=True,frames=16*len(ARMS)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','quality','timing','probes','all'],default='all');args=p.parse_args();e=Experiment()
    if args.phase=='prepare':return
    if args.phase in ['validate','all']:validate(e)
    if args.phase in ['quality','all']:quality(e)
    if args.phase in ['timing','all']:timing(e)
    if args.phase in ['probes','all']:probes(e)
    if args.phase=='all':
        analysis('--report');e.check_runtime()
        for name in ['benchmark_quilt_count_decoupled.py','prepare_quilt_count_decoupled.py','analyze_quilt_count_decoupled.py','repair_quilt_count_reference.py']:
            shutil.copy2(HERE/name,OUT/name)
        cache=OUT/'analysis/cache'
        removed=[]
        for name in ['reference.npy','noise.npy']:
            p=(cache/name).resolve();assert p.is_relative_to(cache.resolve())
            if p.exists():
                removed.append(dict(path=str(p),bytes=p.stat().st_size));p.unlink()
        write(OUT/'temporary-cache-cleanup.json',dict(removed=removed,originalReferenceBatchesPreserved=True))
        write(OUT/'completion.json',dict(complete=True,report=str(OUT/'analysis/report.html')))
        e.progress('SSA N/K decoupled benchmark complete')

if __name__=='__main__':main()
