"""Decoupled one-tree SSS against freshly bracketed conventional PT."""
import argparse,copy,shutil,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import benchmark_quilt_view_ablation as base
from benchmark_quilt_pure_epi import runtime_hashes
from prepare_quilt_count_decoupled import SEEDS
from single_view_equal_time import read,write,sha,rgb

ROOT=base.ROOT
PRIOR=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled'
PTPRIOR=PRIOR.parent/'ssa8-decoupled-matched-pt'
OUT=PRIOR.parent/'sss-decoupled-matched-pt';A=OUT/'analysis';RUNTIME=PRIOR/'runtime'
ANALYZER=Path(__file__).with_name('analyze_quilt_sss_matched_pt.py')

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists();assert shutil.disk_usage(ROOT).free>5*2**30
    expected=read(PRIOR/'manifest.json')['runtimeHashes']['runtime'];assert runtime_hashes(RUNTIME)==expected
    OUT.mkdir(parents=True);A.mkdir()
    for name in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json']:
        shutil.copy2(PRIOR/name,OUT/name)
    for name in ['pairs.npz','pairs.json']:shutil.copy2(PRIOR/'analysis'/name,A/name)
    provenance={}
    for kind in ['samples','captures']:
        shutil.copytree(PRIOR/'analysis'/kind/'SSS',A/kind/'SSS')
        for p in (A/kind/'SSS').glob('*'):provenance[str(p.relative_to(A))]=sha(p)
    plan=dict(scene='Fully Lambertian Cornell; emission-only light',dimensions=[4092,4092],views=66,spacingMeters=.018409167,
        schedule='SSS',trees=1,rounds=3,neighborsEveryRound=6,spatialRadius=10,angularReuse=False,decoupledShading=True,
        temporal=False,accumulation=False,denoising=False,primaryEmissionSeparated=True,bounces=6,RR=True,NEE=True,MIS=True,
        seeds=SEEDS,referenceSPP=32768,
        matching='Largest measured integer PT SPP inside SSS full-frame budget, plus next integer above. Start at28 from prior timings; choose bracket only from fresh timing. Up to five corrections before and after quality. No interpolated error.',
        timing='Three rotated processes each for SSS/PT n/PT n+1, before and after quality. Each2s preconditioning,24warmup,16 fenced complete frames. No captures/profiling/readbacks. CV and pre/post SSS drift<=5%.',
        quality='Reuse16 SSS full-quilt scores and compact samples at the identical32k reference fingerprint after native first-seed bitwise parity. Reuse available PT HDRs only after native parity and hash verification; score against same32k reference. Render only missing PT SPP.',
        statistics='Linear RGB MSE primary, Rec709 MSE secondary; all three pairwise comparisons times two metrics form one Bonferroni family of6 using paired t(15). Independent reference-half sensitivity. Reference-noise/RGB RMSE<=5%. No noise subtraction.',
        validation='Frozen private schedule runtime, no renderer edits. Strict reduced SSS transport; first-seed SSS and PT28 bitwise parity. Scene/material/device/camera and effective settings audited.',
        storage='Preserve all older artifacts and reference. New scratch PT HDRs scored and hashed before removal; retain first HDR per new SPP, per-seed scores and compact arrays. Approximately1GiB temporary reference cache and under1GiB new retained output.')
    write(OUT/'plan.json',plan)
    m=dict(runtime=str(RUNTIME),runtimeHashes=expected,sourceManifestSHA256=sha(PRIOR/'manifest.json'),
        inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']},
        reusedSSSFiles=provenance)
    write(OUT/'manifest.json',m);return m

class Experiment:
    def __init__(self):self.out=OUT;self.manifest=prepare()
    def progress(self,msg):
        print(msg,flush=True);write(OUT/'progress.json',dict(message=msg,timeUTC=datetime.now(timezone.utc).isoformat()))
    def check_runtime(self):
        assert runtime_hashes(RUNTIME)==self.manifest['runtimeHashes']
        for n,h in self.manifest['inputs'].items():assert sha(OUT/n)==h
    def cfg(self,arm,phase,spp=1,seeds=None,small=False):
        c=copy.deepcopy(read(PRIOR/'timing/SSS/0/settings.json'));pt=arm!='SSS'
        c.update(arm=arm,method='pt' if pt else 'reuse',phase=phase,seeds=SEEDS if seeds is None else seeds,
            scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092])
        c.pop('schedule',None);o=c['options'];o.update(samplesPerPixel=spp,fixedSeed=900000,useReSTIRPT=not pt)
        o['reSTIRPathTracingOptions'].update(useDecoupledShading=not pt,useTemporalResampling=False)
        lf=o['lightFieldOptions'];lf.update(calibrationProfile=str(OUT/'calibration.json'),validateTransport=phase=='validation' and not pt)
        if pt:lf.update(neighbors='None',rounds=1,quiltViewCount=0)
        else:assert spp==1
        return c
    def launch(self,label,cfg):
        base.DEPLOY=RUNTIME;return base.Campaign.launch(self,label,cfg)
    def rotation(self,label,spp):
        arms=[('SSS',1),('pt',spp),('next',spp+1)];runs={a:[] for a,_ in arms}
        for rep in range(3):
            for key,n in arms[rep:]+arms[:rep]:
                arm='SSS' if key=='SSS' else f'PT-{n}'
                f=self.launch(f'{label}/{key}/{rep}',self.cfg(arm,'timing',n,[]));runs[key].append(read(f/'timing.json')['samplesMs'])
        t={k:base.summarize(v) for k,v in runs.items()}
        assert all(v['processMedianCV']<=.05 for v in t.values()),('Unstable timing',label,t)
        return t

def validate(e):
    if (OUT/'validation.json').exists():return
    f=e.launch('validation/SSS',e.cfg('SSS','validation',seeds=[713,714],small=True))
    for row in read(f/'samples.json'):
        s=row['statistics'];assert all(s[k]==0 for k in base.FAILURES) and s['reuseInverseTests']>0
        assert s['temporalDomains']==0 and s['reuseCandidateSlots']==6
    checks=[]
    targets=[('SSS',1,Path(read(A/f'captures/SSS/{SEEDS[0]}.json')['source']['path'])),
        ('PT-28',28,Path(read(PTPRIOR/'quality-sources.json')['PT-28'][0]['path']))]
    for arm,n,old in targets:
        f=e.launch('parity/'+arm,e.cfg(arm,'quality',n,SEEDS[:1]));p=f/read(f/'samples.json')[0]['image']
        assert np.array_equal(rgb(old),rgb(p)),('Native parity',arm)
        checks.append(dict(arm=arm,bitwiseParity=True,source=str(old),sha256=sha(p)))
    write(OUT/'validation.json',dict(passed=True,strictTransport=True,tolerancesUnchanged=True,checks=checks))

def analysis(*args):subprocess.run([sys.executable,str(ANALYZER),*args],cwd=ROOT,check=True)

def quality(e,n):
    sources=read(PTPRIOR/'quality-sources.json');analysis('--prepare')
    for spp in [n,n+1]:
        arm=f'PT-{spp}'
        if all((A/f'captures/{arm}/{seed}.json').exists() for seed in SEEDS):continue
        if arm in sources and all(Path(r['path']).exists() for r in sources[arm]):
            analysis('--reuse-pt',str(spp))
        else:
            c=e.cfg(arm,'quality',spp);c.update(compactQuality=True,analysisPython=sys.executable,analyzer=str(ANALYZER))
            e.launch('quality/'+arm,c)

def run(e):
    validate(e)
    if not (OUT/'pre-calibration.json').exists():
        n=28;attempts=[]
        for attempt in range(5):
            t=e.rotation(f'timing/pre-{attempt}',n);attempts.append(dict(spp=n,timing=t));write(OUT/'pre-attempts.json',attempts)
            if t['pt']['medianMs']<=t['SSS']['medianMs']<t['next']['medianMs']:break
            n+=-1 if t['pt']['medianMs']>t['SSS']['medianMs'] else 1
            assert 1<=n<128
        else:raise RuntimeError('Pre-quality bracket unstable')
        write(OUT/'pre-calibration.json',dict(spp=n,timing=t))
    pre=read(OUT/'pre-calibration.json');n=pre['spp']
    if not (OUT/'matching.json').exists():
        attempts=[]
        for attempt in range(5):
            quality(e,n);t=e.rotation(f'timing/post-{attempt}',n)
            drift=abs(t['SSS']['medianMs']/pre['timing']['SSS']['medianMs']-1)
            attempts.append(dict(spp=n,timing=t,drift=drift));write(OUT/'post-attempts.json',attempts)
            assert drift<=.05,('SSS frame-time drift',drift)
            if t['pt']['medianMs']<=t['SSS']['medianMs']<t['next']['medianMs']:break
            n+=-1 if t['pt']['medianMs']>t['SSS']['medianMs'] else 1
            assert 1<=n<128
        else:raise RuntimeError('Post-quality bracket unstable')
        write(OUT/'matching.json',dict(spp=n,nextSpp=n+1,timing=t,SSSFrameDriftFraction=drift,
            utilizationPercent=100*t['pt']['medianMs']/t['SSS']['medianMs'],unusedMs=t['SSS']['medianMs']-t['pt']['medianMs']))
    analysis('--report');e.check_runtime()
    for p in [Path(__file__),ANALYZER]:shutil.copy2(p,OUT/p.name)
    from analyze_quilt_count_decoupled import safe_unlink
    for name in ['reference.npy','noise.npy']:
        if (A/'cache'/name).exists():safe_unlink(A/'cache'/name,A/'cache')
    write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html')));e.progress('SSS matched-time PT complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','validate','run'],default='run');args=p.parse_args();e=Experiment()
    if args.phase=='validate':validate(e)
    elif args.phase=='run':run(e)
