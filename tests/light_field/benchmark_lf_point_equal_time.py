"""Point-primary PrunedRace, separate DI, native Cornell equal-time campaign.

Explicit run freezes the renderer, validates point reuse and reference accumulation,
builds a split PT reference, matches integer PT SPP, and scores eight raw frames.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import numpy as np
import gris_32_tree_epi_uniform_equal_time as common
from gris_1_tree_equal_time import ROOT, SEEDS, METRICS, PrimaryScorer, provenance, read_json, write_json, sha
from gris_32_tree_equal_time import summarize_timing, select_pt_spp, metric_summary
from benchmark_uniform_selector_optimizations import read_rgb
from benchmark_lf_separate_di import configuration, idle

PREVIOUS = ROOT / 'build/lf-separate-di-prunedrace/20261013'
WORKER = Path(__file__).with_name('render_lf_point_equal_time.py')

class Campaign:
    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        if not (out/'manifest.json').exists():
            assert shutil.disk_usage(out).free > 10*1024**3
            old = read_json(PREVIOUS/'manifest.json')
            assert old['rendererProvenance'] == provenance()
            shutil.copytree(PREVIOUS/'runtime', out/'runtime', ignore=common.IGNORE)
            for name in ('calibration.json', 'cornell_box.pyscene'):
                shutil.copy2(PREVIOUS/name, out/name)
            base = read_json(PREVIOUS/'base.json')
            base['scene'] = str(out/'cornell_box.pyscene')
            base['options']['lightFieldOptions'].update(filter='Point', calibrationProfile=str(out/'calibration.json'))
            write_json(out/'base.json', base)
            for p in (Path(__file__), WORKER): shutil.copy2(p, out/p.name)
            m = dict(status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(),
                rendererProvenance=provenance(), runtimeHashes=old['runtimeHashes'], camera=old['camera'],
                controllerSHA256=sha(Path(__file__)), workerSHA256=sha(WORKER), preset=old['preset'],
                parent=str(PREVIOUS), dimensions=[1440,2560], filter='Point', separateDI=True,
                initialRISTarget='Luminance', seeds=list(SEEDS),
                referencePlan='Two independent 8192-SPP PT halves; assess split noise against 5% of measured RMSE and relRMSE.',
                timing='2 s preconditioning, 24 warmup, 16 timed frames, median of three process medians; rotating final verification.',
                timeError='frame ms * mean(per-seed error squared); MAPE in fractions, heuristic product')
            write_json(out/'manifest.json',m)
        self.manifest = read_json(out/'manifest.json')
        assert self.manifest['controllerSHA256']==sha(Path(__file__))
        assert self.manifest['workerSHA256']==sha(WORKER)
        self.base = read_json(out/'base.json')
        self.inputs = dict(referenceConfig=dict(camera=self.manifest['camera']))

    def cfg(self, method, phase, spp=1):
        return configuration(self.base, method, phase, spp)

    def launch(self, label, cfg):
        f = self.out/label
        if not (f/'completion.json').exists():
            assert not f.exists(), 'Incomplete process retained: '+str(f)
            idle()
            assert provenance()==self.manifest['rendererProvenance']
            f.mkdir(parents=True)
            write_json(f/'settings.json', cfg)
            write_json(self.out/'progress.json', dict(status='running', active=label))
            print('START', label, flush=True)
            env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
            env.update(LF_EQUAL_TIME_OUTPUT=str(f), LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),
                       FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
            begin=time.perf_counter()
            with (f/'process.log').open('w') as log:
                p=subprocess.run([str(self.out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
                    '--script',str(self.out/WORKER.name)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
            write_json(f/'process-result.json', dict(exitCode=p.returncode,seconds=time.perf_counter()-begin))
            assert p.returncode==0 and (f/'completion.json').exists(), 'Failed: '+str(f)
            print('PASS', label, flush=True)
        assert read_json(f/'settings.json')==cfg
        if cfg['phase']!='reference':
            common.audit(f,cfg,self.inputs)
        else:
            common.check_subset(read_json(f/'effective-properties.json'),{k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
            obs=read_json(f/'configuration.json')
            assert obs['accumulation']=='Double' and obs['dimensions']==cfg['dimensions'] and obs['scene']==cfg['scene']
            for k,v in self.manifest['camera'].items():
                if k!='aspectRatio' or cfg['dimensions']==[1440,2560]: assert obs['camera'][k]==v
            assert not obs['profilerEnabled'] and read_json(f/'device.json')==self.inputs['device']
        return f

    def validate(self):
        f=self.launch('validation/reuse',self.cfg('reuse','smoke'))
        for row in read_json(f/'samples.json'):
            s=row['statistics']
            for k in ('identityFailures','inverseFailures','repeatedIdentityFailures','reuseInverseFailures','reuseIdentityFailures','rejectedDeltaConnectionFailures'):
                assert s[k]==0,(k,s[k])
            assert s['reuseInverseTests']>0
        cfg=self.cfg('pt','smoke',64)
        f=self.launch('validation/pt-raw',cfg)
        raw=[read_rgb(f/r['image']).astype(np.float64) for r in read_json(f/'samples.json')]
        cfg['phase']='reference'
        f=self.launch('validation/pt-accumulated',cfg)
        observed=read_rgb(f/read_json(f/'reference.json')['image'])
        expected=(raw[0]+raw[1])*.5
        assert np.allclose(expected,observed,rtol=2e-7,atol=1e-7)
        write_json(self.out/'validation.json',dict(passed=True,transport='Point identity and inverse checks passed',
            accumulatorMaxError=float(np.max(np.abs(expected-observed))),
            primarySampling='Point sets filterZ to zero in initial generation and destination reuse; no primary jitter. Transport remains stochastic.'))

    def reference(self):
        halves=[]
        for i,start in enumerate((40000000,80000000)):
            cfg=self.cfg('pt','reference',64)
            cfg['seeds']=[start+104729*j for j in range(128)]
            f=self.launch(f'reference/half-{i}',cfg)
            halves.append(read_rgb(f/read_json(f/'reference.json')['image']).astype(np.float64))
        ref=(halves[0]+halves[1])*.5
        np.save(self.out/'reference-16384spp.npy',ref)
        protocol=dict(schema='interlaced-physical-subpixel-v2',shape=list(ref.shape),
            reference_rgb_float64_sha256=hashlib.sha256(ref.astype('<f8').tobytes()).hexdigest(),
            mape_floor=max(.01*float(ref.mean()),1e-20))
        scorer=PrimaryScorer(ref,protocol)
        noise=scorer(halves[0]) # (A-B)/2 estimates noise of the combined mean.
        write_json(self.out/'reference.json',dict(spp=16384,protocol=protocol,noise=noise,
            sha256=sha(self.out/'reference-16384spp.npy'),estimator='A=(8192 spp), B=(8192 spp), reference=(A+B)/2; noise=(A-B)/2'))
        return scorer,noise

    def timing(self,label,method,spp):
        f=self.launch(label,self.cfg(method,'timing',spp))
        row=read_json(f/'timing.json')
        assert len(row['samplesMs'])==16 and not row['profilerEnabled'] and not row['statisticsReadback']
        return row['samplesMs']

    def triple(self,label,method,spp):
        for attempt in range(2):
            r=summarize_timing([self.timing(f'{label}/attempt-{attempt}-{i}',method,spp) for i in range(3)])
            write_json(self.out/f'{label}/summary-{attempt}.json',r)
            if r['processMedianCv']<=.05: return r
        raise AssertionError('Unstable timing triplet: '+label)

    def rotation(self,label,spp):
        arms=[('reuse','reuse',1),('pt','pt',spp),('next','pt',spp+1)]
        rows={a:[] for a,_,_ in arms}
        for i in range(3):
            for a,m,s in arms[i:]+arms[:i]: rows[a].append(self.timing(f'{label}/{i}-{a}',m,s))
        summary={a:summarize_timing(v) for a,v in rows.items()}
        write_json(self.out/f'{label}/summary.json',summary)
        assert all(v['processMedianCv']<=.05 for v in summary.values()),'Unstable rotating timing'
        return summary

    def quality(self,method,spp,scorer):
        f=self.launch(f'quality/{method}-{spp}',self.cfg(method,'quality',spp))
        rows=[]
        samples=read_json(f/'samples.json')
        assert [r['seed'] for r in samples]==list(SEEDS)
        for r in samples:
            if method=='reuse':
                s=r['statistics']
                assert s['freshPaths']==s['targets']==11059200 and s['anchorShifts']==s['temporalDomains']==0
                assert s['ssatPrunedViewCutoff']==2 and s['ssatQueriesPerInteriorTarget']==63 and s['reuseCandidateSlots']==6
            image=f/r['image']
            rows.append(dict(seed=r['seed'],capture=str(image.relative_to(self.out)),sha256=sha(image),**scorer(read_rgb(image))))
        write_json(self.out/f'quality-{method}-{spp}.json',rows)
        return rows

    def run(self):
        self.validate()
        scorer,noise=self.reference()
        target=self.triple('timing/initial-reuse','reuse',1)
        selected=select_pt_spp(target['robustMedianMs'],lambda s:self.triple(f'timing/search-pt-{s}','pt',s))
        write_json(self.out/'initial-selection.json',selected)
        spp=selected['ptSpp']
        pre=[]
        for attempt in range(3):
            t=self.rotation(f'timing/pre-{attempt}',spp)
            pre.append(dict(spp=spp,timing=t))
            if t['pt']['robustMedianMs']<=t['reuse']['robustMedianMs']<t['next']['robustMedianMs']: break
            spp += -1 if t['pt']['robustMedianMs']>t['reuse']['robustMedianMs'] else 1
        write_json(self.out/'pre-calibration.json',pre)
        reuse=self.quality('reuse',1,scorer)
        pts={s:self.quality('pt',s,scorer) for s in (spp,spp+1)}
        final=self.rotation('timing/final',spp)
        if final['pt']['robustMedianMs']>final['reuse']['robustMedianMs']:
            spp-=1
            pts[spp]=self.quality('pt',spp,scorer)
            final=self.rotation('timing/conservative-final',spp)
        assert final['pt']['robustMedianMs']<=final['reuse']['robustMedianMs'],'No under-budget PT verified'
        rows={}
        for arm,perseed in (('reuse',reuse),('pt',pts[spp]),('next',pts[spp+1])):
            ms=final[arm]['robustMedianMs']
            rows[arm]=dict(frameMs=ms,spp=1 if arm=='reuse' else spp+(arm=='next'),perSeed=perseed,
                metrics=metric_summary(perseed),timeMeanSquaredError={k:ms*statistics.mean(r[k]**2 for r in perseed) for k in METRICS})
        fractions={k:noise[k]/min(r['metrics'][k]['mean'] for r in rows.values()) for k in ('rmse_subpixel','relrmse_subpixel')}
        ratio={k:rows['reuse']['timeMeanSquaredError'][k]/rows['pt']['timeMeanSquaredError'][k] for k in METRICS}
        result=dict(ptSpp=spp,rows=rows,timing=final,preCalibration=pre,referenceNoise=noise,
            referenceNoiseErrorFraction=fractions,referencePasses5Percent=all(v<=.05 for v in fractions.values()),
            utilizationPercent=100*rows['pt']['frameMs']/rows['reuse']['frameMs'],
            nextPtExceedsBudget=final['next']['robustMedianMs']>final['reuse']['robustMedianMs'],timeErrorReuseOverPT=ratio,
            paired={k:dict(reuseOverPt=rows['reuse']['metrics'][k]['mean']/rows['pt']['metrics'][k]['mean'],
                ptWins=sum(a[k]>b[k] for a,b in zip(reuse,pts[spp]))) for k in METRICS})
        write_json(self.out/'results.json',result)
        self.report(result)
        assert provenance()==self.manifest['rendererProvenance']
        assert all(sha(self.out/'runtime'/p)==h for p,h in self.manifest['runtimeHashes'].items())
        self.manifest.update(status='complete',finishedUTC=datetime.now(timezone.utc).isoformat(),runtimeUnchanged=True)
        write_json(self.out/'manifest.json',self.manifest)
        write_json(self.out/'progress.json',dict(status='complete'))
        print('COMPLETE',self.out,flush=True)

    def report(self,r):
        lines=['# Point-primary LF PrunedRace versus equal-time PT','',
            'Native CornellBox 1440x2560 interlaced LF. Point sampling gives each physical subpixel a fixed primary ray. One initial RIS tree (luminance target), three reuse rounds, six neighbours, Reconnection. Original Gaussian PrunedRace: X/Y offsets {-1,0,+1}, seven angular offsets {-3,...,+3}, 63 queries, spatial sigma 3, angular sigma 0.5, radius-one gather and historical +/-2 guarded enumeration envelope. Gaussian neighbour weights remain enabled. Direct lighting bypasses reservoirs and is added once to the full image. Temporal reuse, repurposing and decoupled shading are off.','',
            'Eight independent raw frames per setting, compared with a new point-filtered 16,384-SPP PT reference built from two independent 8192-SPP halves. No accumulation in measured methods. Timings exclude compilation, seed assignment, image capture and statistics readback; each process uses two seconds preconditioning, 24 warmup and 16 measured frames. Headline timing is the median of three process medians in rotating order.','',
            '| Method | SPP/trees | Frame ms | RMSE | relRMSE | MAPE % | T RMSE^2 | T relRMSE^2 | T MAPE^2 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm,x in r['rows'].items():
            e,t=x['metrics'],x['timeMeanSquaredError']
            lines.append(f"| {arm} | {x['spp']} | {x['frameMs']:.4f} | {e['rmse_subpixel']['mean']:.6f} | {e['relrmse_subpixel']['mean']:.6f} | {100*e['mape_subpixel']['mean']:.4f} | {t['rmse_subpixel']:.6f} | {t['relrmse_subpixel']:.6f} | {t['mape_subpixel']:.6f} |")
        lines+=['',f"PT budget utilization: {r['utilizationPercent']:.2f}%. Adjacent PT SPP exceeds budget in final verification: {r['nextPtExceedsBudget']}. All pre-calibration attempts are retained in results.json; adjacent-SPP quality is included for timing sensitivity.",'',
            'Errors are per physical RGB subpixel, not luminance. RMSE = sqrt(mean((I-R)^2)); relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE = mean(abs(I-R)/(R+epsilon)), epsilon = 0.01*mean(R). Table errors average the eight per-seed values. Time-error = milliseconds * mean(per-seed error squared); MAPE uses fractions and that product is heuristic.','',
            f"Split-reference noise / smallest measured error: RMSE {100*r['referenceNoiseErrorFraction']['rmse_subpixel']:.2f}%, relRMSE {100*r['referenceNoiseErrorFraction']['relrmse_subpixel']:.2f}%. Passes planned 5% gate: {r['referencePasses5Percent']}. No noise subtraction was applied.",'',
            'Point transport identity/inverse checks and a two-frame GPU accumulation versus CPU arithmetic-mean check passed. Source, deployed shaders, frozen binaries, effective options, camera and GPU were audited. This changes the LF measurement from the previous Gaussian-filtered campaign; cross-campaign error reductions are diagnostic, not an equal-estimand A/B comparison.','']
        (self.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['run'])
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    Campaign(a.output.resolve()).run()
