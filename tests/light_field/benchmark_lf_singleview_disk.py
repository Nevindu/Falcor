"""Native point-filtered LF: PrunedRace and single-view disk proposals +/- geometry.

Explicit validate/run launches sequential renders. Each selector gets its own
integer-SPP PT match; captures and diagnostic readback are outside timing.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics
import numpy as np
import benchmark_lf_point_equal_time as parent
from gris_1_tree_equal_time import ROOT, DEPLOY, SEEDS, METRICS, PrimaryScorer, provenance, read_json, write_json, sha
from gris_32_tree_equal_time import summarize_timing, metric_summary
from benchmark_uniform_selector_optimizations import read_rgb

PREVIOUS = ROOT/'build/lf-point-prunedrace/20261013'
WORKER = Path(__file__).with_name('render_lf_singleview_disk.py')
parent.WORKER = WORKER
ARMS = ('pruned', 'disk', 'gated')
INVALID = np.uint32(0xffffffff)


class Campaign(parent.Campaign):
    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        if not (out/'manifest.json').exists():
            assert shutil.disk_usage(out).free > 12*1024**3
            old = read_json(PREVIOUS/'manifest.json')
            shutil.copytree(DEPLOY, out/'runtime', ignore=parent.common.IGNORE)
            for name in ('calibration.json', 'cornell_box.pyscene', 'reference-16384spp.npy', 'reference.json'):
                shutil.copy2(PREVIOUS/name, out/name)
            base = read_json(PREVIOUS/'base.json')
            base['scene'] = str(out/'cornell_box.pyscene')
            base['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
            write_json(out/'base.json',base)
            for p in (Path(__file__), WORKER, Path(parent.__file__),
                      ROOT/'tests/light_field/benchmark_lf_separate_di.py',
                      ROOT/'tests/light_field/gris_1_tree_equal_time.py',
                      ROOT/'tests/light_field/gris_32_tree_equal_time.py',
                      Path(parent.common.__file__)):
                shutil.copy2(p,out/p.name)
            hashes=provenance()
            for rel in hashes:
                if Path(rel).parts[0]=='Source':
                    dst=out/'source-snapshot'/rel
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(ROOT/rel,dst)
            m=dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
                rendererProvenance=hashes,controllerSHA256=sha(Path(__file__)),workerSHA256=sha(WORKER),
                runtimeHashes={str(p.relative_to(out/'runtime')):sha(p) for p in parent.common.runtime_files(out/'runtime')},
                camera=old['camera'],parent=str(PREVIOUS),dimensions=[1440,2560],seeds=list(SEEDS),
                conditions='Point LF; 1 luminance RIS tree; 3 rounds; 6 proposal slots; Reconnection; separate DI; temporal, repurposing and decoupled shading OFF.',
                disk='Single-view 8192-offset RG8Snorm disk table, random start plus six consecutive entries; radius 10 panel pixels; horizontal offsets scaled by 3; truncation, duplicates and self proposals retained; out-of-bounds rejected without refill.',
                geometry='Valid initial-primary hits; shading normal dot >= 0.5; abs(radialDepthTarget-radialDepthSource) < 0.1*radialDepthTarget, relative to common base camera origin; no extra rays.',
                reference='Reused validated point-filtered 16384-SPP reference; require fresh default-selector and PT regression against original captures.',
                timing='2 seconds preconditioning, 24 warmup, 16 measured frames; median of three process medians, rotating final verification; under-budget PT and adjacent SPP.',
                quality='Eight raw frames per setting, physical-subpixel v2 metrics; no accumulation or luminance conversion.',
                timeError='frame ms * mean(per-seed error squared); fractional MAPE product is heuristic')
            write_json(out/'manifest.json',m)
        self.manifest=read_json(out/'manifest.json')
        assert self.manifest['controllerSHA256']==sha(Path(__file__))
        assert self.manifest['workerSHA256']==sha(WORKER)
        self.base=read_json(out/'base.json')
        self.inputs=dict(referenceConfig=dict(camera=self.manifest['camera']))

    def cfg(self, method, phase, spp=1):
        cfg=parent.configuration(self.base,'pt' if method=='pt' else 'reuse',phase,spp)
        cfg['variant']=method
        lf=cfg['options']['lightFieldOptions']
        lf.update(randomDiskGuiding='None',randomDiskSampling='Distinct',randomDiskGeometry='None',
                  measureReuseSuccess=phase in ('smoke','diagnostic'),
                  neighborDiagnosticSamples=6435 if phase=='smoke' and method!='pt' else (2048 if phase=='diagnostic' else 0))
        if method in ('disk','gated'):
            lf.update(neighbors='RandomScreenDisk',spatialNeighbors=6,angularNeighbors=0,spatialRadius=10.,
                jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool',ssatSampler='Race',ssatPrunedViewCutoff=6,
                randomDiskSampling='SingleView',randomDiskGeometry='SingleView' if method=='gated' else 'None')
        if phase=='diagnostic': cfg['seeds']=list(SEEDS[:2])
        return cfg

    def ids(self, folder, sample):
        n=sample['neighbors']
        return np.fromfile(folder/Path(n['path']).name,dtype='<u4').reshape(n['rounds'],n['sampleCount'],n['slots'])

    def geometry_check(self, disk, gated, full=False):
        records=[]
        for a,b in zip(read_json(disk/'samples.json'),read_json(gated/'samples.json')):
            proposals,selected=self.ids(disk,a),self.ids(gated,b)
            kept=selected!=INVALID
            assert np.all((selected==proposals)|~kept), 'Geometry changed a proposal instead of rejecting it'
            n=b['neighbors']; filename=gated/Path(n['path']).name
            targets=np.fromfile(str(filename)+'.compat-target.f32',dtype='<f4').reshape(n['sampleCount'],6)
            sources=np.fromfile(str(filename)+'.compat-source.f32',dtype='<f4').reshape(*selected.shape,6)
            assert n['compatibilityGeometry']=='InitialPrimaryHit'
            center=np.array(self.manifest['camera']['position'],dtype=np.float32)
            def gate(src):
                td=np.sqrt(np.sum((targets[:,:3]-center)**2,axis=-1))[None,:,None]
                sd=np.sqrt(np.sum((src[...,:3]-center)**2,axis=-1))
                normal=np.sum(targets[None,:,None,3:]*src[...,3:],axis=-1)
                return (np.sum(targets[:,3:]**2,axis=-1)[None,:,None]>0)&(np.sum(src[...,3:]**2,axis=-1)>0)&(normal>=.5)&(np.abs(td-sd)<.1*td)
            assert np.all(gate(sources)[kept]), 'Accepted source violates single-view geometry'
            if full:
                assert n['sampleStride']==1 and n['sampleCount']==n['targetCount']
                valid=proposals!=INVALID
                expected=valid & gate(targets[np.where(valid,proposals,0)])
                assert np.array_equal(kept,expected), 'GPU rejection differs from full CPU primary-geometry oracle'
            records.append(dict(seed=a['seed'],slots=int(selected.size),accepted=int(kept.sum()),
                rejectedByGate=int(((proposals!=INVALID)&~kept).sum()),outOfBounds=int((proposals==INVALID).sum()),
                primaryHitFraction=float(np.mean(np.sum(targets[:,3:]**2,axis=-1)>0)),fullOracle=full))
        return records

    def validate(self):
        folders={}
        for arm in ARMS:
            f=self.launch('validation/'+arm,self.cfg(arm,'smoke'))
            folders[arm]=f
            for row in read_json(f/'samples.json'):
                s=row['statistics']
                for k in ('identityFailures','inverseFailures','repeatedIdentityFailures','reuseInverseFailures','reuseIdentityFailures','rejectedDeltaConnectionFailures'):
                    assert s[k]==0,(arm,k,s[k])
                assert s['reuseInverseTests']>0
                assert s['neighborProposalSlots']==6435*6*3
                assert s['neighborAcceptedSlots']+s['neighborGeometryRejected']+s['neighborOutOfBounds']==s['neighborProposalSlots']
        records=self.geometry_check(folders['disk'],folders['gated'],full=True)
        assert any(x['rejectedByGate']>0 and x['accepted']>0 for x in records)
        self.launch('validation/pt',self.cfg('pt','smoke',4))
        write_json(self.out/'validation.json',dict(passed=True,geometry=records,
            transport='Three selectors: initial and reuse identity/inverse checks, two seeds, no failures.',
            geometryOracle='Every small-image proposal checked against captured primary geometry; no replacement or refill.'))

    def reference(self):
        r=read_json(self.out/'reference.json')
        assert sha(self.out/'reference-16384spp.npy')==r['sha256']
        return PrimaryScorer(np.load(self.out/'reference-16384spp.npy'),r['protocol']),r['noise']

    def quality(self,method,spp,scorer):
        f=self.launch(f'quality/{method}-{spp}',self.cfg(method,'quality',spp))
        samples=read_json(f/'samples.json')
        assert [r['seed'] for r in samples]==list(SEEDS)
        rows=[]
        for i,r in enumerate(samples):
            if method!='pt':
                s=r['statistics']
                assert s['freshPaths']==s['targets']==11059200 and s['anchorShifts']==s['temporalDomains']==0
                assert s['reuseCandidateSlots']==6
                assert not s['reuseSuccessMeasured']
                if method=='gated':
                    assert s['diskPrimaryGeometry']=='InitialPrimaryHit' and s['compatibilityHitBytes']==11059200*24
                    assert s['jointCacheBytes']==s['jointCacheBuildsThisFrame']==0
                if method=='pruned': assert s['ssatQueriesPerInteriorTarget']==63 and s['ssatPrunedViewCutoff']==2
            image=f/r['image']; rgb=read_rgb(image)
            regression=None
            if method=='pruned' or (method=='pt' and spp==21):
                old=PREVIOUS/'quality'/('reuse-1' if method=='pruned' else 'pt-21')/r['image']
                regression=bool(np.array_equal(rgb,read_rgb(old)))
                assert regression,'Default rendering changed: '+str(image)
            rows.append(dict(seed=r['seed'],capture=str(image.relative_to(self.out)),sha256=sha(image),
                previousCaptureBitwiseEqual=regression,**scorer(rgb)))
        write_json(self.out/f'quality-{method}-{spp}.json',rows)
        return rows

    def diagnostics(self):
        folders={a:self.launch('diagnostic/'+a,self.cfg(a,'diagnostic')) for a in ARMS}
        geometry=self.geometry_check(folders['disk'],folders['gated'])
        records={}
        for arm,f in folders.items():
            records[arm]=[]
            for r in read_json(f/'samples.json'):
                s=r['statistics']; ids=self.ids(f,r); valid=ids!=INVALID
                n=r['neighbors']; dest=(np.arange(n['sampleCount'],dtype=np.int64)*n['sampleStride'])[None,:,None]
                safe=np.where(valid,ids,0).astype(np.int64)
                dx=(safe%4320-dest%4320)/3; dy=safe//4320-dest//4320
                records[arm].append(dict(seed=r['seed'],statistics=s,
                    meanAcceptedSlots=s['neighborAcceptedSlots']/(s['targets']*3),
                    geometryRejectionFraction=s['neighborGeometryRejected']/s['neighborProposalSlots'],
                    outOfBoundsFraction=s['neighborOutOfBounds']/s['neighborProposalSlots'],
                    forwardPositiveFraction=s['reuseForwardPositive']/max(1,s['reuseForwardShifts']),
                    reversePositiveFraction=s['reuseReversePositive']/max(1,s['reuseReverseShifts']),
                    sampledMeanScreenDistance=float(np.mean(np.sqrt(dx[valid]**2+dy[valid]**2))),
                    sampledSelfFraction=float(np.mean((safe==dest)[valid])),
                    sampledSameColorFraction=float(np.mean((safe%3==dest%3)[valid]))))
        result=dict(geometry=geometry,records=records)
        write_json(self.out/'diagnostics.json',result)
        return result

    def rotation_arm(self,label,arm,spp):
        choices=[('reuse',arm,1),('pt','pt',spp),('next','pt',spp+1)]
        rows={a:[] for a,_,_ in choices}
        for i in range(3):
            for a,m,s in choices[i:]+choices[:i]: rows[a].append(self.timing(f'{label}/{i}-{a}',m,s))
        summary={a:summarize_timing(v) for a,v in rows.items()}
        write_json(self.out/f'{label}/summary.json',summary)
        assert all(v['processMedianCv']<=.05 for v in summary.values()), 'Unstable rotating timing'
        return summary

    def run(self):
        self.validate()
        scorer,noise=self.reference()
        # These fresh images also verify compatibility with the reused reference.
        quality={'pruned':self.quality('pruned',1,scorer)}
        pts={21:self.quality('pt',21,scorer)}
        diagnostics=self.diagnostics()
        results={}
        for arm in ARMS:
            target=self.triple(f'timing/{arm}/initial',arm,1)['robustMedianMs']
            # Prior measured slope is a starting guess only. The rotating runs
            # below determine the actual accepted integer SPP boundary.
            spp=max(1,min(127,round(target/3.45)))
            calibrations=[]
            for attempt in range(8):
                t=self.rotation_arm(f'timing/{arm}/calibrate-{attempt}',arm,spp)
                calibrations.append(dict(spp=spp,timing=t))
                budget=t['reuse']['robustMedianMs']
                if t['pt']['robustMedianMs']<=budget<t['next']['robustMedianMs']: break
                step=-1 if t['pt']['robustMedianMs']>budget else 1
                spp+=step
                assert 1<=spp<128
            else: raise AssertionError('No stable PT boundary: '+arm)
            if arm not in quality: quality[arm]=self.quality(arm,1,scorer)
            for s in (spp,spp+1):
                if s not in pts: pts[s]=self.quality('pt',s,scorer)
            final=self.rotation_arm(f'timing/{arm}/final',arm,spp)
            # If noise moves the boundary down, conservatively reduce PT; do
            # not use an over-budget PT result as the headline comparison.
            if final['pt']['robustMedianMs']>final['reuse']['robustMedianMs']:
                spp-=1
                if spp not in pts: pts[spp]=self.quality('pt',spp,scorer)
                final=self.rotation_arm(f'timing/{arm}/conservative-final',arm,spp)
            assert final['pt']['robustMedianMs']<=final['reuse']['robustMedianMs']
            rows={}
            for name,perseed in (('reuse',quality[arm]),('pt',pts[spp]),('next',pts[spp+1])):
                ms=final[name]['robustMedianMs']
                rows[name]=dict(frameMs=ms,spp=1 if name=='reuse' else spp+(name=='next'),perSeed=perseed,
                    metrics=metric_summary(perseed),timeMeanSquaredError={k:ms*statistics.mean(r[k]**2 for r in perseed) for k in METRICS})
            fractions={k:noise[k]/min(r['metrics'][k]['mean'] for r in rows.values()) for k in ('rmse_subpixel','relrmse_subpixel')}
            result=dict(ptSpp=spp,rows=rows,timing=final,calibrations=calibrations,
                utilizationPercent=100*rows['pt']['frameMs']/rows['reuse']['frameMs'],
                nextPtExceedsBudget=final['next']['robustMedianMs']>final['reuse']['robustMedianMs'],
                referenceNoise=noise,referenceNoiseErrorFraction=fractions,referencePasses5Percent=all(v<=.05 for v in fractions.values()),
                timeErrorReuseOverPT={k:rows['reuse']['timeMeanSquaredError'][k]/rows['pt']['timeMeanSquaredError'][k] for k in METRICS},
                paired={k:dict(reuseOverPt=rows['reuse']['metrics'][k]['mean']/rows['pt']['metrics'][k]['mean'],
                    ptWins=sum(a[k]>b[k] for a,b in zip(quality[arm],pts[spp]))) for k in METRICS})
            results[arm]=result
            write_json(self.out/'results.json',dict(arms=results,diagnostics=diagnostics))
            self.report(results,diagnostics)
            print('ARM COMPLETE',arm,'PT',spp,'time',rows['reuse']['frameMs'],flush=True)
        assert provenance()==self.manifest['rendererProvenance']
        assert all(sha(self.out/'runtime'/p)==h for p,h in self.manifest['runtimeHashes'].items())
        self.manifest.update(status='complete',finishedUTC=datetime.now(timezone.utc).isoformat(),runtimeUnchanged=True)
        write_json(self.out/'manifest.json',self.manifest)
        write_json(self.out/'progress.json',dict(status='complete'))
        print('COMPLETE',self.out,flush=True)

    def report(self,results,diagnostics):
        lines=['# LF single-view neighbor selection: equal-time CornellBox','',
            self.manifest['conditions'], '', self.manifest['disk'], '', self.manifest['geometry'],'',
            'Native 1440x2560. Direct lighting is outside reservoirs and retained in the final image. All colors and LF views are eligible. PrunedRace retains original Gaussian sigma 3 spatial / 0.5 angular, X/Y offsets {-1,0,+1}, 63 queries, +/-2 guarded enumeration envelope. Disk has no angular or EPI restriction. Six proposals can yield fewer than six accepted neighbors; geometry rejects without refill.', '',
            '| Method | Trees / PT SPP | Frame ms | RMSE | relRMSE | MAPE % | T RMSE^2 | T relRMSE^2 | T MAPE^2 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm,r in results.items():
            for name,x in r['rows'].items():
                e,t=x['metrics'],x['timeMeanSquaredError']
                label=arm if name=='reuse' else f'{arm}: PT'+(' adjacent' if name=='next' else '')
                lines.append(f"| {label} | {x['spp']} | {x['frameMs']:.4f} | {e['rmse_subpixel']['mean']:.6f} | {e['relrmse_subpixel']['mean']:.6f} | {100*e['mape_subpixel']['mean']:.4f} | {t['rmse_subpixel']:.6f} | {t['relrmse_subpixel']:.6f} | {t['mape_subpixel']:.6f} |")
        lines+=['','Eight independent raw frames per method, same seeds. Errors are means of per-frame physical R/G/B subpixel errors, not luminance. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=0.01*mean(R). Time-error=milliseconds*mean(per-frame error squared). MAPE uses fractions and that time product is heuristic. No reference-noise subtraction.','',self.manifest['timing'],'']
        for arm,r in results.items():
            lines.append(f"{arm}: PT {r['ptSpp']} SPP uses {r['utilizationPercent']:.2f}% of budget; adjacent PT exceeds budget: {r['nextPtExceedsBudget']}. Split-reference noise / smallest measured error: RMSE {100*r['referenceNoiseErrorFraction']['rmse_subpixel']:.2f}%, relRMSE {100*r['referenceNoiseErrorFraction']['relrmse_subpixel']:.2f}%; passes 5% gate: {r['referencePasses5Percent']}.")
        lines+=['','| Selection diagnostics (two seeds) | Accepted / 6 proposals | Geometry rejection % | Forward positive % | Reverse positive % | Mean screen distance (panel px) |','|---|---:|---:|---:|---:|---:|']
        for arm,records in diagnostics['records'].items():
            avg=lambda k:statistics.mean(x[k] for x in records)
            lines.append(f"| {arm} | {avg('meanAcceptedSlots'):.3f} | {100*avg('geometryRejectionFraction'):.2f} | {100*avg('forwardPositiveFraction'):.2f} | {100*avg('reversePositiveFraction'):.2f} | {avg('sampledMeanScreenDistance'):.3f} |")
        lines+=['','Diagnostics are separate, untimed renders. Positive-shift fractions are conditional on attempted shifts, not a direct measure of estimator variance or independence. Geometry rejection can save shift work but also reduce reuse. The gated selector caches 24 bytes of initial-primary geometry per subpixel (265,420,800 bytes native); no additional ray query or per-round geometry rebuild. The ungated disk does not allocate this cache.','',
            'Validation: CPU option validation; GPU offset-table, boundary, no-refill and geometry checks; existing disk and estimator regression tests; renderer identity/inverse checks for all selectors; full small-image CPU geometry oracle; native retained-ID/no-refill check. Fresh PrunedRace and PT21 captures are required to be bitwise identical to the previous point campaign, allowing reuse of its validated 16,384-SPP reference. Timed runs disable diagnostic instrumentation. Frozen binaries, shaders, source, effective options, camera and GPU are audited.','',
            'This isolates neighbor selection within LF. It does not make adjacent LF subpixels share the single-view camera or identical primary rays. Disk radius and geometry thresholds are fixed for this experiment, not tuned for Cornell. The random-offset sequence structure matches single-view sampling, while LF retains its dedicated per-target selection RNG and LF estimator.','']
        (self.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['validate','run'])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); campaign=Campaign(a.output.resolve())
    campaign.validate() if a.phase=='validate' else campaign.run()
