"""Verify complete cache A/B evidence and summarize production and diagnostic times."""
import argparse
from pathlib import Path
import statistics
import time
import numpy as np
from benchmark_fast_sa_view_cache import read,write,sha,REPO,BUILD,CPP


def report(out):
    for phase in ('validation','timing','profile'): assert read(out/(phase+'-complete.json'))['complete']
    m=read(out/'manifest.json'); bm=read(out/'build-manifest.json')
    for runtime,hashes in bm['runtimeHashes'].items():
        for p,h in hashes.items(): assert sha(out/runtime/p)==h,p
    assert sha(out/'runtime-verify'/bm['oracleModule'])==bm['oracleSHA256']
    for p,h in m['sourceHashesBefore'].items():
        assert sha(REPO/p)==(m['sourceAfterSHA256'] if p==CPP else h),p
    for p,key in [('worker.py','workerSHA256'),('config.json','configSHA256'),('cornell_box.pyscene','sceneSHA256'),('calibration.json','calibrationSHA256')]:assert sha(out/p)==m[key],p
    jobs=list((out/'jobs').glob('*/*'))
    assert len(jobs)==13,len(jobs)
    for job in jobs:
        assert read(job/'completion.json')['complete'] and read(job/'process-result.json')['code']==0,job
        assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
    oracle=read(out/'jobs/validation/oracle/neighbor-oracle.json')
    assert len(oracle)==8*64
    for row in oracle:
        assert row['cacheOracleTargets']==(11059200 if row['frame']>0 else 0),row
        assert row['cacheOracleQueries']<=row['cacheOracleTargets'],row
        if row['frame']>0:assert row['cacheOracleQueries']>0,row
        assert all(row[k]==0 for k in ('cacheOracleIdMismatches','cacheOracleScoreMismatches','cacheOracleViewMismatches')),row
    totals={k:sum(r[k] for r in oracle) for k in oracle[0] if k.startswith('cacheOracle')}
    moving={k:sum(r[k] for r in oracle if 16<=r['frame']<56) for k in totals}
    parity={}
    for label in ('validation/off','validation/on','validation/oracle','profile/off','profile/on','lookup-profile/off','lookup-profile/on'):
        records=read(out/'jobs'/label/'image-parity.json')
        assert len(records)==(40 if label.startswith('validation/') else 5),label
        assert all(r['unequalChannels']==0 and r['RMSE']==0 and r['maxAbs']==0 for r in records),label
        parity[label]=len(records)
    keys=['reuseForwardShifts','reuseReverseShifts','temporalForwardShifts','temporalReverseShifts',
        'reuseDispatchesThisFrame','temporalDispatchesThisFrame','temporalDomains','reuseTargets','pointPrimaryHitCacheEnabled']
    counts=[]
    for phase in ('validation','profile','lookup-profile'):
        a=read(out/'jobs'/phase/'off/diagnostics.json');b=read(out/'jobs'/phase/'on/diagnostics.json')
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert (x['seed'],x['frame'])==(y['seed'],y['frame'])
            assert all(x['statistics'][k]==y['statistics'][k] for k in keys),(phase,x['frame'])
            assert not x['statistics']['temporalViewCacheEnabled'] and y['statistics']['temporalViewCacheEnabled']
            assert y['statistics']['temporalViewCacheValid'] and y['statistics']['temporalViewCacheBytes']==44236800
            counts.append(dict(phase=phase,seed=x['seed'],frame=x['frame'],equal=True))
    result=dict(oracleTotals=totals,oracleMovingFrames=moving,imageChecks=parity,workCountParity=counts,arms={})
    alignment={}
    def profile(label):
        p=read(out/'jobs'/label/'profile.json');assert p['frame_count']==44
        def raw(name):
            matches=[k for k in p['events'] if k.endswith('/'+name+'/gpu_time')]; assert len(matches)==1,(name,matches)
            a=np.asarray(p['events'][matches[0]]['records']);assert len(a)==44 and np.isfinite(a).all();return a
        signature='LF temporal primary localization' if label.startswith('lookup-profile/') else 'LF temporal collect history'
        a=raw(signature)
        # Localization independently establishes boundaries in each split arm;
        # unchanged capture schedule transfers that mapping to production profiles.
        if label!='profile/on':
            midpoint=(np.median(a[[0,1,42,43]])+np.median(a[2:42]))/2
            assert np.array_equal(np.flatnonzero(a>midpoint),np.arange(2,42)),(label,a.tolist())
        alignment[label]=dict(signature=signature,records=a.tolist(),movingRecords=list(range(2,42)),trajectoryFrames=list(range(16,56)),
            method='Both split localization traces and production uncached collect independently bracket movement; identical worker/capture protocol in cached production')
        names=['LF temporal reuse','LF temporal reservoir merge','onFrameRender']
        names+=['LF temporal primary localization','LF temporal address lookup','LF temporal load and queue',
                'LF temporal forward shifts','LF temporal reverse shifts'] if label.startswith('lookup-profile/') else [
                'LF temporal collect history','LF temporal path shifts','LF reuse round 1','LF reuse round 2','tracePass','LF initialize targets']
        return {name:float(np.mean(raw(name)[2:42])) for name in names}
    properties=[]
    for arm in ('off','on'):
        medians=[]
        for ri in range(3):
            job=out/'jobs'/f'timing-{ri}'/arm;t=read(job/'timing.json')
            assert not t['profilerEnabled'] and not t['captureEnabled'] and len(t['samplesMs'])==40
            medians.append(statistics.median(t['samplesMs']))
            prop=read(job/'effective-properties.json');assert prop['lightFieldOptions'].pop('cacheTemporalViews')==(arm=='on');properties.append(prop)
        result['arms'][arm]=dict(frameMs=statistics.median(medians),processMediansMs=medians,
            productionGpuMs=profile('profile/'+arm),diagnosticGpuMs=profile('lookup-profile/'+arm))
    assert all(p==properties[0] for p in properties)
    old=result['arms']['off'];new=result['arms']['on'];saving=old['frameMs']-new['frameMs']
    result.update(frameSavingMs=saving,frameSavingPercent=100*saving/old['frameMs'],cacheBytes=44236800,
        profileAlignment=alignment,scope='Results apply to this Cornell general-motion TS3A3 configuration; private oracle/profile overhead excluded from headline frame timing')
    write(out/'results.json',result)
    rows=[('Total frame (profiler off)',old['frameMs'],new['frameMs']),
          ('Temporal pass (production GPU)',old['productionGpuMs']['LF temporal reuse'],new['productionGpuMs']['LF temporal reuse']),
          ('Collect history (production GPU)',old['productionGpuMs']['LF temporal collect history'],new['productionGpuMs']['LF temporal collect history']),
          ('Path shifts (production GPU)',old['productionGpuMs']['LF temporal path shifts'],new['productionGpuMs']['LF temporal path shifts']),
          ('Reservoir merge (production GPU)',old['productionGpuMs']['LF temporal reservoir merge'],new['productionGpuMs']['LF temporal reservoir merge']),
          ('Address lookup (split diagnostic)',old['diagnosticGpuMs']['LF temporal address lookup'],new['diagnosticGpuMs']['LF temporal address lookup'])]
    lines=['# Fast SpatialAngular exact view-cache benchmark','',
        'Native 1440x2560 diffuse Cornell,66 DiscreteNominal Point views,OwningChannel,Hybrid six-bounce paths,TS3A3,general XYZ/yaw/pitch/roll camera motion. Same RTX PRO 6000 Blackwell and D3D12 runtime. Automatic Point optimizations enabled.','',
        f'Profiler-off total frame: {old["frameMs"]:.4f} -> {new["frameMs"]:.4f} ms, saving {saving:.4f} ms ({result["frameSavingPercent"]:.2f}%).','',
        '| Scope | Cache off ms | Cache on ms | Saving ms |','|---|---:|---:|---:|']
    lines += [f'| {name} | {a:.4f} | {b:.4f} | {a-b:.4f} |' for name,a,b in rows]
    lines += ['',f'Off process medians: {old["processMediansMs"]}. On process medians: {new["processMediansMs"]}.',
        '', 'Three independently warmed processes per arm in alternating order,40 moving frames each. Headline is median of process medians of renderFrame+device.wait wall time. Profiler, captures and statistics readback disabled in these frames. Cache construction occurs before measurement.',
        '', 'GPU means come from separate profile processes. Split lookup profiling changes dispatches/storage and also separates shift directions; it is a diagnostic comparison, not an additive decomposition of production time. Raw44 records and motion-boundary alignment are retained.',
        '', '## Correctness evidence','',
        f'- Eight seeds,63 history frames each: {totals["cacheOracleTargets"]:,} complete table-value checks and {totals["cacheOracleQueries"]:,} actual projected-query neighbor comparisons. Moving frames include {moving["cacheOracleQueries"]:,} query comparisons.',
        '- Zero selected-ID mismatches, zero score-bit/candidate-count mismatches, zero cached-view bit mismatches. Invalid returned IDs are compared too.',
        '- Both production arms:40 checkpoint images each match the prior baseline bit-for-bit. Private oracle:40 more exact images. Four profiling arms:20 more exact images. All comparisons use float32 RGB bit patterns; RMSE and maximum absolute error are zero.',
        '- Forward/reverse shifts, domains, S/A work and Point optimization state match at all captured checkpoints.',
        '', '## Implementation and limits','',
        'ReducedLattice + DiscreteNominal + SpatialAngular now qualifies for the existing cacheTemporalViews option (default true). Its builder uses canonical LightField.center(), matching the uncached scorer, not the arithmetic lookup reciprocal helper. Candidate generation, metric, tie-breaks, winning-ray calibration and shifting are unchanged.',
        'The cache is a float32 table:44,236,800 bytes (42.1875 MiB). It is keyed by calibration/layout; camera motion does not rebuild it. This change uses the existing temporal table rather than sharing the separate packed angular table.',
        'The oracle lives only in runtime-verify and is excluded from timings and deployment. It compiles a renamed independent copy of the frozen uncached lookup, compares both paths within each real query, and records separately allocated per-frame counters. Production runtime differs from the frozen baseline only in PathTracer.dll.',
        'These are measured results for the tested scene, calibration and trajectory, not a universal performance or parity guarantee. No ray/path/sample-count or estimator changes were made.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'completion.json',dict(complete=True,all13JobsVerified=True,oracle=totals,imageChecks=sum(parity.values()),
        reportSHA256=sha(out/'REPORT.md'),resultsSHA256=sha(out/'results.json'),completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    write(out/'progress.json',dict(active=None,complete=True))
    print(dict(frameSavingMs=saving,frameSavingPercent=result['frameSavingPercent'],oracle=totals,rows=rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);report(p.parse_args().out.resolve())
