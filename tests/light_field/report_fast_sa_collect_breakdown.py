"""Report collection substeps without pretending intrusive timings are additive."""
import argparse
from pathlib import Path
import time
import numpy as np
from benchmark_fast_sa_collect_breakdown import read,write,sha,REPO,BUILD,CPP,SHADER

def report(out):
    assert read(out/'runs-complete.json')['complete']
    m=read(out/'manifest.json');im=read(out/'instrumentation-manifest.json')
    for runtime,hashes in [('runtime',m['runtimeHashes']),('runtime-split',im['runtimeHashes'])]:
        for name,h in hashes.items():assert sha(out/runtime/name)==h,name
    for file,key in [('worker.py','workerSHA256'),('cornell_box.pyscene','sceneSHA256'),('calibration.json','calibrationSHA256'),('config.json','configSHA256')]:assert sha(out/file)==m[key],file
    for name,h in m['sourceHashes'].items():assert sha(REPO/name)==h,name
    assert sha(BUILD/'bin/Release/plugins/PathTracer.dll')==m['runtimeHashes']['plugins/PathTracer.dll']
    result=dict(profiles={},parity={},alignment={},referenceCollectMs=m['priorReportedCollectMs'],productionUnchanged=True)
    arrays={}
    for arm in ('combined','split'):
        job=out/'jobs'/arm
        assert read(job/'completion.json')['complete'] and read(job/'process-result.json')['code']==0
        assert '(Error)' not in (job/'process.log').read_text(errors='replace')
        p=read(job/'profile.json');assert p['frame_count']==44
        def raw(name):
            keys=[k for k in p['events'] if k.endswith('/'+name+'/gpu_time')];assert len(keys)==1,(name,keys)
            a=np.asarray(p['events'][keys[0]]['records']);assert len(a)==44 and np.isfinite(a).all();return a
        signatureName='LF temporal collect history' if arm=='combined' else 'LF temporal address lookup'
        signature=raw(signatureName);moving=np.flatnonzero(signature>(signature.min()+signature.max())/2)
        assert np.array_equal(moving,np.arange(2,42)),(arm,moving)
        result['alignment'][arm]=dict(event=signatureName,rawMs=signature.tolist(),selectedRecords=moving.tolist(),trajectoryFrames=list(range(16,56)))
        names=['LF temporal reuse','LF temporal path shifts','LF temporal reservoir merge']
        names+=['LF temporal collect history'] if arm=='combined' else [
            'LF temporal primary localization','LF temporal address lookup','LF temporal reservoir load and scratch setup','LF temporal queue emission']
        arrays[arm]={name:raw(name)[2:42] for name in names}
        result['profiles'][arm]={name:dict(meanMs=float(np.mean(a)),medianMs=float(np.median(a)),minMs=float(np.min(a)),maxMs=float(np.max(a))) for name,a in arrays[arm].items()}
        parity=read(job/'image-parity.json');assert len(parity)==5 and all(x['unequalChannels']==0 for x in parity)
        result['parity'][arm]=parity
    assert read(out/'jobs/combined/effective-properties.json')==read(out/'jobs/split/effective-properties.json')
    keys=['reuseForwardShifts','reuseReverseShifts','temporalForwardShifts','temporalReverseShifts','reuseDispatchesThisFrame','temporalDomains','reuseTargets','firstSpatialRoundUsesTemporalSources','pointPrimaryHitCacheEnabled']
    a=read(out/'jobs/combined/diagnostics.json');b=read(out/'jobs/split/diagnostics.json');counts=[]
    assert len(a)==len(b)==5
    for x,y in zip(a,b):
        assert x['frame']==y['frame'] and all(x['statistics'][k]==y['statistics'][k] for k in keys)
        assert x['statistics']['pointPrimaryHitCacheEnabled']
        assert y['statistics']['temporalDispatchesThisFrame']==2*x['statistics']['temporalDispatchesThisFrame']
        counts.append(dict(frame=x['frame'],counts={k:x['statistics'][k] for k in keys},
            productionTemporalDispatches=x['statistics']['temporalDispatchesThisFrame'],diagnosticTemporalDispatches=y['statistics']['temporalDispatchesThisFrame']))
    result['workCountParity']=counts
    substeps=['LF temporal primary localization','LF temporal address lookup','LF temporal reservoir load and scratch setup','LF temporal queue emission']
    splitSum=sum(arrays['split'][k] for k in substeps)
    combined=arrays['combined']['LF temporal collect history']
    result.update(combinedCollectMeanMs=float(np.mean(combined)),splitCollectSumMeanMs=float(np.mean(splitSum)),
        splitMinusCombinedCollectMs=float(np.mean(splitSum-combined)),
        temporalParentDeltaMs=float(np.mean(arrays['split']['LF temporal reuse']-arrays['combined']['LF temporal reuse'])))
    for arm in ('combined','split'):
        pieces=combined if arm=='combined' else splitSum
        residual=arrays[arm]['LF temporal reuse']-pieces-arrays[arm]['LF temporal path shifts']-arrays[arm]['LF temporal reservoir merge']
        result['profiles'][arm]['Remaining temporal scope']=dict(meanMs=float(np.mean(residual)))
    result['collectionStages']=[dict(stage=k,meanMs=result['profiles']['split'][k]['meanMs'],shareOfDiagnosticCollection=100*result['profiles']['split'][k]['meanMs']/result['splitCollectSumMeanMs']) for k in substeps]
    write(out/'results.json',result)
    write(out/'profile-alignment.json',result['alignment'])
    descriptions=[
        ('Primary localization / temporal projection','Trace the current Point ray and project its hit (or miss direction) into the previous camera rig using the general-motion projection.'),
        ('Previous-subpixel address lookup','Generate reduced-lattice candidates, score actual discrete-camera addresses with SpatialAngular, select one reservoir address and calibrate its center.'),
        ('Reservoir load and scratch setup','Read selected history and current-reservoir eligibility, cap history confidence, write the full history scratch reservoir, clear forward scratch, and save query/state plus queue predicates.'),
        ('Queue emission','Read saved predicates, reserve queue slots, emit forward/reverse work records and accumulate counters. Reset diagnostic flag storage before path shifting.')]
    lines=['# Fast SpatialAngular history-collection breakdown','',
        f"Current production collect: **{result['combinedCollectMeanMs']:.4f} ms** in this paired profile; prior reported collect: **{m['priorReportedCollectMs']:.4f} ms**. Four separately timed diagnostic kernels sum to **{result['splitCollectSumMeanMs']:.4f} ms**, a net difference of **{result['splitMinusCombinedCollectMs']:+.4f} ms**.",'',
        'Same optimized build, native 1440x2560 diffuse Cornell, 66 DiscreteNominal Point views, OwningChannel, Hybrid six-bounce paths, TS3A3 and general camera motion. Automatic Point optimizations remain enabled. NVIDIA RTX PRO 6000 Blackwell Workstation Edition, D3D12.','',
        '| Collection operation | Isolated GPU ms | Share of diagnostic sum | Included work |','|---|---:|---:|---|']
    for row,(name,desc) in zip(result['collectionStages'],descriptions):lines.append(f"| {name} | {row['meanMs']:.4f} | {row['shareOfDiagnosticCollection']:.1f}% | {desc} |")
    lines+=['',
        '**These are intrusive diagnostic timings, not an exact additive decomposition of the production collect kernel.** Splitting adds dispatches, dependency barriers, scratch reads/writes, and changes generated shader code and scheduling. The load/queue boundary saves two predicate flags and then reads/resets them. No normalization or rescaling of stage times is used. The shares above are shares of the diagnostic sum, not shares of production time.','',
        'Forward and reverse path shifts stay in one combined dispatch in both arms. Unlike the earlier full-temporal split diagnostic, this experiment does not scan the shift queue twice.','',
        '| Temporal scope | Production GPU ms | Collection-split GPU ms |','|---|---:|---:|',
        f"| Collection (one combined pass / sum of four diagnostic passes) | {result['combinedCollectMeanMs']:.4f} | {result['splitCollectSumMeanMs']:.4f} |"]
    for name in ('LF temporal path shifts','LF temporal reservoir merge','Remaining temporal scope','LF temporal reuse'):
        lines.append(f"| {name} | {result['profiles']['combined'][name]['meanMs']:.4f} | {result['profiles']['split'][name]['meanMs']:.4f} |")
    lines+=['','## Protocol and validation','',
        'One independently warmed profiling process per arm; 40 moving frames, fixed seed27182819+15485863*frame and identical 64 camera poses. The 44 raw GPU records independently show stationary/moving/stationary boundaries; records[2:42] correspond to trajectory frames16..55. GPU means are reported; this is not a new profiler-OFF total-frame benchmark.','',
        'All five checkpoint images in each arm match the prior unprofiled baseline bit-for-bit (10/10). Active forward/reverse path counts, temporal domains, S3/A3 work, and primary-hit-cache state match. The diagnostic intentionally doubles temporal dispatches (six instead of three per batch); it does not change the work queue contents or estimator.','',
        'The private instrumented host and shader are confined to runtime-split. Only PathTracer.dll and LFTemporal.cs.slang differ from the frozen production runtime. The deployed DLL and workspace renderer source are verified unchanged. Source diffs, original/modified sources, compiler commands, input/binary/shader hashes, raw events, images and per-process completion evidence accompany this report.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'completion.json',dict(complete=True,allRequiredJobsVerified=True,profileProcesses=2,bitwiseImageChecks=10,
        productionUnchanged=True,reportSHA256=sha(out/'REPORT.md'),resultsSHA256=sha(out/'results.json'),completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    write(out/'progress.json',dict(active=None,complete=True))
    print({k:result[k] for k in ('combinedCollectMeanMs','splitCollectSumMeanMs','splitMinusCombinedCollectMs','collectionStages')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);report(p.parse_args().out.resolve())
