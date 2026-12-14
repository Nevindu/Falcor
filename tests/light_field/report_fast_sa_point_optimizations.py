"""Verify completed ablations and report time recovered with exact image parity."""
import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
from benchmark_fast_sa_point_optimizations import VARIANTS,read,write,sha

def completed(job):
    assert read(job/'completion.json')['complete'] and read(job/'process-result.json')['code']==0,job
    assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job

def profile(job):
    p=read(job/'profile.json');assert p['frame_count']==44
    def raw(suffix,required=True):
        keys=[k for k in p['events'] if k.endswith('/'+suffix+'/gpu_time')]
        if not keys and not required:return np.zeros(44)
        assert len(keys)==1,(suffix,keys)
        a=np.array(p['events'][keys[0]]['records']);assert len(a)==44 and np.isfinite(a).all();return a
    collect=raw('LF temporal collect history');threshold=(min(collect)+max(collect))/2
    moving=np.flatnonzero(collect>threshold);assert np.array_equal(moving,np.arange(2,42)),(job,moving)
    mapping=dict(frame='onFrameRender',trace='tracePass',initialization='LF initialize targets',temporal='LF temporal reuse',
        collect='LF temporal collect history',temporalShifts='LF temporal path shifts',temporalMerge='LF temporal reservoir merge',
        S3='LF reuse round 1',A3='LF reuse round 2')
    for ri in (1,2):
        for name,suffix in [('select','LF neighbor selection'),('shift','LF path shifts'),('gather','LF reservoir gather')]:mapping[f'round{ri}-{name}']=f'LF reuse round {ri}/{suffix}'
    stages={k:float(np.mean(raw(v)[2:42])) for k,v in mapping.items()}
    write(job/'profile-alignment.json',dict(rawRecords=44,selectedRecordIndices=moving.tolist(),trajectoryFrames=list(range(16,56)),
        collectRecordsMs=collect.tolist(),method='Independently verify static/moving/static collect signature and slice [2:42]'))
    return stages

def report(out):
    for phase in ('profile','timing','validation','default'):assert read(out/(phase+'-complete.json'))['complete']
    manifest=read(out/'manifest.json')
    for file,h in manifest['runtimeHashes'].items():assert sha(out/'runtime'/file)==h,file
    for file,h in read(out/'default-manifest.json')['runtimeHashes'].items():assert sha(out/'runtime-default'/file)==h,file
    for file,key in [('worker.py','workerSHA256'),('config.json','configSHA256'),('cornell_box.pyscene','sceneSHA256'),('calibration.json','calibrationSHA256')]:
        assert sha(out/file)==manifest[key],file
    assert sha(out/'ReSTIRPathTracingLF-before.cpp')==manifest['sourceHashes']['Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp']
    canonical=None;rows=[]
    countKeys=['reuseForwardShifts','reuseReverseShifts','temporalForwardShifts','temporalReverseShifts',
        'reuseDispatchesThisFrame','temporalDispatchesThisFrame','temporalDomains','reuseTargets']
    baselineStats=read(out/'jobs/profile/none/diagnostics.json')
    for variant in [*VARIANTS,'auto']:
        medians=[]
        for ri in range(3):
            job=out/'jobs'/(f'default/timing-{ri}' if variant=='auto' else f'timing-{ri}/{variant}');completed(job)
            t=read(job/'timing.json');assert not t['profilerEnabled'] and not t['captureEnabled'] and len(t['samplesMs'])==40
            medians.append(statistics.median(t['samplesMs']))
            props=read(job/'effective-properties.json')
            if canonical is None:canonical=props
            else:assert props==canonical,('Estimator settings differ',job)
        pjob=out/'jobs'/('default/profile' if variant=='auto' else f'profile/{variant}');completed(pjob)
        parity=read(pjob/'image-parity.json');assert len(parity)==5
        st=read(pjob/'diagnostics.json');countParity=[]
        for row in st:
            ref=next(x for x in baselineStats if x['frame']==row['frame'])
            countParity.append({k:row['statistics'][k]==ref['statistics'][k] for k in countKeys})
        rows.append(dict(variant=variant,frameMs=statistics.median(medians),processMediansMs=medians,
            processRangeMs=[min(medians),max(medians)],gpu=profile(pjob),imageParity=parity,
            bitwiseImages=all(x['unequalChannels']==0 for x in parity),workCountParity=countParity,
            primaryHitCacheEnabled=st[0]['statistics']['pointPrimaryHitCacheEnabled']))
    baseline=rows[0]['frameMs']
    for row in rows:
        row['savedMs']=baseline-row['frameMs'];row['reductionPercent']=100*row['savedMs']/baseline
    validation={}
    for job in [*(out/'jobs/validation').iterdir(),out/'jobs/default/validation']:
        completed(job);checks=read(job/'image-parity.json');assert len(checks)==40 and all(x['unequalChannels']==0 for x in checks),job
        validation[str(job.relative_to(out))]=dict(images=len(checks),allBitwise=True,seeds=read(job/'completion.json')['seeds'])
    forced=read(out/'jobs/validation/all/diagnostics.json')
    automatic=read(out/'jobs/default/validation/diagnostics.json')
    assert len(forced)==len(automatic)==40
    for a,z in zip(automatic,forced):
        assert (a['seed'],a['frame'])==(z['seed'],z['frame'])
        assert a['statistics']['pointPrimaryHitCacheEnabled']
        assert all(a['statistics'][k]==z['statistics'][k] for k in countKeys)
    assert not any('/LF queue anchor shifts/gpu_time' in k for k in read(out/'jobs/default/profile/profile.json')['events'])
    assert all(r['bitwiseImages'] and all(all(p.values()) for p in r['workCountParity']) for r in rows)
    result=dict(rows=rows,validation=validation,baselineMs=baseline,defaultMs=rows[-1]['frameMs'],
        savedMs=rows[-1]['savedMs'],reductionPercent=rows[-1]['reductionPercent'],
        method='Same frozen estimator/shaders for forced ablations. Default runtime changes only host eligibility; image parity and timing rechecked. Median of 3 process medians, 40 moving frames/process; GPU means from separate aligned profile process.')
    write(out/'results.json',result)
    labels=dict(none='All disabled (baseline)',identity='Identity initialization only',defer='Deferred payload only',view='Cached Point view / direction grouping only',primary='Primary-hit cache only',reuse='Identity + deferred payload + view',all='All four',auto='New automatic default')
    lines=['# Fast SpatialAngular Point optimizations','',
        f"Baseline {baseline:.4f} ms; new default {result['defaultMs']:.4f} ms; recovered {result['savedMs']:.4f} ms ({result['reductionPercent']:.2f}%).",'',
        'Native 1440x2560 diffuse Cornell, 66 DiscreteNominal views, Point/full sampling, OwningChannel, Hybrid, six bounces, T→S3→A3, general XYZ/yaw/pitch/roll motion. Scene, calibration, seeds and estimator settings match the preceding comparison. GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, D3D12.','',
        'The former automatic allowlist covered Continuous/LuminanceRGB legacy lookups. The new discrete lookup was conservatively left outside it; temporal reuse does not intrinsically prohibit these current-frame optimizations.','',
        '## What the switches do','',
        '- Identity initialization: singleton Point groups map each fresh sample to itself, with J=1. Skip the redundant scratch reservoir write/read and empty anchor-shift dispatches. Preserve normalization, owning-channel conversion, merge and RNG.',
        '- Deferred payload: run the same scalar reservoir weights and random decisions in the same order, then copy the final winning path payload once instead of conditionally copying it for every accepted candidate.',
        '- Cached Point view: read the calibrated destination view from the immutable current-frame primary guide. This switch also groups forward and reverse shift work into direction-homogeneous warps; its timing measures both changes.',
        '- Primary-hit cache: store each Point target\'s current-frame primary hit, including misses, during initial tracing and reuse it in S3/A3 shifts. It costs writes and storage but avoids repeated primary intersections. Temporal shift calls explicitly pass usePointPrimaryHitCache=false; previous-camera hits cannot alias the current cache.',
        '', '## Matched total frame times','',
        'Profiler OFF, separately warmed processes, three processes per configuration. Each uses 16 stationary warmup frames followed by 40 moving frames; >=2 seconds of preconditioning precedes the trajectory. Device-fenced renderFrame wall time excludes pose/seed assignment, readback and IO. Headline is the median of the three process medians; ranges are descriptive, not confidence intervals.','',
        '| Configuration | Frame ms | Saved ms | Process range ms | Checkpoint parity |','|---|---:|---:|---|---|']
    for r in rows:lines.append(f"| {labels[r['variant']]} | {r['frameMs']:.4f} | {r['savedMs']:+.4f} | {r['processRangeMs'][0]:.4f}–{r['processRangeMs'][1]:.4f} | bitwise |")
    lines+=['','Forced-control rows use the original frozen host. The automatic-default row is a separate measurement of the rebuilt host with identical frozen shaders and no optimization override. Both runs are reported explicitly rather than combining their timing samples. Individual savings are measured against the same disabled baseline and are not additive.','',
        '## GPU stages','',
        'Separate profiler-ON means over the same 40 moving frames. Each capture independently verifies the stationary/moving/stationary collect signature; raw records [2:42] select the measured interval. GPU scope means differ from profiler-OFF wall medians.','',
        '| Configuration | Trace ms | Initialization ms | Temporal ms | S3 ms | A3 ms | GPU frame ms |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append('| '+labels[r['variant']]+' | '+' | '.join(f"{r['gpu'][k]:.4f}" for k in ('trace','initialization','temporal','S3','A3','frame'))+' |')
    lines+=['','## Validation and scope','',
        'Each isolated and combined forced control plus the new default matches all five saved baseline checkpoint images bit-for-bit. Active forward/reverse shift counts, dispatch counts, temporal domains and reuse targets also match at each checkpoint.',
        '',*[f"- {k}: {v['images']} bitwise-equal checkpoint images across eight seeds." for k,v in validation.items()],
        '', 'This establishes parity for the tested native Cornell calibration, materials, general-motion trajectory and seeds. It is not an exhaustive proof for every scene or camera calibration. No full reservoir-buffer hash claim is made. Bitwise-equal checkpoints have identical quality metrics to their saved baseline; the estimator and neighbor lookup are unchanged.',
        '', 'The new automatic default enables all four switches for Point/full-sampling DiscreteNominal/OwningChannel, ReducedLattice/SpatialAngular, General motion, Hybrid shifts and Direct (or equivalent Auto) EPIDirect JointSpatioAngular reuse. The existing cachePointPrimaryHits option is still honored. Transport-validation configurations keep the original path. Other lookup configurations and legacy automatic eligibility are unchanged.',
        '', 'The rebuilt automatic default also matches the forced-all configuration\'s active work counts over all 40 eight-seed checkpoints. Its primary-hit cache is observed enabled and redundant initialization queue scopes are absent.',
        '', 'Exact new automatic eligibility and before/after source/binary hashes are recorded in default-manifest.json. The four existing process overrides remain available for regression diagnosis. Frozen baseline artifacts and prior reports are preserved.',
        '', '![Frame time comparison](point-optimizations.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5.8))
    colors=['#9ca3af']+['#608db8']*4+['#3b8c84','#32756f','#df9739']
    ax.barh(range(len(rows)),[r['frameMs'] for r in rows],color=colors)
    ax.set_yticks(range(len(rows)),[labels[r['variant']] for r in rows],fontsize=10);ax.invert_yaxis()
    for i,r in enumerate(rows):ax.text(r['frameMs']+.18,i,f"{r['frameMs']:.2f} ms",va='center',fontsize=10)
    ax.set_xlim(0,max(r['frameMs'] for r in rows)+4.4);ax.set_xlabel('Total frame time (ms), profiler off')
    ax.set_title('Fast SpatialAngular: Point optimization ablations',loc='left',pad=16,fontweight='bold')
    ax.spines[['top','right']].set_visible(False);ax.xaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
    fig.text(.02,.02,'Cornell · native 1440×2560 · general motion · TS3A3 · 3 processes × 40 moving frames per configuration',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','svg'):fig.savefig(out/f'point-optimizations.{ext}',dpi=180)
    plt.close(fig)
    completion=dict(complete=True,allRequiredJobsVerified=True,timingProcesses=24,profileProcesses=8,
        validation=validation,reportSHA256=sha(out/'REPORT.md'),resultsSHA256=sha(out/'results.json'),
        completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if (out/'deployment.json').exists():completion['deploymentSHA256']=sha(out/'deployment.json')
    write(out/'completion.json',completion)
    write(out/'progress.json',dict(active=None,complete=True))
    print(json.dumps({k:result[k] for k in ('baselineMs','defaultMs','savedMs','reductionPercent')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);report(p.parse_args().out)
