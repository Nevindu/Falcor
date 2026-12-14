"""Report matched frame times and non-overlapping profiler hierarchy costs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import time
import numpy as np

PRIOR=Path('E:/Falcor9-Benchmarks/cornell-temporal-profile-ts3a3-general/20261208T194611285186Z')
OLD=Path('D:/Falcor9-Benchmarks/cornell-nominal-s3a3-quick-timing/20261207T211645853318Z')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def completed(p):
    assert read(p/'completion.json')['complete'] and read(p/'process-result.json')['code']==0,p
    assert '(Error)' not in (p/'process.log').read_text(errors='replace'),p
def event(p,suffix,required=True):
    keys=[k for k in p['events'] if k.endswith(suffix+'/gpu_time')]
    if not keys and not required:return np.zeros(40)
    assert len(keys)==1,(suffix,keys)
    a=np.asarray(p['events'][keys[0]]['records']);assert len(a)==44 and np.isfinite(a).all()
    start=p['_movingRecordStart'];return a[start:start+40]
def stats(a):return dict(meanMs=float(np.mean(a)),medianMs=float(np.median(a)),minMs=float(np.min(a)),maxMs=float(np.max(a)))

def report(out):
    for phase in ('timing','profile-aligned','bridge'):assert read(out/(phase+'-complete.json'))['complete']
    m=read(out/'manifest.json')
    for name,h in m['runtimeHashes'].items():assert sha(out/'runtime'/name)==h,name
    for name,key in [('worker.py','workerSHA256'),('config.json','configSHA256'),('cornell_box.pyscene','sceneSHA256'),('calibration.json','calibrationSHA256')]:assert sha(out/name)==m[key]
    timing={};canonical=None
    for arm in ('off','on'):
        medians=[];all_samples=[]
        for repeat in range(3):
            p=out/'jobs'/f'timing-{repeat}'/arm;completed(p)
            t=read(p/'timing.json');assert not t['profilerEnabled'] and len(t['samplesMs'])==40
            medians.append(statistics.median(t['samplesMs']));all_samples+=t['samplesMs']
            props=read(p/'effective-properties.json')
            props['reSTIRPathTracingOptions'].pop('useTemporalResampling')
            if canonical is None:canonical=props
            else:assert props==canonical,('Matched settings differ',p)
        timing[arm]=dict(frameMs=statistics.median(medians),fps=1000/statistics.median(medians),processMediansMs=medians,
            processMedianRange=[min(medians),max(medians)],samples=120,meanMs=statistics.mean(all_samples))
    bridge=out/'jobs/bridge/rgb-static';completed(bridge)
    timing['rgb-static-bridge']=dict(frameMs=statistics.median(read(bridge/'timing.json')['samplesMs']),processes=1)
    coarse={};raw={};profiles={};signatures={};starts=[]
    for arm,suffix in [('on','LF temporal collect history'),('split','LF temporal address lookup')]:
        prof=read(out/'jobs/profile-aligned'/arm/'profile.json')
        key=next(k for k in prof['events'] if k.endswith('/'+suffix+'/gpu_time'))
        a=np.asarray(prof['events'][key]['records']);assert len(a)==44
        threshold=float((a.min()+a.max())/2)
        moving=np.flatnonzero(a>threshold)
        assert len(moving)==40 and np.array_equal(moving,np.arange(moving[0],moving[0]+40)),(arm,moving)
        start=int(moving[0]);assert start>0 and start+40<len(a)
        starts.append(start)
        signatures[arm]=dict(event=key,rawRecordsMs=a.tolist(),thresholdMs=threshold,movingRecordIndices=moving.tolist())
    assert starts==[2,2],starts
    alignment=dict(rawRecords=44,movingRecordStart=2,movingRecordEndExclusive=42,
        recordToTrajectoryFrame=list(range(14,58)),selectedTrajectoryFrames=list(range(16,56)),
        captureStartBeforeFrame=16,captureEndAfterFrame=60,signatures=signatures,
        method='Both production collect and split address lookup independently show two stationary records, 40 moving records, two stationary records. Apply the same raw slice [2:42] to all GPU event arrays, including temporal-off. Raw events retained unchanged.')
    write(out/'gpu-profile-alignment.json',alignment)
    stages={'Initial target selection':'/LF select anchors','Initial path tracing':'/tracePass',
        'Target initialization':'/LF initialize targets','Temporal reuse':'/LF temporal reuse',
        'Spatial S3':'/LF reuse round 1','Angular A3':'/LF reuse round 2'}
    for arm in ('off','on','split'):
        p=out/'jobs/profile-aligned'/arm;completed(p);prof=read(p/'profile.json');assert prof['frame_count']==44
        protocol=read(p/'profile-protocol.json')
        assert protocol['captureStartBeforeFrame']==16 and protocol['captureEndAfterFrame']==60
        assert protocol['requestedMovingFrames']==list(range(16,56))
        prof['_movingRecordStart']=2
        profiles[arm]=prof
        total=event(prof,'/onFrameRender');parts={label:event(prof,suffix,required=label!='Temporal reuse' or arm!='off') for label,suffix in stages.items()}
        parts['Other GPU timeline (setup / resolve / queue gaps)']=total-sum(parts.values())
        parts['GPU frame total']=total
        raw[arm]=parts;coarse[arm]={k:stats(v) for k,v in parts.items()}
        coarse[arm]['Profiled CPU wall frame']=stats(read(p/'timing.json')['samplesMs'])
    rows=[]
    for label in raw['off']:
        rows.append(dict(stage=label,off=coarse['off'][label],on=coarse['on'][label],deltaMeanMs=float(np.mean(raw['on'][label]-raw['off'][label]))))
    nested={}
    suffixes=['/LF initialize targets/LF queue anchor shifts','/LF initialize targets/LF execute anchor shifts',
        '/LF initialize targets/LF merge initialized targets',
        '/LF temporal reuse/LF temporal collect history','/LF temporal reuse/LF temporal path shifts','/LF temporal reuse/LF temporal reservoir merge']
    for round in (1,2):
        suffixes += [f'/LF reuse round {round}/'+s for s in ('LF neighbor selection','LF path shifts','LF reservoir gather')]
    for suffix in suffixes:
        a=event(profiles['off'],suffix,False);b=event(profiles['on'],suffix,False)
        nested[suffix]=dict(off=stats(a),on=stats(b),deltaMeanMs=float(np.mean(b-a)))
    split_names=['LF temporal primary localization','LF temporal address lookup','LF temporal load and queue',
        'LF temporal forward shifts','LF temporal reverse shifts','LF temporal reservoir merge']
    split={name:stats(event(profiles['split'],'/LF temporal reuse/'+name)) for name in split_names}
    split_total=raw['split']['Temporal reuse'];split_sum=sum(event(profiles['split'],'/LF temporal reuse/'+n) for n in split_names)
    split['Unattributed within temporal scope']=stats(split_total-split_sum)
    prior_frames=read(PRIOR/'jobs/quality/spatial-angular/trajectories.json')[0]['frames']
    parity=[]
    for arm in ('on','split'):
        p=out/'jobs/profile-aligned'/arm;captures=read(p/'captures.json');assert len(captures)==5
        for row in captures:
            path=p/row['image'];assert sha(path)==row['sha256']
            old=next(v for v in prior_frames if v['frame']==row['frame'])
            a=np.load(path);b=np.load(PRIOR/'jobs/quality/spatial-angular'/old['image'])
            d=a.astype('f8')-b
            parity.append(dict(arm=arm,frame=row['frame'],bitwiseEqual=bool(np.array_equal(a.view('u4'),b.view('u4'))),
                unequalChannels=int(np.count_nonzero(a.view('u4')!=b.view('u4'))),RMSE=float(np.sqrt(np.mean(d*d))),maxAbs=float(np.max(abs(d)))))
    result=dict(timing=timing,addedFrameMs=timing['on']['frameMs']-timing['off']['frameMs'],
        addedFramePercent=100*(timing['on']['frameMs']/timing['off']['frameMs']-1),
        stages=rows,nestedStages=nested,splitTemporalStages=split,profiles=coarse,
        splitTemporalGpuOverheadMs=float(np.mean(split_total-raw['on']['Temporal reuse'])),
        profileImageParity=parity,allProfiledImagesMatchPrior=all(p['bitwiseEqual'] for p in parity),
        historical=dict(quickFrameMs=read(OLD/'results.json')['frameMs'],longFrameMs=27.5236,
            quickReport=str(OLD/'REPORT.md'),longReport='D:/Falcor9-Benchmarks/ssat-unit-energy-restir-s3a3/20261207T223747784168Z/REPORT.md',
            differences='Historical common LuminanceRGB target with conditional RGB shading and stationary camera; matched pair here uses OwningChannel and general motion.',
            sceneHashParity=sha(OLD/'cornell_box.pyscene')==sha(out/'cornell_box.pyscene'),
            calibrationHashParity=sha(OLD/'calibration.json')==sha(out/'calibration.json')),
        device=read(out/'jobs/timing-0/on/device.json'),
        gpuProfileAlignment=alignment,
        primaryHitCacheObserved={arm:read(out/'jobs/profile-aligned'/arm/'diagnostics.json')[0]['statistics']['pointPrimaryHitCacheEnabled'] for arm in ('off','on')},
        method='Matched profiler-OFF wall timing separate from profiler-ON per-stage GPU means; split temporal kernels change dispatch layout and are diagnostic only.')
    assert result['allProfiledImagesMatchPrior'],'Profile instrumentation changed a saved image'
    write(out/'results.json',result)
    lines=['# Fast SpatialAngular temporal performance breakdown','',
        f"Matched full-frame wall time: **{timing['off']['frameMs']:.4f} ms without T**, **{timing['on']['frameMs']:.4f} ms with T**; added **{result['addedFrameMs']:.4f} ms** ({result['addedFramePercent']:.2f}%).",'',
        'Same frozen renderer, scene, calibration, OwningChannel target, seeds and general camera motion; only temporal resampling toggles. Native 1440x2560, 66 DiscreteNominal Point cameras, one initial tree per physical subpixel, Hybrid, six bounces, S3 then A3. Three independently warmed processes per arm; 40 moving frames/process. Profiler off, device-fenced renderFrame wall time.','',
        f"The recalled baseline is real: {result['historical']['quickFrameMs']:.4f} ms in the quick S3A3 run and 27.5236 ms in the longer run. Those use LuminanceRGB/conditional shading and a static camera. A supplementary current-binary static RGB run measures {timing['rgb-static-bridge']['frameMs']:.4f} ms (one process; diagnostic bridge only).",'',
        '## Pipeline stages','',
        'GPU means over the same 40 moving frames, from separate profiler-ON runs. These are not profiler-OFF wall times. Rows are disjoint; the total is their sum. Parent/child scopes are never added twice. The unattributed timeline remainder includes setup, output resolve and possible CPU submission/queue gaps; it is not a measured resolve kernel alone.','',
        '| Stage | T off GPU ms | T on GPU ms | Change ms |','|---|---:|---:|---:|']
    for row in rows:lines.append(f"| {row['stage']} | {row['off']['meanMs']:.4f} | {row['on']['meanMs']:.4f} | {row['deltaMeanMs']:+.4f} |")
    lines+=['','## Temporal substeps','',
        'Production kernels combine localization/lookup/loading in collect, and both shift directions in one shift pass.','',
        '| Combined production pass | GPU ms |','|---|---:|']
    for suffix in suffixes:
        if '/LF temporal reuse/' in suffix:lines.append(f"| {suffix.split('/')[-1]} | {nested[suffix]['on']['meanMs']:.4f} |")
    lines+=['','Existing split instrumentation provides the following diagnostic separation. Extra dispatches, scratch traffic and scanning the shift queue twice affect timing. Do not substitute their sum for the production temporal pass.','',
        '| Split diagnostic substep | GPU ms |','|---|---:|']
    for name,r in split.items():lines.append(f"| {name} | {r['meanMs']:.4f} |")
    lines+=['',f"Split temporal parent: {coarse['split']['Temporal reuse']['meanMs']:.4f} ms; combined temporal parent: {coarse['on']['Temporal reuse']['meanMs']:.4f} ms; instrumentation difference: {result['splitTemporalGpuOverheadMs']:+.4f} ms.",
        f"Profile output parity against the prior unprofiled run: {sum(x['bitwiseEqual'] for x in parity)}/{len(parity)} saved images bitwise equal.",'',
        '## Initialization and spatial/angular detail','',
        '| Nested stage | T off GPU ms | T on GPU ms | Change ms |','|---|---:|---:|---:|']
    for suffix,r in nested.items():
        if '/LF temporal reuse/' not in suffix:lines.append(f"| {suffix} | {r['off']['meanMs']:.4f} | {r['on']['meanMs']:.4f} | {r['deltaMeanMs']:+.4f} |")
    lines+=['','Enabling temporal reuse also disables the default Point-mode identity-initialization shortcut, primary-hit caching, cached Point view reuse, and deferred gather payload copying for this DiscreteNominal/OwningChannel configuration. The automatic fast-path allowlist currently covers older Continuous/LuminanceRGB lookups. No fast paths were force-enabled or renderer code changed in this investigation. T also changes the donor population and paths processed by S3/A3, so their timing deltas cannot be attributed solely to those optimization switches.','',
        'The code switches are in Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp:62-74 (automatic fast-path allowlist), :508-509 (identity initialization), :531-534 (Point view and deferred gather), and ReSTIRPathTracing.h:385-389 (primary-hit cache). The captured statistics confirm primary-hit caching enabled with T off and disabled with T on. These are inspected code facts; this campaign did not isolate each optimization with individual ablations.','',
        'History is preserved by swapping reservoir buffers at endFrame (ReSTIRPathTracing.cpp:399), not copying the entire history buffer every frame. Temporal collect still loads the selected reservoir and writes scratch state; that memory traffic is inside its measured scope.','',
        'GPU timestamp alignment was checked empirically at both camera-motion boundaries. The extended capture starts before trajectory frame16 and ends after frame60. Its 44 raw records contain two stationary frames, 40 moving frames, then two stationary frames in both production collect and split address lookup. All GPU event arrays use raw records [2:42], corresponding to moving frames16..55. Raw records, boundary signatures and alignment evidence are retained in gpu-profile-alignment.json. The earlier provisional 40-record profiles contained two stationary records and are preserved separately; they are not used in this final table. CPU wall timing is independent of profiler capture alignment.','',
        'Exact settings, seeds, poses, scene/calibration/runtime hashes, image parity, individual process completion markers and raw GPU events accompany this report. Historical static RGB data are not merged into the matched temporal on/off result.','',
        '![GPU stage comparison](pipeline-breakdown.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'completion.json',dict(complete=True,timingProcesses=6,profileProcesses=3,bridgeProcesses=1,
        allRequiredJobsVerified=True,profileImageParity=result['allProfiledImagesMatchPrior'],
        reportSHA256=sha(out/'REPORT.md'),resultsSHA256=sha(out/'results.json'),completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    write(out/'progress.json',dict(active=None,complete=True))
    print(json.dumps(dict(timing=timing,addedFrameMs=result['addedFrameMs'],stages=rows,split=split,parity=result['allProfiledImagesMatchPrior']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);report(p.parse_args().out)
