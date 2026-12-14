"""Analyze only complete, identically configured Cornell temporal jobs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import time
import numpy as np

ARMS = ('profile-refined','profile-exhaustive','spatial-angular')
CHECKPOINTS = [24,36,48,55,63]

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x): Path(p).write_text(json.dumps(x,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def completed(p):
    assert read(p/'completion.json')['complete'] and read(p/'process-result.json')['code']==0,p
    assert '(Error)' not in (p/'process.log').read_text(errors='replace'),p
def image(p,row):
    path=p/row['image'];assert sha(path)==row['sha256'],path
    x=np.load(path);assert x.dtype==np.float32 and x.shape==(2560,1440,3) and np.isfinite(x).all()
    return x
def bootstrap_ratio(a,b):
    rng=np.random.default_rng(20261208)
    idx=rng.integers(0,len(a),(20000,len(a)))
    ratios=np.sqrt(np.asarray(a)[idx].mean(axis=1)/np.asarray(b)[idx].mean(axis=1))
    return np.percentile(ratios,[2.5,97.5]).tolist()

def report(out):
    for phase in ('validation','timing','quality','reference','diagnostics'):
        assert read(out/(phase+'-complete.json'))['complete'],phase
    manifest=read(out/'manifest.json')
    assert sha(out/'config.json')==manifest['configSHA256']
    assert sha(out/'cornell_box.pyscene')==manifest['sceneSHA256']
    assert sha(out/'calibration.json')==manifest['calibrationSHA256']
    base=read(out/'config.json')
    for path,h in manifest['runtimeHashes'].items():assert sha(out/'runtime'/path)==h,path
    for path,h in manifest['sourceHashes'].items():assert sha(out/'sources'/path)==h,path
    assert sha(out/'worker.py')==manifest['workerSHA256']
    references={};reference_meta={};reference_cameras={}
    for frame in (24,36,48,55):
        halves=[];inputs=[]
        for half in range(2):
            p=out/'jobs'/f'reference-{frame}-{half}';completed(p)
            row=read(p/'reference.json');assert row['spp']==2048
            if half: assert row['camera']==reference_cameras[frame]
            reference_cameras[frame]=row['camera']
            halves.append(image(p,row).astype(np.float64));inputs.append(dict(path=str(p/row['image']),sha256=row['sha256']))
        ref=(halves[0]+halves[1])*.5;noise=(halves[0]-halves[1])*.5
        den=ref+.01*ref.mean();rms2=float(np.mean(ref*ref));noise_mse=float(np.mean(noise*noise))
        references[frame]=ref.astype(np.float32)
        reference_meta[frame]=dict(spp=4096,inputs=inputs,mean=float(ref.mean()),rmsSquared=rms2,
            estimatedNoiseMSE=noise_mse,estimatedNoiseRMSE=noise_mse**.5,
            estimatedNoiseRelativeMSE=float(np.mean((noise/den)**2)))
        np.save(out/f'reference-frame-{frame}.npy',references[frame])
    references[63]=references[55];reference_meta[63]=dict(reference_meta[55],sharedPoseWithFrame=55)
    reference_cameras[63]=reference_cameras[55]
    rows=[];timing={};trajectories={};parity=[];diagnostics={};canonical_effective=None
    for arm in ARMS:
        expected=copy.deepcopy(base['options'])
        expected['lightFieldOptions'].update(temporalLookup='Exhaustive' if arm==ARMS[1] else 'ReducedLattice',
            temporalLatticeMetric='SpatialAngular' if arm==ARMS[2] else 'Profile')
        for phase in ('quality','diagnostics','timing-0','timing-1','timing-2'):
            actual=read(out/'jobs'/phase/arm/'settings.json')
            assert actual['options']==expected and actual['dimensions']==base['dimensions'] and actual['poses']==base['poses'],(phase,arm)
            effective=read(out/'jobs'/phase/arm/'effective-properties.json')
            effective['lightFieldOptions'].pop('temporalLookup')
            effective['lightFieldOptions'].pop('temporalLatticeMetric')
            if canonical_effective is None: canonical_effective=effective
            else: assert effective==canonical_effective,('Effective settings mismatch',phase,arm)
        medians=[];samples=[]
        for repeat in range(3):
            p=out/'jobs'/f'timing-{repeat}'/arm;completed(p)
            t=read(p/'timing.json');assert len(t['samplesMs'])==40 and not t['profilerEnabled'] and not t['captureEnabled']
            medians.append(statistics.median(t['samplesMs']));samples.extend(t['samplesMs'])
        frame_ms=statistics.median(medians)
        timing[arm]=dict(frameMs=frame_ms,fps=1000/frame_ms,processMedianMs=medians,
            processMedianRange=[min(medians),max(medians)],samples=120,
            p10p90FrameMs=np.percentile(samples,[10,90]).tolist())
        p=out/'jobs'/'quality'/arm;completed(p)
        trajectories[arm]=read(p/'trajectories.json');assert len(trajectories[arm])==8
        for seed_index,run in enumerate(trajectories[arm]):
            assert [r['frame'] for r in run['frames']]==CHECKPOINTS
            for row in run['frames']:
                frame=row['frame'];ref=references[frame].astype(np.float64)
                assert row['camera']==reference_cameras[frame], ('Reference camera mismatch',arm,frame)
                im=image(p,row).astype(np.float64);err=im-ref
                mse=float(np.mean(err*err));den=ref+.01*ref.mean()
                rmse2=float(np.mean((err/den)**2))
                rows.append(dict(arm=arm,frame=frame,seed=run['seed'],seedIndex=seed_index,MSE=mse,RMSE=mse**.5,
                    normalizedRMSE=(mse/reference_meta[frame]['rmsSquared'])**.5,relativeMSE=rmse2,relativeRMSE=rmse2**.5,
                    referenceNoiseFractionOfMSE=reference_meta[frame]['estimatedNoiseMSE']/mse,
                    referenceNoiseFractionOfRelativeMSE=reference_meta[frame]['estimatedNoiseRelativeMSE']/rmse2))
        p=out/'jobs'/'diagnostics'/arm;completed(p)
        ds=read(p/'trajectories.json')[0]['frames']
        assert ds[0]['statistics']['temporalDispatchesThisFrame']==0
        assert all(r['statistics']['temporalDomains']>0 and r['statistics']['firstSpatialRoundUsesTemporalSources'] for r in ds[1:])
        diagnostics[arm]=[dict(frame=r['frame'],temporalDomains=r['statistics']['temporalDomains'],
            temporalForwardShifts=r['statistics']['temporalForwardShifts'],temporalDispatches=r['statistics']['temporalDispatchesThisFrame'],
            firstSpatialRoundUsesTemporalSources=r['statistics']['firstSpatialRoundUsesTemporalSources']) for r in ds]
    for phase in ('validation','quality'):
        pa=out/'jobs'/phase/ARMS[0];pb=out/'jobs'/phase/ARMS[1];completed(pa);completed(pb)
        aa=read(pa/'trajectories.json');bb=read(pb/'trajectories.json')
        for ar,br in zip(aa,bb):
            assert ar['seed']==br['seed']
            for a,b in zip(ar['frames'],br['frames']):
                assert a['frame']==b['frame'] and a['camera']==b['camera']
                x=image(pa,a);y=image(pb,b);different=x.view('u4')!=y.view('u4');d=x.astype('f8')-y
                parity.append(dict(phase=phase,seed=ar['seed'],frame=a['frame'],bitwiseEqual=bool(not different.any()),
                    unequalChannelValues=int(different.sum()),totalChannelValues=int(x.size),RMSE=float(np.sqrt(np.mean(d*d))),maxAbs=float(np.max(abs(d)))))
    # Same paired seeds and camera at every checkpoint for every arm.
    for arm in ARMS[1:]:
        for a,b in zip(trajectories[ARMS[0]],trajectories[arm]):
            assert a['seed']==b['seed']
            assert [r['camera'] for r in a['frames']]==[r['camera'] for r in b['frames']]
    summary={}
    for arm in ARMS:
        summary[arm]=dict(timing[arm])
        for label,frames in (('moving',[24,36,48,55]),('hold',[63])):
            group=[r for r in rows if r['arm']==arm and r['frame'] in frames]
            mean_mse=float(np.mean([r['MSE'] for r in group]));mean_relative=float(np.mean([r['relativeMSE'] for r in group]))
            summary[arm][label]=dict(RMSE=mean_mse**.5,relativeRMSE=mean_relative**.5,
                normalizedRMSE=float(np.sqrt(np.mean([r['normalizedRMSE']**2 for r in group]))),
                MSE=mean_mse,relativeMSE=mean_relative,frameTimeTimesMSE=mean_mse*timing[arm]['frameMs'],
                frameTimeTimesRelativeMSE=mean_relative*timing[arm]['frameMs'],
                maxReferenceNoiseFractionOfMSE=max(r['referenceNoiseFractionOfMSE'] for r in group),
                maxReferenceNoiseFractionOfRelativeMSE=max(r['referenceNoiseFractionOfRelativeMSE'] for r in group))
    comparisons={}
    baseline=ARMS[1]
    for arm in (ARMS[0],ARMS[2]):
        entry=dict(frameTimeRatio=timing[arm]['frameMs']/timing[baseline]['frameMs'])
        for label,frames in (('moving',[24,36,48,55]),('hold',[63])):
            def means(a,key):return [float(np.mean([r[key] for r in rows if r['arm']==a and r['seedIndex']==s and r['frame'] in frames])) for s in range(8)]
            entry[label]=dict(RMSEratio=summary[arm][label]['RMSE']/summary[baseline][label]['RMSE'],
                relativeRMSEratio=summary[arm][label]['relativeRMSE']/summary[baseline][label]['relativeRMSE'],
                pairedBootstrapRMSEratio95=bootstrap_ratio(means(arm,'MSE'),means(baseline,'MSE')),
                pairedBootstrapRelativeRMSEratio95=bootstrap_ratio(means(arm,'relativeMSE'),means(baseline,'relativeMSE')))
        comparisons[arm]=entry
    result=dict(summary=summary,comparisonsToExhaustiveProfile=comparisons,perSeedFrameMetrics=rows,
        reference=reference_meta,profileImageParity=parity,allProfileImagesBitwiseEqual=all(r['bitwiseEqual'] for r in parity),
        diagnostics=diagnostics,device=read(out/'jobs/timing-0/profile-refined/device.json'),
        metricDefinitions=dict(RMSE='sqrt(mean((I-R)^2)) over native physical RGB channels',
            normalizedRMSE='RMSE / sqrt(mean(R^2)), aggregated in squared space across frames/seeds',
            relativeRMSE='sqrt(mean(((I-R)/(R+0.01*mean(R)))^2))',
            referenceNoiseMSE='mean(((R_half0-R_half1)/2)^2), estimates noise in the combined reference',
            aggregation='sqrt(mean(per-image squared error)); moving=frames24/36/48/55, hold=63; eight paired seeds',
            confidence='20,000 bootstrap resamples of eight paired trajectories, retaining four-frame blocks; reference-noise uncertainty not included'))
    if (out/'gpu-contention-note.json').exists():
        result['gpuContentionNote']=read(out/'gpu-contention-note.json')
    write(out/'results.json',result)
    lines=['# Cornell general-motion temporal lookup comparison','',
        'All methods use T -> S3 -> A3, native 1440x2560 Point DiscreteNominal cameras, OwningChannel reservoirs, one initial tree per physical subpixel, Hybrid shifts and six bounces. Fully diffuse Cornell, emission-only ceiling light; 18.409167 mm/view.','',
        '| Lookup | Total frame ms | FPS | Moving RMSE | Moving relative RMSE | Hold relative RMSE |',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=summary[arm];lines.append(f"| {arm} | {r['frameMs']:.4f} | {r['fps']:.3f} | {r['moving']['RMSE']:.6f} | {r['moving']['relativeRMSE']:.6f} | {r['hold']['relativeRMSE']:.6f} |")
    lines+=['',f"Profile image parity: {sum(r['bitwiseEqual'] for r in parity)}/{len(parity)} saved validation/quality images are bitwise equal.",'',
        'Timing: median of three process medians, each over 40 moving frames after >=8 frames/2 s preconditioning and 16 stationary warmup frames. D3D12, profiler off, device-fenced renderFrame wall time. Camera/seed assignment, readbacks and disk writes excluded. All three arms ran serially on the same GPU.','',
        'Motion: 30 mm horizontal, 20 mm vertical, 25 mm forward translation with 1.2 degree yaw, -0.8 degree pitch and 1.5 degree roll, applied continuously over 40 frames; static geometry and fixed intrinsics. Eight paired random-seed trajectories. Four moving checkpoints, then an eight-frame hold.','',
        'Reference: two independent 2048-SPP path-tracing halves for each pose, 4096 SPP combined. Hold shares the final moving pose. Metrics are computed on linear physical RGB/subpixels, with no denoising or accumulation of the tested frames. relative RMSE uses R + 0.01 mean(R) as the per-channel denominator.','',
        'SpatialAngular means the existing fast ReducedLattice SpatialAngular implementation (at most 12 candidates, sigma_s=3 logical pixels and sigma_v=0.5 views), not exhaustive SpatialAngular. Profile refinement remains bounded by 96 score evaluations; empirical agreement here does not prove exactness for all calibrations.','',
        'Integration changes applied equally to all arms: matching three-slot nominal rank-tile prefix enabled; nominal EPIDirect allowed with discrete owning-channel temporal lookup; first spatial round reads temporal reservoirs for both central and donor targets. Original fresh-only OwningChannel donors would not implement the requested TS3A3 dataflow.','',
        'Process medians (ms):']
    lines.append('')
    for arm in ARMS:lines.append(f"- {arm}: "+', '.join(f'{v:.4f}' for v in timing[arm]['processMedianMs']))
    lines+=['','Paired comparisons against exhaustive Profile (ratio below 1 is lower error/time):','']
    for arm,c in comparisons.items():
        ci=c['moving']['pairedBootstrapRelativeRMSEratio95']
        lines.append(f"- {arm}: time ratio {c['frameTimeRatio']:.4f}; moving relative RMSE ratio {c['moving']['relativeRMSEratio']:.6f}, paired 95% bootstrap interval [{ci[0]:.6f}, {ci[1]:.6f}].")
    lines+=['','Reference noise / measured moving MSE (maximum over seed/checkpoint):','']
    for arm in ARMS:lines.append(f"- {arm}: {100*summary[arm]['moving']['maxReferenceNoiseFractionOfMSE']:.3f}% (relative-error metric: {100*summary[arm]['moving']['maxReferenceNoiseFractionOfRelativeMSE']:.3f}%).")
    if 'gpuContentionNote' in result:
        lines+=['','GPU scheduling: a separate LightFieldStudio campaign began about 51 seconds after all nine timing processes completed. It overlapped the tail of the first quality arm only; quality-run timings are excluded. Remaining jobs waited for that controller to finish. See gpu-contention-note.json for timestamps.']
    lines+=['','Scope: one Cornell material/calibration setup and one six-DOF trajectory. This is a total-frame and image-quality benchmark, not a claim about all scenes or an isolated lookup-kernel speedup. Exact poses, seeds, configs, raw captures, timings, runtime/source hashes and completion evidence are retained.']
    lines+=['','[Timing and error chart](comparison.png) | [Matched frame comparison](frame-comparison.png) | [Raw results](results.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'completion.json',dict(complete=True,arms=list(ARMS),qualityTrajectoriesPerArm=8,timingProcessesPerArm=3,
        referenceHalves=8,allRequiredPhasesVerified=True,reportSHA256=sha(out/'REPORT.md'),resultsSHA256=sha(out/'results.json'),
        completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    write(out/'progress.json',dict(active=None,completed=True,report='REPORT.md'))
    print(json.dumps(dict(summary=summary,comparisons=comparisons,allProfileImagesBitwiseEqual=result['allProfileImagesBitwiseEqual']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    report(p.parse_args().out)
