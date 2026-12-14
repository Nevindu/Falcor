"""Isolate temporal-enabled current-frame fast paths and address scoring.

Uses frozen scenes and trajectories from the temporal integration campaign.
No new references, matched PT, neighbour changes, or primary localization edits.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_interlaced_temporal_motion as c
import profile_interlaced_temporal as p

OUT=c.OUT.parent/'temporal-point-fast-paths'

def prepare():
    c.prepare()
    manifest=OUT/'manifest.json'
    if manifest.exists():
        m=c.b.read(manifest)
        for scene in c.SOURCES:assert c.b.hashes(OUT/('runtime-'+scene))==m['runtimeHashes'][scene]
        assert c.b.sha(OUT/'worker.py')==m['workerSHA256']
        return
    prefix=(c.ROOT/'tests/light_field/render_interlaced_temporal_motion.py').read_text().split('\nif reference:\n    pose(',1)[0]
    worker=prefix+'\n'+p.TAIL
    compile(worker,'temporal-fast-path-worker','exec');(OUT/'worker.py').write_text(worker)
    hashes={}
    for scene in c.SOURCES:
        dst=OUT/('runtime-'+scene)
        shutil.copytree(p.OUT/('runtime-'+scene),dst,ignore=c.b.IGNORE)
        shutil.copy2(c.b.DEPLOY/'plugins/PathTracer.dll',dst/'plugins/PathTracer.dll')
        shutil.copy2(c.ROOT/'Source/Modules/ReSTIRPathTracing/LFTemporalLookup.slang',dst/'shaders/ReSTIRPathTracing/LFTemporalLookup.slang')
        hashes[scene]=c.b.hashes(dst)
    (OUT/'campaign').mkdir(exist_ok=True)
    shutil.copy2(c.OUT/'campaign/coffee-camera-right-validated.json',OUT/'campaign/coffee-camera-right-validated.json')
    c.b.write(manifest,dict(runtimeHashes=hashes,workerSHA256=c.b.sha(OUT/'worker.py'),
        parentCampaign=str(c.OUT),profileCampaign=str(p.OUT),
        protocol='Individual controls: SA30, both scenes, seed0. Final controls: both arithmetic modes, both scenes, two seeds and reversed order. Fenced profiler-off trajectory before/after GPU capture. Native frames4/35 checked bitwise against original campaign for every run.',
        settings='Unchanged native Continuous Point, full sampling, 1 tree, S6/S6/A6, common RGB targets, separated primary emission, DI reused, horizontal camera-right motion 1mm/frame, original scene-specific baselines/materials.',
        controls=dict(none='all disabled',identity='singleton initialization only',defer='SSA deferred payload only',view='SSA cached point view only',primary='current-frame primary-hit cache only',score='direct coordinate scoring and hoisted calibration correction reciprocal only',all='four point fast paths plus score')))

def prepare_final():
    path=OUT/'manifest-final.json'
    if path.exists():
        m=c.b.read(path)
        for scene in c.SOURCES:assert c.b.hashes(OUT/('runtime-final-'+scene))==m['runtimeHashes'][scene]
        return
    hashes={}
    for scene in c.SOURCES:
        dst=OUT/('runtime-final-'+scene)
        shutil.copytree(OUT/('runtime-'+scene),dst,ignore=c.b.IGNORE)
        shutil.copy2(c.b.DEPLOY/'plugins/PathTracer.dll',dst/'plugins/PathTracer.dll')
        hashes[scene]=c.b.hashes(dst)
    c.b.write(path,dict(runtimeHashes=hashes,defaults='Identity initialization + deferred SSA payload + cached point view + current-frame primary-hit cache + fast temporal scoring. Automatic point fast paths are scoped to Point/full-sampling/Continuous/common-RGB/arithmetic-temporal configurations without transport validation.',
        note='Separate frozen runtime so individual-control artifacts retain their original binary. Optimized runs leave both optimization environment variables unset to test production defaults. Baseline controls explicitly disable both.'))

def run(scene,arm,variant,repeat,final=False):
    folder=OUT/'campaign'/scene/arm/(variant+f'-{repeat}')
    cfg=c.config(scene,arm,'profile');cfg['seeds']=[c.SEEDS[repeat]]
    cfg.update(split=False,validateImages=True,variant=variant)
    cfg['options']['lightFieldOptions']['profileReuseStages']=True
    if not (folder/'completion.json').exists():
        assert not folder.exists(),f'Inspect incomplete run: {folder}'
        assert shutil.disk_usage(OUT).free>5*2**30
        folder.mkdir(parents=True);c.b.write(folder/'settings.json',cfg)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
        env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),
            LF_TEMPORAL_PROFILE_SPLIT='0',LF_TEMPORAL_POINT_FAST_PATHS='none' if variant=='score' else variant,
            LF_TEMPORAL_FAST_SCORE='1' if variant in ['score','all','reuse'] else '0',FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
        if variant=='optimized':
            del env['LF_TEMPORAL_POINT_FAST_PATHS'];del env['LF_TEMPORAL_FAST_SCORE']
        runtime=OUT/(('runtime-final-' if final else 'runtime-')+scene)
        print('RUN',scene,arm,variant,repeat,flush=True);c.b.write(OUT/'progress.json',dict(active=str(folder)))
        start=time.perf_counter()
        with (folder/'process.log').open('w') as log:
            child=subprocess.run([str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],
                cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        c.b.write(folder/'process-result.json',dict(code=child.returncode,seconds=time.perf_counter()-start,runtime=str(runtime)))
        assert child.returncode==0 and (folder/'completion.json').exists(),folder
        assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    else:assert c.b.read(folder/'settings.json')==cfg
    oldfolder=c.OUT/'campaign'/scene/arm/'quality'
    old=c.b.read(oldfolder/'trajectories.json')[repeat]['frames'];checks=[]
    for row in c.b.read(folder/'validation.json'):
        ref=next(x for x in old if x['frame']==row['frame'])
        a=c.b.rgb(folder/row['image']);b=c.b.rgb(oldfolder/ref['image'])
        checks.append(dict(frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4'))),
            maxAbsDifference=float(np.max(abs(a-b)))))
    c.b.write(folder/'image-parity.json',checks)
    print('PARITY',scene,arm,variant,repeat,checks,flush=True)
    summarize()

def summarize():
    records=[]
    for path in sorted((OUT/'campaign').glob('*/*/*/image-parity.json')):
        folder=path.parent;cfg=c.b.read(folder/'settings.json');tm=c.b.read(folder/'timing.json');prof=c.b.read(folder/'profile.json')
        gpu={k[:-9]:float(np.mean(v['records'])) for k,v in prof['events'].items() if k.endswith('/gpu_time')}
        def event(suffix):
            v=[v for k,v in gpu.items() if k.endswith('/'+suffix)]
            assert len(v)<=1,(suffix,v)
            return v[0] if v else 0.
        stages={k:event(v) for k,v in dict(frame='onFrameRender',trace='PathTracer/tracePass',initialization='LF initialize targets',
            temporal='LF temporal reuse',collect='LF temporal collect history',temporalShift='LF temporal path shifts',temporalMerge='LF temporal reservoir merge',
            SSA='LF spatial angular reuse',selection='LF spatial angular reuse/LF neighbor selection',shift='LF spatial angular reuse/LF path shifts',merge='LF spatial angular reuse/LF reservoir gather').items()}
        records.append(dict(scene=cfg['sceneName'],arm=cfg['arm'],variant=cfg['variant'],seed=cfg['seeds'][0],folder=str(folder),
            cleanWallMedian=float(np.median(tm['beforeMs']+tm['afterMs'])),gpu=stages,parity=c.b.read(path)))
    count_keys=['reuseForwardShifts','reuseReverseShifts','temporalForwardShifts','temporalReverseShifts',
                'reuseDispatchesThisFrame','temporalDispatchesThisFrame','temporalDomains','reuseTargets']
    for r in records:
        baseline=next((x for x in records if (x['scene'],x['arm'],x['seed'],x['variant'])==
            (r['scene'],r['arm'],r['seed'],'none')),None)
        if baseline is None:continue
        a=c.b.read(Path(r['folder'])/'statistics-after-timing.json')
        b=c.b.read(Path(baseline['folder'])/'statistics-after-timing.json')
        r['workCountParity']={k:a[k]==b[k] for k in count_keys}
        assert all(r['workCountParity'].values()),(r['folder'],r['workCountParity'])
    c.b.write(OUT/'results.json',dict(records=records))

def report():
    summarize();records=c.b.read(OUT/'results.json')['records']
    lines=['# Moving-camera temporal point fast paths','',
        'Native Falcor 9 Go interlaced rendering, Continuous Point, full sampling, one initial tree, S6/S6/A6. '
        'Common RGB/luminance reservoir target, conditional physical-channel shading, primary emission separated, DI reused. '
        'Hybrid shifts, six bounces, history cap 20. Cornell uses the fully diffuse override; CoffeeMaker retains its original materials. '
        'The scenes, cameras, native baselines and horizontal 1 mm/frame camera-right motion match the parent temporal campaign.','',
        '## What changed','',
        '- Identity initialization: skip redundant singleton anchor-shift queue/evaluation; retain the original initialization merge.',
        '- Deferred SSA payload: preserve reservoir decisions and RNG; copy the winning path payload once after candidate processing.',
        '- Cached point view: reuse the current-frame guide view with the previously validated ray-construction expression.',
        '- Primary-hit cache: record fresh current-frame point hits for current-frame SSA. Temporal forward/reverse shifts explicitly opt out; previous-camera hits are never read from the current-frame cache.',
        '- Address scoring: score known coordinates directly, avoiding ID decoding; reuse the uniform FP64 reciprocal in the calibrated quotient correction. The explicit rounding stages, candidate addresses, traversal order, score metric and tie-break are preserved. Primary-ray localization is unchanged.','',
        '## Validation','',
        'The D3D12 GPU tests pass: 134,743 replay queries preserve selected IDs, score bits and check counts for both arithmetic modes; '
        'all 11,059,200 native subpixels preserve calibrated center bits in each of the two view orientations (22,118,400 checks). '
        'The existing temporal-domain GPU test also passes. See gpu-test.log. This establishes parity for the tested native calibration, not a proof for arbitrary calibrations.','',
        f'{len(records)} completed native renderer runs. Every run compares frames 4 and 35 against the saved parent-campaign images for the same seed. '
        f'{sum(all(p["differentComponents"]==0 for p in r["parity"]) for r in records)}/{len(records)} runs pass bitwise image parity. '
        'No full reservoir-buffer hash claim is made.','',
        '## Timing protocol','',
        'Each process runs the same 32 moving frames with the profiler disabled before and after a 32-frame GPU capture. '
        'Clean wall time is the median of the 64 device-fenced samples. GPU times are means across the captured trajectory. '
        'Image/statistics readback is outside timing. Individual controls use one process per scene with SA30; final comparisons use two seeds and reverse configuration order on repeat two. '
        'Ranges across two processes are descriptive, not confidence intervals. GPU child scopes are inclusive and must not be added to their parent.','',
        '## Individual controls (SA30, first seed)','',
        '| Scene | Control | Frame wall ms | Init GPU ms | Temporal collect ms | Trace GPU ms | SSA shift ms | SSA merge ms | Image parity |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in records:
        if r['arm']!='sa30' or r['seed']!=c.SEEDS[0] or r['variant'] in ['all','optimized','reuse']:continue
        g=r['gpu'];ok=all(p['differentComponents']==0 for p in r['parity'])
        lines.append(f'| {r["scene"]} | {r["variant"]} | {r["cleanWallMedian"]:.3f} | '+
            ' | '.join(f'{g[k]:.3f}' for k in ['initialization','collect','trace','shift','merge'])+f' | {"bitwise" if ok else "FAILED"} |')
    lines+=['','## Combined controls','',
        '| Scene | Lookup | Control | Processes | Mean frame wall ms | Process range ms | GPU frame ms | Init ms | Temporal collect ms | SSA shift ms | SSA merge ms |',
        '|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for scene in c.SOURCES:
        for arm in ['profile18','sa30']:
            for variant in ['none','reuse','optimized']:
                rows=[r for r in records if (r['scene'],r['arm'],r['variant'])==(scene,arm,variant)]
                if not rows:continue
                wall=[r['cleanWallMedian'] for r in rows]
                lines.append(f'| {scene} | {arm} | {variant} | {len(rows)} | {np.mean(wall):.3f} | {min(wall):.3f}–{max(wall):.3f} | '+
                    ' | '.join(f'{np.mean([r["gpu"][k] for r in rows]):.3f}' for k in ['frame','initialization','collect','shift','merge'])+' |')
    lines+=['','## Frame-time change','',
        '| Scene | Lookup | Before ms | Optimized ms | Reduction |',
        '|---|---|---:|---:|---:|']
    for scene in c.SOURCES:
        for arm in ['profile18','sa30']:
            before=[r['cleanWallMedian'] for r in records if (r['scene'],r['arm'],r['variant'])==(scene,arm,'none')]
            after=[r['cleanWallMedian'] for r in records if (r['scene'],r['arm'],r['variant'])==(scene,arm,'optimized')]
            if len(before)!=2 or len(after)!=2:continue
            a,b=np.mean(before),np.mean(after)
            lines.append(f'| {scene} | {arm} | {a:.3f} | {b:.3f} | {100*(1-b/a):.2f}% |')
    lines+=['','`profile18` is ArithmeticProfile (at most 18 address scores); `sa30` is ArithmeticSpatialAngular '
        '(at most 30 address scores). Both select one historical reservoir; they use different scoring metrics, so compare before/after within each mode.','',
        '`reuse` combines identity initialization, deferred payload, cached view and fast lookup, with primary-hit caching disabled. '
        '`optimized` uses production defaults, including current-frame primary-hit caching when the existing cachePointPrimaryHits option is enabled. '
        'The no-primary-cache combined control has one seed per scene; the principal baseline/default comparisons have two.','',
        'The isolated and combined controls show that the primary-hit cache has no clear net frame benefit in Cornell, '
        'but does benefit CoffeeMaker. It remains conditional on the existing cachePointPrimaryHits option. '
        'The saved combined no-cache control allows this tradeoff to be assessed without changing initialization, lookup or merge behavior.','',
        'The saved active forward/reverse shift counts, temporal-domain counts and reuse-dispatch counts also match the corresponding baseline for every compared run.','',
        '## Sources and scope','',
        '- `manifest.json`: frozen runtimes, worker hash, settings and controls.',
        '- `results.json`: per-process timings, stage times and image parity counts.',
        '- `campaign/<scene>/<lookup>/<control>-<repeat>/`: settings, profiles, wall samples, images, logs and parity checks.',
        '- `offline/queries.bin`, `offline/gpu-mode-*.u32`: saved-query fixture and GPU replay results.',
        '- `before/`: source snapshot before this optimization work.',
        '- Parent references, error metrics and matched PT remain in `../temporal-direct-integration/`. No new PT matching or reference rendering is part of this experiment. '
        'Bitwise-equal checkpoint images have identical error metrics to their parent images; a new equal-time PT claim requires a fresh timing match.',
        '- Process controls `LF_TEMPORAL_POINT_FAST_PATHS` and `LF_TEMPORAL_FAST_SCORE` must be fixed before renderer creation. '
        'The first chooses `none`, `identity`, `defer`, `view`, `primary`, `reuse` or `all`; the second chooses 0/1. '
        'With neither variable set, the validated Point/full-sampling/Continuous/common-RGB arithmetic-temporal configuration enables the point fast paths and arithmetic lookup uses fast scoring. '
        'Other temporal configurations retain the original point-fast-path gating.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['isolate','final','summarize'],default='isolate');args=parser.parse_args()
    prepare()
    if args.stage=='isolate':
        for scene in c.SOURCES:
            for variant in ['none','identity','defer','view','primary','score']:run(scene,'sa30',variant,0)
    elif args.stage=='final':
        prepare_final()
        for scene in c.SOURCES:run(scene,'sa30','reuse',0,final=True)
        for repeat in range(2):
            for scene in (list(c.SOURCES) if repeat==0 else list(c.SOURCES)[::-1]):
                for arm in ['profile18','sa30']:
                    for variant in (['none','optimized'] if repeat==0 else ['optimized','none']):run(scene,arm,variant,repeat,final=True)
    report();c.b.write(OUT/'progress.json',dict(completedStage=args.stage,active=None))

if __name__=='__main__':main()
