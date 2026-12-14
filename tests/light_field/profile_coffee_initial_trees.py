"""Profile Coffee initial tracing with unchanged scene/SSA; private cost ablation."""
import argparse
import shutil
import os
import subprocess
import numpy as np
import benchmark_coffee_ssa_trees as bench
import diagnose_coffee_ssa_transport as util

b=bench.b
OUT=bench.OUT/'initialization-profile'
BASE=bench.BASE

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():return
    parent=b.read(BASE/'manifest.json');assert b.hashes(bench.RUNTIME)==parent['runtimeHashes']
    # The only diagnostic runtime drops merging across initial trees. It still
    # traces every tree and updates within-tree RIS. Not a valid quality arm.
    private=OUT/'no-cross-tree-merge-runtime'
    shutil.copytree(bench.RUNTIME,private,ignore=b.IGNORE)
    p=private/'shaders/ReSTIRPathTracing/ReSTIRPT.slang';t=p.read_text()
    old='''        PathReservoir previous = {};
        if (path.getSampleIdx() != totalSamples - 1) previous = pathReservoirs[reservoirIdx];
        pathReservoirs[reservoirIdx] = PathReservoir::accumulateLFTree(previous, path.restirPTData.pathRis,
            path.restirPTData.pathRcInfo.initRandomSeed, path.lfSample, path.getSampleIdx(), totalSamples, path.sg);'''
    new='''        // PRIVATE COST ABLATION: retain only the last tree, while tracing all.
        // This intentionally changes the estimator; do not report image quality.
        if (path.getSampleIdx() == 0)
            pathReservoirs[reservoirIdx] = PathReservoir::accumulateLFTree(PathReservoir(), path.restirPTData.pathRis,
                path.restirPTData.pathRcInfo.initRandomSeed, path.lfSample, 0u, 1u, path.sg);'''
    p.write_text(util.once(t,old,new))
    worker=(BASE/'worker.py').read_text()
    # Independent validation capture uses a saved Coffee seed. Pixel statistics
    # are collected only AFTER all normal timing/profiling and image capture.
    worker=util.once(worker,'        estimate(100000)\n        save(\'validation.json\',dict(image=capture(\'validation\')))',
        "        estimate(27182819)\n        save('validation.json',dict(image=capture('validation')))")
    marker="save('completion.json', dict(complete=True))"
    stats="""if cfg.get('captureRayCounts',False):
    renderer.pixelStats.enabled = True
    rayrows=[]
    for seed in [27182819,27287548]:
        estimate(seed)
        rayrows.append(dict(seed=seed,stats=renderer.pixelStats.stats))
    save('pixel-statistics.json',rayrows)
    renderer.pixelStats.enabled = False
"""
    worker=util.once(worker,marker,stats+marker)
    (OUT/'worker.py').write_text(worker)
    b.write(OUT/'manifest.json',dict(camera=parent['camera'],parentRuntimeHashes=parent['runtimeHashes'],privateRuntimeHashes=b.hashes(private),
        configuration='Original CoffeeMaker materials, camera, Continuous point, S6 S6 A6, RGB/luminance target, no temporal. Same neighbouring coverage for all reuse profiles.',
        arms='t1,t2,t4,PT1,PT4 production; last-only4 discards earlier trees ONLY in private cost ablation, not a valid estimator comparison.',
        timing='Two processes per arm with reversed order. Falcor GPU timestamps separate from profiler-off frame medians; ray statistics collected after timing.'))

def run():
    assert b.read(bench.OUT/'floor-path-audit/validation.json')['passed'],'Finish floor audit first'
    b.OUT=OUT;prepare()
    order=['t1','t2','t4','pt1','pt4','last-only4']
    for rep in range(2):
        for arm in order if rep==0 else reversed(order):
            cfg=bench.cfg('t4' if arm=='last-only4' else arm,'profile')
            cfg.update(validationCapture=arm in ('t1','t4'),captureRayCounts=rep==0)
            runtime=OUT/'no-cross-tree-merge-runtime' if arm=='last-only4' else bench.RUNTIME
            folder=b.launch(f'{arm}-{rep}',cfg,runtime=runtime)
            if cfg['validationCapture']:
                old=BASE/'ssa/quality' if arm=='t1' else bench.OUT/'t4/quality'
                saved=b.read(old/'samples.json')[0];v=b.read(folder/'validation.json')
                assert np.array_equal(b.rgb(folder/v['image']).view('u4'),b.rgb(old/saved['image']).view('u4'))
    analyze()

def analyze():
    result={}
    for arm in ['t1','t2','t4','pt1','pt4','last-only4']:
        entries=[]
        for rep in range(2):
            f=OUT/f'{arm}-{rep}'
            if not(f/'completion.json').exists():continue
            p=b.read(f/'profile.json');w=b.read(f/'wall-times.json')
            gpu={k:float(np.mean(v['records'])) for k,v in p['events'].items() if k.endswith('/gpu_time')}
            trace=[v for k,v in gpu.items() if k.endswith('/tracePass/gpu_time')];assert len(trace)==1
            entries.append(dict(frameMs=float(np.median(w['beforeMs']+w['afterMs'])),traceMs=trace[0],gpu=gpu))
        if entries:result[arm]=dict(frameMs=float(np.median([e['frameMs'] for e in entries])),traceMs=float(np.mean([e['traceMs'] for e in entries])),processes=entries)
        s=OUT/f'{arm}-0/pixel-statistics.json'
        if s.exists():result[arm]['rayStatistics']=b.read(s)
    b.write(OUT/'results.json',result)
    print({k:{x:v[x] for x in ('frameMs','traceMs')} for k,v in result.items()},flush=True)

def hardware():
    import csv
    import math
    # Reuse previously successful GPU Trace settings, with bounded capture.
    old=b.read(bench.c.ROOT/'build/lf-hardware-profile/20261014/triage-6/launch.json')['command']
    worker=(bench.c.ROOT/'tests/light_field/profile_lf_hardware_worker.py').read_text().replace('estimate(100000)','estimate(27182819)')
    (OUT/'hardware-worker.py').write_text(worker)
    summaries={}
    for arm in ('t1','t4'):
        folder=OUT/f'hardware-{arm}'
        short=arm=='t4' and (folder/'stdout.log').exists() and 'periodic sampling data was dropped' in (folder/'stdout.log').read_text(errors='replace')
        if short:folder=OUT/'hardware-t4-short'
        low=short and (folder/'stdout.log').exists() and 'periodic sampling data was dropped' in (folder/'stdout.log').read_text(errors='replace')
        if low:folder=OUT/'hardware-t4-lowbandwidth'
        folder.mkdir(exist_ok=True)
        (folder/'capture').mkdir(exist_ok=True)
        cfg=bench.cfg(arm,'profile');cfg.update(phase='hardware',hardwareLoopSeconds=100)
        b.write(folder/'settings.json',cfg)
        env=os.environ.copy();env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',LF_HW_BASE_WORKER=str(OUT/'worker.py'))
        overrides=';'.join(k+'='+env[k] for k in ('LF_EQUAL_TIME_OUTPUT','LF_EQUAL_TIME_SETTINGS','FALCOR_DEVMODE','PYTHONDONTWRITEBYTECODE','LF_HW_BASE_WORKER'))+';'
        cmd=old.copy()
        for key,value in {'--exe':str(bench.RUNTIME/'Mogwai.exe'),'--dir':str(bench.RUNTIME),'--env':overrides,
                          '--args':subprocess.list2cmdline(['--headless','--device-type','d3d12','--script',str(OUT/'hardware-worker.py')]),
                          '--output-dir':str(folder/'capture'),'--start-after-ms':'45000','--max-duration-ms':'600'}.items():cmd[cmd.index(key)+1]=value
        if short:
            cmd[cmd.index('--max-duration-ms')+1]='300'
            cmd[cmd.index('--pm-bandwidth-limit')+1]='500'
            cmd[cmd.index('--allocated-event-buffer-memory-kb')+1]='200000'
        if low:
            cmd[cmd.index('--max-duration-ms')+1]='200'
            cmd[cmd.index('--pm-bandwidth-limit')+1]='100'
        if not(folder/'exit.json').exists():
            b.idle();b.write(folder/'launch.json',dict(command=cmd))
            print('Hardware',arm,flush=True)
            with (folder/'stdout.log').open('w') as log:
                p=subprocess.run(cmd,cwd=bench.RUNTIME,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
            b.write(folder/'exit.json',dict(code=p.returncode))
        log=(folder/'stdout.log').read_text(errors='replace')
        warnings=[s for s in log.splitlines() if 'TARGET WARNING:' in s or 'TARGET ERROR:' in s]
        export=folder/'capture/BASE_UNLOCKED'
        if not(export/'GPUTRACE_REGIMES.xls').exists():
            summaries[arm]=dict(unavailable=True,warnings=warnings,exit=b.read(folder/'exit.json'));continue
        rows=list(csv.DictReader((export/'GPUTRACE_REGIMES.xls').open(),delimiter='\t'))
        times=list(csv.DictReader((export/'D3DPERF_EVENTS.xls').open(),delimiter='\t'));assert len(rows)==len(times)
        entries=[]
        for row,t in zip(rows,times):
            assert row['flattened_event_name'].split('/')[-1]==t['event_text'].strip()
            if not row['flattened_event_name'].endswith('/tracePass/raytraceScene'):continue
            metrics={}
            for k,v in row.items():
                try:x=float(v)
                except ValueError:continue
                if math.isfinite(x):metrics[k]=x
            entries.append(dict(ms=float(t['time_ms']),metrics=metrics))
        keys=set(k for e in entries for k in e['metrics'])
        means={k:sum(e['ms']*e['metrics'][k] for e in entries if k in e['metrics'])/sum(e['ms'] for e in entries if k in e['metrics']) for k in keys}
        saved=BASE/'ssa/quality' if arm=='t1' else bench.OUT/'t4/quality';v=b.read(folder/'validation.json');c=b.read(saved/'samples.json')[0]
        parity=np.array_equal(b.rgb(folder/v['image']).view('u4'),b.rgb(saved/c['image']).view('u4'));assert parity
        summaries[arm]=dict(folder=str(folder),ranges=len(entries),metrics=means,warnings=warnings,imageBitwiseParity=bool(parity),rangesTotalMs=sum(e['ms'] for e in entries))
    b.write(OUT/'hardware-summary.json',summaries)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--hardware',action='store_true');a=p.parse_args()
    if a.run:run()
    elif a.hardware:hardware()
    elif a.analyze:analyze()
    else:p.error('Explicit --run or --analyze required')
