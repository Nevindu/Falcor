"""Reproduce the uniform EPI round-count timing anomaly without rendering."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import threading
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'build/reverse-epi-comparison/20261020'
OUT = ROOT / 'build/epi-round-timing-audit/20261021'
LAYOUTS = ['padded', 'compact', 'round-major']


def run(order):
    folder = OUT / order
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LF_REVERSE_EPI_COMPARE=str(PRIOR/'input.bin'),
               LF_EPI_ROUND_AUDIT=str(folder), LF_REVERSE_EPI_PROFILE_ORDER='reverse' if order.endswith('reverse') else 'forward', FALCOR_DEVMODE='0')
    if 'serial-' in order: env['LF_EPI_AUDIT_SERIAL']='1'
    if order.startswith(('direct-','verified-')): env['LF_EPI_AUDIT_DIRECT']='1'
    if order in ('legacy-telemetry','fixed-original'):
        shutil.copyfile(PRIOR/'input.bin',folder/'input.bin')
        env['LF_REVERSE_EPI_COMPARE']=str(folder/'input.bin')
        env['LF_REVERSE_EPI_PROFILE_ORDER']='forward'
        env.pop('LF_EPI_ROUND_AUDIT',None)
    sources=[ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cpp',
             ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cs.slang',
             ROOT/'build/windows-ninja-msvc/bin/Release/FalcorTest.exe']
    (folder/'manifest.json').write_text(json.dumps(dict(environment={k:v for k,v in env.items() if k.startswith(('LF_EPI','LF_REVERSE','FALCOR_DEVMODE'))},
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),indent=2))
    stop = threading.Event()
    start = time.perf_counter()
    def monitor():
        with (folder/'telemetry.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['hostSeconds', 'pstate', 'graphicsMHz', 'memoryMHz', 'powerW', 'gpuPercent', 'temperatureC'])
            while not stop.is_set():
                p = subprocess.run(['nvidia-smi', '--query-gpu=pstate,clocks.gr,clocks.mem,power.draw,utilization.gpu,temperature.gpu',
                                    '--format=csv,noheader,nounits'], capture_output=True, text=True)
                if p.returncode == 0:
                    for row in csv.reader(p.stdout.splitlines()):
                        w.writerow([time.perf_counter()-start]+[x.strip() for x in row]); f.flush()
                stop.wait(.25)
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    with (folder/'gpu.log').open('w') as log:
        p = subprocess.run([str(ROOT/'build/windows-ninja-msvc/bin/Release/FalcorTest.exe'),
                            '--device-type', 'd3d12', '--test-case', 'LightFieldReverseEPISelectorComparison'],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    stop.set(); thread.join(timeout=5)
    (folder/'exit.json').write_text(json.dumps(dict(exitCode=p.returncode,wallSeconds=time.perf_counter()-start),indent=2))
    print(folder, 'exit', p.returncode, flush=True)
    if p.returncode: raise SystemExit(p.returncode)


def ids(path, n, rounds, layout):
    a = np.fromfile(path, '<u4')
    if layout == 'round-major': return a.reshape(rounds,n,6).transpose(1,0,2)
    return a.reshape(n,3 if layout=='padded' else rounds,6)[:,:rounds]


def summary(a):
    a = np.array(a, float)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p10=float(np.percentile(a,10)),p90=float(np.percentile(a,90)),min=float(a.min()),max=float(a.max()))


def analyze():
    expected = np.load(PRIOR/'expected.npz')
    result = dict(parity={},timings={},pairedRatios={},telemetry={},legacy={},timerValidation={})
    for order in ['forward','reverse','serial-forward','serial-reverse','direct-forward','direct-reverse',
                  'direct-serial-forward','direct-serial-reverse','verified-forward','verified-reverse','verified-serial-forward']:
        folder = OUT/order
        if not (folder/'paired.csv').exists(): continue
        assert json.loads((folder/'exit.json').read_text())['exitCode']==0
        baseline = ids(folder/'padded-r3.large.ids.u32',524160,3,'padded')
        for layout in LAYOUTS:
            for rounds in (2,3):
                name=f'{layout}-r{rounds}'
                small=ids(folder/f'{name}.ids.u32',8190,rounds,layout)
                large=ids(folder/f'{name}.large.ids.u32',524160,rounds,layout)
                expected_small=expected[f'epi-uniform-r{rounds}'][:,:rounds]
                mismatches=int(np.any(small!=expected_small,axis=2).sum())
                large_mismatches=int(np.any(large!=baseline[:,:rounds],axis=2).sum())
                assert mismatches==large_mismatches==0,(order,name,mismatches,large_mismatches)
                result['parity'][f'{order}:{name}']=dict(savedOracleMismatchedSets=mismatches,
                    largeCrossLayoutMismatchedSets=large_mismatches,largeRoundSets=524160*rounds)
        grouped={}; blocks={}
        timing_rows=list(csv.DictReader((folder/'paired.csv').open()))
        if order.startswith('verified-'):
            fixed_errors=[abs(float(x['msPerDispatch'])-float(x['fixedCopyMsPerDispatch'])) for x in timing_rows]
            lag_errors=[abs(float(x['uncheckedCopyMsPerDispatch'])*int(x['batch'])-
                            float(prev['msPerDispatch'])*int(prev['batch'])) for prev,x in zip(timing_rows,timing_rows[4:])]
            result['timerValidation'][order]=dict(measurements=len(timing_rows),fixedCopyMaxErrorMs=max(fixed_errors),
                uncheckedPreviousMatches=int(np.sum(np.array(lag_errors)<1e-8)),uncheckedPreviousComparisons=len(lag_errors),
                uncheckedPreviousMaxErrorMs=max(lag_errors))
            assert max(fixed_errors)==0, 'Explicit-transition readback differs from direct readback'
        for row in timing_rows:
            key=f"{LAYOUTS[int(row['layout'])]}:{row['queries']}:{row['batch']}"
            rounds=int(row['rounds']); ms=float(row['msPerDispatch'])
            grouped.setdefault(f'{key}:r{rounds}',[]).append(ms)
            blocks.setdefault(key,{}).setdefault(int(row['block']),{}).setdefault(rounds,[]).append(ms)
        for key,values in grouped.items(): result['timings'].setdefault(key,{})[order]=summary(values)
        for key,b in blocks.items():
            ratios=[np.mean(v[2])/np.mean(v[3]) for v in b.values()]
            result['pairedRatios'].setdefault(key,{})[order]=summary(ratios)
        telemetry=list(csv.DictReader((folder/'telemetry.csv').open()))
        result['telemetry'][order]={c:summary([float(x[c]) for x in telemetry]) for c in ['graphicsMHz','memoryMHz','powerW','gpuPercent','temperatureC']}
        result['telemetry'][order]['pstates']=sorted(set(x['pstate'] for x in telemetry))
    for file in [PRIOR/'timings-forward.csv',PRIOR/'timings-reverse.csv',OUT/'legacy-repeat/timings-forward.csv',
                 OUT/'legacy-telemetry/timings-forward.csv']:
        groups={}
        if not file.exists(): continue
        for row in csv.DictReader(file.open()):
            if 'uniform' not in row['arm']: continue
            groups.setdefault(f"{row['arm']}:{row['queries']}",[]).append(float(row['ms']))
        result['legacy'][str(file)]={key:summary(values) for key,values in groups.items()}
    paths=[ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cpp',
           ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cs.slang',Path(__file__)]
    result['hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    old_manifest=json.loads((PRIOR/'manifest.json').read_text())
    result['productionSelectorHashesUnchanged']=all(hashlib.sha256((ROOT/'Source/Modules/ReSTIRPathTracing'/p).read_bytes()).hexdigest()==h
                                                    for p,h in old_manifest['productionHashes'].items())
    assert result['productionSelectorHashesUnchanged']
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    if all(x in result['timerValidation'] for x in ['verified-forward','verified-reverse','verified-serial-forward']):
        report(result)
    for key,processes in result['pairedRatios'].items():
        print(key, {o:round(s['median'],4) for o,s in processes.items()})


def report(r):
    def time_ms(layout,n,rounds,orders=('verified-forward','verified-reverse'),batch=16):
        return np.mean([r['timings'][f'{layout}:{n}:{batch}:r{rounds}'][o]['median'] for o in orders])
    lines=['# Uniform EPI: two versus three reuse rounds — timing audit', '', 'Date: 2026-10-21.', '',
        '**The earlier large two-round slowdown is not a stable selector cost.** Under verified timestamps and '
        'sustained GPU work, two rounds are slightly faster than three. The investigation found both a reproducible '
        'timestamp-readback defect and a strong dependence on submission/readback cadence. No native image rendering '
        'or matched-PT benchmark was run.', '', '## What was wrong', '',
        '1. **A reused Falcor GpuTimer can return the preceding measurement on this setup.** '
        '`GpuTimer::resolve()` writes timestamp results into its device-local resolve buffer, then '
        '`copyResource()` transitions that buffer to CopySource. The next resolve does not transition it '
        'back to CopyDest. An experimental copy path with that transition omitted reproduces the stale '
        'readback; adding only the transition makes it agree exactly with resolving directly to a readback buffer.',
        '2. **One-dispatch submit/wait timing changes the measured workload.** The original harness resolves, '
        'copies, submits and waits after every dispatch. That protocol reproduces the large reversal. '
        'With the same kernels and verified timestamps, queued batches converge to a small advantage for two rounds. '
        'The CPU wait is outside the timestamp interval, but execution gaps and submission boundaries can affect '
        'the following GPU work. The precise driver/cache/scheduling cause of this cadence effect is not isolated.',
        '3. **Output padding is not the explanation.** The same sustained result holds for the original '
        '18-slot padded layout, a compact per-query layout, and the renderer’s round-major layout.', '',
        'The stale-reading bug by itself does not explain the whole original 26% gap: most original samples '
        'within a block measured the same arm. It does explain stale boundary samples and can swap labels '
        'in alternating comparisons. Both the readback defect and the cadence dependence had to be controlled.', '',
        '## Timestamp proof', '',
        '| Verified process | Measurements | Explicit-transition copy versus direct readback: maximum error | Unchecked copy equals preceding measurement |',
        '|---|---:|---:|---:|']
    for order,s in r['timerValidation'].items():
        lines.append(f"| {order} | {s['measurements']} | {s['fixedCopyMaxErrorMs']:.9f} ms | {s['uncheckedPreviousMatches']}/{s['uncheckedPreviousComparisons']} |")
    lines += ['', 'These comparisons use the same timestamp query values. For the queued protocol, the first '
        'four values have no previous block; all subsequent unchecked-copy values match the prior block. '
        'The usual GpuTimer values are retained alongside the independent readings in each CSV. Preliminary '
        '`forward`, `reverse`, `serial-*` results used the uncorrected timer and are diagnostic evidence only. '
        'Use `verified-*` for the conclusions below.', '', '## Verified sustained timings', '',
        'NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 596.71, D3D12. Each arm is precompiled. '
        'For each layout/size, both arms receive one second of warm-up. Sixteen dispatches are queued per '
        'timed segment; ABBA/BAAB order alternates for 16 blocks, with a single wait after each four-segment block. '
        'Two fresh processes reverse the initial arm order. Numbers below are means of process medians '
        '(32 samples per arm/process/configuration); their ranges are process-median ranges, not confidence intervals.', '',
        '| Output layout | Queries per dispatch | Two rounds, ms | Three rounds, ms | Two-round time reduction |',
        '|---|---:|---:|---:|---:|']
    for layout in LAYOUTS:
        for n in (8190,131040,524160):
            t2,t3=[time_ms(layout,n,k) for k in (2,3)]
            lines.append(f'| {layout} | {n:,} | {t2:.6f} | {t3:.6f} | {100*(1-t2/t3):.3f}% |')
    lines += ['', 'The renderer-style layout at 131,040 queries has these process medians:', '',
        '| Process | Two rounds, ms | Three rounds, ms |', '|---|---:|---:|']
    for order in ('verified-forward','verified-reverse'):
        lines.append(f"| {order} | {time_ms('round-major',131040,2,(order,)):.6f} | {time_ms('round-major',131040,3,(order,)):.6f} |")
    a,b=[time_ms('padded',131040,k,('verified-serial-forward',),1) for k in (2,3)]
    c,d=[time_ms('padded',131040,k,('verified-serial-forward',),16) for k in (2,3)]
    lines += ['', '## Submission-cadence control', '',
        'The verified serial control uses the same compiled kernels but waits after every timed segment. '
        'Within that one process, at 131,040 queries with the original padded layout:', '',
        '| Dispatches per segment | Two rounds, ms | Three rounds, ms | Two/three ratio |', '|---|---:|---:|---:|',
        f'| 1, wait after every dispatch | {a:.6f} | {b:.6f} | {a/b:.4f} |',
        f'| 16, wait after the batch | {c:.6f} | {d:.6f} | {c/d:.4f} |', '',
        'Thus the large reversal can be a real observed duration under the stop/start profiling protocol, '
        'while being an artifact as a prediction of sustained selector throughput. There is no evidence here '
        'that adding a third reuse round makes the native renderer faster. Telemetry records high graphics '
        'and memory clocks during both kinds of work; a simple low-clock explanation is insufficient.', '',
        'The original reported 0.730624 ms (two rounds) versus 0.578880 ms (three rounds) is superseded '
        'as evidence about the relative intrinsic selector cost. Raw historical measurements are preserved.', '',
        '## Settings and validation', '',
        '- Native Cornell point guides: 4,095 targets × two seeds = 8,190 target/seed queries; repurposing OFF.',
        '- Uniform EPI, six neighbours, eight scheduled view bins, three rows, no residual cutoff; production '
        'arithmetic lookup, occupied-period skipping and fixed-six uniform pools.',
        '- The larger dispatches repeat saved geometry 16 or 64 times with independently offset random seeds. '
        'These are sampled kernel tests, not a full native raster-order frame.',
        '- All 8,190-query outputs match saved production selection expectations across layouts. '
        'All 524,160-query variants match across layouts, and the first two rounds match between the two- '
        'and three-round kernels. No selection algorithm or RNG was changed.',
        f'- Production selector source hashes unchanged: {r["productionSelectorHashesUnchanged"]}.', '',
        'Both round counts construct the same candidate geometry once. A third round adds its own hash/ranking '
        'work over that shared pool. Consequently, removing a round need not save one third of selection time. '
        'The measured small sustained difference is compatible with substantial shared work, but this test '
        'does not attribute hardware cycles to individual shader operations.', '',
        '## Changes and limits', '',
        'The standalone test harness now resolves its reported timestamps directly into a readback buffer '
        'and subtracts integer ticks before converting to milliseconds. Its `ms` field is the independent '
        'measurement; `legacyMs` is retained only as a diagnostic. Paired batch profiling and the three output '
        'layouts are available through the audit mode. No renderer, production selector, or core GpuTimer '
        'source was changed. The core timer correction is identified and demonstrated in test code.', '',
        'This investigation does not recompute previous native frame-time or equal-time error results. '
        'Those use different profiling workflows and require separate provenance checks before making broader '
        'claims. The prior Reverse EPI report’s neighbour IDs/residual distributions remain valid; its standalone '
        'timing ratios should be remeasured with this verified sustained protocol before quantitative use.', '',
        '## Sources and reproduction', '',
        f'- Output and raw data: `{OUT}`', f'- Original report: `{PRIOR / "REPORT.md"}`',
        f'- Controller: `{Path(__file__).resolve()}`',
        f'- Test implementation: `{ROOT / "Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cpp"}`',
        f'- Test shader: `{ROOT / "Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cs.slang"}`',
        f'- Timer defect location: `{ROOT / "Source/Falcor/Core/API/GpuTimer.cpp"}` (`resolve`, lines 111–134).',
        '- Run `python tests/light_field/audit_epi_round_timing.py verified-forward`, then '
        '`verified-reverse`, then `verified-serial-forward`; use `analyze` to verify IDs and regenerate this report.',
        '- Each final process saves settings/source/binary hashes, all timestamps, hardware telemetry, '
        'selected IDs and the FalcorTest log. `results.json` preserves full precision and all diagnostic stages.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=['forward','reverse','serial-forward','serial-reverse',
        'direct-forward','direct-reverse','direct-serial-forward','direct-serial-reverse','verified-forward','verified-reverse',
        'verified-serial-forward','legacy-telemetry','fixed-original','analyze'])
    a=p.parse_args(); analyze() if a.phase=='analyze' else run(a.phase)
