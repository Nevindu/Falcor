"""Explicitly invoked EPI post-selection gate comparison; native 69.696 mm Cornell.

Reuses the verified reference; no new PT rendering. Fresh rotated timing and
eight-seed quality for EPI, gated EPI and disk. All artifacts stay in build/.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'build/lf-baseline-ablation/20261021-69p696mm'
OUT = ROOT / 'build/lf-epi-geometry-gate/20261021-69p696mm'
LEVEL = '69p696mm'
ARMS = ['epi', 'epi-gate', 'disk']
sys.path.insert(0, str(PRIOR / 'tools'))
import benchmark_lf_baseline_ablation as b
import diagnose_lf_baseline_ablation as d
b.ROOT = ROOT
b.OUT = OUT
b.SCALES = {LEVEL: 1.0}
d.OUT = OUT


def prepare():
    if (OUT / 'manifest.json').exists():
        return
    b.idle()
    assert not OUT.exists(), 'Inspect incomplete preparation'
    assert shutil.disk_usage(ROOT).free > 15 * 2**30
    OUT.mkdir(parents=True)
    b.status('Preparing native EPI geometry-gate comparison')
    shutil.copytree(PRIOR / 'runtime', OUT / 'runtime', ignore=b.IGNORE)
    plugin = ROOT / 'build/windows-ninja-msvc/bin/Release/plugins/PathTracer.dll'
    shutil.copy2(plugin, OUT / 'runtime/plugins/PathTracer.dll')
    reuse = 'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
    old = (PRIOR / 'runtime' / reuse).read_text()
    assert old.count('#if LF_SINGLEVIEW_GEOMETRY\n') == 1
    patched = old.replace('#if LF_SINGLEVIEW_GEOMETRY\n',
        '#if LF_SINGLEVIEW_GEOMETRY || LF_EPI_GEOMETRY_GATE\n'
        '        // Rejection only: preserve the original EPI race, slot order and proposal\n'
        '        // count. Rejected proposals stay invalid and are never refilled.\n')
    (OUT / 'runtime' / reuse).write_text(patched)
    assert patched == (ROOT / 'Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang').read_text(), 'Unexpected production shader differences'
    shutil.copytree(OUT / 'runtime', OUT / 'profile-runtime', ignore=b.IGNORE)
    shutil.copy2(PRIOR / 'profile-runtime/Falcor.dll', OUT / 'profile-runtime/Falcor.dll')
    shutil.copy2(PRIOR / 'worker.py', OUT / 'worker.py')
    shutil.copytree(PRIOR / 'profiles', OUT / 'profiles')
    configs = {}
    for arm in ARMS:
        cfg = copy.deepcopy(b.read(PRIOR / 'configs.json')[LEVEL + '/' + ('epi' if arm == 'epi-gate' else arm)])
        cfg['options']['lightFieldOptions']['epiGeometryGate'] = arm == 'epi-gate'
        configs[LEVEL + '/' + arm] = cfg
    b.write(OUT / 'configs.json', configs)
    ref = b.read(PRIOR / f'references/{LEVEL}/metadata.json')
    assert b.sha(ref['path']) == ref['sha256']
    b.write(OUT / f'references/{LEVEL}/metadata.json', ref)
    for rel in ['LightField.h', 'LightField.cpp', 'ReSTIRPathTracing.cpp', 'ReSTIRPathTracingLF.cpp', 'LFReuse.cs.slang']:
        dest = OUT / 'source' / rel
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / 'Source/Modules/ReSTIRPathTracing' / rel, dest)
    oldm = b.read(PRIOR / 'manifest.json')
    b.write(OUT / 'manifest.json', dict(status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(),
        sourceCampaign=str(PRIOR), camera=oldm['camera'], levels=oldm['levels'], seeds=b.SEEDS,
        settings=oldm['settings'], gate='After six EPI selections; same shading-normal dot>=0.5 and central-camera relative radial depth<0.1 as disk. No refill.',
        normalization='Unchanged LF gather: retained valid source count, central-only fallback for zero sources; same as disk.',
        runtimeHashes=b.hashes(OUT / 'runtime'), profileRuntimeHashes=b.hashes(OUT / 'profile-runtime'),
        reference=ref, timing=oldm['timing'], metrics=oldm['metrics'],
        controllerSHA256=b.sha(Path(__file__)), workerSHA256=b.sha(OUT / 'worker.py')))
    shutil.copy2(Path(__file__), OUT / Path(__file__).name)


def config(arm, phase='quality', seeds=None, rounds=2, diagnostic=False):
    return b.config(LEVEL, arm, phase, seeds=seeds, rounds=rounds, diagnostic=diagnostic)


def validate():
    if (OUT / 'validation.json').exists():
        assert b.read(OUT / 'validation.json')['passed']
        return
    rows = []
    for arm in ARMS:
        folder = b.launch(f'validation/{LEVEL}-{arm}', config(arm, seeds=[100000, 204729, 100000]))
        samples = b.read(folder / 'samples.json')
        images = [b.rgb(folder / r['image']).view('u4') for r in samples]
        assert np.array_equal(images[0], images[2]), (arm, 'deterministic replay')
        assert not np.array_equal(images[0], images[1]), (arm, 'seed variation')
        if arm != 'epi-gate':
            old = PRIOR / f'validation/{LEVEL}-{arm}'
            prev = b.read(old / 'samples.json')
            for i in range(3):
                assert np.array_equal(images[i], b.rgb(old / prev[i]['image']).view('u4')), (arm, 'historical native image differs')
        rows.append(dict(arm=arm, finite=True, deterministicReplay=True, seedVariation=True, historicalBitwise=arm!='epi-gate'))
    b.write(OUT / 'validation.json', dict(passed=True, rows=rows))


def quality_and_timing():
    # Each arm occupies each process-order position before and after quality.
    for block in ['pre', 'post']:
        for i in range(3):
            order = ARMS[i:] + ARMS[:i]
            if block == 'post': order = order[::-1]
            for arm in order:
                b.timer(LEVEL, arm, block, i)
        if block == 'pre':
            for arm in ARMS:
                folder = b.quality(LEVEL, arm)
                if arm != 'epi-gate':
                    previous = PRIOR / LEVEL / 'quality' / arm
                    old = b.read(previous / 'samples.json')
                    for row, prev in zip(b.read(folder / 'samples.json'), old):
                        assert row['seed'] == prev['seed']
                        assert np.array_equal(b.rgb(folder/row['image']).view('u4'), b.rgb(previous/prev['image']).view('u4')), (arm, 'quality control parity')
    analyze()


def diagnostics():
    for rounds in [1, 2]:
        folder = b.launch(f'{LEVEL}/diagnostics/epi-gate-r{rounds}',
            config('epi-gate', seeds=b.SEEDS[:4], rounds=rounds, diagnostic=True))
        d.analyze_capture(folder, LEVEL, 'epi-gate', rounds)
    checks = []
    for si in range(4):
        old = np.load(PRIOR / f'{LEVEL}/diagnostics/epi-r2/compact-{si:02d}.npz')
        new = np.load(OUT / f'{LEVEL}/diagnostics/epi-gate-r2/compact-{si:02d}.npz')
        one = np.load(OUT / f'{LEVEL}/diagnostics/epi-gate-r1/compact-{si:02d}.npz')
        assert np.array_equal(old['targetIDs'], new['targetIDs'])
        assert np.array_equal(old['targetGeometry'], new['targetGeometry']), 'Primary geometry changed'
        target = old['targetGeometry']; source = old['sourceGeometry']
        camera = np.asarray(b.read(OUT / 'manifest.json')['camera']['position'], dtype='f4')
        td = np.linalg.norm(target[:, :3]-camera, axis=-1)
        sd = np.linalg.norm(source[..., :3]-camera, axis=-1)
        gate = ((old['selected'] != 0xffffffff) & (np.sum(target[:,3:]**2,axis=-1)>0)[None,:,None]
            & (np.sum(source[...,3:]**2,axis=-1)>0)
            & (np.sum(target[None,:,None,3:]*source[...,3:],axis=-1)>=.5)
            & (abs(sd-td[None,:,None])<.1*td[None,:,None]))
        expected = np.where(gate, old['selected'], np.uint32(0xffffffff))
        assert np.array_equal(expected, new['selected']), (si, 'selected IDs differ from exact rejection-only oracle')
        assert np.array_equal(one['selected'], new['selected'][:1]), (si, 'round-one prefix')
        hit = np.sum(target[:,3:]**2,axis=-1)>0
        checks.append(dict(seed=b.SEEDS[si], exactRejectedIDOracle=True, roundPrefix=True,
            targets=len(hit), retainedPerSurfaceTarget=gate[:,hit].sum(axis=-1).mean(axis=1).tolist(),
            retainedPerTarget=gate.sum(axis=-1).mean(axis=1).tolist()))
    b.write(OUT/'gate-validation.json', dict(passed=True, checks=checks,
        scope='Native saved original EPI selections, identical primary geometry, CPU normal/depth oracle, per-slot exact IDs in both rounds; no refill or reordering.'))


def profiles():
    runs = {}
    for repeat in range(2):
        for arm in (ARMS if repeat == 0 else ARMS[::-1]):
            c=config(arm, 'profile', seeds=[])
            folder=b.launch(f'{LEVEL}/profiles/{arm}-{repeat}', c, runtime=OUT/'profile-runtime')
            raw=b.read(folder/'profile.json');assert raw['frame_count']==32
            gpu={k[:-9]:st.mean(v['records']) for k,v in raw['events'].items() if k.endswith('/gpu_time')}
            assert all(np.isfinite(list(gpu.values()))) and min(gpu.values())>=0
            val=OUT/f'validation/{LEVEL}-{arm}'
            assert np.array_equal(b.rgb(folder/b.read(folder/'validation.json')['image']).view('u4'),
                b.rgb(val/b.read(val/'samples.json')[0]['image']).view('u4')), (arm,'profile image parity')
            runs[f'{arm}/{repeat}']=dict(gpuMs=gpu,imageBitwise=True)
    summary={}
    for arm in ARMS:
        rr=[runs[f'{arm}/{i}']['gpuMs'] for i in range(2)]
        means={k:st.mean(r[k] for r in rr) for k in rr[0]}
        pick=lambda suffix:sum(v for k,v in means.items() if k.endswith(suffix))
        summary[arm]=dict(initialMs=pick('/tracePass'),preselectionMs=pick('/LF weighted neighbor preselection'),
            selectionMs=pick('/LF weighted neighbor preselection')+pick('/LF neighbor selection'),
            shiftMs=pick('/LF path shifts'),mergeMs=pick('/LF reservoir gather'),gpuFrameMs=pick('/onFrameRender'),allScopes=means)
        assert all(summary[arm][k]>0 for k in ['initialMs','selectionMs','shiftMs','mergeMs','gpuFrameMs'])
    b.write(OUT/'stage-profiles.json',dict(summary=summary,runs=runs,
        timer='Same validated private Falcor timer as prior campaign; uninstrumented headline timing.'))


def analyze():
    refmeta=b.read(OUT/f'references/{LEVEL}/metadata.json');ref=np.load(refmeta['path'])
    assert b.sha(refmeta['path'])==refmeta['sha256']
    rows={}
    for arm in ARMS:
        times={block:[st.median(b.read(OUT/f'{LEVEL}/timing/{block}/{arm}-{i}/timing.json')['samplesMs']) for i in range(3)] for block in ['pre','post']}
        alltimes=times['pre']+times['post'];t=st.median(alltimes)
        errors=b.score_folder(OUT/f'{LEVEL}/quality/{arm}',ref)
        rows[arm]=dict(frameMs=t,processMedians=times,errors=errors,
            mean={k:st.mean(e[k] for e in errors) for k in b.METRICS},
            timeMeanSquare={k:t*st.mean(e[k]**2 for e in errors) for k in b.METRICS},
            timeSquareMean={k:t*st.mean(e[k] for e in errors)**2 for k in b.METRICS},
            processCV=st.stdev(alltimes)/st.mean(alltimes),prePostDrift=st.median(times['post'])/st.median(times['pre'])-1)
    idx=np.random.default_rng(20261021).integers(0,8,(20000,8))
    comparisons={}
    for a,z in [('epi-gate','epi'),('epi-gate','disk')]:
        metrics={}
        for k in b.METRICS:
            av=np.array([e[k] for e in rows[a]['errors']]);zv=np.array([e[k] for e in rows[z]['errors']])
            metrics[k]=dict(errorRatio=float(av.mean()/zv.mean()),
                pairedSquaredError95=np.quantile((av[idx]**2).mean(1)/(zv[idx]**2).mean(1),[.025,.975]).tolist(),
                timeErrorRatio=rows[a]['timeMeanSquare'][k]/rows[z]['timeMeanSquare'][k],lowerErrorSeeds=int((av<zv).sum()))
        comparisons[a+'_vs_'+z]=dict(frameTimeRatio=rows[a]['frameMs']/rows[z]['frameMs'],metrics=metrics)
    noise={k:refmeta['noise'][{'RMSE':'rmse_subpixel','relRMSE':'relrmse_subpixel','MAPE':'mape_subpixel'}[k]]/min(r['mean'][k] for r in rows.values()) for k in b.METRICS}
    b.write(OUT/'results.json',dict(rows=rows,comparisons=comparisons,reference=refmeta,referenceNoiseFraction=noise,
        referencePasses5Percent=max(noise.values())<=.05))
    report()


def report():
    data=b.read(OUT/'results.json')
    lines=['# EPI post-selection normal/depth gate: 69.696 mm Cornell','',
        'Continuous, Point, native 1440 x 2560, 4 trees, 2 rounds, 6 proposal slots; uniform EPI 8 bins x 3 rows. '
        'Hybrid; full sampling; temporal OFF; primary emission separated, reflected DI reused. '
        'Only gated EPI enables epiGeometryGate. Same gate as disk: primary shading-normal dot >= 0.5 and central-camera radial-depth difference < 10%. No refill.', '',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in data['rows'].items():
        lines.append(f"| {arm} | {r['frameMs']:.3f} | {r['mean']['RMSE']:.6f} | {r['mean']['relRMSE']:.6f} | {100*r['mean']['MAPE']:.3f} | "+' | '.join(f"{r['timeMeanSquare'][k]:.6f}" for k in b.METRICS)+' |')
    lines+=['','Eight independent quality seeds plus deterministic replay. Fresh six-process rotated timing per arm, before/after quality; profiler OFF. '
        'Times in ms; time-error uses mean per-seed squared errors and MAPE fractions. JSON also includes time times squared mean errors. '
        'Full linear illumination, physical subpixel errors; no luminance conversion. Existing 32,768-SPP reference reused after control parity checks.', '',
        'RMSE = sqrt(mean((I-R)^2)); relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE = mean(abs(I-R)/(R+epsilon)); epsilon = 0.01 mean(R).', '',
        'Unchanged gather normalizes using retained valid source count, including its pairwise MIS terms; zero retained sources copy the central reservoir. Six proposal attempts remain fixed.']
    for label,c in data['comparisons'].items():
        lines+=['',label+': frame change '+f"{100*(c['frameTimeRatio']-1):+.2f}%."]
        for k,m in c['metrics'].items():
            lines.append(f"- {k}: error change {100*(m['errorRatio']-1):+.2f}%; time-error change {100*(m['timeErrorRatio']-1):+.2f}%; lower in {m['lowerErrorSeeds']}/8 seeds; paired squared-error ratio 95% interval {m['pairedSquaredError95']}.")
    lines+=['','Intervals cover seed variation only, not timing or reference uncertainty. Reference noise/error fractions: '+str(data['referenceNoiseFraction'])+'.']
    if (OUT/'stage-profiles.json').exists():
        lines+=['','| Method | Initial ms | Selection ms | Shift ms | Gather ms | GPU frame ms |','|---|---:|---:|---:|---:|---:|']
        for arm,r in b.read(OUT/'stage-profiles.json')['summary'].items():
            lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.3f}' for k in ['initialMs','selectionMs','shiftMs','mergeMs','gpuFrameMs'])+' |')
        lines+=['','Two reversed-order profiling processes per arm with validated private timer; profile images match production bitwise. Scopes need not sum to frame time.']
    if (OUT/'gate-validation.json').exists():
        gate=b.read(OUT/'gate-validation.json');assert gate['passed']
        retained=np.mean([x['retainedPerSurfaceTarget'] for x in gate['checks']],axis=0)
        lines+=['','Native rejection-only validation passed for four seeds, both rounds: saved original selected IDs become either the identical ID in the identical slot or invalid, exactly matching the CPU geometry gate. Primary geometry is unchanged; one-round IDs match the two-round prefix. Diagnostic images and reservoir-plus-emission reconstruction match bitwise.',
                'Mean retained proposals per surface target by round: '+str(retained.tolist())+'.']
    lines+=['','No new matched-PT runs. This isolates the selector gate against fresh EPI/disk controls. Previous matched PT results retain their original timing context.',
        '', 'Source campaign: '+str(PRIOR), 'Full precision and provenance: results.json, manifest.json, validation.json, gate-validation.json, stage-profiles.json.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','validate','main','diagnostics','profiles','finalize','all']);args=p.parse_args()
    prepare()
    if args.phase=='prepare':return
    validate()
    if args.phase=='validate':return
    if args.phase in ['main','all']:quality_and_timing()
    if args.phase in ['diagnostics','all']:diagnostics()
    if args.phase in ['profiles','all']:profiles()
    if args.phase in ['finalize','all']:
        assert b.read(OUT/'gate-validation.json')['passed'] and (OUT/'stage-profiles.json').exists()
        manifest=b.read(OUT/'manifest.json')
        assert b.hashes(OUT/'runtime')==manifest['runtimeHashes']
        assert b.hashes(OUT/'profile-runtime')==manifest['profileRuntimeHashes']
        analyze()
        manifest.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat())
        b.write(OUT/'manifest.json',manifest)
        b.status('EPI gate comparison complete',report=str(OUT/'REPORT.md'))


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():b.status('EPI gate comparison stopped for inspection',traceback=traceback.format_exc())
        raise
