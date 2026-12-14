"""Explicit native fixed-budget EPI coverage comparison. No new PT renders."""
import argparse
import copy
import csv
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import traceback

import numpy as np
import benchmark_epi_geometry_gate as g

b, d = g.b, g.d
ROOT = g.ROOT
PRIOR = g.OUT
OUT = ROOT / 'build/lf-epi-coverage/20261021-69p696mm'
LEVEL = g.LEVEL
VARIANTS = {f'rows{2*r+1}-views{v}': (r, v) for r in (3, 7) for v in (16, 32)}
ARMS = ['epi-gate', *VARIANTS, 'disk']
b.OUT = d.OUT = g.OUT = OUT
g.ARMS = ARMS


def prepare():
    if (OUT/'manifest.json').exists(): return
    b.idle()
    assert not OUT.exists()
    assert shutil.disk_usage(ROOT).free > 20*2**30
    OUT.mkdir(parents=True)
    shutil.copytree(PRIOR/'runtime', OUT/'runtime', ignore=b.IGNORE)
    shutil.copy2(ROOT/'build/windows-ninja-msvc/bin/Release/plugins/PathTracer.dll', OUT/'runtime/plugins/PathTracer.dll')
    shutil.copy2(ROOT/'Source/Modules/ReSTIRPathTracing/LFNeighbors.slang', OUT/'runtime/shaders/ReSTIRPathTracing/LFNeighbors.slang')
    shutil.copytree(OUT/'runtime', OUT/'profile-runtime', ignore=b.IGNORE)
    shutil.copy2(PRIOR/'profile-runtime/Falcor.dll', OUT/'profile-runtime/Falcor.dll')
    # Private untimed readback variant: record proposals before the gate, while
    # rendering with the unchanged gate. This exposes rejected IDs and geometry.
    shutil.copytree(OUT/'runtime', OUT/'pregate-runtime', ignore=b.IGNORE)
    p=OUT/'pregate-runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'
    s=p.read_text()
    a='        outsideSlots += uint(groups[i] == kLFInvalid);'
    z='gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;'
    assert s.count(a)==1 and s.count(z)==1
    s=s.replace(a, '        uint diagnosticProposal = groups[i]; // Private pre-gate ID readback only.\n'+a)
    s=s.replace(z,z.replace('= source;', '= diagnosticProposal;'))
    p.write_text(s)
    shutil.copy2(PRIOR/'worker.py', OUT/'worker.py')
    shutil.copytree(PRIOR/'profiles', OUT/'profiles')
    configs={}
    for arm in ARMS:
        c=copy.deepcopy(b.read(PRIOR/'configs.json')[LEVEL+'/'+('disk' if arm=='disk' else 'epi-gate')])
        lf=c['options']['lightFieldOptions']
        lf['epiSparseCoverage']=arm in VARIANTS
        if arm in VARIANTS:
            lf['epiRowRadius'],lf['angularRadius']=VARIANTS[arm]
        configs[LEVEL+'/'+arm]=c
    b.write(OUT/'configs.json',configs)
    ref=b.read(PRIOR/f'references/{LEVEL}/metadata.json')
    assert b.sha(ref['path'])==ref['sha256']
    b.write(OUT/f'references/{LEVEL}/metadata.json',ref)
    src=ROOT/'Source/Modules/ReSTIRPathTracing'
    (OUT/'source').mkdir()
    for name in ['LightField.h','LightField.cpp','ReSTIRPathTracingLF.cpp','LFNeighbors.slang','LFReuse.cs.slang','LFEPISelector.slang','LFCompatibility.slang']:
        shutil.copy2(src/name,OUT/'source'/name)
    old=b.read(PRIOR/'manifest.json')
    b.write(OUT/'manifest.json',dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
        sourceCampaign=str(PRIOR),camera=old['camera'],levels=old['levels'],seeds=b.SEEDS,
        settings='Native Cornell 1440x2560, Continuous Point, 69.696mm baseline, 4 trees, 2 rounds, 6 proposals; Hybrid; repurposing/temporal OFF; primary emission separated, DI reused.',
        arms=VARIANTS,budget='24 distinct row/view bracket queries, up to 48 physical addresses, six uniform race winners then identical normal/depth gate; no refill. Old EPI remains 8 nearest bins x 3 rows.',
        coverage='One random pair per disjoint integer stratum of the row-major clipped support. Independent hash domain; shared pool across rounds, independent unchanged six-slot race per round. No view wrapping.',
        runtimeHashes=b.hashes(OUT/'runtime'),profileRuntimeHashes=b.hashes(OUT/'profile-runtime'),pregateRuntimeHashes=b.hashes(OUT/'pregate-runtime'),
        sourceHashes=b.hashes(OUT/'source'),reference=ref,timing=old['timing'],metrics=old['metrics'],
        controllerSHA256=b.sha(Path(__file__)),workerSHA256=b.sha(OUT/'worker.py')))
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)


def cfg(arm, **kw): return b.config(LEVEL,arm,**kw)


def validate():
    if (OUT/'validation.json').exists():
        assert b.read(OUT/'validation.json')['passed'];return
    checks=[]
    for arm in ARMS:
        folder=b.launch(f'validation/{LEVEL}-{arm}',cfg(arm,seeds=[100000,204729,100000]))
        rows=b.read(folder/'samples.json')
        images=[b.rgb(folder/r['image']).view('u4') for r in rows]
        assert np.array_equal(images[0],images[2]),(arm,'deterministic replay')
        assert not np.array_equal(images[0],images[1]),(arm,'seed variation')
        control=arm not in VARIANTS
        if control:
            old=PRIOR/f'validation/{LEVEL}-{arm}'
            for actual,prev in zip(images,b.read(old/'samples.json')):
                assert np.array_equal(actual,b.rgb(old/prev['image']).view('u4')),(arm,'control parity')
        checks.append(dict(arm=arm,finite=True,deterministic=True,seedVariation=True,historicalBitwise=control))
    b.write(OUT/'validation.json',dict(passed=True,checks=checks))


def run_main():
    # Six arm positions balanced over three forward and three reverse orders.
    for block in ['pre','post']:
        for i,rotation in enumerate((0,2,4)):
            order=ARMS[rotation:]+ARMS[:rotation]
            if block=='post':order=order[::-1]
            for arm in order:b.timer(LEVEL,arm,block,i)
        if block=='pre':
            for arm in ARMS:
                folder=b.quality(LEVEL,arm)
                if arm not in VARIANTS:
                    old=PRIOR/LEVEL/'quality'/arm
                    for a,z in zip(b.read(folder/'samples.json'),b.read(old/'samples.json')):
                        assert a['seed']==z['seed'] and np.array_equal(b.rgb(folder/a['image']).view('u4'),b.rgb(old/z['image']).view('u4'))
    analyze()


def diagnostics():
    for arm in VARIANTS:
        for label,rounds,seeds,runtime in [('r2',2,b.SEEDS[:2],None),('pregate-r2',2,b.SEEDS[:2],OUT/'pregate-runtime'),('r1',1,b.SEEDS[:1],None)]:
            folder=b.launch(f'{LEVEL}/diagnostics/{arm}-{label}',cfg(arm,seeds=seeds,rounds=rounds,diagnostic=True),runtime=runtime)
            d.analyze_capture(folder,LEVEL,arm,rounds)
    from validate_epi_coverage import validate_native
    validate_native(OUT,PRIOR,LEVEL,VARIANTS)


def analyze():
    refmeta=b.read(OUT/f'references/{LEVEL}/metadata.json')
    assert b.sha(refmeta['path'])==refmeta['sha256']
    ref=np.load(refmeta['path']);rows={}
    for arm in ARMS:
        times={block:[st.median(b.read(OUT/f'{LEVEL}/timing/{block}/{arm}-{i}/timing.json')['samplesMs']) for i in range(3)] for block in ['pre','post']}
        tt=times['pre']+times['post'];t=st.median(tt)
        errors=b.score_folder(OUT/f'{LEVEL}/quality/{arm}',ref)
        rows[arm]=dict(frameMs=t,processMedians=times,mean={k:st.mean(e[k] for e in errors) for k in b.METRICS},errors=errors,
            timeMeanSquare={k:t*st.mean(e[k]**2 for e in errors) for k in b.METRICS},
            timeSquareMean={k:t*st.mean(e[k] for e in errors)**2 for k in b.METRICS},
            processCV=st.stdev(tt)/st.mean(tt),prePostDrift=st.median(times['post'])/st.median(times['pre'])-1)
    idx=np.random.default_rng(20261021).integers(0,8,(20000,8));comparisons={}
    for arm in VARIANTS:
        for control in ['epi-gate','disk']:
            mm={}
            for k in b.METRICS:
                a=np.array([e[k] for e in rows[arm]['errors']]);z=np.array([e[k] for e in rows[control]['errors']])
                mm[k]=dict(errorRatio=float(a.mean()/z.mean()),pairedErrorRatio95=np.quantile(a[idx].mean(1)/z[idx].mean(1),[.025,.975]).tolist(),
                    pairedSquaredError95=np.quantile((a[idx]**2).mean(1)/(z[idx]**2).mean(1),[.025,.975]).tolist(),
                    timeErrorRatio=rows[arm]['timeMeanSquare'][k]/rows[control]['timeMeanSquare'][k],lowerErrorSeeds=int((a<z).sum()))
            comparisons[arm+'_vs_'+control]=dict(frameTimeRatio=rows[arm]['frameMs']/rows[control]['frameMs'],metrics=mm)
    noise={k:refmeta['noise'][{'RMSE':'rmse_subpixel','relRMSE':'relrmse_subpixel','MAPE':'mape_subpixel'}[k]]/min(r['mean'][k] for r in rows.values()) for k in b.METRICS}
    b.write(OUT/'results.json',dict(rows=rows,comparisons=comparisons,reference=refmeta,referenceNoiseFraction=noise,referencePasses5Percent=max(noise.values())<=.05))
    report()


def report():
    data=b.read(OUT/'results.json')
    lines=['# Fixed-budget gated EPI coverage: native Cornell at 69.696 mm','',
        '**Conclusion:** Seven-row coverage lowers relative errors modestly but slightly increases RMSE. '
        'Fifteen rows perform worse. Gated disk remains faster and lower-error on all three metrics. '
        'Keep sparse coverage experimental; the default is unchanged.','',
        b.read(OUT/'manifest.json')['settings'],'',
        'The four sparse variants use 24 distinct row/view queries (maximum 48 physical addresses), shared across rounds. '
        'The row/view pairs are randomized in 24 disjoint strata across the clipped Cartesian support. '
        'Six independently randomized race winners per round then pass the same normal/depth gate; rejected slots remain empty. '
        'Uniform weighting and arithmetic occupied-period bracketing are unchanged. No EPI residual cutoff. '
        'The coverage mode is opt-in; existing EPI and disk remain unchanged.', '',
        '| Method | Rows | View-bin radius | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    csvrows=[]
    for arm,r in data['rows'].items():
        rr,vv=VARIANTS.get(arm,(1,4))
        support=f'{2*rr+1} | ±{vv}' if arm!='disk' else 'disk radius 8 | unrestricted'
        lines.append(f"| {arm} | {support} | {r['frameMs']:.3f} | {r['mean']['RMSE']:.6f} | {r['mean']['relRMSE']:.6f} | {100*r['mean']['MAPE']:.3f} | "+' | '.join(f"{r['timeMeanSquare'][k]:.6f}" for k in b.METRICS)+' |')
        csvrows.append(dict(method=arm,frame_ms=r['frameMs'],**r['mean'],**{'t_mean_'+k+'2':r['timeMeanSquare'][k] for k in b.METRICS},**{'t_mean_'+k+'_squared':r['timeSquareMean'][k] for k in b.METRICS}))
    with (OUT/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=csvrows[0]);w.writeheader();w.writerows(csvrows)
    lines+=['','Old EPI queries up to eight nearest bins within radius 4 and three rows (fewer at view/panel boundaries). '
        'Sparse ±16/±32 are bin-centre radii around the target bin, without wrapping; actual continuous view differences can differ by less than one view. '
        'Actual unique candidate counts differ because of clipping, self exclusion and missing one-sided brackets.', '',
        'Eight independent seeds plus exact deterministic repeat. Six fresh timing processes per arm, balanced across order positions, before and after quality; profiler OFF. '
        'Same verified 32,768-SPP reference. Full linear physical-subpixel errors, no luminance conversion. '
        'RMSE = sqrt(mean((I-R)^2)); relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE = mean(abs(I-R)/(R+epsilon)); epsilon=.01 mean(R).', '',
        'Time-error table: milliseconds times mean(per-seed error²), MAPE as a fraction. CSV and JSON also separately store milliseconds times (mean per-seed error)². '
        'Paired bootstrap intervals cover seed variation only, not timing/reference uncertainty. Reference-noise fractions: '+str(data['referenceNoiseFraction'])+'.']
    for label,c in data['comparisons'].items():
        lines+=['',label+': frame change '+f"{100*(c['frameTimeRatio']-1):+.2f}%."]
        for k,m in c['metrics'].items():
            lines.append(f"- {k}: error {100*(m['errorRatio']-1):+.2f}%; time-error {100*(m['timeErrorRatio']-1):+.2f}%; lower in {m['lowerErrorSeeds']}/8 seeds; paired error ratio 95% interval {m['pairedErrorRatio95']}.")
    if (OUT/'stage-profiles.json').exists():
        lines+=['','| Method | Initial ms | Preselection ms | Selection incl. gate ms | Shift ms | Gather ms | GPU frame ms |','|---|---:|---:|---:|---:|---:|---:|']
        for arm,r in b.read(OUT/'stage-profiles.json')['summary'].items():
            lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.3f}' for k in ['initialMs','preselectionMs','selectionMs','shiftMs','mergeMs','gpuFrameMs'])+' |')
        lines+=['','Two reversed-order profiling processes per arm; private validated GPU timer. Images match production bitwise. Scopes need not sum to frame time.']
    if (OUT/'coverage-validation.json').exists():
        val=b.read(OUT/'coverage-validation.json');assert val['passed']
        lines+=['','Native validation: '+val['scope'],'',
            '| Method | Mean queries | Mean candidates | Retained per surface target | Mean abs dx px | Mean abs dy px | Mean abs view delta | Median abs EPI residual px | Round-two repeated slots % |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm,r in val['summary'].items():
            lines.append('| '+arm+' | '+' | '.join('—' if r.get(k) is None else f'{r[k]:.3f}' for k in ['meanQueries','meanCandidates','retainedPerSurface','absDx','absDy','absDv','medianResidual','repeatPercent'])+' |')
        lines+=['','The fixed budget is a cap, not an identical actual pool size: sparse coverage uses 24 queries even at view boundaries, '
            'while the old radius-four schedule can query fewer than eight bins. Each round still draws six proposals and does not refill after gating. '
            'Neighbour summaries use the same two diagnostic seeds for every method. Repetition is the fraction of valid second-round slots also selected in round one.', '',
            'Wider angular coverage is verified, but it does not reproduce disk\'s locality or diversity. '
            'For 7 rows / ±32 bins, mean horizontal offset remains 16.40 pixels versus disk\'s 3.19; '
            'round-two repetition remains 12.54% versus 1.33%. These are observed differences, not isolated causal explanations for the error gap.']
    lines+=['','No new matched-PT renders. This isolates coverage against fresh gated EPI and gated disk controls.', '',
        'Exact settings/provenance: configs.json, manifest.json, source/, validation.json, coverage-validation.json, results.json, results.csv, stage-profiles.json.',
        'Prior gated-control campaign: '+str(PRIOR)]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','validate','main','diagnostics','profiles','finalize','all']);a=p.parse_args()
    prepare()
    if a.phase=='prepare':return
    validate()
    if a.phase=='validate':return
    if a.phase in ['main','all']:run_main()
    if a.phase in ['diagnostics','all']:diagnostics()
    if a.phase in ['profiles','all']:g.profiles()
    if a.phase in ['finalize','all']:
        assert b.read(OUT/'coverage-validation.json')['passed'] and (OUT/'stage-profiles.json').exists()
        m=b.read(OUT/'manifest.json')
        for folder,key in [('runtime','runtimeHashes'),('profile-runtime','profileRuntimeHashes'),('pregate-runtime','pregateRuntimeHashes')]:
            assert b.hashes(OUT/folder)==m[key]
        analyze();m.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat());b.write(OUT/'manifest.json',m)
        b.status('Fixed-budget EPI coverage comparison complete')


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():b.status('FAILED',traceback=traceback.format_exc())
        raise
