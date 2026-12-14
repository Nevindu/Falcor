"""Summarize the frozen anchor-shift campaign without launching renders."""
import difflib
import shutil
import statistics as st
import xml.etree.ElementTree as ET
import benchmark_lf_anchor_rgb_shift as b
from analyze_lf_point_primary_cache import profile, EVENTS, PT

NAMES=('baseline','copy','shift')
LABELS=dict(baseline='Full LF gated disk',copy='Anchor RGB copy',shift='Anchor RGB final shift')
EVENTS.update({'Destination DI':PT+'LF destination direct lighting',
               'Final anchor shifts':PT+'LF reservoir pipeline/LF final anchor shifts'})


def summary(v):
    return dict(mean=st.mean(v),standardError=st.stdev(v)/len(v)**.5 if len(v)>1 else 0,
                min=min(v),max=max(v),values=v)


def main():
    q=b.read(b.OUT/'quality.json');v=b.read(b.OUT/'validation.json')
    assert v['cacheEquivalence']['allBitwiseEqual']
    assert all(q['regression'][n]['allBitwiseEqual'] for n in ('baseline','copy'))
    groups={}
    for n in NAMES:
        assert len(q['rows'][n])==8
        for detail in ('coarse','fine'):
            rows=[profile(b.OUT/f'profile/{n}-{detail}-{i}') for i in (1,2,3)]
            for row in rows:
                if detail=='fine':row['All shifts']=row.get('Path shifts',0)+row.get('Final anchor shifts',0)
            groups[n+'-'+detail]={k:summary([r.get(k,0.) for r in rows])
                for k in ['wallOffMs','wallOnMs',*EVENTS,'All shifts'] if detail=='fine' or k in rows[0]}
    timing=[]
    for label,key,detail in [('Frame wall time (profiler OFF)','wallOffMs','coarse')]+[(k,k,'fine') for k in [*EVENTS,'All shifts']]:
        timing.append(dict(metric=label,**{n:groups[n+'-'+detail][key]['mean'] for n in NAMES}))
    metrics={n:{k:summary([r[k] for r in q['rows'][n]]) for k in b.METRICS} for n in NAMES}
    time_error={n:{k:groups[n+'-coarse']['wallOffMs']['mean']*st.mean(r[k]**2 for r in q['rows'][n])
                   for k in b.METRICS} for n in NAMES}
    stats={n:b.read(b.OUT/f'quality/{n}/samples.json')[0]['statistics'] for n in NAMES}
    manifest=b.read(b.OUT/'manifest.json')
    assert manifest['runtimeHashes']==b.common.runtime_hashes(b.OUT/'runtime')
    tests=[]
    for p in sorted((b.OUT/'unit-tests').glob('*.xml')):
        t=ET.parse(p)
        assert not t.findall('.//failure') and not t.findall('.//error') and not t.findall('.//skipped')
        tests.extend(c.get('name') for c in t.findall('.//testcase'))
    assert len(tests)==11
    r=dict(timing=timing,processGroups=groups,metrics=metrics,timeError=time_error,
        statistics=stats,quality=q,validation=v,unitTests=tests,runtimeUnchanged=True,
        originalModesBitwiseUnchanged=True,
        method='Same per-frame sampling settings; derived time-error products, not a new accumulated equal-time PT comparison.')
    extra=b.OUT/'additional-validation.json'
    if extra.exists():r['additionalValidation']=b.read(extra)
    b.write(b.OUT/'results.json',r)
    report(r)
    root=b.OUT.parent;patch=[]
    paths=[p.relative_to(root/'before') for p in (root/'before').rglob('*') if p.is_file()]
    paths += [b.Path(p) for p in ('Source/Modules/ReSTIRPathTracing/LFFinalAnchorShift.cs.slang',
        'tests/light_field/benchmark_lf_anchor_rgb_shift.py','tests/light_field/analyze_lf_anchor_rgb_shift.py')]
    for rel in paths:
        before=root/'before'/rel;after=root/'after'/rel
        after.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(b.ROOT/rel,after)
        patch.extend(difflib.unified_diff(before.read_text().splitlines(True) if before.exists() else [],
            after.read_text().splitlines(True),fromfile='a/'+rel.as_posix() if before.exists() else '/dev/null',tofile='b/'+rel.as_posix()))
    (root/'implementation.patch').write_text(''.join(patch),encoding='utf-8')
    for script in ('benchmark_lf_anchor_rgb_shift.py','analyze_lf_anchor_rgb_shift.py'):
        shutil.copy2(b.ROOT/'tests/light_field'/script,b.OUT/script)
    b.write(b.OUT/'delivery-audit.json',dict(runtimeUnchanged=True,nativeSeeds=8,profileProcesses=18,
        gpuFrames=576,unitTests=11,originalModesBitwiseUnchanged=True,
        hashes={p.name:b.common.sha(p) for p in (b.OUT/'REPORT.md',b.OUT/'results.json',root/'implementation.patch')}))
    print((b.OUT/'REPORT.md').read_text(encoding='utf-8'))


def report(r):
    def link(label,path):return f'[{label}](<{path.as_posix()}>)'
    base=r['statistics']['baseline'];a=r['statistics']['shift'];t=r['timing'][0]
    lines=['**Anchor-only RGB reuse followed by shifted expansion: Cornell Box**','',
        f"The new mode renders in **{t['shift']:.3f} ms/frame**, versus {t['baseline']:.3f} ms for full LF gated disk and {t['copy']:.3f} ms for anchor RGB copying. This is **{t['baseline']/t['shift']:.3f}x faster than full LF**. It maintains {a['groups']:,} RGB anchor reservoirs ({100*a['groups']/a['targets']:.2f}% of the {a['targets']:,} physical targets) throughout reuse, then shifts the final selected paths to the remaining targets.",'',
        f"Mean per-frame RMSE is {r['metrics']['shift']['rmse_subpixel']['mean']:.6f}, versus {r['metrics']['baseline']['rmse_subpixel']['mean']:.6f} for full LF and {r['metrics']['copy']['rmse_subpixel']['mean']:.6f} for copying. The derived time x MSE product is **{100*(1-r['timeError']['shift']['rmse_subpixel']/r['timeError']['baseline']['rmse_subpixel']):.2f}% lower than full LF**. This establishes a better measured frame-level time-error tradeoff, while accumulated equal-time convergence remains untested.",'',
        'Settings: native 1440x2560 Cornell Box, Point primary sampling, 1 RIS tree, 3 reuse rounds, 6 disk proposal slots, radius 10 panel pixels, SingleView geometry gate, Reconnection, temporal OFF, separate DI retained in the final image. The primary-hit cache is ON. Eight independent frame seeds; no temporal or image accumulation. Same 16,384-SPP point-filtered reference as the previous campaign.','',
        '**Implementation**','',
        'Enable `lightFieldOptions.repurposing=true`, `compactAnchorTracing=true`, and `repurposingMode="AnchorRGBShift"`, with `sampleDI=false`. The mode retains the existing compact RGB anchor selection and reuse. After the three rounds, one compute invocation per group shifts the final normalized RGB reservoir to each non-anchor physical primary ray. It applies the reconnection Jacobian, categorical anchor-probability correction, and forward/reverse MIS compensation, including failed shifts. Reservoir confidence is not divided out a second time. Only a scalar indirect output is expanded; non-anchor reservoirs never participate in reuse.','',
        'Each physical target gets its own separate DI. Anchor DI comes from initial path tracing; a new non-anchor pass evaluates primary emission, primary next-event estimation and first-BSDF light hits using the original MIS calculation, then stops. The final image adds this DI to the shifted indirect contribution. Thus the mode saves long-path tracing and repeated reservoir reuse, but still performs primary intersections and short DI paths for non-anchors. The full primary-hit cache is populated by these two passes and shared by reuse and final expansion.','',
        'This mode currently requires Point interlaced rendering, compact anchor tracing, luminance RGB initial/reuse targets, Direct SingleView disk sampling, no guiding, Analytic/RankedPool, and temporal OFF. It is opt-in. Existing full LF and AnchorRGBCopy images remain bit-for-bit unchanged on all eight native seeds.','',
        '**Timing**','','| Metric | Full LF ms | Anchor copy ms | Anchor final shift ms |','|---|---:|---:|---:|']
    for row in r['timing']:
        lines.append(f"| {row['metric']} | {row['baseline']:.3f} | {row['copy']:.3f} | {row['shift']:.3f} |")
    lines += ['',
        'Frame wall times use profiler-disabled samples in three independent coarse-scope processes per method. GPU stage times use three fine-scope processes. Eighteen balanced-order processes; 576 captured GPU frames. Each process uses two seconds preconditioning, 24 warmup + 16 wall samples, 24 warmup + 33 profile frames (32 valid GPU records), then 24 warmup + 16 wall samples. Captures/statistics are outside timing. Nested stages must not be added together. Path shifts is reuse only; All shifts adds final expansion. These pass times do not isolate hardware RT-unit or memory-bus utilization.','',
        '| Configuration | Wall mean ms | Process-mean range ms | GPU frame ms |','|---|---:|---:|---:|']
    for n,g in r['processGroups'].items():
        w=g['wallOffMs'];lines.append(f"| {n} | {w['mean']:.3f} | {w['min']:.3f}-{w['max']:.3f} | {g['GPU frame interval']['mean']:.3f} |")
    lines += ['', '**Physical-subpixel errors**','','| Method | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|']
    for n,m in r['metrics'].items():
        lines.append(f"| {LABELS[n]} | {m['rmse_subpixel']['mean']:.6f} | {100*m['relrmse_subpixel']['mean']:.3f}% | {100*m['mape_subpixel']['mean']:.3f}% |")
    lines += ['',
        'For all physical subpixels, RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)). Each stored R/G/B component is a separate LF measurement; no luminance conversion is used for scoring. The table averages the eight per-seed metrics. Standard errors and all values are in results.json.', '',
        f"Epsilon={r['quality']['reference']['protocol']['mape_floor']:.12g}, from the unchanged physical-subpixel-v2 protocol. The finite-reference split-noise estimate is {r['quality']['reference']['noise']}. No reference-noise subtraction was applied.",'',
        '**Derived time-error products**','','| Method | ms x MSE | ms x relMSE | ms x mean(MAPE squared) |','|---|---:|---:|---:|']
    for n,v in r['timeError'].items():
        lines.append(f"| {LABELS[n]} | {v['rmse_subpixel']:.6f} | {v['relrmse_subpixel']:.6f} | {v['mape_subpixel']:.6f} |")
    lines += ['',
        'These products multiply measured frame time by mean squared per-seed errors. Smaller is better; MAPE squared is a heuristic. This campaign does not establish long-time convergence or compare newly accumulated equal-time images against PT. The shifted estimator removes untransported radiance copying, but these tests alone are not a proof that the complete reused estimator is unbiased.','',
        '**Validation and memory**','',
        'Release PathTracer, Mogwai and FalcorTest built successfully. Eleven selected CPU/D3D12 tests passed. The new finite-domain GPU test covers unequal anchor probabilities, normalized source weights, Jacobians and failed shifts. Two-seed 144x256 diagnostics reconstruct final MIS coefficients on CPU (including a 1:3:7 anchor-weight variant), verify scalar indirect + per-target DI resolves exactly, and compare cache ON/OFF images bit for bit. Destination DI matches the original full-path renderer bit for bit. Compact reservoir bytes, selected neighbours and anchor/group maps match AnchorRGBCopy bit for bit: final expansion does not modify the preceding reuse rounds.','',
        'The baseline and the unequal-anchor stress test expose pre-existing near-singular-path numerical validation failures during initial/reuse transport. The old frozen renderer reproduces the tested counters and the corresponding baseline images or compact anchor reservoirs exactly; shader tolerances were not relaxed. Equal-anchor one-tree shifted-mode checks pass with zero inverse/identity failures. Final expansion has zero inverse failures in all tested one-tree variants, including unequal anchors. Ordinary rejected/occluded final shifts are expected and are handled by the MIS compensation.','',
        f"Four reservoir banks total {base['reservoirBankBytes']/2**30:.3f} GiB for full LF and {a['reservoirBankBytes']/2**30:.3f} GiB for final-shift mode. The final scalar indirect buffer adds {a['finalIndirectBytes']/2**20:.2f} MiB. The full point-hit cache occupies {a['pointPrimaryHitCacheBytes']/2**20:.2f} MiB; unlike AnchorRGBCopy, destination DI storage also covers every physical target. These are selected allocations, not total VRAM.",'',
        'Evidence: '+link('results and per-seed metrics',b.OUT/'results.json')+', '+link('validation',b.OUT/'validation.json')+', '+link('campaign script',b.ROOT/'tests/light_field/benchmark_lf_anchor_rgb_shift.py')+', '+link('final expansion shader',b.ROOT/'Source/Modules/ReSTIRPathTracing/LFFinalAnchorShift.cs.slang')+', '+link('configuration',b.ROOT/'docs/light_field/CONFIGURATION.md')+', '+link('turn-only patch',b.OUT.parent/'implementation.patch')+'.']
    if 'additionalValidation' in r:lines += ['', 'Additional checks: '+link('multi-tree DI and reconstruction validation',b.OUT/'additional-validation.json')+'.']
    (b.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
