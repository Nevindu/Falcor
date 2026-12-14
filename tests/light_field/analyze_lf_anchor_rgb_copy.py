"""Reduce the frozen anchor-copy campaign; no renders are launched."""
import difflib
import shutil
import statistics as st
import xml.etree.ElementTree as ET
import benchmark_lf_anchor_rgb_copy as b
from analyze_lf_point_primary_cache import profile as read_profile, EVENTS


def summary(values):
    return dict(mean=st.mean(values),standardError=st.stdev(values)/len(values)**.5 if len(values)>1 else 0,
                min=min(values),max=max(values),values=values)


def main():
    out=b.OUT
    validation=b.read(out/'validation.json')
    assert validation['cacheEquivalence']['allBitwiseEqual'] and validation['gatingOnlyRejects']
    assert b.read(out/'baseline-regression.json')['allBitwiseEqual']
    diagnostic=b.read(out/'copy-error-diagnostic.json')
    assert diagnostic['diagnosticsBitwiseUnchanged']
    groups={}
    for name in ('baseline-coarse','anchor-coarse','baseline-fine','anchor-fine'):
        rows=[read_profile(out/f'profile/{name}-{i}') for i in (1,2,3)]
        groups[name]={k:summary([r.get(k,0.) for r in rows]) for k in ['wallOffMs','wallOnMs',*EVENTS]}
    timing=[]
    for label,key,detail in [('Frame wall time (profiler OFF)','wallOffMs','coarse')]+[(k,k,'fine') for k in EVENTS]:
        a=groups['baseline-'+detail][key]['mean'];c=groups['anchor-'+detail][key]['mean']
        timing.append(dict(metric=label,baselineMs=a,anchorMs=c,savedMs=a-c,reductionPercent=100*(a-c)/a if a else 0.,speedup=a/c if c else None))
    q=b.read(out/'quality.json'); metrics={};time_error={};stats={}
    for name in ('baseline','anchor'):
        frame=groups[name+'-coarse']['wallOffMs']['mean']
        metrics[name]={k:summary([r[k] for r in q['rows'][name]]) for k in b.METRICS}
        time_error[name]={k:frame*st.mean(r[k]**2 for r in q['rows'][name]) for k in b.METRICS}
        stats[name]=b.read(out/f'quality/{name}/samples.json')[0]['statistics']
    manifest=b.read(out/'manifest.json')
    assert manifest['runtimeHashes']==b.common.runtime_hashes(out/'runtime')
    tests=[]
    for p in (out/'unit-tests').glob('*.xml'):
        t=ET.parse(p);assert not t.findall('.//failure') and not t.findall('.//error') and not t.findall('.//skipped')
        tests += [v.get('name') for v in t.findall('.//testcase')]
    assert len(tests)==10
    result=dict(timing=timing,processGroups=groups,metrics=metrics,timeError=time_error,
        statistics=stats,quality=q,validation=validation,copyErrorDiagnostic=diagnostic,unitTests=tests,runtimeUnchanged=True,
        baselineBitwiseUnchanged=True,method='Same settings and per-frame sample budget; not a new equal-time PT match.')
    b.write(out/'results.json',result)
    write_report(result)
    root=out.parent; changes=[]
    for before in (root/'before').rglob('*'):
        if not before.is_file():continue
        rel=before.relative_to(root/'before');after=root/'after'/rel
        after.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(b.ROOT/rel,after)
        changes.extend(difflib.unified_diff(before.read_text().splitlines(True),after.read_text().splitlines(True),fromfile='a/'+rel.as_posix(),tofile='b/'+rel.as_posix()))
    (root/'implementation.patch').write_text(''.join(changes))
    for name in ('benchmark_lf_anchor_rgb_copy.py','analyze_lf_anchor_rgb_copy.py'):
        shutil.copy2(b.ROOT/'tests/light_field'/name,out/name)
    b.write(out/'delivery-audit.json',dict(runtimeUnchanged=True,nativeSeeds=8,profileProcesses=12,gpuFrames=384,
        unitTests=len(tests),baselineBitwiseUnchanged=True,nativeCopyOraclePassed=True,
        hashes={p.name:b.common.sha(p) for p in (out/'REPORT.md',out/'results.json',root/'implementation.patch')}))
    print(b.read(out/'REPORT.md') if False else (out/'REPORT.md').read_text(encoding='utf-8'))


def write_report(r):
    def link(label,path):return f'[{label}](<{path.as_posix()}>)'
    a=r['statistics']['anchor'];base=r['statistics']['baseline'];t=r['timing'][0]
    lines=['**Anchor-only RGB reuse with final radiance copy: Cornell gated disk**','',
        f"Frame time changed from **{t['baselineMs']:.3f} to {t['anchorMs']:.3f} ms** ({t['speedup']:.3f}x speedup). The mode maintains **{a['reuseTargets']:,} active RGB reservoirs**, compared with {base['reuseTargets']:,} physical-subpixel reservoirs. It traces {a['freshPaths']:,} fresh paths/frame and performs no anchor-to-member shifts. The original baseline remains bit-for-bit identical to all eight saved native captures.",'',
        'Cornell Box, native 1440x2560 interlaced output, Point primaries, 1 initial RIS tree, 3 reuse rounds, 6 disk proposal slots, radius 10 panel pixels, Reconnection, separate DI retained in final output, temporal OFF, explicit decoupled shading OFF. The point primary-hit cache is ON in both arms. Each raw image is one frame with no accumulation. Both modes use the same eight frame seeds and original 16,384-SPP point-filtered reference.','',
        '**Implementation and estimator**','',
        '`repurposing=true, repurposingMode="AnchorRGBCopy"` opts into the new mode; the default `Shift` behavior is retained. Groups have up to one member of each colour in the same discrete view bin. One random anchor is selected per group per frame. All initial and reused reservoirs use a luminance target and retain RGB transport. Reservoir banks, separate DI, primary-hit cache and gating geometry use compact group storage. Reuse is dispatched only for groups. There is no per-member initialization or channel reweighting. Final resolve copies the corresponding component of the anchor\'s separate DI plus normalized RGB indirect reservoir to each member.','',
        'The original six panel-space disk offsets are generated per active group. A proposed physical subpixel maps to its group\'s selected anchor. The actual anchor must lie inside the original radius, then pass the same shading-normal and radial-depth gate. Duplicate and self-group proposals remain slots; rejected proposals are not refilled. Group mapping changes the candidate distribution, so this is not identical neighbour coverage. Reconnection visibility and forward/reverse shifts still occur between active anchors.','',
        '**This is approximate LF reconstruction.** Different members have different primary rays even within the same discrete view bin. Copying both direct and indirect illumination introduces spatial/angular reconstruction bias. The images are not expected to match the full-target renderer. Errors below compare against the original physical-subpixel reference, without luminance conversion or any filtering. No equal-time PT match or high-SPP bias-isolation experiment was run.','',
        '**Timing**','','| Metric | Current LF ms | Anchor RGB copy ms | Reduction |','|---|---:|---:|---:|']
    for v in r['timing']:
        lines.append(f"| {v['metric']} | {v['baselineMs']:.3f} | {v['anchorMs']:.3f} | {v['reductionPercent']:.2f}% |")
    lines += ['', 'Frame wall time uses profiler-disabled samples from three independent coarse-scope processes per method. Shift and other GPU stages use three fine-scope processes. Balanced process order; each process uses two seconds preconditioning, 24 warmup + 16 wall samples, 24 warmup + 33 captured frames (32 GPU records), then 24 warmup + 16 more wall samples. Captures and statistics are outside timing. Nested stage rows must not be added together.','',
        '| Configuration | Wall mean ms | Range of process means ms | GPU frame ms |','|---|---:|---:|---:|']
    for name,g in r['processGroups'].items():
        w=g['wallOffMs'];lines.append(f"| {name} | {w['mean']:.3f} | {w['min']:.3f}–{w['max']:.3f} | {g['GPU frame interval']['mean']:.3f} |")
    lines += ['', '**Error metrics: mean over eight independent seed images**','',
        '| Method | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|']
    for name,m in r['metrics'].items():
        lines.append(f"| {name} | {m['rmse_subpixel']['mean']:.6f} | {100*m['relrmse_subpixel']['mean']:.3f}% | {100*m['mape_subpixel']['mean']:.3f}% |")
    lines += ['',
        'For N physical subpixels, RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)). Each stored RGB component is a separate physical LF measurement. Epsilon=0.01*mean(R), using the unchanged physical-subpixel-v2 protocol. Standard errors and all seed values are in results.json.','',
        f"Reference epsilon: {r['quality']['reference']['protocol']['mape_floor']:.12g}. The existing split-reference noise estimate is {r['quality']['reference']['noise']}. Finite reference noise is present in both scores; no noise correction was applied.",'',
        '**Where the additional error occurs**','',
        'An additional untimed native capture at seed 100000 exports the active-anchor map, RGB reservoirs and separate DI. Its image is bit-for-bit identical to the corresponding quality capture, and CPU reconstruction from those buffers matches the final image within float32 rounding. The following masks are applied identically to baseline and anchor-copy images.','',
        '| Physical subpixels | Current LF RMSE | Anchor RGB copy RMSE |','|---|---:|---:|---:|']
    d=r['copyErrorDiagnostic']
    for name in ('activeAnchorSubpixels','copiedSubpixels'):
        v=d['regions'][name]
        lines.append(f"| {name} ({100*v['fraction']:.2f}%) | {v['baseline']['rmse']:.6f} | {v['anchor']['rmse']:.6f} |")
    lines += ['',
        f"Copied subpixels account for **{100*d['copiedSubpixelMSEShare']:.2f}% of total squared error** in this diagnostic. {100*d['brightMismatchMSEShare']:.2f}% of squared error occurs where either the reference or estimate exceeds 10 scene-linear radiance units. There are {d['brightCopiedDIOnDarkReference']['count']:,} subpixels with copied separate DI above 10 but reference total radiance below 1; these alone account for {100*d['brightCopiedDIOnDarkReference']['mseShare']:.2f}% of squared error. Bright emission copied onto dark measurements also explains the very large relative RMSE. These are single-seed diagnostics, not averages over eight seeds.",'',
        f"Copy distance for non-anchor members is {d['copyDistancePanelPixels']['mean']:.3f} panel pixels on average, {d['copyDistancePanelPixels']['p95']:.3f} at the 95th percentile and {d['copyDistancePanelPixels']['max']:.3f} maximum. Same view-bin membership does not preserve visibility across these distances. The measured gain is real, but unguarded final radiance copying is a poor quality tradeoff for this point-sampled scene.",'',
        '**Derived time-error products**','','| Method | ms × MSE | ms × relMSE | ms × mean(MAPE²) |','|---|---:|---:|---:|']
    for name,v in r['timeError'].items():lines.append(f"| {name} | {v['rmse_subpixel']:.6f} | {v['relrmse_subpixel']:.6f} | {v['mape_subpixel']:.6f} |")
    lines += ['', 'These products use mean squared per-seed errors and the unprofiled mean frame time. MAPE² is a heuristic. Because anchor copying introduces reconstruction bias, these products do not predict unlimited equal-time convergence.','',
        '**Storage and validation**','',
        f"Four reservoir banks: {base['reservoirBankBytes']/2**30:.3f} GiB baseline versus {a['reservoirBankBytes']/2**30:.3f} GiB anchor mode. Primary-hit cache: {base['pointPrimaryHitCacheBytes']/2**20:.2f} versus {a['pointPrimaryHitCacheBytes']/2**20:.2f} MiB. Geometry cache: {base['compatibilityHitBytes']/2**20:.2f} versus {a['compatibilityHitBytes']/2**20:.2f} MiB. These are selected allocations, not total VRAM.",'',
        'Small-image diagnostics check physical anchor IDs for nonempty reservoirs, zero point jitter, separate DI and indirect contributions, final CPU reconstruction, actual-anchor radius and geometry gates, gating-only rejection, and cache-on/off image equality. The CPU reconstruction allows float32 multiply/add rounding. All one-tree transport inverse and identity failure counters are zero. An additional four-tree numerical probe is recorded separately; see inverse-probe evidence and validation.json for its known near-singular source-path issue.','',
        f"Release build succeeded; {len(r['unitTests'])} selected CPU/D3D12 tests passed. Frozen renderer hashes remained unchanged. All eight rebuilt baseline images match the original native captures bit for bit.",'',
        'Evidence: '+link('results and per-seed data',b.OUT/'results.json')+', '+link('validation',b.OUT/'validation.json')+', '+link('native copy diagnostic',b.OUT/'copy-error-diagnostic.json')+', '+link('image preview',b.OUT/'preview.png')+', '+link('reproducible campaign',b.ROOT/'tests/light_field/benchmark_lf_anchor_rgb_copy.py')+', '+link('implementation patch',b.OUT.parent/'implementation.patch')+'.']
    (b.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
