"""Audit the cached-point-view fix and record paired production measurements."""
import difflib, json, shutil, statistics
from pathlib import Path
import numpy as np
import experiment_lf_cached_view as e

CASES = ['rolled', 'glass', 'three', 'one-tree', 'ssat', 'gaussian', 'nominal', 'reconnection']

def main():
    assert e.compare('production', 'native', e.BASE / 'native/quality/production-0')
    for case in CASES:
        old = e.BASE / case / 'quality/production-0'
        if not old.exists(): old = e.OUT / case / 'quality/baseline-0'
        assert e.compare('production', case, old)
    # Restore the accepted runtime after the last archived-control process.
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        shutil.copy2(e.OUT / 'production' / rel, e.OUT / 'runtime' / rel)
    for rel in e.SHADERS:
        shutil.copy2(e.OUT / 'production/shaders' / rel, e.OUT / 'runtime/shaders' / rel)
    deploy = e.ROOT / 'build/windows-ninja-msvc/bin/Release'
    hashes = {}
    for rel in e.SHADERS:
        source = e.ROOT / ('Source/RenderPasses/PathTracer/PathTracer.slang' if rel==e.SHADERS[3] else 'Source/Modules/' + rel)
        digest = e.d.sha(source)
        assert digest == e.d.sha(deploy/'shaders'/rel) == e.d.sha(e.OUT/'runtime/shaders'/rel)
        assert digest == e.d.sha(e.OUT/'production/shaders'/rel)
        hashes['shaders/' + rel] = digest
    cpp = e.ROOT / 'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
    assert e.d.sha(cpp) == e.d.sha(e.OUT/'production'/cpp.name)
    hashes[cpp.name] = e.d.sha(cpp)
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        assert e.d.sha(deploy/rel) == e.d.sha(e.OUT/'production'/rel) == e.d.sha(e.OUT/'runtime'/rel)
        hashes[rel] = e.d.sha(deploy/rel)
    manifest = e.d.read(e.OUT/'manifest.json')
    allowed = {'plugins/PathTracer.dll', 'shaders/ReSTIRPathTracing/LFReuse.cs.slang'}
    for rel,h in manifest['runtimeHashes'].items():
        if rel.replace('\\','/') not in allowed: assert e.d.sha(e.OUT/'runtime'/rel)==h, rel
    reference = e.BASE/'native/quality/production-0'
    ref_image = e.d.rgb(reference/e.d.read(reference/'samples.json')[0]['image'])
    for kind,rep in [('baseline',2),('production',0),('production',1),('baseline',3)]:
        folder = e.OUT/f'native/profile/{kind}-{rep}'
        image = e.d.rgb(folder/e.d.read(folder/'validation.json')['image'])
        assert np.array_equal(ref_image.view('u1'),image.view('u1')), (kind,rep)
    timing = e.timings(('baseline','production'), {'baseline':[2,3], 'production':[0,1]})
    old, new = timing['baseline'], timing['production']
    assert new['frameMs'] < old['frameMs'] and new['shiftMs'] < old['shiftMs']
    quality = e.d.read(e.BASE/'errors.json')
    errors = quality['results']['production']
    for row in timing.values():
        row['timeError'] = {k: row['frameMs'] * statistics.mean(x[k]**2 for x in errors) for k in ['RMSE','relRMSE','MAPE']}
    # All image bits match the archived images whose errors were already scored.
    means = {k: statistics.mean(x[k] for x in errors) for k in ['RMSE','relRMSE','MAPE']}
    result = dict(timing=timing, frameReduction=1-new['frameMs']/old['frameMs'],
        shiftReduction=1-new['shiftMs']/old['shiftMs'], errors=means, reference=quality['reference'],
        epsilon=quality['epsilon'], nativeSeeds=8, smallCases=CASES, smallSeedsPerCase=2,
        sourceAndDeploymentHashes=hashes, matchedPTRun=False, additionalCacheAllocationBytes=0)
    e.d.write(e.OUT/'results.json',result)
    diagnostics=[]
    a=e.d.read(e.OUT/'point/quality/baseline-0/samples.json')
    b=e.d.read(e.OUT/'point/quality/diagnostic-0/samples.json')
    for x,y in zip(a,b):
        delta={k:y['statistics'][k]-x['statistics'][k] for k in
               ['neighborProposalSlots','neighborAcceptedSlots','neighborGeometryRejected','neighborOutOfBounds']}
        assert list(delta.values())[:3]==[0,0,0]
        diagnostics.append(dict(seed=x['seed'], cachedViewBitMismatches=delta['neighborProposalSlots'],
            coCompiledRayOriginMismatches=delta['neighborAcceptedSlots'],
            coCompiledRayDirectionMismatches=delta['neighborGeometryRejected'], activeDirectedShifts=delta['neighborOutOfBounds']))
    e.d.write(e.OUT/'coordinate-diagnostics.json', diagnostics)
    patch=''
    for original, current, label in [
        (e.OUT/'original/ReSTIRPathTracingLF.cpp',cpp,'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'),
        (e.OUT/'original'/e.SHADERS[0],e.ROOT/'Source/Modules'/e.SHADERS[0],'Source/Modules/'+e.SHADERS[0])]:
        patch+=''.join(difflib.unified_diff(original.read_text().splitlines(True),current.read_text().splitlines(True),
                                          fromfile='a/'+label,tofile='b/'+label))
    (e.OUT/'integration.patch').write_text(patch,encoding='utf-8')
    report=f'''
## Cached point-view rounding investigation and fix (2026-10-14)

The current-frame EPI guide's angular coordinate is now reused by eligible Point spatial-reuse shifts. This builds on the retained identity-initialization and deferred-gather optimizations above. No neighbour, transport, target-function or lighting policy changed. No new cache allocation or extra pass was added.

### Cause and evidence

The earlier unconditional cached lookup did not read stale or differently rounded view coordinates. Two small Cornell seeds checked every active directed shift (about 3.3 million each): cached and recomputed view bits matched. However, independently compiled baseline/cached shaders produced different camera-ray origins and directions. At destination 20736, both recorded view -24.82592010498047; origin.x was -0.4570244252681732 versus -0.4570244550704956. The point-hit cache was identical, but the changed ray direction still enters view-dependent shading, footprints and Hybrid replay.

The same-shader ray comparison initially hid the effect: co-compilation could share arithmetic. Separate diagnostic builds preserved their respective uninstrumented image results and exposed the origin differences. Additional intermediate-output instrumentation itself changed some cached results, demonstrating that this is sensitive to generated code.

DXIL inspection showed that unconditional lookup removed all six FP64 arithmetic operations used by calibration. Adding `precise` to the cached center did not help. An explicit FP64 product/cast was optimized back to FP32 and also failed. A diagnostic FP64 divide/multiply round trip, which returned the same float view, restored exact images. Retaining the genuine runtime cache-validity branch and original calibration fallback also restored exact output, while allowing the cached branch to skip calibration. This localizes the issue to shader-code-generation-dependent FP32 ray rounding, not cache contents. Multiplication reassociation explains the sampled changed origins but does not explain every sampled value; the exact native GPU instruction transformation was not established. No new hardware capture was made.

### Production scope and validation

`LF_CACHE_POINT_VIEW` is enabled for Direct/eligible Auto scheduling, interlaced Point, repurposing off, temporal off, transport validation off, and an available initial-primary EPI guide. A uniform check of the actual capture flag, filter and representation guards the lookup. The original `gLF.center()` path remains compiled as the fallback; removing it previously changed numerical results. Other configurations compile the existing path. The cache comes from this frame's initial tracing, including misses, and is immutable during reuse.

The Release build passed. Eight native Cornell seeds have bitwise-identical images, complete final reservoir/emission hashes and sampled neighbour IDs against the archived accepted renderer. Two seeds each also passed for rolled camera, glass, three neighbours, one tree, Reconnection shifts, original Gaussian PrunedRace, Gaussian primary filtering, and nominal EPI guidance. The last three configurations exercise the existing path. Separate profiler-off validation images also matched for every final timing process. These are measured equivalence checks on the current GPU/compiler/driver, not a promise of identical lowering across future toolchains.

### Final production timing

Native Cornell 1440x2560, four trees, three rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid, full sampling, temporal off, primary emission separate and DI reused. The control includes the previous initialization/gather optimizations. Fresh processes run baseline/production/production/baseline. Each has 32 fenced profiler-off wall-time trials and a separate 32-frame GPU timestamp segment; wall values average process medians and stages average timestamp records.

| Timing | Before cached view | Production cached view |
|---|---:|---:|
| Frame ms | {old['frameMs']:.3f} | {new['frameMs']:.3f} |
| Shift GPU ms | {old['shiftMs']:.3f} | {new['shiftMs']:.3f} |
| Gather GPU ms | {old['gatherMs']:.3f} | {new['gatherMs']:.3f} |
| Initialization GPU ms | {old['initMs']:.3f} | {new['initMs']:.3f} |

Frame time decreased {result['frameReduction']*100:.2f}%; shifting decreased {result['shiftReduction']*100:.2f}%. Process medians: baseline {old['processMedians']}, production {new['processMedians']}. Stage values need not sum to wall time.

Errors remain RMSE {means['RMSE']:.8f}, relRMSE {means['relRMSE']:.8f}, MAPE {means['MAPE']*100:.5f}%. The existing physical-channel error formulas and 16,384-SPP Point reference are unchanged. Time-error uses milliseconds times the mean squared per-seed metric (MAPE as a fraction): RMSE {old['timeError']['RMSE']:.6f} -> {new['timeError']['RMSE']:.6f}; relRMSE {old['timeError']['relRMSE']:.6f} -> {new['timeError']['relRMSE']:.6f}; MAPE {old['timeError']['MAPE']:.6f} -> {new['timeError']['MAPE']:.6f}. No matched PT run or equal-time PT win is claimed.

Evidence: [results and hashes](../../build/lf-cached-view/20261014/results.json), [coordinate counters](../../build/lf-cached-view/20261014/coordinate-diagnostics.json), [independent ray differences](../../build/lf-cached-view/20261014/ray-dump-differences.json), [integration patch](../../build/lf-cached-view/20261014/integration.patch), and archived per-case parity JSON, shaders, DXIL, profiles and logs in that directory. Reproduction: `experiment_lf_cached_view.py` and `finalize_lf_cached_view.py`. The failed first intermediate-dump shader compile is excluded from results; diagnostic variants are confined to the isolated runtime and absent from production.
'''
    doc=e.ROOT/'docs/light_field/FULL_SAMPLING_RESEARCH_STATUS.md'
    marker='\n## Cached point-view rounding investigation and fix (2026-10-14)'
    doc.write_text(doc.read_text().split(marker)[0].rstrip()+'\n'+report,encoding='utf-8')
    manifest.update(status='complete', sourceAndDeploymentHashes=hashes)
    e.d.write(e.OUT/'manifest.json',manifest)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
