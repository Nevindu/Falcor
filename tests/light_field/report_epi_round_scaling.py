"""Reduce the controlled selector probes without claiming a new matched-PT run."""
import collections,json,shutil,statistics as st
from pathlib import Path
import investigate_epi_round_scaling as c
import inspect_epi_dxil

def main():
    out=c.OUT
    inspect_epi_dxil.main()
    groups=collections.defaultdict(list)
    for f in sorted((out/'profile').glob('*/analysis.json')):
        a=c.d.read(f);groups[(a['variant'],a['rounds'])].append(a)
    summary=[]
    for (name,rounds),rows in groups.items():
        summary.append(dict(variant=name,rounds=rounds,processes=len(rows),
            frameMs=st.mean(a['frameMs'] for a in rows),preselectMs=st.mean(a['preselectMs'] for a in rows),
            frameProcessMedians=[a['frameMs'] for a in rows],preselectProcessMeans=[a['preselectMs'] for a in rows],
            gpuStages={k:st.mean(a['gpuStages'][k] for a in rows) for k in rows[0]['gpuStages']}))
    get=lambda name,r:next(a for a in summary if a['variant']==name and a['rounds']==r)
    base=get('baseline',3);fast=get('linear6',3)
    quality=c.d.read(out/'quality/linear6-r3-0/equivalence.json')
    assert len(quality)==8 and all(all(v for k,v in row.items() if k!='seed') for row in quality)
    errors=c.d.read(c.SOURCE/'quality/lf-epi-uniform-r3/analysis.json')
    def te(a):return {k:a['frameMs']*st.mean(r[k]**2 for r in errors['rows']) for k in ('RMSE','relRMSE','MAPE')}
    dxil=c.d.read(out/'dxil/index.json')
    for item in dxil:
        item['compiledDuring']=[]
        for folder in (out/'profile').iterdir():
            if (folder/'completion.json').exists() and (folder/'settings.json').stat().st_mtime<=item['mtime']<=(folder/'completion.json').stat().st_mtime:
                item['compiledDuring'].append(folder.name)
    c.d.write(out/'dxil/index.json',dxil)
    result=dict(profiles=summary,quality=quality,errors=errors['mean'],baselineTimeError=te(base),fixedSlotTimeError=te(fast),
        frameReduction=1-fast['frameMs']/base['frameMs'],preselectionReduction=1-fast['preselectMs']/base['preselectMs'],
        limitation='No new matched-PT benchmark or GPU hardware-counter capture. Static DXIL local arrays are not proof of NVIDIA register spills.')
    c.d.write(out/'results.json',result)
    lines=['# EPI multiround preselection investigation','',
      'The expensive part is the dynamically indexed multiround top-k heap. Fixed-slot compare/exchange selection removes the three-round timing cliff while retaining the same candidate geometry, RNG keys, tie-breaking and final source-ID order. The exact NVIDIA register/spill/occupancy mechanism has not been measured.','',
      'Native Cornell 1440x2560, full LF sampling, one tree, Hybrid, three reuse rounds where indicated, six neighbors, Point, temporal off. Primary emission is separate; direct-light paths remain in reservoirs. Uniform EPI uses eight view bins, three rows, occupied-period arithmetic lookup and one shared candidate construction. No production shader was changed; all probes ran in a copied runtime.','',
      '## Controlled scaling','',
      '| Rounds | Current heap preselection ms | Fixed slots preselection ms | Current frame ms | Fixed slots frame ms |',
      '|---|---:|---:|---:|---:|']
    for r in [1,2,3]:
        b=get('baseline',r);f=get('linear6',r)
        lines.append(f"| {r} | {b['preselectMs']:.3f} | {f['preselectMs']:.3f} | {b['frameMs']:.3f} | {f['frameMs']:.3f} |")
    lines+=['',f"Three-round preselection falls {100*result['preselectionReduction']:.1f}%; profiler-off frame time falls {100*result['frameReduction']:.1f}%. Three-round baseline and fixed-slot results each average two separate processes, with reversed order on repetition. One/two-round results here are single-process probes and agree with the previous baseline campaign. Each process has 32 GPU timestamp records and 32 separate profiler-off wall samples after warmup. No captures/readbacks are inside timed regions.",'',
      '## Interventions at three rounds','',
      '| Probe | Preselection ms | Frame ms | Interpretation |','|---|---:|---:|---|']
    notes={'baseline':'Eight-slot heap, six retained entries, three simultaneous heaps.',
      'width6':'Only shrink heap arrays from eight slots to six; same dynamic heap algorithm.',
      'capacity6':'Also make heap capacity a compile-time six; no extra benefit.',
      'looprounds':'Keep eight slots, force round-offer loop instead of unrolling; no benefit.',
      'linear6':'Six statically indexed compare/exchange slots replace the heap; substantial improvement.',
      'linearsort6':'Also use fixed-index final ID sorting; only a small extra gain in a single probe.',
      'serialgeometry':'Use one heap at a time but regenerate geometry for each round; substantially slower.'}
    for name,note in notes.items():
        a=get(name,3);lines.append(f"| {name} | {a['preselectMs']:.3f} | {a['frameMs']:.3f} | {note} |")
    lines+=['','## Evidence and limits','',
      'Source inspection confirms geometry is enumerated once in the production shared-candidate path. Each candidate updates all round heaps; hashes change with round. The nonlinear cost is not caused by generating more candidate locations at round three. Shrinking arrays removes part of the excess cost; removing dynamic heap indexing removes most of it. The new implementation still ranks the same candidates and does not increase their quality.',
      '', 'DXIL disassembly provides compiler-level evidence: the original three-round selector retains 24-element integer and float local heap arrays. The width-six heap retains 18-element arrays. Fixed slots eliminate the heap-key float array and replace dynamic heap accesses with scalar compare/exchange operations. Static local load/store instruction sites fall from 101/135 to 35/57 (linear6); these counts are not executed memory transactions. The fixed final sort further reduces array operations but adds little speed. DXIL is intermediate code; it cannot establish actual GPU register allocation, occupancy, spill counts or cache traffic.','',
      'All eight native linear6 images and all eight full final reservoir banks match historical three-round output bitwise. Exported neighbor IDs match at approximately 8,192 sampled targets in every round of every seed (the exporter uses a regular stride, so the actual sample count can be slightly smaller). The sampled IDs test does not claim exhaustive address validation for all targets. Each other three-round probe also passed a native image check at seed 100000.','',
      '## Error and efficiency','',
      '| Mode | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |','|---|---:|---:|---:|---:|---:|---:|']
    for label,a in [('Current heap',base),('Fixed slots',fast)]:
        e=errors['mean'];t=te(a)
        lines.append(f"| {label} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    lines+=['', 'Errors are the existing physical-subpixel, full-illumination metrics against the same 16,384-SPP Point reference, justified by bitwise image replay. Time-error uses milliseconds times the mean squared per-seed metric, with MAPE as a fraction. This is a speed-only improvement; it changes neither estimator nor noise. These diagnostic seeds are reused, not a held-out quality experiment.','',
      'Fixed-slot time-MSE remains above historical matched PT (~0.45–0.47 ms·radiance²). There is no new PT win claim: PT must be rematched to the lower frame budget. This removes a substantial avoidable selector cost, but further variance reduction and/or reuse-cost reductions are still needed.','',
      'Recommended next implementation: promote a guarded six-neighbor uniform singleton specialization, preserving the general heap for other capacities/ownership/weighting modes. Retain shared geometry and independent per-round keys. The current prototype deliberately hardcodes six and is not a general replacement. Validate the guarded production path before rerunning matched PT or changing coverage; do not tune tree counts to conceal this implementation overhead.','',
      'Artifacts: `results.json`, per-process `profile/*/analysis.json`, raw timestamp/wall files, `quality/linear6-r3-0/equivalence.json`, and disassembly with compile attribution under `dxil/`. Reconstruct each isolated shader from the frozen controller or inspect `variants/`.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for name in notes:
        dst=out/'variants'/name;dst.mkdir(parents=True,exist_ok=True)
        for n,s in c.variant(name).items():(dst/n).write_text(s,encoding='utf-8')
    for p in [Path(c.__file__),Path(__file__),Path(inspect_epi_dxil.__file__)]:shutil.copy2(p,out/p.name)
    m=c.d.read(out/'manifest.json')
    assert all(c.d.sha(out/'runtime'/rel)==h for rel,h in m['runtimeHashes'].items())
    assert all((c.ROOT/'Source/Modules/ReSTIRPathTracing'/n).read_text(encoding='utf-8')==(out/'original'/n).read_text(encoding='utf-8') for n in c.NAMES)
    m.update(status='complete',runtimeRestored=True,productionSelectorsUnchanged=True,qualitySeeds=8,
        controllerHashes={p.name:c.d.sha(p) for p in out.glob('*.py')})
    c.d.write(out/'manifest.json',m);c.d.write(out/'progress.json',dict(active=None,status='complete'))
    print('\n'.join(lines[:15]))

if __name__=='__main__':main()
