"""Assemble the completed floor-path audit and initialization profile, no renders."""
import shutil
import re
import numpy as np
import benchmark_coffee_ssa_trees as bench
import audit_coffee_floor_paths as audit
import profile_coffee_initial_trees as profile

b=bench.b
ROOT=bench.OUT
FLOOR=ROOT/'floor-path-audit-reverse'
OUT=ROOT/'floor-and-initialization'

def main():
    OUT.mkdir(exist_ok=True)
    a=b.read(FLOOR/'analysis.json');p=b.read(profile.OUT/'results.json');hw=b.read(profile.OUT/'hardware-summary.json')
    target=b.read(FLOOR/'targets.json');g=a['t4']['groups'];tail=g['fourTreeTop64'];control=g['randomFloor']
    original=b.read(bench.BASE/'manifest.json')
    assert b.hashes(bench.RUNTIME)==original['runtimeHashes'],'Frozen production runtime changed'
    for path,digest in original['sceneInputs'].items():assert b.sha(path)==digest,('Scene input changed',path)
    checks=[]
    for arm in ('t1','t4'):
        old=np.load(ROOT/'floor-path-audit'/f'{arm}-records.npz')['raw']
        new=np.load(FLOOR/f'{arm}-records.npz')['raw']
        assert np.array_equal(old[...,:168],new[...,:168])
        checks.append(dict(arm=arm,richHeaderAndDonorRecordsMatchBetweenAuditsBitwise=True))
    b.write(OUT/'validation.json',dict(passed=True,frozenProductionRuntimeUnchanged=True,sceneInputsUnchanged=True,imageParity=b.read(FLOOR/'validation.json'),
        additionalAuditParity=checks,selectedIDsIdenticalAcrossTreeCounts=a['selectedIDsIdenticalAcrossTreeCounts'],
        hardware={arm:dict(imageBitwiseParity=v['imageBitwiseParity'],warnings=v['warnings']) for arm,v in hw.items()},
        controllers={str(q):b.sha(q) for q in [__file__,audit.__file__,profile.__file__]}))
    for q in [__file__,audit.__file__,profile.__file__]:shutil.copy2(q,OUT/(__import__('pathlib').Path(q).name))
    lines=['# CoffeeMaker: dominant floor paths and four-tree initialization','',
        'Completed diagnostic investigation. Original materials, camera, SSA coverage and production renderer are unchanged. No new matched-PT quality campaign was run.', '',
        '## Configuration and evidence', '',
        'Falcor 9; native 1440×2560, 11,059,200 physical RGB-subpixel targets; Continuous point sampling; full sampling, no temporal reuse; S6 → S6 → A6; six bounces, RR OFF; Hybrid (.25 roughness, .01 near-field thresholds). S uses the R10 same-nominal-view table with normal/depth gates; A uses optimized uniform EPIDirect, ±4 views, ±1 row, ±8 px residual, ungated. Common LuminanceRGB target throughout with conditional final physical-channel shading. Primary emission is separate; reflected DI is reused.', '',
        'Coffee camera spacing is 12.366 mm per view (the scene’s existing 35° camera), not Cornell’s approximately18 mm. Calibration, materials and neighbours were not retuned.', '',
        'The previous full-frame, eight-seed analysis attributed89.295% of the net four-tree excess MSE over PT22 to Floor. The present path audit uses two saved seeds (27182819 and27287548): the64 largest four-tree floor squared errors per seed, plus128 uniformly sampled floor addresses evaluated at both seeds. Those64 outliers account for1.425% and1.494% of their respective full floor SSE. This intentionally selected extreme cohort explains mechanisms; it is not an unbiased population estimate. Reference remains the matching32,768-SPP full-illumination reference.', '',
        '## Floor-path result', '',
        '| Four-tree diagnostic | Extreme floor cases | Random floor controls |',
        '|---|---:|---:|']
    rows=[('Target/seed observations','count',1),('Positive final terms, mean','positiveTermsMean',1),('Distinct path seeds, mean','distinctSeedMean',1),
          ('Largest seed’s contribution, median (%)','largestSeedFractionMedian',100),('Contribution concentration equivalent count','seedGroupedESSMean',1),
          ('Contribution from replayed paths (%)','replayContributionFraction',100),('Contribution with a delta floor reflection (%)','primaryDeltaReplayContributionFraction',100),
          ('Contribution from full-replay paths (%)','fullReplayContributionFraction',100),('Central path survives both S rounds (%)','canonicalSurvivedBothSpatialRoundsFraction',100),
          ('Central retention coefficient, median','canonicalCoefficientMedian',1),('Positive terms with a zero inverse','failedInversePositiveTerms',1)]
    for label,key,scale in rows:
        fmt='.0f' if key in ('count','failedInversePositiveTerms') else '.4f'
        lines.append(f'| {label} | {tail[key]*scale:{fmt}} | {control[key]*scale:{fmt}} |')
    lines += ['', 'The concentration equivalent count is `(sum of positive contributions)^2 / sum(grouped-by-seed contribution^2)`. It describes concentration, not a measured statistical effective sample size. Seed identity is a local ancestry proxy; it is not a proof of complete path identity. Grouping scarcely changes the extreme-case result (1.316124→1.316115), so repeated ancestry does not explain their concentration.', '',
        '**All128 extreme cases are dominated by the retained central path.** This path survived both spatial rounds. The original Floor material is plastic with roughness0, IOR 1.5 and specular reflectance≈0.04, so it has a true delta reflection lobe as well as diffuse scattering. The audit observes that lobe; some other outliers start diffusely on the floor and encounter delta/glossy events later on the machine. Material-visit contribution shares overlap: the extreme paths visit orange plastic73.48%, glass54.06%, and metal41.61%. This is not a causal attribution to a single material.', '',
        '| Central-path outward shift rejected | Extreme cases | Random controls |', '|---|---:|---:|']
    for x,y in zip(tail['reverseFailuresByRound'],control['reverseFailuresByRound']):lines.append(f"| Round{x['round']} ({'S' if x['round']<3 else 'A'}) | {100*x['failedFraction']:.3f}% | {100*y['failedFraction']:.3f}% |")
    lines += ['', 'In the final angular round, 698 of768 extreme-case central-to-neighbour shifts return zero. 673 report zero replayed throughput; 129 also report a missing reconnection predecessor, 13 an inverse-prefix footprint failure, and10 blocked reconnection visibility. Reason bits overlap. A zero forward contribution here means the path has no usable mapped contribution at that neighbour; it is not itself an inverse-consistency bug.', '',
        'Conversely, every positive incoming term in this targeted audit has a positive inverse. Independently instrumented forward evaluations match production bitwise; the99th percentile forward×inverse Jacobian product is1.00000015. This does not clear the separate, previously discovered whole-frame inverse defects; it shows that those defects do not explain these particular dominant contributions.', '',
        '### Why MIS leaves the outlier intact', '',
        'For K neighbours, central target H and reverse-shifted target H_j J_j, the implemented central coefficient is', '',
        r'\[c_0=\frac{1+\sum_{j=1}^{K}\frac{H/K}{H/K+H_jJ_j}}{K+1}.\]', '',
        'If every outward shift has zero target, each compensation term is1, so c₀=1. Reuse cannot safely divide this unsupported contribution by7. The observed extreme-case median is exactly1 and its mean is.958805; random floor controls have a median near.265337. Removing this compensation would change the estimator and can introduce bias.', '',
        'Example: seed27182819, target9672783 = (x101,y2239,R). Reference .436174, rendered4.479341. The final central contribution alone is4.266702. All six reverse targets are zero, centralMIS=7, and the same seed1728924196 persists through all three rounds. Another case, target9730002, starts with delta reflection on Floor, visits orange plastic, glass and metal, reaches the emitter, and uses full replay (rc=255); its central contribution is3.107428 against reference.496503.', '',
        'The S table matches **nominal bins**, not identical Continuous camera coordinates. Measured selected |Δview| means are.33655,.33207,1.82374 for S,S,A; S reaches almost one view. Thus same-bin spatial neighbours can still change the viewing direction of a specular path. This is relevant to comparison with an exact-view quilt S pass, but its isolated causal effect has not been measured. Switching to Nominal would change the rendering problem and would need a matching reference.', '',
        '## Initialization profile', '',
        'Two fresh processes per arm, with order reversed on the second pass. Each uses profiler-off frame timings plus separate32-record Falcor GPU timestamp captures. Pixel statistics run only afterward. Original1-/4-tree and hardware validation images match the saved originals bitwise.', '',
        '| Arm | Frame ms | Initial trace GPU ms | Per-process trace means, ms |', '|---|---:|---:|---|']
    for arm,label in [('t1','ReSTIR 1 tree'),('t2','ReSTIR 2 trees'),('t4','ReSTIR 4 trees'),('last-only4','Private 4-tree trace, last tree retained'),('pt1','PT 1 SPP'),('pt4','PT 4 SPP')]:
        v=p[arm];means=', '.join(f"{x['traceMs']:.4f}" for x in v['processes'])
        lines.append(f"| {label} | {v['frameMs']:.4f} | {v['traceMs']:.4f} | {means} |")
    delta=p['t4']['traceMs']-p['last-only4']['traceMs'];ratio=p['t4']['traceMs']/p['t1']['traceMs']
    lines += ['', f'Four-tree initialization is{ratio:.3f}× one-tree cost. Counted scattering/shadow rays rise almost exactly4×: about40.169 million→160.623 million; average path length stays near2.358. Inline primary queries are not included in these PixelStats counts; there are also four primary queries per target at four trees.', '',
        f'The private last-tree-only arm traces all four trees and still performs within-tree RIS, but removes cross-tree bank accumulation and retains only the last tree. Its ray counts match production four-tree counts exactly for both diagnostic seeds. Initial tracing saves only{delta:.4f} ms ({100*delta/p["t4"]["traceMs"]:.2f}%). Its frame time and output are **not** a valid equivalent-estimator improvement: downstream reservoirs deliberately differ.', '',
        'Plain PT also has the scaling discontinuity (5.187→34.191 ms, 6.59×). The shared MinimalPayload ray-generation shader serially loops over samples inside each target thread. These controls locate the major extra cost in multi-sample tracing/execution rather than cross-tree reservoir accumulation, neighbour selection or increased average path length.', '',
        '## GPU counter evidence', '',
        '| Initial trace counter | 1 tree | 4 trees |', '|---|---:|---:|']
    metrics=[('SM throughput, % peak','GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed'),('DRAM throughput, % peak','dram__sectors.avg.pct_of_peak_sustained_elapsed'),
             ('RT-core cycles, % peak','rtcore__cycles_executed.avg.pct_of_peak_sustained_elapsed'),('Predicated-on lanes per instruction /32','Top_Level_Triage.sm__average_thread_inst_executed_pred_on_per_inst_executed_realtime.ratio'),
             ('Raygen active warps, % peak','GPUTrace.PCSampler.tpc__warps_active_shader_raygen.avg.pct_of_peak_sustained_elapsed'),('Register allocation, % peak','tpc__sm_rf_registers_allocated_shader_cs_queue_sync_realtime.avg.pct_of_peak_sustained_elapsed')]
    for label,key in metrics:lines.append(f"| {label} | {hw['t1']['metrics'][key]:.3f} | {hw['t4']['metrics'][key]:.3f} |")
    warns=hw['t4']['warnings']
    lines += ['', f"Range-weighted Nsight Top-Level Triage counters from{hw['t1']['ranges']} one-tree and{hw['t4']['ranges']} four-tree initial-trace ranges; clocks unaltered. These captures diagnose execution and do not replace ordinary timing.", '',
        ('**Counter limitation:** the four-tree capture still reports periodic sample drops. The counter comparison remains provisional; the repeated uninstrumented timings and ray-count control do not depend on it.' if warns else 'The retained captures report no target warnings or dropped periodic samples.'), '',
        'The observed lane-utilization reduction supports investigating divergence/scheduling inefficiency in the serial multi-sample path. The retained counter values do not show raw DRAM bandwidth saturation. Register allocation is high in both arms, but these short, loss-affected captures do not reliably establish an occupancy change or prove that register pressure or spills cause the slowdown. A compiler spill count and a source-level causal scheduling ablation were not obtained.', '',
        '## Next action', '',
        'Prioritize an isolated, image-identical four-tree initialization scheduling experiment: inspect the raygen loop/live state, then compare an explicit fixed-four specialization or separated per-tree dispatches while retaining exactly the same per-tree seeds, order, primary rays and RIS merge. This targets the measured shared tracing overhead; merely eliminating cross-tree merging is unlikely to help much.', '',
        'For quality, investigate how to retain more independent estimates for poorly reusable specular/replay paths. The present evidence argues against another generic neighbour-radius sweep as the first response to the floor tail. A path-class split or independently averaged retained component would require an explicit estimator design and support/MIS validation; do not simply discard the central compensation or clamp bright contributions. These changes have not been implemented.', '',
        '## Saved artifacts', '',
        f'- Exact audit aggregates: `{FLOOR / "analysis.json"}`', f'- Individual dominant paths: `{FLOOR / "dominant-paths.json"}`',
        f'- Cohort IDs and selection provenance: `{FLOOR / "targets.json"}`', f'- Raw per-round probes: `{FLOOR / "t4-records.npz"}` and `t1-records.npz`',
        f'- Timing/profiler data: `{profile.OUT / "results.json"}`', f'- Counter summaries and raw capture folders: `{profile.OUT / "hardware-summary.json"}`',
        f'- Validation and controller snapshots: `{OUT}`', '',
        f'Code inspected: `{bench.RUNTIME / "shaders/RenderPasses/PathTracer/TracePassMinimalPayload.rt.slang"}` (serial sample loop); `{bench.RUNTIME / "shaders/ReSTIRPathTracing/ReSTIRPT.slang"}` and `PathReservoir.slang` (initial-tree accumulation); `LFEstimator.slang` (pairwise MIS compensation); `HybridShiftTraceRays.slang` and `LFShift.slang` (replayed paths).', '',
        'No production renderer edits, material edits, neighbour changes, new reference renders or matched-PT benchmark were made. Failed private shader/import and Nsight capture attempts are preserved separately; only successful parity-checked diagnostic records enter the findings.']
    # Keep numeric prose legible without changing literal artifact paths/math.
    lines=[re.sub(r'(?<=[a-z])(?=\d|\.\d)',' ',s) if '`' not in s and not s.startswith('\\[') else s for s in lines]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(OUT/'REPORT.md')

if __name__=='__main__':main()
