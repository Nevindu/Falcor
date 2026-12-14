"""Assemble the completed slowdown investigation without rendering."""
from pathlib import Path
import argparse,json,shutil,statistics
import investigate_nominal_ssa_slowdown as base
b=base.b
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();out=args.out
    replay=b.read(out/'results.json');follow=b.read(out/'followup-results.json');neighbors=b.read(out/'neighbor-comparison.json')
    cpu=b.read(out/'variants/shared-prefix/cpu-validation.json')
    old=b.read(base.OLD/'results.json')['arms']['epidirect'];new=b.read(base.NEW/'results.json')['arms']['ssa']
    assert b.read(out/'replay-completion.json')['complete'] and b.read(out/'followup-completion.json')['complete']
    c=replay['current-continuous'];n=replay['current-nominal'];v=follow['shared-search']
    assert len(v['imageParity'])==8
    matchedNominalA=statistics.median(r['roundProfile']['3']['LF neighbor selection'] for r in follow['current-nominal'])
    post=statistics.median(b.read(out/'current-nominal/timing-post-variant/timing.json')['samplesMs'])
    lines=['# Why nominal CSR SSA was slower than Continuous EPIDirect SSA','',
        'Completed investigation using frozen Falcor 9 runtimes. Production renderer files were not changed. All new run artifacts are on D:. No new PT or reference campaign was run.',
        '', '## Result','',
        f'The regression reproduces: current-runtime Continuous SSA is {c["frameMs"]:.3f} ms and nominal CSR SSA is {n["frameMs"]:.3f} ms ({100*(n["frameMs"]/c["frameMs"]-1):.1f}% slower). The old runtime still runs Continuous SSA at {replay["old-continuous"]["frameMs"]:.3f} ms. This rules out a general runtime regression as the explanation for this13ms gap.',
        '', 'The 54.43% empty-period statistic belongs to the original bounded-retry sampler. It does not describe the optimized Continuous enumeration comparator: that method already fills essentially all six angular slots.',
        '', '## Fixed configuration and camera distinction','',
        'Fully diffuse Cornell; native Go 1440x2560; 66 cameras; 18.409167 mm view spacing; Point sampling; 1 tree; S6->S6->A6; six bounces; Hybrid shifts; temporal/repurposing off. Common luminance RGB reuse target with conditional physical-channel final shading. Primary emission separate; reflected DI reused; RTXDI off. S uses gated SameViewTableR10, no refill; A is ungated uniform selection. Band: +/-4 view units, +/-1 row, +/-8 panel-pixel EPI residual.',
        '', 'Continuous and DiscreteNominal generate different rays and use separate matching references. The discrete interval includes nine integer IDs at interior targets. This is not a pure selector-quality comparison under one camera model.',
        '', '## Matched runtime replay','',
        '| Control | Profiler-off frame ms | Three process medians | First saved image bitwise |',
        '|---|---:|---|---|']
    for name,r in replay.items():
        lines.append(f'| {name} | {r["frameMs"]:.3f} | '+', '.join(f'{x:.3f}' for x in r['processMedians'])+f' | {r["quality"]["bitwise"]} |')
    lines+=['','Same worker, scene/calibration, GPU and rotated process order. Each process: 2s preconditioning,24warmup,16device-fenced frames, profiler off; headline median of three process medians. The exact settings, effective properties, material audits, runtime hashes and process completion evidence are saved.',
        '', '## Saved image quality','',
        '| Saved mode | Original frame ms | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|---:|']
    for label,r in [('Continuous optimized enumeration',old),('DiscreteNominal CSR',new)]:
        lines.append(f'| {label} | {r["frameMs"]:.3f} | '+' | '.join(f'{r["errors"][k]["mean"]:.8f}' for k in ('RMSE','relRMSE','MAPE'))+' |')
    lines+=['','Eight-seed saved means, each with its own matching reference. These are physical-channel errors, not luminance. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=.01*mean(R). The Continuous reference has32768SPP; nominal16384SPP. Reference and seed uncertainty prevent interpreting tiny cross-model differences as an isolated selector effect.',
        '', '## Neighbour diagnosis','', '| Sampled diagnostic (4095targets) | Continuous enumeration | Nominal CSR |','|---|---:|---:|']
    a=neighbors['continuous'];z=neighbors['nominal']
    rows=[('Eligible A population',a['eligible']['mean'],z['eligible']['mean'])]
    for j,label in enumerate(('S1 accepted','S2 accepted','A accepted')):rows.append((label,a['rounds'][j]['meanAccepted'],z['rounds'][j]['meanAccepted']))
    rows.append(('A slot fill (%)',100*a['rounds'][2]['fillFraction'],100*z['rounds'][2]['fillFraction']))
    for label,key in [('Mean absolute view offset','absoluteViewOffset'),('Mean absolute residual (pixels)','absoluteResidualPixels'),('Mean absolute row offset','absoluteRowOffset')]:
        rows.append((label,a['rounds'][2][key]['mean'],z['rounds'][2][key]['mean']))
    for label,x,y in rows:lines.append(f'| {label} | {x:.6f} | {y:.6f} |')
    overlap=neighbors['addressOverlap']['rounds']
    lines+=['',f'Full-row saved-guide replay verified support, uniqueness, membership and exact min(6,population) fill for both. Nominal has a {100*(z["eligible"]["mean"]/a["eligible"]["mean"]-1):.1f}% larger available population, but still merges six angular inputs with similar residual/row coverage. S1/S2 selected sets remain identical at {100*overlap[0]["identicalSetFraction"]:.2f}% / {100*overlap[1]["identicalSetFraction"]:.2f}% of sampled targets. More available addresses do not automatically create more independent transport estimates or improve shifted contributions.',
        '', 'The original retry sampler had3.9345/6fill; occupied-period proposals raised this to4.2575/6; verified enumeration had already eliminated retry-induced underfill. The screenshot60.546ms SSA row and later58.603ms SSA row both use optimized enumeration and the validated saved quality captures; they are separate timing campaigns.',
        '', '## Fresh GPU profile','', '| Event | Current Continuous ms | Current nominal ms | Delta ms |','|---|---:|---:|---:|']
    for rnd in ('1','2','3'):
        for event in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
            x=c['roundProfile'][rnd][event];y=n['roundProfile'][rnd][event]
            lines.append(f'| Round{rnd}: {event} | {x:.3f} | {y:.3f} | {y-x:+.3f} |')
    lines+=['','Separate profiler-enabled captures; medians of subevents need not sum exactly to enclosing-scope medians. They cannot be directly subtracted from profiler-off frame time.',
        '', '## Why eliminating enumeration did not eliminate cost','',
        f'On the actual saved nominal guides, CSR queries {cpu["probeStatistics"]["groups"]["mean"]:.3f} row/view lists per target; {cpu["probeStatistics"]["emptyGroups"]["mean"]:.3f} resulting band slices contain no eligible addresses. It executes {cpu["probeStatistics"]["baselineBoundAddressProbes"]["mean"]:.3f} lower/upper binary-search address probes plus2self-removal probes before decoding roughly6addresses. Each search probe depends on the prior result and performs a packed table lookup, residual calculation and branch. These are source-operation counts, not GPU transactions or measured DRAM traffic.',
        '', 'The shader also carries27span descriptors, nine shifts and eight ranks. S and A share a compiled selection kernel with a runtime round branch; the larger A implementation can affect S allocation even when S does not execute the searches. The spatial selector itself uses the same calibration/binning operations in both modes and adds no nominal-ray computation. Shared allocation is a plausible resource-pressure mechanism, not a measured register-spill diagnosis.',
        '', 'The earlier3.848ms standalone CSR test excludes production pair construction, mixed S/A selection and scratch writes, and uses tiled guide fixtures. It compared against ordinary nominal EPI, not optimized Continuous enumeration. It should not have been treated as the expected full-render A cost. Static CSR construction is once at initialization, not per-frame.',
        '', '## Same-seed profiler ON/OFF control','', '| Arm / repetition | OFF before ms | ON ms | OFF after ms |','|---|---:|---:|---:|']
    for arm in ('current-continuous','current-nominal'):
        for i,r in enumerate(follow[arm]):lines.append(f'| {arm} / {i} | {r["beforeMs"]:.3f} | {r["profiledMs"]:.3f} | {r["afterMs"]:.3f} |')
    lines+=['','The original profiling worker used different seed sets when profiling was ON versus OFF. This follow-up uses the identical16seeds, repeated twice during the32recorded ON frames. Timestamp queries, readback and command scheduling differ when profiling; the unprofiled wall time remains the performance headline. Any remaining ON/OFF gap is a measurement perturbation requiring a GPU timeline/counter study for hardware-level attribution, not grounds to subtract unrelated GPU-stage medians from wall time.',
        '', '## Private exact-search intervention','',
        f'A private shader variant shares the common prefix of the two binary searches. It retains the exact residual predicate, slices, self exclusion, rank RNG, sorting and selected-neighbour semantics. All {cpu["groupSlicesChecked"]:,} saved row/view slices have identical endpoints on the CPU.',
        f'Bound-search probes fell {cpu["probeStatistics"]["baselineBoundAddressProbes"]["mean"]:.3f}->{cpu["probeStatistics"]["sharedPrefixBoundAddressProbes"]["mean"]:.3f} ({cpu["boundProbeReductionPercent"]:.2f}% fewer).',
        '', '| Nominal implementation | Profiler-off frame ms | A selection GPU ms |','|---|---:|---:|',
        f'| Current CSR | {n["frameMs"]:.3f} | {matchedNominalA:.3f} |',
        f'| Private shared search | {v["frameMs"]:.3f} | {v["roundProfile"]["3"]["LF neighbor selection"]:.3f} |',
        '', 'A-selection comparison above uses the identical16seed profiling list for both variants; baseline is the median of two captures. Frame time remains profiler off.',
        '', f'Private variant images matched all eight corresponding saved nominal images bitwise: {all(x["bitwise"] for x in v["imageParity"])}. Process medians: '+', '.join(f'{x:.3f}' for x in v['processMedians'])+'.',
        '', f'The unchanged nominal baseline was repeated after the variant: {post:.3f} ms. The private change recovers {n["frameMs"]-v["frameMs"]:.3f} ms ({100*(1-v["frameMs"]/n["frameMs"]):.2f}%) in profiler-off frame time. The smaller profiled A-stage improvement must not be mistaken for the entire unprofiled benefit; the instrumented execution also changes.',
        '', 'This is an isolated cost experiment, not a new quality result or a production integration. It distinguishes search work from neighbour quality; unchanged images cannot gain accuracy from this optimization.',
        '', '## Recommended action','',
        'Retain optimized Continuous enumeration as the faster established control. Evaluate the private exact shared search on the nominal path, then separate S and A compilation to test shared-kernel resource costs. Profile compiled occupancy/register/spill behavior before assigning the residual slowdown to spills. Do not expect another fill improvement: both tested angular samplers already fill essentially all six slots. Quality work must instead change useful coverage, input diversity or reuse efficiency, and be compared under matching camera models/references.',
        '', '## Evidence','',
        f'- Old Continuous campaign: `{base.OLD}`',f'- Nominal full-render campaign: `{base.NEW}`',
        '- `results.json`: matched runtime replay, fresh profiles and one-seed parity.',
        '- `followup-results.json`: same-seed ON/OFF controls, private variant timings and eight-seed parity.',
        '- `neighbor-comparison.json`: saved-guide full-row support, fill, coverage and provenance.',
        '- `variants/shared-prefix/cpu-validation.json`: exact slice endpoints and source-operation counts.',
        '- `manifest.json`, `followup-prepared.json`, per-worker settings/effective-properties/process-result/completion: runtime, configuration and completion evidence.',
        '- Original54.43% provenance: `Falcor/docs/light_field/EPIDIRECT_ALGORITHM_AND_RESULTS.md:391` and verified enumeration at755–784.',
        '- Screenshot source: `output/sss-aaa-rgb-target/REPORT.md:37`.', '']
    text='\n'.join(lines)
    for before,after in {'this13ms':'this 13 ms','4095targets':'4,095 targets','32768SPP':'32,768 SPP','nominal16384SPP':'nominal 16,384 SPP','24warmup':'24 warmup','16device-fenced':'16 device-fenced','2s preconditioning':'2 s preconditioning','had3.9345/6fill':'had 3.9345/6 fill','to4.2575/6':'to 4.2575/6','screenshot60.546ms':'screenshot 60.546 ms','later58.603ms':'later 58.603 ms','plus2self-removal':'plus 2 self-removal','roughly6addresses':'roughly 6 addresses','carries27span':'carries 27 span','earlier3.848ms':'earlier 3.848 ms','identical16seeds':'identical 16 seeds','the32recorded':'the 32 recorded','identical16seed':'identical 16-seed','Original54.43%':'Original 54.43%','at755':'at 755'}.items():text=text.replace(before,after)
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    b.write(out/'summary.json',dict(continuousMs=c['frameMs'],nominalMs=n['frameMs'],privateNominalMs=v['frameMs'],nominalPostVariantMs=post,
        nominalSlowdownPercent=100*(n['frameMs']/c['frameMs']-1),privateSavedMs=n['frameMs']-v['frameMs'],privateEightSeedBitwise=all(x['bitwise'] for x in v['imageParity']),
        emptyPeriodClaim='54.43% applied to old retry proposals; both current A selectors fill99.9% of slots',cameraModelsDiffer=True,productionChanged=False))
    for name in ('investigate_nominal_ssa_slowdown.py','investigate_nominal_ssa_followup.py','analyze_nominal_ssa_neighbors.py','audit_nominal_csr_shared_search.py','report_nominal_ssa_slowdown.py'):
        shutil.copy2(Path(__file__).parent/name,out/name)
    b.write(out/'completion.json',dict(complete=True,productionRendererChanged=False,report='REPORT.md',privateVariantEightSeedImageParity=all(x['bitwise'] for x in v['imageParity'])))
    print(str(out/'REPORT.md'))
if __name__=='__main__':main()
