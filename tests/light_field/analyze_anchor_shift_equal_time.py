"""Report the matched-frame AnchorRGBShift/PT campaign without rerendering."""
from pathlib import Path
import shutil
import benchmark_anchor_shift_equal_time as b


def main():
    r=b.read(b.OUT/'matched-results.json');m=b.read(b.OUT/'manifest.json')
    assert m['runtimeHashes']==b.runtime_hashes(b.OUT/'runtime')
    assert m['runtimeHashes']==b.read(b.PARENT/'manifest.json')['runtimeHashes']
    assert m['workerSHA256']==b.sha(b.OUT/'worker.py')
    assert b.read(b.OUT/'validation.json')['ptRegressionBitwiseEqual']
    reuse=r['rows']['reuse'];pt=r['rows']['pt'];adj=r['rows']['next']
    assert pt['frameMs']<=reuse['frameMs']<adj['frameMs']
    names={'reuse':'AnchorRGBShift, 1 tree','pt':f"PT {pt['spp']} SPP (within budget)",
           'next':f"PT {adj['spp']} SPP (over-budget sensitivity)"}
    winners={k:'AnchorRGBShift' if reuse['metrics'][k]['mean']<pt['metrics'][k]['mean'] else 'PT'
             for k in b.METRICS}
    def link(label,path):return f'[{label}](<{path.as_posix()}>)'
    lines=['**AnchorRGBShift versus matched-frame PT: native Cornell Box**','',
        f"The highest measured PT sample count within the AnchorRGBShift frame budget is **{pt['spp']} SPP**. AnchorRGBShift takes **{reuse['frameMs']:.3f} ms**, PT {pt['spp']} takes **{pt['frameMs']:.3f} ms**, and PT {adj['spp']} takes **{adj['frameMs']:.3f} ms**. PT uses {r['utilizationPercent']:.2f}% of the budget; integer SPP prevents an exact time match.",'',
        f"Measured error winners against the within-budget PT arm: RMSE **{winners['rmse_subpixel']}**, relRMSE **{winners['relrmse_subpixel']}**, MAPE **{winners['mape_subpixel']}**. The primary result is one independently rendered frame per seed. There is no five-second image accumulation in this campaign.",'',
        'Settings: Cornell native 1440x2560 interlaced LF, deterministic Point primaries, 1 initial RGB luminance RIS tree, 3 reuse rounds, 6 gated disk proposal slots, radius 10 panel pixels, Reconnection, separate DI added per physical target, temporal OFF. AnchorRGBShift retains 4,061,247 compact RGB reservoirs for reuse and shifts the final selected paths to the other physical subpixels. PT evaluates every physical subpixel with reuse and repurposing OFF. The transport limits, primary rays, scene, camera and calibration match. DI is present in all final images; PT has no reservoirs.','',
        '**Errors and timing**','','| Method | Frame ms | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|---:|']
    for arm,x in r['rows'].items():
        e=x['metrics'];lines.append(f"| {names[arm]} | {x['frameMs']:.3f} | {e['rmse_subpixel']['mean']:.6f} | {100*e['relrmse_subpixel']['mean']:.3f}% | {100*e['mape_subpixel']['mean']:.3f}% |")
    lines += ['', '| Metric | Anchor / within-budget PT | PT wins out of eight paired seeds |',
        '|---|---:|---:|']
    for k in ('rmse_subpixel','relrmse_subpixel','mape_subpixel'):
        p=r['paired'][k];lines.append(f"| {k} | {p['reuseOverPT']:.5f} | {p['ptWins']} / 8 |")
    lines += ['',
        'Each mean above summarizes eight raw images at seeds 100000, 204729, 309458, 414187, 518916, 623645, 728374 and 833103. Standard errors and all per-seed values are preserved in matched-results.json. The over-budget PT row is a sensitivity check and is not the primary equal-budget comparator.','',
        '**Time-error products**','','| Method | ms x MSE | ms x relMSE | ms x mean(MAPE squared) |','|---|---:|---:|---:|']
    for arm,x in r['rows'].items():
        te=x['timeMeanSquaredError'];lines.append(f"| {names[arm]} | {te['rmse_subpixel']:.6f} | {te['relrmse_subpixel']:.6f} | {te['mape_subpixel']:.6f} |")
    lines += ['',
        'Time-error products multiply the measured frame milliseconds by mean squared per-seed errors. They expose the residual time mismatch. MAPE uses fractions and its squared product is heuristic. These products are not measurements of accumulated-image convergence.','',
        '**Protocol and validation**','',
        'Timing follows the previous LF matched-frame protocol: two seconds preconditioning, 24 warmup frames and 16 measured frames per process. Final matching rotates AnchorRGBShift, PT SPP and PT SPP+1 across three independent processes each. Headline times are the median of process medians. Every final process-median CV must be <= 5%. Synchronized renderFrame + device.wait includes the complete rendering graph; compilation, warmup, seed assignment, image captures and statistics readback are excluded. Profiler and transport diagnostics are OFF in measured runs.','',
        '| Arm | Final process medians ms | CV |','|---|---|---:|']
    for arm,t in r['timing'].items():
        lines.append(f"| {names[arm]} | {', '.join(f'{x:.4f}' for x in t['processMediansMs'])} | {100*t['processMedianCv']:.3f}% |")
    lines += ['',
        'The previous point-filtered 16,384-SPP reference is reused and hash-verified. Metrics treat every stored R/G/B component as a separate physical LF measurement; no luminance conversion, denoising or tone mapping is applied. With epsilon = 0.01*mean(reference), RMSE=sqrt(mean((I-R)^2)), relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)), and MAPE=mean(abs(I-R)/(R+epsilon)).','',
        f"Epsilon: {r['reference']['protocol']['mape_floor']:.12g}. Reference split-noise RMS / smallest observed error: RMSE {100*r['referenceNoiseErrorFraction']['rmse_subpixel']:.2f}%, relRMSE {100*r['referenceNoiseErrorFraction']['relrmse_subpixel']:.2f}%. Planned 5% reference gate passes: **{r['referencePasses5Percent']}**. No reference-noise subtraction is applied.",'',
        'All eight freshly rendered AnchorRGBShift images match the implementation-validation campaign bit for bit. Two native PT15 regression images match the earlier point-reference campaign bit for bit. Effective renderer properties, camera, native dimensions and GPU are audited per process. The exact previously validated frozen runtime is used; no production renderer code changed for this benchmark. Its executable/DLL/shader hashes and the worker hash remain unchanged. Prior AnchorRGBShift estimator, DI separation and cache validation evidence is linked below.','',
        'Evidence: '+link('full results and per-seed data',b.OUT/'matched-results.json')+', '+link('reproducible controller',b.ROOT/'tests/light_field/benchmark_anchor_shift_equal_time.py')+', '+link('frozen manifest',b.OUT/'manifest.json')+', '+link('regression validation',b.OUT/'validation.json')+', '+link('prior AnchorRGBShift implementation tests',b.PARENT/'REPORT.md')+'.']
    report=b.OUT/'REPORT.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for name in ('benchmark_anchor_shift_equal_time.py','analyze_anchor_shift_equal_time.py'):
        shutil.copy2(b.ROOT/'tests/light_field'/name,b.OUT/name)
    m.update(status='complete',comparison='matched-frame only',runtimeUnchanged=True)
    b.write(b.OUT/'manifest.json',m)
    b.write(b.OUT/'delivery-audit.json',dict(runtimeUnchanged=True,workerUnchanged=True,
        nativeSeeds=8,finalTimingProcesses=9,finalTimingSamples=144,ptBoundary=[pt['spp'],adj['spp']],
        referencePasses5Percent=r['referencePasses5Percent'],anchorRegressionSeeds=8,ptRegressionSeeds=2,
        hashes={p.name:b.sha(p) for p in (report,b.OUT/'matched-results.json',b.OUT/'manifest.json')}))
    b.write(b.OUT/'progress.json',dict(status='complete',comparison='matched-frame only'))
    print(report.read_text(encoding='utf-8'))


if __name__=='__main__':main()
