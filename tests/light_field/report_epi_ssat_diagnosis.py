"""Write a compact HTML report from the completed native diagnosis artifacts."""
import argparse
import html
import json
from pathlib import Path
import shutil
import statistics


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def table(headers, rows):
    return '<table><thead><tr>' + ''.join('<th>' + html.escape(str(h)) + '</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table>'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('diagnosis', type=Path)
    root = p.parse_args().diagnosis.resolve()
    capture = read(root / 'report.json')
    base = Path(capture['baseline'])
    original = read(base / 'results.json')
    analysis = read(root / 'analysis.json')
    cache = read(root / 'geometry-cache-ablation/report.json')
    distribution = read(root / 'distribution-ablation/results.json')
    assert all(v['status'] == 'complete' for v in (capture, cache, distribution))
    assert capture['provenanceUnchanged'] and cache['sharedProvenanceUnchanged'] and distribution['sharedProvenanceUnchanged']
    names = ['EPI', 'SSAT-PrunedRace']
    stages = analysis['stages']
    metrics = ['rmse_subpixel', 'relrmse_subpixel', 'mape_subpixel']
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8"><title>EPI versus PrunedRace — native diagnosis</title>
<style>body{font:16px/1.55 system-ui,sans-serif;color:#182339;max-width:1100px;margin:44px auto;padding:0 24px}h1{line-height:1.15}p{max-width:1000px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:20px 0 26px}td,th{padding:10px 12px;border-bottom:1px solid #d9e0ea;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#eef2f8}strong{color:#152f60}.note{font-size:14px;color:#48556b}img{max-width:100%;height:auto}code{background:#eef2f8;padding:2px 5px;font-size:14px}li{margin:8px 0}</style>
<h1>Why the current EPI selector is slower, and why its error differs</h1>
<p><strong>The current EPI implementation is a correctness-first indexed lookup, repeated separately in every reuse round. PrunedRace shares candidate enumeration and geometric weights across all three rounds.</strong> EPI chooses neighbors closer to its nominal EPI, but concentrates almost all selection weight on six candidates. Actual captures and controlled experiments separate the performance issue from the sampling-distribution issue.</p>
<p class="note">Cornell Box; native Go 1440 × 2560 (11,059,200 physical RGB targets); one fresh RIS tree per target; repurposing OFF; temporal OFF; three reuse rounds; six neighbors per round; Direct schedule; D3D12; RTX PRO 6000 Blackwell. Matched 18-mm reversed-view calibration from the original comparison. Static camera and scene.</p>''']
    rows = []
    for n in names:
        s = stages[n]['gpuMs']; r = original['results'][n]
        rows.append([n, f"{r['frameTimeMs']['medianOfMedians']:.3f}",
                     f"{s['LF weighted neighbor preselection'] + s['LF neighbor selection']:.3f}",
                     f"{s['LF path shifts']:.3f}", f"{s['LF reservoir gather']:.3f}"])
    parts += ['<p><strong>Measured cost.</strong> The original wall-time gap is 17.269 ms. The separately instrumented neighbor-selection gap is 14.424 ms, about 84% of that gap. Path shifts differ by 0.964 ms; EPI’s final reservoir gather is 0.469 ms faster. GPU components are diagnostic means, not an exact additive decomposition of the independently measured wall times.</p>',
        table(['Method', 'Frame ms', 'All selection GPU ms', 'Path shifts GPU ms', 'Reservoir gather GPU ms'], rows),
        '<p class="note">Wall time: original three fresh processes, 24 warmup + 16 measured frames each, median of process medians. Stage times: two additional fresh processes per method, three delayed GPU samples each, diagnostics/counters disabled. SSAT selection = 40.124 ms preselection + 2.427 ms per-round source selection. Every captured diagnostic HDR matches the original seed realization bit for bit.</p>',
        '<p><strong>What the code actually does.</strong> Neither selector reads path reservoirs to generate its geometry candidates. The selected six still need reservoir reads and path shifts afterward. “No reservoir gather during selection” therefore does not imply constant-time or memory-free selection.</p>',
        '<ul><li>EPI performs 8 view-bin × 3 row predecessor/successor queries per target per round. These are dependent binary-search reads from a 42.83 MiB immutable row index, followed by ownership lookup, calibrated continuous-view evaluation, residual scoring, two logarithms for a log-space race, and a small retained-pool scan.</li><li>In the sampled native workload EPI has 45.06 eligible addresses on average, evaluated three times per frame: about 135 candidate score evaluations per target. PrunedRace’s offline reconstruction gives about 77.16 distinct enumerated addresses, visited once for all three rounds, with about 64.65 positive-weight addresses. It shares row/angular work, uses bit masks to avoid duplicate enumeration, and rejects candidates whose weight bound cannot beat a race cutoff.</li><li>PrunedRace caches nominal geometry and calibrated view coordinates, and writes three independently randomized neighbor lists in one preselection pass. EPI was explicitly excluded from both this cache and shared preselection in the initial implementation.</li><li>The proposal’s direct arithmetic inverse was not implemented. Its decimal inverse and the authoritative FP32 calibration disagree at 5,602 native addresses, so the exact row-index fallback was chosen. That preserved calibration correctness, but did not fulfill the intended arithmetic fast path. A direct implementation must preserve the authoritative rounding and certify its bounded endpoint/period corrections.</li></ul>',
        '<p class="note">Source anchors: LFEPISelector.slang:67 (binary search), :108 (calibrated scoring); LFNeighbors.slang:590 (PrunedRace), :815 (EPI), :864 (guide choice); ReSTIRPathTracingLF.cpp:17 (shared-preselection eligibility), :161 (geometry-cache exclusion), :609 (reuse scheduling). Files are under Source/Modules/ReSTIRPathTracing in the Falcor workspace. Candidate reconstruction is diagnostic CPU FP32 arithmetic, checked to contain every captured GPU selection; it is not native instruction or cache-miss instrumentation.</p>']
    cache_rows = [['Original EPI', f"{original['results']['EPI']['frameTimeMs']['medianOfMedians']:.3f}", f"{stages['EPI']['gpuMs']['LF neighbor selection']:.3f}"]]
    for label, variant in [('Cache guide only', 'guide-only'), ('Cache guide and calibrated views', 'guide-and-views')]:
        rr = [r for r in cache['runs'] if r['variant'] == variant]
        cache_rows.append([label, f"{statistics.median(r['medianWallMs'] for r in rr):.3f}", f"{statistics.mean(sum(v for k,v in r['gpuMs'].items() if k.endswith('/LF neighbor selection/gpu_time')) for r in rr):.3f}"])
    parts += ['<p><strong>Controlled performance ablation.</strong> An isolated copy enabled the existing geometry cache for EPI, then reused cached calibrated views during candidate scoring. Both variants preserve all eight HDR images, every sampled selected ID, and native guidance bit for bit. Each has two fresh-process timing runs. Caching the guide alone saves less than 1 ms here; reusing calibrated views removes about another 5 ms. The remaining indexed lookup, scoring/race work, and repeated per-round enumeration still leave EPI slower. These experiments do not isolate a GPU cache-miss, register-pressure, or spill count.</p>',
              table(['Isolated EPI variant', 'Frame ms', 'Selection GPU ms'], cache_rows),
              '<p class="note">Cache results are warm, static-camera timings. The added float3 guide/view buffer is 132,710,400 bytes. Cold cache construction and moving-scene cache maintenance are not characterized by this ablation. Experimental sources/DLL are retained under geometry-cache-ablation/build; the copied runtime was restored and the shared renderer was never modified.</p>']
    rows = []
    for n in names:
        a = analysis['methods'][n]
        rows.append([n, f"{a['distinctThreeRounds']['mean']:.2f}", f"{a['distinctAcrossEightSeeds']['mean']:.2f}",
                     f"{a['epiDistance']['median']:.2f}", f"{a['absView']['mean']:.2f}", f"{100*a['forwardPositiveFraction']:.3f}%"])
    parts += ['<p><strong>Actual selected neighbors.</strong> Captured 8,186 targets × 8 seeds × 3 rounds × 6 slots per method. No self IDs or within-round duplicates. EPI fills all six sampled slots; PrunedRace fills 99.9919%. The methods share 2.274 neighbors per target/round on average; 19.93% of round sets have no common neighbor.</p>',
        table(['Method', 'Distinct IDs / 18 slots', 'Distinct IDs / 8 seeds', 'Median EPI distance, px', 'Mean |Δview|', 'Positive forward shifts'], rows),
        '<p>EPI’s mean residual distance is 2.03 px versus 6.12 px, but SSAT’s long tail includes nominal misses. Restricting to nominal hits gives medians 1.50 versus 2.59 px: EPI still aligns more closely. EPI selects only rows −1, 0, +1; 38.11% of SSAT selections come from rows −2 or +2. EPI also reaches farther across the panel (mean 33.12 versus 24.72 px) and across views. 43.20% of EPI selections lie outside SSAT’s query windows.</p>',
        '<p>EPI’s six largest geometric weights carry 99.52% of total candidate weight on average; SSAT’s carry about 77.08%. Effective weight support, (Σw)²/Σw², averages 3.92 versus 8.23. This is a measure of weight concentration, not the number of independent light paths. Repeated source IDs can contain different reservoirs in later rounds; nevertheless, they show much less exploration of distinct sources.</p>',
        '<img src="selected-neighbors.png" alt="Distributions of actual EPI and PrunedRace selected neighbors">']
    rows = []
    for n in names:
        r = original['results'][n]
        rows.append([n, f"{analysis['methods'][n]['distinctThreeRounds']['mean']:.2f}"] + [f"{r['metrics'][k]['mean'] * (100 if k == 'mape_subpixel' else 1):.5f}" for k in metrics])
    for v in distribution['variants']:
        rows.append(['EPI, ' + ('sigma X = 2 only' if v['name'] == 'sigmaX2' else 'row radius = 2 only'), f"{v['meanDistinctThreeRounds']:.2f}"] +
                    [f"{v['metrics'][k]['mean'] * (100 if k == 'mape_subpixel' else 1):.5f}" for k in metrics])
    parts += ['<p><strong>Controlled quality ablations.</strong> Each changes one EPI setting, keeps 3 rounds / 6 selected neighbors / 1 fresh tree, and reuses all eight seeds and the 4096-spp reference. Sigma X = 2 keeps the same discovered address pool and softens residual weighting. Row radius = 2 expands the candidate bound from 48 to 80 addresses while retaining the original sigmas. Their timings were not measured.</p>',
        table(['Method / one-setting change', 'Distinct IDs / 18 slots', 'RMSE', 'relRMSE', 'MAPE %'], rows),
        '<p>Softening only the horizontal residual weight reduces relRMSE by 5.47% and MAPE by 5.49%, improving both in every seed; it closes approximately 72% and 66% of the original respective gaps to PrunedRace. RMSE changes by +0.000666 ± 0.000696 paired SE, with no clear improvement. Adding two rows alone reduces RMSE by 0.005385 ± 0.001127 paired SE, but its relRMSE change is small and MAPE slightly worsens. Broader support and softer weighting affect different parts of the error; simply selecting closer to the nominal EPI does not ensure a better estimator.</p>',
        '<p>The full-image error decomposition also distinguishes the metrics: roughly 78% of the excess relative MSE lies in the dimmer half of reference subpixels, while about 93% of the excess ordinary MSE lies in the brightest quartile. The weight-concentration mechanism is supported by the controlled sigma experiment, but these measurements do not establish the complete cause of the residual error gap or identify a universally optimal parameter setting.</p>',
        '<p class="note">Errors are scene-linear physical RGB subpixels, without tone mapping, denoising, or averaging images before scoring. RMSE = sqrt(mean((I−R)²)); relRMSE = sqrt(mean(((I−R)/(R+ε))²)); MAPE = mean(|I−R|/(R+ε)); ε = 0.008456253378533818. Eight per-seed scores are averaged. Shared finite-reference uncertainty is not included in seed standard errors. Subsampled error strata are retained in analysis.json but do not replace full-image headline scores.</p>',
        '<p><strong>Implementation direction.</strong> First generate the geometry candidate list and log-scores once per frame and maintain three independently seeded races, retaining the existing source-bank semantics for each round. Specialize singleton ownership when repurposing is OFF. Then replace the binary-search row index with an arithmetic inverse certified against the production rounded calibration. Reuse exact calibrated coordinates where appropriate. Validate selected-ID/HDR equivalence for cost-only changes; treat changes to row support or sigmas as separate sampling-policy experiments. These are recommended next implementation steps, not optimizations claimed to be deployed.</p>',
        '<p class="note">Artifacts: analysis.json (distributions, pool reconstruction, per-stratum errors); report.json (profiling and HDR equality); geometry-cache-ablation/report.json (cost controls and equality); distribution-ablation/results.json (eight-seed quality controls). All native settings, raw HDR, captured IDs, logs, original-source provenance, and reproduction scripts are retained alongside this report. Only diagnostic/analysis scripts were added to the workspace; production selector defaults and shared binaries remain unchanged.</p>',
        '</html>']
    (root / 'report.html').write_text('\n'.join(parts), encoding='utf-8')
    for script in Path(__file__).parent.glob('*epi*diagnos*.py'):
        shutil.copy2(script, root / script.name)
    shutil.copy2(Path(__file__).parent / 'experiment_epi_geometry_cache.py', root / 'experiment_epi_geometry_cache.py')
    shutil.copy2(Path(__file__).parent / 'experiment_epi_distribution.py', root / 'experiment_epi_distribution.py')
    print(root / 'report.html')


if __name__ == '__main__':
    main()
