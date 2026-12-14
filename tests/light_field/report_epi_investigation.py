"""Assemble the measured quilt distance, material, and transport investigation."""
from pathlib import Path
import shutil
from single_view_equal_time import ROOT,read,write,sha

OUT=ROOT/'build/lf-quilt-epi-investigation/20261028'
BASE=ROOT/'build/lf-quilt-inbounds-benchmark/20261028'

def change(row):return f'{100*(row["ratio"]-1):+.2f}%'
def interval(row):return ' to '.join(f'{100*(r-1):+.2f}%' for r in row['ci95'])

def main():
    assert read(OUT/'render-completion.json')['complete']
    assert read(OUT/'analysis-distance/completion.json')['complete']
    assert read(OUT/'transport-probes/completion.json')['HDRBitwiseParity']
    assert read(OUT/'production-verification.json')['productionUnchanged']
    comp=read(OUT/'analysis-distance/comparisons.json')
    probe=read(OUT/'probe-analysis.json')
    donor=read(OUT/'analysis-distance/donor-audit.json')
    labels={'inbounds':'All in-bounds other views','near32':'Closest 32 eligible other views',
            'near12':'Closest 12 eligible other views','near6':'Closest 6 eligible other views'}
    rows=[]
    for arm in labels:
        c=comp[arm+'/spatial']
        gap=22.232 if arm=='inbounds' else donor[arm]['records']['eligible65']['meanViewGap']
        same=.9115 if arm=='inbounds' else donor[arm]['records']['eligible65']['samePlaneFraction']
        rows.append(f'<tr><td>{labels[arm]}</td><td>{change(c["full"])}</td><td>{interval(c["full"])}</td><td>{change(c["eligible65"])}</td><td>{gap:.2f}</td><td>{100*same:.2f}%</td></tr>')
    material=[]
    for name,key in [('Original rough materials','inbounds/spatial'),('Lambertian non-light materials','diffuse_all/diffuse_spatial')]:
        c=comp[key]
        material.append(f'<tr><td>{name}</td><td>{change(c["full"])}</td><td>{change(c["eligible65_allSamePlane"])}</td><td>{interval(c["eligible65_allSamePlane"])}</td><td>{change(c["eligible65_someOtherSurface"])}</td></tr>')
    weights=[]
    names={'spatial':'Spatial only','all':'All in-bounds Pure EPI','near6':'Closest-six Pure EPI'}
    for arm,name in names.items():
        p=probe['arms'][arm]['eligible65_partialSamePlane']
        weights.append(f'<tr><td>{name}</td><td>{100*p["activeSourceFraction"]:.2f}%</td><td>{100*p["positiveTransportGivenActive"]:.2f}%</td><td>{100*p["centralSelectionMassPositive"]["mean"]:.2f}%</td><td>{p["effectiveSampleSizePositive"]["mean"]:.2f}</td></tr>')
    variance=[]
    for arm,name in names.items():
        p=probe['arms'][arm]['eligible65'];v=p['varianceDecomposition']
        corr=p['withinTargetCovariance']['sourceContribution']['rgb']['meanOffDiagonalCorrelation']
        variance.append(f'<tr><td>{name}</td><td>{v["conditionalMeanRGBVariance"]:.6f}</td><td>{v["expectedConditionalResamplingRGBVariance"]:.6f}</td><td>{corr:+.5f}</td><td>{p["jacobianPositive"]["quantiles"]["99"]:.4f}</td></tr>')
    scalar=max(probe['arms'][a]['all']['scalarReconstructionRelativeError']['quantiles']['100'] for a in names)
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Why broad Pure EPI loses — quilt investigation</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 24px;line-height:1.5;color:#222;background:#fff}}table{{border-collapse:collapse;width:100%;margin:18px 0}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}th{{background:#f2f4f6}}img{{width:100%;height:auto}}.lead{{font-size:21px}}a{{color:#145f8e}}code{{font-size:14px}}</style>
<h1>Why broad in-bounds Pure EPI loses to spatial reuse</h1>
<p class="lead">The evidence points to distant angular donors causing geometric and view-dependent proposal mismatch. Restricting the pool to the closest six eligible other views changes the full-frame result from <b>+7.54% MSE to −12.58% MSE</b> versus the specified spatial-only baseline.</p>
<p>18.409167 mm per view; Cornell; 4092 × 4092 quilt; 66 views; six proposal slots; one fresh path per pixel and one reuse round; Point/Hybrid; primary emission retained separately; temporal reuse off. Spatial-only uses Falcor's disk sequence at radius 10 px. Every angular control uses pure EPI addresses with no spatial fallback. Quality comparisons use eight paired seeds and scene-matched 4096-spp PT references. These additional controls measure quality, not equal-time performance.</p>
<h2>Distance is a controllable cause</h2>
<p>The bounded controls first find the complete in-bounds interval, then choose its closest centered/clamped window containing the target and up to N other views. They draw six distinct other views without replacement. Closest-six uses every available member of that six-donor pool in random order. All three controls preserve exactly the original 393,906 full-frame null slots, so the improvement is not explained by gaining proposal slots.</p>
<table><tr><th>Angular donor pool</th><th>Full-frame MSE vs spatial</th><th>95% paired interval</th><th>Eligible65 MSE vs spatial</th><th>Mean view gap, eligible65</th><th>Same-plane donors, eligible65</th></tr>{''.join(rows)}</table>
<p>With the broad sampler, the eligible65 cohort's mean separation is approximately 409 mm (22.23 views); the 90th percentile is 45 views, approximately 828 mm. Closest-six lowers the mean gap to 2.06 views, approximately 38 mm.</p>
<img src="analysis-distance/distance-controls.png" alt="Full-frame error against spatial-only for near and broad angular pools, in the original and Lambertian scenes">
<h2>In bounds does not mean the donor sees the same surface</h2>
<p>Among 33,968 sampled targets with every other view in bounds, 22,592 have all 65 rounded EPI donor rays hit the same object and plane. Broad Pure EPI is +1.55% MSE versus spatial there, with a 95% interval of −3.51% to +8.14%; there is no clear loss in that aggregate. The other 11,376 targets have at least one projected donor hit another surface: broad Pure EPI is +32.71% (interval +26.55% to +39.76%). This latter cohort contains 92.23% of the measured eligible65 excess MSE. That is a localization, not an independent causal attribution of exactly 92.23% to occlusion.</p>
<p>ReSTIR can reject or correctly transport such paths while still paying a variance cost. A valid address does not guarantee a useful source path. The CPU geometry reconstruction agrees with all 65,154 sampled GPU target hit/miss classifications, with maximum depth discrepancy 9.35 micrometers. Same-plane classification concerns the actual rounded EPI pixel's primary ray; it is not an exact continuous-point visibility oracle.</p>
<img src="../../lf-quilt-inbounds-benchmark/20261028/investigation-existing/findings.png" alt="Eligible65 error split by projected primary-surface visibility and donor same-plane rates by angular distance">
<h2>View-dependent materials are a second distance cost</h2>
<p>The original Cornell non-light surfaces use StandardMaterial at roughness 0.5, with glossy reflection and Frostbite diffuse. Their source path distributions change with outgoing camera direction. A separate control replaces all seven non-light materials with PBRTDiffuseMaterial while retaining base colors, geometry, cameras, and the emitter. This control has its own PT reference.</p>
<table><tr><th>Scene materials</th><th>Broad EPI full-frame MSE vs spatial</th><th>All65 same-plane MSE vs spatial</th><th>95% interval, same-plane</th><th>Partly different-plane MSE vs spatial</th></tr>{''.join(material)}</table>
<p>On the same-plane cohort, the broad angular benefit becomes clear with Lambertian materials. Excluding pixels whose primary hit is the unchanged light still gives an 11.14% broad-angular MSE reduction. Broad angular reuse remains worse on the partly different-plane cohort even in the Lambertian scene. These findings support both geometry and view-dependent transport mismatch. Changing the material class changes all non-light scattering and BSDF branches; it does not isolate only the first-surface glossy term.</p>
<h2>What the transport and weight probes say</h2>
<p>Private instrumentation captured 16 paired seeds at 3,430 targets, including 1,777 eligible65 targets (1,179 all same-plane and 598 partly different-plane). It records initial and transported RGB, source weights/seeds, Jacobians, forward MIS, reverse target values, canonical compensation, and the chosen result. All three instrumented first-seed HDR images are bit-for-bit identical to their ordinary renders.</p>
<p>The following table is restricted to the eligible65 targets with some cross-view surface changes. Active means the source reservoir has positive weight; successful means positive transported target and Jacobian. Effective sample size is the diagnostic quantity (sum weights)² / sum squared weights over the six donors and canonical candidate, not an estimator normalization.</p>
<table><tr><th>Method</th><th>Active source slots</th><th>Positive shift / active source</th><th>Canonical selection mass</th><th>Weight ESS</th></tr>{''.join(weights)}</table>
<p>Broad sampling produces fewer active sources, more unsuccessful shifts, and stronger dependence on the target's own path. The same weighting implementation responds to these different distributions; no Pure-EPI-specific normalization error was found. Six-slot pairwise MIS, reverse compensation, and final division by seven are shared by all quilt arms.</p>
<table><tr><th>Method, eligible65</th><th>Variance before final RIS draw</th><th>Additional conditional RIS variance</th><th>Mean raw donor pair correlation</th><th>Positive J, 99th percentile</th></tr>{''.join(variance)}</table>
<p>The pre-draw value is the exact conditional weighted RGB sum for the captured candidates. Broad EPI increases its measured variance by 13.69% versus spatial in this probe; the extra conditional variance from the final reservoir selection is 4.45% lower. The excess is therefore not explained by the final categorical draw. Large Jacobian tails also do not stand out: broad EPI's positive J 99th percentile is about 1.02, compared with 1.68 for spatial.</p>
<p>Covariance is centered separately for every target and donor slot across seeds before pooling. Raw source pair correlations are close to zero, with no positive angular-correlation signal and no repeated active source seeds in the angular probes. Broad EPI's weighted off-diagonal covariance is negative in the eligible65 cohort. This does not prove perfect RNG independence, but it contradicts positive donor correlation as the dominant explanation for this loss.</p>
<h2>Verification and limits</h2>
<ul><li>Nearest controls passed sampled count, uniqueness, other-view, exact EPI pixel, and nearest-window checks; all preserve min(6, eligible views).</li>
<li>Original and Lambertian PT reference noise gates passed. Full-frame effect sizes above come from the eight-seed quality campaign; the smaller 16-seed transport probe is used to explain mechanisms, not replace those estimates.</li>
<li>CPU reconstruction of the captured normalization agrees with the output scalar to at most {scalar:.2g} relative error. This validates the diagnostic arithmetic, not every transport identity.</li>
<li>Seed variance explains essentially the observed error gap. No systematic bias was detected, but finite seeds and reduced-resolution strict transport checks cannot prove zero bias or exclude every native FP32 corner case.</li>
<li>Primary emission is retained per target outside reservoir resampling. The spatial baseline remains radius 10 px; this is not a sweep over the best spatial radius.</li>
<li>A separate pre-existing RNG-seeding alias repeats IDs modulo 65,536. Actual angular donor sets had no repeated streams within a neighborhood, so it does not explain this comparison. It was not changed during these controls.</li>
<li>Production runtime and the parent frozen runtime are unchanged. All sampler and probe changes exist only in private experiment copies.</li></ul>
<p>The measured next candidate is an angular pool restricted to the closest eligible views, while preserving the complete in-bounds search to supply six donors near array boundaries. A broader scene set and matched timing remain necessary before treating the closest-six result as a universal production choice.</p>
<p>Data: <a href="analysis-distance/comparisons.json">distance/material comparisons</a>, <a href="analysis-distance/donor-audit.json">donor audits</a>, <a href="probe-analysis.json">transport, weights, covariance, and variance decomposition</a>, <a href="transport-probes/manifest.json">probe layout and provenance</a>, <a href="manifest.json">control protocol</a>, <a href="../../lf-quilt-inbounds-benchmark/20261028/investigation-existing/visibility.json">visibility cohorts</a>.</p></html>'''
    (OUT/'report.html').write_text(html,encoding='utf-8')
    sources=['investigate_quilt_epi_distance.py','analyze_epi_distance_controls.py','epi_transport_probe.py',
             'run_epi_transport_probes.py','analyze_epi_transport_probe.py','report_epi_investigation.py']
    frozen=OUT/'analysis-source';frozen.mkdir(exist_ok=True)
    for f in sources:shutil.copy2(Path(__file__).with_name(f),frozen/f)
    write(OUT/'completion.json',dict(complete=True,productionUnchanged=True,qualitySeeds=8,
        probeSeeds=16,probeTargets=3430,originalReferenceSPP=4096,lambertianReferenceSPP=4096,
        report='report.html',analysisSources={f:sha(frozen/f) for f in sources}))
    print(OUT/'report.html')

if __name__=='__main__':main()
