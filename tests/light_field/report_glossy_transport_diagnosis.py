"""Preserve the glossy transport investigation, including unresolved checks."""
import difflib,html,json,shutil
from pathlib import Path
from single_view_equal_time import read,write,sha
from benchmark_quilt_pure_epi import runtime_hashes
import diagnose_quilt_glossy_transport as diag
import benchmark_quilt_glossy_ssa as bench

OUT=diag.OUT;A=OUT/'analysis'

def stats(variant):
    return read(OUT/variant/'full-validation/samples.json')[0]['statistics']

def main():
    # Save generated shader variants and verify exact hashes used by completed runs.
    variants=['baseline','nee-unoffset','nee-match-sampler','nee-match-visibility','visibility-bypass-control','rejection-stage-probe','threshold-value-probe']
    exports={}
    for v in variants:
        diag.shader(v);folder=OUT/'variants'/v;folder.mkdir(parents=True,exist_ok=True)
        for n in ['Shift.slang','ReSTIRPT.slang','LFInitial.cs.slang']:
            shutil.copy2(diag.RUNTIME/'shaders/ReSTIRPathTracing'/n,folder/n)
        expected=read(OUT/(v+'-runtime.json'))['hashes'];actual=runtime_hashes(diag.RUNTIME)
        exports[v]=dict(exactRuntimeHashMatch=expected==actual,changedKeys=[k for k in expected if expected[k]!=actual.get(k)])
        # Diagnostic variants include changes only to the copied runtime.
        assert exports[v]['exactRuntimeHashMatch'],(v,exports[v])
    diag.shader('nee-match-visibility') # Never leave the visibility-bypass or payload-instrumented runtime active.
    before=(bench.RUNTIME/diag.SHIFT).read_text(encoding='utf-8').splitlines(True)
    after=(diag.RUNTIME/diag.SHIFT).read_text(encoding='utf-8').splitlines(True)
    patch=''.join(difflib.unified_diff(before,after,fromfile='original/Shift.slang',tofile='diagnostic/Shift.slang'))
    (A/'endpoint-consistency.patch').write_text(patch,encoding='utf-8')
    assert runtime_hashes(bench.RUNTIME)==read(bench.PRIOR/'manifest.json')['runtimeHashes']
    assert read(OUT/'baseline/full-validation/parity.json')['bitwiseEqual']
    counts=[]
    for v,label in [('baseline','Original'),('nee-match-sampler','Match NEE direction'),('nee-match-visibility','Also match NEE visibility endpoint'),('visibility-bypass-control','Diagnostic visibility bypass')]:
        s=stats(v);counts.append(dict(variant=v,label=label,**{k:s[k] for k in ['identityTests','identityFailures','reuseInverseTests','reuseInverseFailures','reuseIdentityFailures']}))
    probe=stats('rejection-stage-probe')['initialIdentityDiagnostics'];thresholds=[]
    for i in range(0,len(probe),8):
        thresholds.append(dict(target=int(probe[str(i)][3]),stage=probe[str(i+7)][0],forwardFootprintRatio=probe[str(i+7)][1],
            inverseFootprintRatio=probe[str(i+7)][2],roughnessRejected=probe[str(i+5)][0]!=0))
    impact=read(A/'nee-match-visibility-impact.json')
    raw=read(A/'impact.json');raw['variant']='nee-match-sampler'
    raw['limitations']='Three paired seeds, direction-only diagnostic; no timing. Residual endpoint and hybrid-threshold issues are reported separately.'
    write(A/'nee-match-sampler-impact.json',raw)
    small=read(OUT/'nee-match-visibility/extended/transport-summary.json')
    summary=dict(status='dominant-cause-identified; residual-hybrid-threshold-failures',productionCodeChanged=False,
        frozenBenchmarkRuntimeUnchanged=True,baselineImageBitwiseParity=True,validationTolerancesUnchanged=True,
        fullResolution=dict(dimensions=[4092,4092],seed=27182819,rows=counts),
        extendedSmall=dict(dimensions=[352,192],seeds=[r['seed'] for r in small],
            identityTests=sum(r['identityTests'] for r in small),inverseTests=sum(r['reuseInverseTests'] for r in small),
            identityFailures=sum(r['identityFailures'] for r in small),inverseFailures=sum(r['reuseInverseFailures'] for r in small)),
        residualThresholds=thresholds,impact=impact['means'],impactSeeds=impact['seeds'],variantExports=exports,
        conclusions=['Dominant failure: initial emissive NEE evaluates its BSDF with a two-endpoint-offset direction, while reconnection previously offset only the shading endpoint.',
            'Grazing NEE visibility endpoint mismatch accounts for three additional full-resolution identity failures and22 inverse failures.',
            'The two residual full-resolution identity failures and30 inverse failures are inverse-footprint threshold rejections, not visibility or roughness rejections.',
            'Matching endpoints changes mean image MSE by about0.0025% across three paired seeds; this dominant defect does not explain the measured SSA-versus-PT advantage.',
            'The exact arithmetic source of the residual footprint disagreement and a production fix remain outstanding. No tolerance was relaxed.'])
    write(A/'summary.json',summary)
    table=''.join(f'<tr><td>{r["label"]}</td><td>{r["identityFailures"]:,} / {r["identityTests"]:,}</td><td>{r["reuseInverseFailures"]:,} / {r["reuseInverseTests"]:,}</td></tr>' for r in counts)
    quality=''.join(f'<tr><td>{r["seed"]}</td><td>{r["RGBMSEChangePercent"]:+.6f}%</td><td>{r["YMSEChangePercent"]:+.6f}%</td></tr>' for r in impact['rows'])
    report=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Glossy quilt transport diagnosis</title>
<style>body{{font:16px/1.6 system-ui;max-width:1250px;margin:32px auto;padding:0 24px;background:#f7f9fb;color:#203244}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:right;border-bottom:1px solid #cad4de;padding:9px}}th:first-child,td:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%}}.note{{padding:15px;background:#fff0ce}}a{{color:#165d99}}code{{background:#e5edf3}}</style>
<h1>Glossy quilt transport: root-cause investigation</h1>
<p class="note"><b>The dominant failure is identified.</b> Initial light sampling and reconnection use different endpoint offsets to evaluate the glossy BSDF. Matching the conventions removes almost all failures. Two rare full-resolution hybrid-threshold failures remain; the original benchmark remains provisional. Changes are isolated to a diagnostic runtime; production source, frozen benchmark runtime and tolerances are unchanged.</p>
<h2>Why an identity shift changed the contribution</h2>
<p>Falcor's emissive-light sampling offsets both the shading point and sampled light point, then uses that direction for BSDF evaluation. Reconnection offsets the shading point but reconstructs the direction toward the original, unoffset light surface. Thus even an identity shift evaluates a slightly different direction. Roughness0.20 has a narrow glossy lobe, making this small angular discrepancy measurable.</p>
<p><code>initial: normalize(offset(light) − offset(surface))</code><br><code>old reconnection: normalize(light − offset(surface))</code></p>
<p>This asymmetry exists in the repository's checked-in HEAD versions of both functions, before the local LF modifications. It is not introduced by pure EPI selection. The existing LF geometry-Jacobian correction already uses consistent unoffset positions, explaining why the first recorded failures had matching Jacobians while RGB contributions differed.</p>
<p>Initial example: stored RGB [96.06657,67.57236,22.36713], re-evaluated [96.28674,67.72781,22.41897], identity Jacobian1. The diagnostic patch reconstructs the sampled light from its stored barycentrics and applies the same endpoint offset as initial NEE. It does not copy the canonical contribution or change weights to force an identity result.</p>
<h2>Controlled full-quilt check</h2><p>4092×4092,66views, one tree, SSA8, six neighbors, decoupled shading on, no temporal reuse, seed27182819. The copied baseline reproduces the original benchmark image bit-for-bit. Tests retain <code>abs(error) ≤ 1e-5 + 1e-3×abs(expected)</code> and the original Jacobian tolerance.</p>
<table><tr><th>Variant</th><th>Identity failures / tests</th><th>Inverse failures / tests</th></tr>{table}</table>
<p>The visibility-bypass row is a deliberately nonphysical diagnostic control, never a quality result or proposed fix. It demonstrates that the final two failures are not caused by reconnection visibility. Shifted-path identity failures are zero in every row. Inverse-test totals can change slightly because changed transport changes path selection and positive-shift eligibility.</p>
<h2>Two smaller mechanisms</h2><p><b>Grazing-light visibility:</b> matching the NEE shadow-ray endpoint to the initial sampler removes another three full-resolution identity failures and22 inverse failures. The direction-only change left one failure in ten additional reduced-resolution seeds; matching visibility removed it. Those ten seeds then passed all {summary['extendedSmall']['identityTests']:,} identity and {summary['extendedSmall']['inverseTests']:,} inverse tests.</p>
<p><b>Hybrid threshold boundary:</b> instrumented full-resolution paths at target1161468 and7893154 are rejected by the inverse-footprint test, with normalized ratios0.99968779 and0.99986637; the cutoff is1. Both pass the roughness check. For the first path, instrumentation captured an initial ratio1.00059378, changing sides of the cutoff after reconstruction. Its initial and reconstructed PDFs are9.46946812 and9.46947956; the geometry/footprint reconstruction also differs. The second path was accepted through the NEE candidate branch; its initial ratio was not captured by that probe. The exact arithmetic source of these rare threshold disagreements remains to be isolated. Do not bypass or loosen the invertibility condition as a fix.</p>
<h2>Does the dominant mismatch explain SSA's lower error?</h2>
<p>No evidence of that: three paired full-resolution seeds, using the unchanged16,384-spp glossy reference and fixed primary-emission exclusion, give mean changes of <b>{impact['means']['RGBMSEChangePercent']:+.6f}% RGB MSE</b> and <b>{impact['means']['YMSEChangePercent']:+.6f}% Rec.709 luminance MSE</b> after both endpoint corrections. These are sensitivity measurements, not a replacement16-seed benchmark or a new timing comparison. The earlier reported27.45% RGB and39.20% luminance advantage is much larger than this observed change.</p>
<table><tr><th>Paired seed</th><th>RGB MSE change</th><th>Luminance MSE change</th></tr>{quality}</table>
<img src="nee-match-visibility-view32.png" alt="Reference, original SSA, endpoint-corrected SSA and an amplified image difference"><p>View32, first seed; common display mapping, no denoising. The difference panel shows linear per-pixel RGB RMSE with an amplified0–0.01 scale. A small aggregate error change does not prove every path or pixel is unchanged, nor does it prove unbiasedness.</p>
<h2>Implementation follow-up</h2><p>Use a shared endpoint/direction convention for initial tracing, shift evaluation and visibility, then resolve the rare hybrid threshold disagreement with consistent geometry/PDF evaluation. A more extensive redesign separating physical scattering directions from offset visibility rays would also require updating initial PT and regenerating its reference. The saved diagnostic patch instead matches the current initial sampler and leaves native PT unchanged.</p>
<p>Do not reinterpret these results as a completed production fix. The endpoint patch is a validated diagnostic prototype; broad material, lighting, geometry and interlaced regression coverage has not been run. The source code and old benchmark artifacts remain unchanged.</p>
<p><a href="summary.json">Investigation summary</a> · <a href="nee-match-visibility-impact.json">Three-seed image impact</a> · <a href="nee-match-sampler-impact.json">Direction-only image impact</a> · <a href="endpoint-consistency.patch">Diagnostic endpoint patch</a> · <a href="../variants/nee-match-visibility/Shift.slang">Diagnostic shader</a> · <a href="../threshold-value-probe/full-validation/samples.json">Threshold probe</a> · <a href="../../20261029-r020-ssa8-matched-pt/analysis/report.html">Original benchmark</a></p></html>'''
    (A/'report.html').write_text(report,encoding='utf-8')
    for n in ['diagnose_quilt_glossy_transport.py','analyze_glossy_transport_impact.py','report_glossy_transport_diagnosis.py']:
        shutil.copy2(Path(__file__).with_name(n),OUT/n)
    write(A/'report-metadata.json',dict(reportSHA256=sha(A/'report.html'),summarySHA256=sha(A/'summary.json'),originalRuntimeUnchanged=True))
    index=OUT.parent/'index.html';s=index.read_text(encoding='utf-8');entry='<li><a href="20261029-r020-transport-diagnosis/analysis/report.html">Glossy transport failure investigation and image impact</a></li>'
    if entry not in s:index.write_text(s.replace('</ul>',entry+'</ul>'),encoding='utf-8')
    print('REPORT_READY',A/'report.html',flush=True)

if __name__=='__main__':main()
