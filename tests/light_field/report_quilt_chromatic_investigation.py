"""Build a reproducible HTML report from completed quilt chromatic diagnostics.

CPU analysis only. Never launches a renderer or changes any estimator/runtime.
Use --require-complete for the final report after clean timing and profiling.
"""
import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path

import numpy as np

from single_view_equal_time import read, write, sha

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / 'build/lf-quilt-lambertian-support/20261028/tssa8-motion-1tree'
INV = CAMPAIGN / 'analysis/red-speckle-investigation'
NOISE = INV / 'noise-analysis'
RUNTIME = CAMPAIGN.parent / 'ssa8-matched-pt/runtime'
NVIDIA = 'https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/'
SCALARS = ('MSE', 'shaderYMSE', 'rec709YMSE', 'chromaticMSE',
           'intensityDirectionMSE', 'redChromaticOutlierRate', 'greenChromaticOutlierRate')
SOURCES = [
    ('Initial path selection and shader target', RUNTIME/'shaders/ReSTIRPathTracing/PathReservoir.slang', 'bool addPSSSample'),
    ('Scalar target coefficients', RUNTIME/'shaders/ReSTIRPathTracing/PathReservoir.slang', 'return dot(color, float3(0.299'),
    ('Scalar reservoir merge', RUNTIME/'shaders/ReSTIRPathTracing/PathReservoir.slang', 'bool merge('),
    ('Original quilt RGB resolve', RUNTIME/'shaders/RenderPasses/PathTracer/ResolveLightField.cs.slang', 'r.integrand * r.weight'),
    ('First-surface direct illumination handling', RUNTIME/'shaders/ReSTIRPathTracing/ReSTIRPT.slang', 'isPrimaryHit && !sampleDI'),
    ('Primary emission separation', RUNTIME/'shaders/ReSTIRPathTracing/ReSTIRPT.slang', 'resamplePrimaryEmission'),
    ('Stock spatial decoupled shading', RUNTIME/'shaders/ReSTIRPathTracing/SpatialResampling.cs.slang', 'outColor += centralReservoir.integrand'),
    ('Stock decoupled shading option', ROOT/'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.h', 'bool useDecoupledShading = false;'),
    ('LF rejects the stock shading option', ROOT/'Source/RenderPasses/PathTracer/PathTracer.cpp', 'LF does not support decoupled shading'),
    ('Current-frame primary-hit cache eligibility', ROOT/'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.h', 'bool useLFPointPrimaryHitCache()'),
    ('Temporal confidence weighting', RUNTIME/'shaders/ReSTIRPathTracing/LFTemporal.cs.slang', 'history.M = min('),
    ('Private conditional final RGB sum', ROOT/'build/quilt-rgb-probe-20261029/runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang', 'conditionalRGBSum += (shifted.integrand / h)'),
    ('Private output-only resolve', ROOT/'build/quilt-rgb-probe-20261029/runtime/shaders/RenderPasses/PathTracer/ResolveLightField.cs.slang', 'gTargetColor[id].w == 2.f'),
]


def href(path):
    return html.escape(Path(os.path.relpath(path, INV)).as_posix(), quote=True)


def link(path, label=None):
    return f'<a href="{href(path)}">{html.escape(label or Path(path).name)}</a>'


def n(x, digits=6):
    return f'{float(x):.{digits}g}'


def pct(x):
    return f'{100 * float(x):.2f}%'


def table(headers, rows, css=''):
    return '<div class="table-wrap"><table class="'+css+'"><thead><tr>'+''.join(
        '<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def figure(path, caption):
    if not Path(path).exists():
        return ''
    return f'<figure><a href="{href(path)}"><img loading="lazy" src="{href(path)}" alt="{html.escape(caption, quote=True)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def scalar_summary(region):
    return {k: region[k] for k in SCALARS}


def baseline_subset(baseline, seeds, region='full'):
    result = {}
    for arm, values in baseline['arms'].items():
        positions = {row['seed']: i for i, row in enumerate(values['inputs'])}
        selected = [values['regions'][region]['perSeed'][positions[seed]] for seed in seeds]
        result[arm] = {k: float(np.mean([s[k] for s in selected])) for k in SCALARS}
        result[arm]['perSeed'] = selected
    return result


def paired_change(base_rows, new_rows, key):
    """Descriptive paired seed range; no unplanned inferential confidence claim."""
    b = np.array([r[key] for r in base_rows]); c = np.array([r[key] for r in new_rows])
    return dict(meanBaseline=float(b.mean()), meanControl=float(c.mean()),
                ratioOfMeans=float(c.mean()/b.mean()),
                pairedChangeFractionRange=[float(np.min(c/b-1)), float(np.max(c/b-1))],
                improvedSeeds=int(np.count_nonzero(c < b)), seeds=len(b))


def load_profile(path):
    if not path.exists():
        return None
    data = read(path)
    result = dict(frameCount=data['frame_count'], scopes=[])
    events = data['events']
    if isinstance(events, list):
        events = {event['name']: event for event in events}
    for name, event in events.items():
        if name.endswith('/gpu_time'):
            records = event['records']
            assert len(records) == data['frame_count'], name
            result['scopes'].append(dict(name=name, meanMs=float(np.mean(records))))
    result['scopes'].sort(key=lambda s: -s['meanMs'])
    return result


def make_comparison():
    """Small saved-patch comparison only; caller runs this after clean timings."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(NOISE/'TSSA-8-patches.npz') as f:
        reference = f['reference'].copy(); baseline = f['images'][0].copy()
    with np.load(NOISE/'PT-patches.npz') as f:
        pt = f['images'][0].copy()
    with np.load(NOISE/'controls/conditional-patches.npz') as f:
        conditional = f['images'][0].copy()
    panels = [('Reference',reference),('Original TSSA-8',baseline),('Conditional final RGB',conditional),('PT31',pt)]
    fig, axes = plt.subplots(1,4,figsize=(13,3.2),layout='constrained')
    for ax,(label,rgb) in zip(axes,panels):
        x = np.maximum(rgb,0)
        ax.imshow((x/(1+x))**(1/2.2),interpolation='nearest'); ax.set_title(label); ax.axis('off')
    fig.suptitle('Same back-wall patch, view 33 / frame 90 / first paired seed')
    fig.savefig(NOISE/'controls/conditional-comparison.png',dpi=160)
    plt.close(fig)


def source_rows():
    rows = []
    provenance = []
    for title, path, needle in SOURCES:
        lines = path.read_text(encoding='utf-8').splitlines()
        hits = [i + 1 for i, line in enumerate(lines) if needle in line]
        if not hits:
            raise ValueError(f'Source anchor no longer found: {path}: {needle}')
        line = hits[0]
        rows.append([html.escape(title), link(path, path.name)+f':{line}',
                     '<code>'+html.escape(lines[line-1].strip())+'</code>'])
        provenance.append(dict(label=title, path=str(path), line=line, sha256=sha(path)))
    return rows, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--make-comparison', action='store_true', help='Generate the small four-panel patch plot after clean timing has finished.')
    args = parser.parse_args()
    paths = dict(baseline=NOISE/'metrics.json', palette=NOISE/'path-color-signatures.json',
                 reference=NOISE/'reference-color-noise.json', example=NOISE/'example-pixel.json',
                 validation=INV/'controls/conditional-validation.json', replay=INV/'controls/replay.json',
                 parity=NOISE/'shader-y-parity-TSSA-8-conditional.json', matching=CAMPAIGN/'matching.json',
                 plan=CAMPAIGN/'plan.json', referenceLevel=CAMPAIGN/'reference/pose-061/level.json',
                 timing=INV/'controls/timing-summary.json', timingProtocol=INV/'controls/timing-extension.json',
                 profile=INV/'profiles/TSSA-8/0/profile.json',
                 paired=NOISE/'controls/conditional-paired-contrasts.json',
                 effective=INV/'controls/quality/conditional/effective-properties.json')
    baseline = read(paths['baseline']); palette = read(paths['palette']); refnoise = read(paths['reference'])
    example = read(paths['example']); validation = read(paths['validation']); replay = read(paths['replay'])
    parity = read(paths['parity']); matching = read(paths['matching']); plan = read(paths['plan'])
    controls = {name: read(NOISE/'controls'/f'{name}.json') for name in ['DI-out', 'PT1', 'RIS1', 'conditional']}
    seeds = controls['conditional']['seeds']
    assert len(seeds) == 8 and all(v['seeds'] == seeds for v in controls.values())
    assert all(len(a['inputs']) == 16 for a in baseline['arms'].values())
    assert baseline['frame'] == 90 and parity['seeds'] == seeds
    assert parity['allWithinConditionalTolerance']
    assert validation['strictTransportPassed'] and validation['statisticsIdentical'] and validation['repeatedTrajectoryBitwise']
    assert replay['nativeBaselineBitwise']
    paired = baseline_subset(baseline, seeds)
    conditional = controls['conditional']['regions']['full']
    change = paired_change(paired['TSSA-8']['perSeed'], conditional['perSeed'], 'MSE')
    contrasts = read(paths['paired'])
    assert contrasts['seeds'] == seeds
    timing = read(paths['timing']) if paths['timing'].exists() else None
    budget_bracket = None
    if timing is not None and 'PT31' in timing and 'PT32' in timing:
        budget_bracket = timing['PT31']['meanMotionMs'] <= timing['conditional']['meanMotionMs'] < timing['PT32']['meanMotionMs']
    profile = load_profile(paths['profile'])
    missing = [name for name in ['timing', 'profile'] if not paths[name].exists()]
    if args.require_complete and missing:
        raise RuntimeError('Final report requires completed '+', '.join(missing))
    if args.make_comparison:
        make_comparison()
    srcrows, source_provenance = source_rows()
    full = {a: v['regions']['full'] for a, v in baseline['arms'].items()}
    pf = palette['quantizedArms']['f2']['TSSA-8']
    patch_count = len(baseline['arms']['TSSA-8']['inputs']) * np.prod([
        baseline['patch']['x'][1]-baseline['patch']['x'][0], baseline['patch']['y'][1]-baseline['patch']['y'][0]])
    diagnostics = read(CAMPAIGN/'diagnostics/TSSA-8/trajectories.json')
    stats = next(r['statistics'] for r in diagnostics[0]['frames'] if r['frame'] == 90)
    shift_total = sum(stats[k] for k in ['reuseForwardShifts', 'reuseReverseShifts', 'temporalForwardShifts', 'temporalReverseShifts'])
    summary = dict(createdUTC=datetime.now(timezone.utc).isoformat(), status='complete' if not missing else 'awaiting-'+','.join(missing),
        scope='Frame 90 chromatic diagnosis; 16-seed archived baseline and 8-seed paired causal controls. Not a repeat of the full original quality benchmark.',
        frame=90, poseMM=61, baselineSeeds=16, causalSeeds=seeds,
        archived16Seed={a: scalar_summary(v) for a,v in full.items()},
        paired8Seed={a: scalar_summary(v) for a,v in paired.items()},
        controls8Seed={a: scalar_summary(v['regions']['full']) for a,v in controls.items()},
        conditionalVsPairedBaseline=change,
        pairedRGBContrasts=contrasts['contrasts']['MSE'],
        conditionalVsArchivedPT31PairedMSEFraction=conditional['MSE']/paired['PT']['MSE'],
        contemporaneousPT31ConditionalPT32TimingBracket=budget_bracket,
        nativeShaderYParity={k:parity[k] for k in ['allWithinConditionalTolerance','maxAbsDifference','meanRMSEDifference']},
        reducedValidation=validation, archivedNativeReplayBitwise=replay['nativeBaselineBitwise'],
        palette=dict(points=int(patch_count),fractionWithin1e_6=pf['fractionWithin1e_6'],maxChromaticityDifference=pf['distancePercentiles'][-1],materialPrecision='FP16 material values, FP32 accumulation/output'),
        referenceNoise=refnoise, diagnosticWork=dict(freshPaths=stats['freshPaths'],directedShifts=shift_total,
             reservoirBankBytes=stats['reservoirBankBytes'],motionVectorBytes=stats['quiltMotionVectorBytes'],pointPrimaryHitCacheBytes=stats['pointPrimaryHitCacheBytes']),
        archivedMatchedTiming={k:{f:v[f] for f in ['meanMotionMs','p95MotionMs']} for k,v in matching['timing'].items()},
        cleanControlTiming=None if timing is None else {k:{f:v[f] for f in ['meanMotionMs','p95MotionMs','processMeanCV']} for k,v in timing.items()},
        profile=profile, sources=source_provenance,
        inputs={str(p):sha(p) for p in list(paths.values())+[NOISE/'controls'/f'{name}.json' for name in controls] if p.exists()},
        reportGeneratorSHA256=sha(Path(__file__)))

    baseline_rows = [[{'TSSA-8':'TSSA-8, 1 tree','TSSS':'TSSS, 1 tree','PT':'PT, 31 trees'}[arm],n(v['MSE']),n(v['shaderYMSE']),n(v['rec709YMSE']),pct(v['chromaticErrorFraction']),n(v['perPixelSeedCorrelationRGB'][0][1],4)] for arm,v in full.items()]
    control_rows = [[label,n(v['MSE']),n(v['shaderYMSE']),n(v['rec709YMSE'])] for label,v in [
        ('Archived TSSA-8, paired subset',paired['TSSA-8']),('DI out of reservoir',controls['DI-out']['regions']['full']),
        ('PT1, no reuse',controls['PT1']['regions']['full']),('Initial RIS1, no reuse',controls['RIS1']['regions']['full']),
        ('TSSA-8, conditional final RGB',conditional),('Archived PT31, paired subset',paired['PT'])]]
    contrast_rows = [[('Conditional minus '+name),n(v['difference']),
                     '['+', '.join(n(x) for x in v['ci95'])+']',f"{v['relativePercent']:+.2f}%"]
                     for name,v in contrasts['contrasts']['MSE'].items()]
    example_rows = [[label,', '.join(n(x,5) for x in example[rgbkey]),n(example[ykey],6)] for label,rgbkey,ykey in [
        ('Reference','referenceRGB','referenceShaderY'),('Original TSSA-8','TSSA_RGB','TSSA_ShaderY'),('PT31','PT_RGB','PT_ShaderY')]]
    costs = [
        ['Fresh path trees',f"{stats['freshPaths']:,}"],['Directed forward/reverse shifts, all passes',f'{shift_total:,}'],
        ['Neighbor proposal slots, 3 rounds',f"{stats['neighborProposalSlots']:,}"],
        ['S/A dispatches',str(stats['reuseDispatchesThisFrame'])],['Temporal dispatches',str(stats['temporalDispatchesThisFrame'])],
        ['Reservoir banks',f"{stats['reservoirBankBytes']/2**30:.2f} GiB"],['Per-view FP32 motion vectors',f"{stats['quiltMotionVectorBytes']/2**20:.2f} MiB"],
        ['Active point-primary cache',f"{stats['pointPrimaryHitCacheBytes']} bytes"]]
    noise_rows = [[region,n(v['RGBNoiseMSE']),n(v['shaderYNoiseMSE']),pct(v['shaderYNoiseMSE']/baseline['arms']['TSSA-8']['regions'][region]['shaderYMSE'])] for region,v in refnoise.items()]
    timing_html = '<p class="pending">Clean control timing is not yet available. No new equal-time conclusion is made.</p>'
    if timing is not None:
        timing_html = table(['Clean trajectory variant','Moving-frame time(ms)','p95(ms)','Process mean CV'],[[name,n(v['meanMotionMs'],5),n(v['p95MotionMs'],5),pct(v['processMeanCV'])] for name,v in timing.items()])
        timing_html += f'<p>The conditional diagnostic changes measured time by {100*(timing["conditional"]["meanMotionMs"]/timing["baseline"]["meanMotionMs"]-1):+.2f}% versus its concurrently remeasured baseline. This small timing difference is not evidence of a reliable speedup. These are three clean trajectory processes per setting, using the median of process means over moving frames 30–119. Its quality comparison is to the archived PT31 captures; the new measurement does not recapture the full original quality campaign.</p>'
        if budget_bracket is True:
            timing_html += '<p><strong>The contemporaneous bracket PT31 ≤ conditional TSSA &lt; PT32 passes.</strong> At this measured frame budget, the eight-seed frame-90 comparison favors conditional shading over the archived PT31 images. This is a measured-budget diagnostic result at one checkpoint, not a rerun of the original full-trajectory quality benchmark.</p>'
        elif budget_bracket is False:
            timing_html += '<p class="note">The contemporary PT31 ≤ conditional TSSA &lt; PT32 bracket does not pass. A new PT budget calibration is needed before claiming an equal-time conditional-shading win.</p>'
    profile_html = '<p class="pending">GPU stage profiling is not yet available; the work counts below are not a millisecond breakdown.</p>'
    if profile is not None:
        selected = [s for s in profile['scopes'] if any(word in s['name'].lower() for word in ['lightfield','lfreuse','lftemporal','pathtracer','initialize','selection','gather','shift'])]
        profile_html = table(['Diagnostic GPU scope (inclusive)','Mean(ms)'],[[html.escape(s['name']),n(s['meanMs'],5)] for s in selected[:35]])
        profile_html += f'<p>{profile["frameCount"]} GPU records cover frames 60–91 of one separate profiled trajectory. Scopes are nested: do not add parent and child rows. Timestamp instrumentation is for diagnosis only; the clean wall timings above establish cost.</p>'

    css = '''body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:#202d3b;background:#f3f6f8;margin:0;line-height:1.62}main{max-width:1160px;margin:auto;background:white;padding:40px 48px 70px}h1{font-size:2.2rem;line-height:1.18;margin:0 0 12px}h2{font-size:1.45rem;margin:38px 0 12px;border-top:1px solid #d9e1e8;padding-top:22px}h3{font-size:1.1rem;margin:25px 0 8px}p{max-width:100ch}a{color:#056f97}code,pre{font-family:Consolas,monospace;background:#eef3f6;border-radius:4px}code{font-size:.91em;padding:1px 4px}pre{padding:18px;overflow:auto;font-size:.94rem;line-height:1.6}.lead{font-size:1.15rem;background:#e8f5f3;border-left:5px solid #219986;padding:18px 22px}.meta,figcaption{color:#526477;font-size:.91rem}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.94rem}td,th{text-align:left;padding:10px 12px;border-bottom:1px solid #dce5eb;vertical-align:top}th{background:#eaf0f5;font-weight:600}tbody tr:nth-child(even){background:#f8fafb}figure{margin:25px 0}figure img{display:block;max-width:100%;height:auto;border:1px solid #d9e1e8}figcaption{margin-top:9px}.note,.pending{padding:14px 18px;background:#fff5dc;border-left:4px solid #d3a249}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.stat{background:#edf3f8;padding:16px}.stat strong{font-size:1.75rem;display:block;line-height:1.3}.stat span{font-size:.9rem;color:#526477}li{margin-bottom:8px}.source-table code{word-break:break-all}footer{margin-top:38px;border-top:1px solid #dce5eb;padding-top:18px;font-size:.87rem;color:#526477}@media(max-width:760px){main{padding:24px 16px}.grid{grid-template-columns:1fr}h1{font-size:1.7rem}}'''
    conditional_reduction = 1-change['ratioOfMeans']
    rgb_ratio = full['TSSA-8']['MSE']/full['PT']['MSE']
    shader_reduction = 1-full['TSSA-8']['shaderYMSE']/full['PT']['shaderYMSE']
    content = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Why quilt ReSTIR produces colored speckles</title><style>{css}</style></head><body><main>
<h1>Why quilt ReSTIR produces colored speckles</h1>
<p class="meta">Falcor 9 · Point quilt · fully Lambertian Cornell · frame 90 (+61 mm) · generated {summary['createdUTC'][:10]}</p>
<p class="lead">The dominant problem in this capture is chromatic selection variance: the current quilt pipeline keeps one luminance-selected RGB path for shading. It controls the scalar target well but can retain a strongly red or green path instead of the mixture of path colors. A private diagnostic that averages the final selection conditionally reduces RGB MSE by <strong>{pct(conditional_reduction)}</strong> on the same eight trajectories while preserving shader Y to floating-point precision.</p>
<div class="grid"><div class="stat"><strong>{rgb_ratio:.2f}×</strong><span>original TSSA-8 RGB MSE / matched PT31, 16 seeds</span></div><div class="stat"><strong>{pct(shader_reduction)}</strong><span>lower shader-Y MSE than PT31, despite worse RGB</span></div><div class="stat"><strong>{pct(conditional_reduction)}</strong><span>RGB MSE removed by conditional final shading, 8 paired seeds</span></div></div>
<p>This diagnoses a consequential shading choice in the current LF implementation. It does not show that angular reuse itself causes the speckles, that every transport calculation is correct, or that ReSTIR PT fundamentally loses to PT. TSSS shows the same color problem. The private diagnostic is not a production feature or a repeat of the full 16-seed, six-checkpoint quality campaign. Its measured frame-budget comparison is reported separately below.</p>

<h2>What is measured</h2>
<p>The original benchmark renders a 4092×4092 quilt of 66 views with {plan['shared']['spacingMeters']*1000:.3f} mm adjacent-view spacing. TSSA-8 uses one initial tree, temporal reuse, then two spatial rounds at radius 10 px and one pure EPI angular round with support of eight other views; each round requests six neighbors. TSSS uses three spatial rounds. The scene is static; the camera translates horizontally 1 mm per frame during frames 30–119. Hybrid shifts, six surface bounces, NEE, MIS and Russian roulette are enabled. History confidence is capped at 20.</p>
<p>All numbers below use linear HDR RGB with camera-visible primary emission masked identically in estimate and reference. The archived baseline has 16 independent trajectories; the new causal controls repeat the same complete trajectory for the first eight seeds and capture frame 90. The original benchmark's primary result averages six checkpoints; this report isolates the frame shown in the question. No tone mapping is used for scoring.</p>
{table(['Archived arm, 16 seeds','RGB MSE','Shader-Y MSE','Rec.709-Y MSE','Orthogonal chromatic fraction','Across-seed R–G correlation'],baseline_rows)}
<p><code>Shader Y = 0.299R + 0.587G + 0.114B</code> is the actual reservoir scalar target. It is neither a claim of perceptual brightness nor the Rec.709 luminance metric, which is reported separately. The orthogonal chromatic fraction is the share of RGB squared error perpendicular to the reference RGB vector; the complementary component changes magnitude along that vector. It is a geometric RGB decomposition, not a perceptual color-difference metric. The R–G number is the mean per-pixel covariance across independent seeds converted to correlation; it is not angular or spatial neighbor correlation. The negative TSSA value means red and green errors largely trade against one another.</p>
{figure(NOISE/'neutral-patch.png','Identical neutral back-wall patch, view 33 / frame 90. Top: first seed. Bottom: 16-seed mean. Common display mapping and nearest-pixel display; colors are present in HDR data, not introduced by the viewer.')}
{figure(NOISE/'patch-distributions.png','Chromaticity and scalar-Y distributions in the same patch. The second panel concerns the shader scalar target, not a perceptual brightness measure.')}

<h2>Where the red and green pixels come from</h2>
<p>Lambertian describes the angular scattering law; it does not make the materials gray. The Cornell walls remain red and green, and the emission-only light has RGB [85, 60, 20]. An indirect path that reflects from the red wall legitimately carries a saturated red contribution. A diffuse scene makes those path colors especially easy to recognize because each path's chromaticity is a product of the encountered diffuse reflectances and light color.</p>
<p>In the inspected back-wall patch, all {int(patch_count):,} TSSA pixel/seed samples match the finite material-product chromaticity palette within {n(pf['distancePercentiles'][-1],4)} in the maximum RGB-sum chromaticity component when the material values' FP16 storage is accounted for. This is strong evidence that the colored spots carry valid colored-path signatures. It identifies spectral product classes, not exact geometric path order, and does not validate their selection weights. FP16 material storage explains the exact palette values; it is not the cause of the speckles.</p>
{table(['One illustrative pixel','Linear RGB','Shader Y'],example_rows)}
<p>The example at view {example['location']['view']}, pixel ({example['location']['localX']}, {example['location']['localY']}) has nearly the right shader Y and a very wrong color. It was chosen illustratively; the aggregate tables establish how common the problem is. {link(NOISE/'path-color-signatures.json','Palette audit')} · {link(NOISE/'example-pixel.json','Pixel values')}</p>

<h2>The source-level mechanism and the causal control</h2>
<p>The initial RIS and later merges score path contributions with a scalar target, select one candidate, and retain its RGB integrand. Quilt resolve adds <code>r.integrand*r.weight</code> to the separated residual. Multiplying by a scalar corrects magnitude but cannot turn one red path into the red/green/neutral mixture represented by all candidates. Ordinary PT sums its path contributions and the matched arm averages 31 initial trees per frame.</p>
<p>For the final merge, let <code>fⱼ</code> be a mapped candidate's RGB integrand, <code>hⱼ=Y(fⱼ)</code>, <code>wⱼ</code> its actual sanitized selection weight, and <code>S=Σwⱼ</code>. The six slots plus canonical candidate use a denominator of seven. Neighbor weights include source reservoir weight, Jacobian, correction and pairwise MIS; the canonical weight includes the complete reverse-MIS compensation. The diagnostic leaves those quantities unchanged:</p>
<pre>Original selected output:   C = f_selected × S / (7 × h_selected)
Selection probability:      pⱼ = wⱼ / S
Conditional final RGB:      E[C | final candidates] = Σ (fⱼ / hⱼ) × wⱼ / 7
Scalar consequence:        Y(C) = S/7 = Y(E[C | final candidates])</pre>
<p>Zero-weight or zero-target terms contribute zero. The diagnostic uses actual sanitized merge weights, retains invalid-slot canonical compensation, and adds the existing residual exactly once. It does not average the already displayed image or change the chosen reservoir. Earlier initial/temporal/spatial resampling variance remains. In exact arithmetic, conditional expectation removes the final-selection component of variance without changing the estimator's expectation; this does not independently establish that the underlying estimator is unbiased.</p>
{table(['Frame 90 causal control, 8 paired seeds','RGB MSE','Shader-Y MSE','Rec.709-Y MSE'],control_rows)}
<p>The final-RGB diagnostic improves RGB MSE on {change['improvedSeeds']}/{change['seeds']} paired seeds. The per-seed relative changes range from {100*change['pairedChangeFractionRange'][0]:+.2f}% to {100*change['pairedChangeFractionRange'][1]:+.2f}%; these are observed ranges, not confidence intervals. The table uses the same eight archived baseline/PT seeds throughout. Its conditional RGB MSE is {pct(conditional['MSE']/paired['PT']['MSE'])} of the archived PT31 value; timing and scope limitations remain below.</p>
{table(['Paired RGB contrast','Mean MSE difference','Adjusted 95% CI for difference','Difference / comparison mean'],contrast_rows)}
<p>These exploratory frame-90 intervals use paired seed differences and a Bonferroni family of two RGB contrasts. The percentage is scaled by the observed comparison mean; it is not a ratio confidence interval. The scalar-Y difference between original and conditional output is floating-point noise and is not interpreted as a quality improvement. {link(paths['paired'],'Paired contrast definitions and values')}</p>
{figure(NOISE/'controls'/'conditional-comparison.png','First paired seed, same back-wall patch and display mapping: reference, original TSSA-8, conditional final RGB, archived PT31.')}
{figure(NOISE/'controls'/'patch-comparison.png','Same back-wall patch across the causal controls, first paired seed, common display mapping. The conditional control retains residual color noise from earlier resampling.')}
<h3>Why separating primary emission did not prevent this</h3>
<p>Primary emission means a camera ray directly sees the emitter. It is already separated. Reflected direct illumination is light reaching a surface before traveling to the camera; with <code>sampleDI=true</code>, these NEE contributions compete with indirect paths inside the reservoir. The <code>sampleDI=false</code> control moves first-surface direct illumination into the residual instead. It leaves RGB MSE approximately unchanged here and substantially worsens shader-Y error. Thus simply moving direct illumination out does not address the dominant problem measured here.</p>
<p>The PT1/RIS1 no-reuse controls show an RGB penalty consistent with single-tree compression before temporal or angular reuse. Their scalar-target error distributions are much closer, but these controls do not have pointwise shader-Y parity or identical traced paths. The compression mechanism follows from the source formula; the PT1/RIS1 comparison alone is not a same-path causal isolation. Reuse greatly reduces error relative to either one-tree control, but the final one-path RGB selection can still discard useful color information.</p>
<h3>Stock machinery versus the LF path</h3>
<p><strong>Yes: Falcor 9 already has decoupled shading.</strong> Its option is <code>useDecoupledShading</code> (default false, and false in these {link(paths['effective'],'effective run properties')}). The stock spatial ReSTIR PT path uses <code>USE_DECOUPLED_SHADING</code> to accumulate candidate RGB contributions for final shading while retaining a selected reservoir for reuse. LF currently rejects that option and bypasses the standard spatial gather and resolve passes; its quilt resolve follows the selected-reservoir RGB path. The private shader probe adapts the same conditional-shading principle to this LF merge. It does not enable the stock flag or implement a production LF option.</p>
<p>Interlaced output selects physical color channels separately. The argument that selected-path normalization cancels final selection for a scalar channel does not remove the quilt's RGB chromatic variance. This distinction matters when interpreting older LF notes.</p>
<p>As external context, NVIDIA's <a href="{NVIDIA}">ReSTIR PT Enhanced abstract (May 2026)</a> explicitly discusses existing color-noise reduction techniques and unified direct/global illumination reservoirs. That abstract is context only: the evidence for this diagnosis is the local source, captures and controlled shader intervention above, not a claimed detailed equivalence to the paper's algorithm.</p>

<h2>Validation and limits of the intervention</h2>
<p>The frozen parent runtime is unchanged. The private clone modifies only <code>LFReuse.cs.slang</code> and <code>ResolveLightField.cs.slang</code>; the original RNG calls, selected reservoir payload/weight/M, and history writes are retained. Reduced-resolution strict transport validation passed with unchanged tolerances, all reported statistics matched, and a repeated trajectory was bitwise identical. A native baseline replay reproduced its archived RGB image bitwise.</p>
<p>Across all eight native conditional captures, every shader-Y pixel meets the predefined parity tolerance. Maximum absolute difference is {n(parity['maxAbsDifference'],4)} and mean per-seed RMS difference is {n(parity['meanRMSEDifference'],4)}. This strongly supports an output-color intervention with stable scalar behavior. Native Y parity is not a bitwise proof of every native reservoir/history byte; native reservoir dumps were not retained. The small validation's statistics equality likewise is not a proof of all transport paths.</p>
<p class="note">The private output buffer is repurposed to hold residual+conditional RGB at the final round. Its auxiliary file named <code>primary-emission.f32</code> would therefore no longer be emission-only. The analysis uses the reference emitter mask and final HDR captures; it does not use that auxiliary file as an unchanged emission oracle.</p>
<p>{link(INV/'conditional-runtime-manifest.json','Private runtime formula, hashes and limitations')} · {link(INV/'controls/conditional-validation.json','Reduced validation')} · {link(NOISE/'shader-y-parity-TSSA-8-conditional.json','Native shader-Y parity')}</p>

<h2>Why matched PT can afford 31 trees</h2>
<p>The archived clean timing was {matching['timing']['reuse']['meanMotionMs']:.2f} ms per moving TSSA frame and {matching['timing']['pt']['meanMotionMs']:.2f} ms for PT31; PT32 exceeded the TSSA budget. ReSTIR spends much of its work shifting and weighting reused paths, rather than generating more independent fresh trees. Its final retained RGB contribution is still one path unless shading is decoupled.</p>
{table(['Native frame 90 workload','Count/storage'],costs)}
<p>There are about {shift_total/1e6:.1f} million directed shift evaluations per frame in this diagnostic snapshot, versus {stats['freshPaths']*matching['spp']/1e6:.1f} million fresh trees for PT31. Those operations have different costs, so counts do not establish a speed ratio. The Point primary-hit cache is requested but disabled by the implementation whenever temporal reuse is enabled; same-frame S/A shifts consequently also fall back to tracing their destination primary ray. A safe current-frame cache could be an optimization target, but it has not been implemented or measured here.</p>
{timing_html}
{profile_html}
<p>Temporal history is a confidence-weighted reservoir, not a 20-frame image average. Its M cap can be reached by same-frame spatial merges; correlated history does not become 20 independent samples. This can affect efficiency and deserves separate ablation, but it is not needed to explain the immediate red/green variance identified by the final-shading control.</p>

<h2>Reference noise, bias and what remains open</h2>
{table(['Region','Estimated reference RGB noise MSE','Estimated reference shader-Y noise MSE','Fraction of original TSSA shader-Y MSE'],noise_rows)}
<p>Raw MSE includes noise in the independent-half reference. The whole-quilt reference floor is small relative to the reported RGB errors; it is appreciable relative to shader-Y error in the small back-wall patch. The scalar advantage is therefore conservative in expectation under independent reference noise, but tiny patch-Y differences should not be interpreted beyond this floor. Across-seed covariance and empirical variance do not depend on reference noise.</p>
<p>The corrected squared-bias estimates are close to zero and can be negative from sampling noise. This is evidence that variance dominates these captures, not a proof of unbiased transport or normalization. Only one scene, camera trajectory and selected checkpoint are diagnosed here; color distributions, occlusion, materials and temporal behavior can change the outcome.</p>
<p>The supported next step is a production-quality quilt final-shading path with broader correctness checks, followed by a new timing match and the full six-checkpoint comparison. Further controls could isolate initial RIS color compression and temporal confidence/correlation. Neither angular neighbor selection nor material roughness needs to be changed to explain the present colored spots.</p>

<h2>Auditable inputs and implementation anchors</h2>
{table(['Relevant behavior','File:line','Exact source anchor'],srcrows,'source-table')}
<p>{link(NOISE/'metrics.json','16-seed baseline metrics')} · {link(NOISE/'controls/conditional.json','8-seed conditional metrics')} · {link(INV/'controls/plan.json','Control protocol')} · {link(CAMPAIGN/'plan.json','Original benchmark protocol')} · {link(CAMPAIGN/'reference/pose-061/level.json','Reference sampling level')} · {link(INV/'summary.json','Concise machine-readable summary')} · {link(Path(__file__),'Report generator')}</p>
<footer>This report is generated solely from saved local captures, metrics, manifests and source files. Analysis Python may live in a neighboring project environment; all renderer executions and shader interventions in this investigation use the frozen Falcor 9 runtime. No Reservoir-Splatting renderer result is used. Input hashes and report-generator hash are recorded in summary.json.</footer>
</main></body></html>'''
    write(INV/'summary.json', summary)
    (INV/'report.html').write_text(content, encoding='utf-8')
    (INV/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps(dict(report=str(INV/'report.html'), status=summary['status'], conditionalRGBReduction=conditional_reduction), indent=2))


if __name__ == '__main__':
    main()
