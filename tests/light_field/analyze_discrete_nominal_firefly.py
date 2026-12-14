"""Offline forensic checks for the native Point seed 309458. No rendering."""
import json
import ast
import re
from pathlib import Path
import numpy as np
import validate_reverse_epi as oracle
from compare_discrete_nominal import read, write, rgb, sha, ROOT
from investigate_discrete_nominal_firefly import PARENT, OUT

F = np.float32
SIZE = (32, 12)
ORIGIN = (512, 432)
SEED = 309458


def trace(mode):
    return np.fromfile(OUT/'trace'/mode/'trace-00.u32', dtype='f4',
                       count=3*1152*8*40).reshape(3, 1152, 8, 40)


def index(x, y, c):
    return ((y-432)*32+x-512)*3+c


def address(i):
    y, stripe = divmod(int(i), 4320)
    return [stripe//3, y, stripe % 3]


def seed(v):
    return int(v[14])+65536*int(v[15])


def source_summary(v):
    return dict(address=address(v[0]), id=int(v[0]), weight=float(v[1]),
                integrand=v[3:6].tolist(), seed=seed(v),
                pathLength=int(v[18]), rcVertexLength=int(v[19]),
                primaryEmission=bool(v[20]), jacobian=float(v[6]))


def forward_candidates(display, target, guide, cfg):
    """Scan all physical stripes; no arithmetic inverse or CSR lookup."""
    bins, rows = display.schedule(target, guide, cfg)
    offered = {}
    for raw in bins:
        u = F(display.sign*(int(raw)+.5-display.n/2))
        # Shader multiply-add can contract; use one FP32 rounding here.
        delta = F(u-guide[2])
        px = F(float(oracle.panel_x(guide[0])) + float(guide[3])*float(delta))
        prediction = F(3*float(px)-.5)
        for y in rows:
            stripes = np.flatnonzero(display.row(y)['bins'] == raw)
            left = stripes[stripes <= prediction]
            right = stripes[stripes >= prediction]
            hits = set(([int(left[-1])] if len(left) else []) +
                       ([int(right[0])] if len(right) else []))
            for stripe in hits:
                sid = y*display.stripes+stripe
                if sid == target:
                    continue
                # Independently evaluate actual nominal view at this source.
                su = display.row(y)['u'][stripe]
                projected = F(float(oracle.panel_x(guide[0])) +
                              float(guide[3])*float(F(su-guide[2])))
                ex = F(F(display.x[stripe]-projected)/F(cfg.sx))
                ey = F(F(F(y+.5)-F(guide[1]+F(.5)))/F(cfg.sy))
                r2 = F(float(ex)*float(ex)+float(F(ey*ey)))
                if np.isfinite(r2):
                    offered[sid] = r2
    return np.fromiter(offered, 'u4'), np.fromiter(offered.values(), 'f4')


def validate_neighbors():
    cfg = oracle.Settings(sx=4, sy=4, slots=6, rounds=3, bins=8,
                          angular_radius=4, row_radius=1)
    log_path = PARENT.parents[1]/'reverse-epi-validation/20261020/gpu-replay.bin.rng.f32'
    oracle.GPU_LOG_TABLE = np.memmap(log_path, dtype='f4', mode='r')
    assert len(oracle.GPU_LOG_TABLE) == 8388608
    results = {}
    optics = read(PARENT/'calibration.json')['optics']
    for mode in ['discrete', 'continuous']:
        a = trace(mode)
        d = oracle.Display(1440, 2560, optics)
        if mode == 'discrete':
            for y in range(430, 446):
                row = d.row(y)
                row['u'] = (d.sign*(row['bins']-(d.n-1)/2)).astype('f4')
        mismatches = []
        guide_errors = []
        count = 0
        for local in range(1152):
            c = local % 3
            y, x = divmod(local//3, 32)
            y += 432; x += 512
            target = y*4320+3*x+c
            guide = a[0, local, 0, 21:25]
            assert np.all(a[:, local, 0, 21:25] == guide)
            guide_errors.append(abs(float(guide[2])-float(d.row(y)['u'][3*x+c])))
            ids, errors = forward_candidates(d, target, guide, cfg)
            expected, keys = oracle.topk(ids, errors, SEED, target, cfg)
            actual = a[:, local, 1:7, 0].astype('u4')
            count += actual.size
            if not np.array_equal(expected, actual):
                mismatches.append(dict(target=target, xyz=[x,y,c], actual=actual.tolist(),
                                       expected=expected.tolist()))
        results[mode] = dict(targets=1152, rounds=3, selectedAddresses=count,
                             mismatches=mismatches, maxNominalGuideUError=max(guide_errors))
        print('ORACLE', mode, count, 'addresses;', len(mismatches), 'mismatched targets', flush=True)
    write(OUT/'neighbor-oracle.json', results)
    assert all(not r['mismatches'] and r['maxNominalGuideUError'] == 0 for r in results.values())


def contributions():
    result = {}
    for mode in ['discrete', 'continuous']:
        a = trace(mode)
        rounds = []
        for x,y,c in [(526,437,0), (526,436,1), (526,437,1), (532,437,1), (538,437,2), (532,438,0)]:
            for rnd in range(3):
                b = a[rnd,index(x,y,c)]
                row = dict(target=[x,y,c], round=rnd+1, guide=b[0,21:25].tolist(),
                           central=source_summary(b[0]), final=source_summary(b[7]),
                           centralContribution=float(b[7,22])/7,
                           output=float(F(b[7,1]*b[7,3+c])), candidates=[])
                for v in b[1:7]:
                    s = source_summary(v)
                    s.update(shiftedIntegrand=v[21:24].tolist(), shiftJ=float(v[24]),
                             sourceHat=float(v[25]), destinationHatOverCount=float(v[26]),
                             forwardMIS=float(v[27]), correction=float(v[28]),
                             reverseHat=float(v[29]), mergeWeight=float(v[31]),
                             outputContribution=float(v[31])/7)
                    row['candidates'].append(s)
                row['reconstructedOutput'] = row['centralContribution']+sum(v['outputContribution'] for v in row['candidates'])
                rounds.append(row)
        # Independently evaluate contribution/MIS/normalization throughout the trace.
        valid = a[:,:,1:7,0] >= 0
        src = a[:,:,1:7,:]
        channels = np.arange(1152) % 3
        shifted = np.take_along_axis(src[:,:,:,21:24], np.broadcast_to(channels[None,:,None,None], (3,1152,6,1)),axis=3)[...,0]
        expected_mis = src[...,25].astype('f8') / np.maximum(src[...,25].astype('f8')+src[...,26],1e-300)
        expected_w = shifted.astype('f8')*src[...,24]*src[...,1]*src[...,28]*src[...,27]
        final = np.take_along_axis(a[:,:,7,3:6], np.broadcast_to(channels[None,:,None], (3,1152,1)),axis=2)[...,0]*a[:,:,7,1]
        reconstructed = (np.sum(np.where(valid,src[...,31],0).astype('f8'),axis=2)+a[:,:,7,22])/7
        relative = np.abs(final-reconstructed)/np.maximum(np.abs(final),1e-10)
        checks = dict(maxForwardMISAbsoluteError=float(np.max(np.abs(expected_mis[valid]-src[...,27][valid]))),
                      maxCandidateWeightRelativeError=float(np.max(np.abs(expected_w[valid]-src[...,31][valid])/np.maximum(abs(expected_w[valid]),1e-10))),
                      maxFinalRadianceRelativeError=float(np.max(relative)),
                      finiteOutputs=bool(np.isfinite(final).all()))
        assert checks['maxFinalRadianceRelativeError'] < 1e-5
        assert checks['maxCandidateWeightRelativeError'] < 1e-5
        assert checks['maxForwardMISAbsoluteError'] < 1e-6
        result[mode] = dict(checks=checks, rounds=rounds)
        print('CONTRIBUTIONS',mode,checks,flush=True)
    write(OUT/'reservoir-contributions.json', result)


def report():
    from PIL import Image, ImageDraw, ImageFont
    from analyze_discrete_nominal_comparison import metrics, display
    pixels = read(OUT/'pixel-errors.json')
    measured = {}
    canvas = Image.new('RGB', (1080, 610), '#101923')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    draw.text((24,18), 'Point seed 309458: a reservoir firefly near the emitter edge', font=font, fill='white')
    draw.text((24,50), 'Red channel, native pixels enlarged 10x; identical tone map. Pink box marks (526, 437).', font=small, fill='#b2c4d5')
    table = []
    for row, mode in enumerate(['continuous', 'discrete']):
        ref = np.load(PARENT/'reference'/(mode+'-point')/'reference-16384spp.npy', mmap_mode='r')
        original = rgb(PARENT/'quality'/(mode+'-point')/'sample-02.PathTracer.color.0.exr')
        folder = OUT/'ablations'/('emission-separated-'+mode)
        control = rgb(folder/read(folder/'samples.json')[0]['image'])
        eps = .01*float(ref.mean())
        measured[mode] = dict(original=metrics(original,ref,eps),
                             emissionSeparated=metrics(control,ref,eps), epsilon=eps)
        table.append(f"<tr><td>{mode.title()}</td><td>{measured[mode]['original']['relRMSE']:.6f}</td>"
                     f"<td>{measured[mode]['emissionSeparated']['relRMSE']:.6f}</td>"
                     f"<td>{original[437,526,0]:.6f}</td><td>{control[437,526,0]:.6f}</td>"
                     f"<td>{ref[437,526,0]:.6f}</td></tr>")
        for col, (label, arr) in enumerate([('Matching PT reference',ref),('Original joint EPI',original),('Primary emission separated',control)]):
            x,y = 24+col*352, 90+row*250
            draw.text((x,y), mode.title()+' / '+label, font=small, fill='white')
            tile = display(np.repeat(arr[430:446,512:544,0:1],3,axis=2)).resize((320,160), Image.Resampling.NEAREST)
            canvas.paste(tile,(x,y+28))
            draw.rectangle((x+138,y+96,x+151,y+109), outline='#ff5bb3', width=2)
            draw.text((x,y+200),f'R at (526,437): {arr[437,526,0]:.6f}',font=small,fill='#b2c4d5')
    canvas.save(OUT/'firefly-comparison.png')
    write(OUT/'emission-control-metrics.json', measured)
    m = read(PARENT/'manifest.json')
    immutability = {}
    for key, root in [('runtimeHashes', PARENT/'runtime'), ('rendererSourceHashes',ROOT)]:
        bad = [p for p,digest in m[key].items() if not (root/p).is_file() or sha(root/p)!=digest]
        immutability[key] = dict(count=len(m[key]),mismatches=bad)
        assert not bad, bad
    immutability['privateShaderRestored'] = sha(OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang') == sha(OUT/'LFReuse.original.slang')
    assert immutability['privateShaderRestored']
    write(OUT/'immutability.json',immutability)
    accepted = []
    for completion in sorted(OUT.rglob('completion.json')):
        f = completion.parent
        result = read(f/'process-result.json')
        assert result['exitCode'] == 0 and read(completion)['complete']
        text = (f/'process.log').read_text(errors='replace')
        errors = re.findall(r'(?im)^.*(?:\[error\]|\bfatal\b|error \d+:|Traceback).*$',text)
        assert not errors, (f,errors[:2])
        accepted.append(str(f.relative_to(OUT)))
    for name in ['investigate_discrete_nominal_firefly.py','trace_discrete_nominal_firefly.py',Path(__file__).name]:
        ast.parse((Path(__file__).parent/name).read_text())
    write(OUT/'validation.json',dict(acceptedProcesses=accepted,acceptedProcessCount=len(accepted),
        compilerWarnings='Existing Slang inheritance/global-parameter warnings; no errors in accepted runs.',
        preservedFailedAttempt='trace/discrete-invalid-capacity: diagnostic capacity rejected before rendering; corrected to supported capacity.',
        helperScriptsParse=True))
    content = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Point seed 309458 investigation</title><style>
body{max-width:1080px;margin:40px auto;padding:0 24px;background:#101923;color:#e8eff5;font:17px/1.65 system-ui}
h1,h2{line-height:1.2}h1{font-size:32px}h2{margin-top:36px;font-size:23px}a{color:#8bccff}table{border-collapse:collapse;width:100%;font-size:15px}
td,th{padding:10px;text-align:left;border-bottom:1px solid #34495b}th{color:#b2c4d5}pre{white-space:pre-wrap;padding:18px;background:#1a2a38;border-radius:8px;font-size:15px}img{width:100%;height:auto}.small{color:#b2c4d5;font-size:14px}
</style><h1>A reservoir-resampling firefly, with correct integer-view selection</h1>
<p>Seed <b>309458</b>, Point filtering, Go native <b>1440 × 2560</b>. The evidence identifies a high-weight reflected-path reservoir that propagates from the emitter into dark ceiling pixels. Correct changes to the EPI candidate lists alter a later reservoir choice. The integer camera coordinates, bin lookup, and neighbor race all pass the focused checks.</p>
<p>The original scene, camera, calibration, 32 initial RIS trees, three reuse rounds, six neighbors, eight queried views, and EPI score settings were retained. All comparisons use matching 16,384-spp PT references. The emission-separated renders below are explicitly a diagnostic ablation, not a replacement for the original benchmark.</p>
<img src="firefly-comparison.png" alt="Matching references, original renders, and emission-separated control for both camera modes">
<h2>Where the metric increase comes from</h2>
<p>At (526,437), red is <b>31.312738</b> versus reference <b>0.042805</b> in DiscreteNominal. That single channel accounts for <b>50.96%</b> of its total relative squared error. Green at (526,436) contributes another <b>11.44%</b>. The five largest channels account for 65.42%. This is a concentrated cluster, not a broad image-wide degradation.</p>
<p>For diagnosis only, excluding its five largest errors gives relRMSE 0.15109 instead of 0.25692. The original benchmark retains every pixel; no outlier was discarded from its reported metrics.</p>
<h2>The causal path through the reservoirs</h2>
<ol><li>Before EPI reuse, both modes retain the same one-bounce reflected path at (532,438,R), path seed 1413624127. DiscreteNominal has integrand R = 1.161713 and reservoir weight W = 158.1604. This reservoir includes primary emission in its accumulated candidate weights.</li>
<li>After round 1, (538,437,B) retains this path in both modes. In DiscreteNominal its blue integrand is only 0.023656, while it represents about 18.01 radiance, giving W = 761.3204. A low-integrand path can receive a large normalization weight when it represents accumulated bright emission.</li>
<li>In round 2, (532,437,G) receives slightly different, valid EPI neighbor lists. DiscreteNominal retains that reflected path: green integrand 0.091061, W = 609.1602. Continuous retains a primary-emission path: green integrand 60, W = 0.924634. Their scalar outputs are almost identical (55.47056 and 55.47807), but their retained path payloads differ greatly for future reuse.</li>
<li>In round 3, the worst red target selects <b>the same six neighbor addresses in both modes</b>. The (532,437,G) source contributes 30.61622 to the discrete output, or 97.78% of its final value. The continuous source stores the primary-emission path, whose shift to this dark target fails and contributes zero. Continuous still has the smaller shared green firefly at (526,437).</li></ol>
<p>The upstream round-2 lists at (532,437,G), in sorted target-ID order, are:</p>
<pre>Discrete:   1885098 1885117 1889436 1889455 1889456 1893756
Continuous: 1885098 1885117 1889436 1889456 1893738 1893756</pre>
<p>This changes the reservoir lottery, including which RNG draw is associated with the high-weight path. It is a deterministic, seed-dependent Monte Carlo event, not nondeterministic GPU behavior. A correct neighbor selector can change variance and the outcome of one seed.</p>
<h2>The large term is explained by its reservoir weight</h2>
<p>With K = 6 sources, channel target p, source weight W, shift Jacobian J, and categorical correction 1, the gather uses:</p>
<pre>m_i = p_source / (p_source + p_shifted × J / K)
w_i = p_shifted × J × W_source × m_i
L_target = (w_central + Σ w_i) / (K + 1)

Worst red target, dominant discrete source:
w_i = 0.975071 × 1.013308 × 609.1602 × 0.356074 = 214.31352
w_i / 7 = 30.61622
L_target = (214.31352 + 0.246424 + 4.629195) / 7 = 31.31274</pre>
<p>The Jacobian is close to one. The source and target nominal camera coordinates are −29.5 and −27.5, so the source difference is exactly −2 views. There is no fractional-view leakage in this discrete prediction.</p>
<h2>Focused validation</h2>
<ul><li>Two uninstrumented repeated captures reproduce the entire original discrete image bit for bit.</li>
<li>Arithmetic → Indexed EPI lookup and disabling the Point primary-hit cache each reproduce the entire original discrete image bit for bit.</li>
<li>Private diagnostic shader replays reproduce both original native images bit for bit. Production source and the frozen benchmark runtime were never patched.</li>
<li>An independent forward scan of every physical stripe in scheduled rows, followed by the weighted race, matches <b>41,472 / 41,472 selected addresses</b>: 1,152 local targets × 3 rounds × 6 slots × 2 modes. Nominal guide U has zero discrepancy in both modes.</li>
<li>Recomputed pair MIS, candidate weights, and gathered radiance agree to floating-point precision throughout the traced region; maximum final radiance relative discrepancy is 2.97 × 10<sup>−7</sup>.</li>
<li>All 4,566 frozen runtime hashes and 232 renderer source hashes match the original manifest. The private diagnostic shader was restored after tracing.</li></ul>
<h2>Primary-emission separation control</h2>
<p>Turning on the existing <code>separatePrimaryEmission</code> option, with identical camera, seed, EPI settings and sample counts, removes the large reservoir weight associated with mixing primary emission into the reusable path reservoir. The observed cluster disappears:</p>
<table><tr><th>Mode</th><th>Original relRMSE</th><th>Separated relRMSE</th><th>Original R</th><th>Separated R</th><th>Reference R</th></tr>TABLE</table>
<p>This supports emission/indirect-path reservoir mixing as the source of the firefly. It does not establish equal variance between camera modes, or certify the estimator globally. A broader multi-seed emission-separation comparison would be needed before changing defaults. No production settings or rendering code were changed in this investigation.</p>
<h2>Reproducible evidence</h2><p>
<a href="pixel-errors.json">Pixel error localization</a> · <a href="reservoir-contributions.json">Per-round contributions and path identities</a> ·
<a href="neighbor-oracle.json">Neighbor oracle</a> · <a href="ablation-equivalence.json">Exact replay checks</a> ·
<a href="trace-replay.json">Trace equivalence</a> · <a href="trace-layout.json">Trace layout</a> ·
<a href="emission-control-metrics.json">Control metrics</a> · <a href="immutability.json">Hash checks</a> ·
<a href="validation.json">Process validation</a> · <a href="trace-only.patch">Private instrumentation patch</a></p>
<p class="small">Native data remain in trace/ and ablations/. One diagnostic setup attempt requested unsupported buffer capacity and was rejected before rendering; its log is preserved in trace/discrete-invalid-capacity/. Accepted runs use the supported capacity. Timing from these diagnostic runs is not used for performance comparisons.</p></html>'''
    (OUT/'index.html').write_text(content.replace('TABLE',''.join(table)),encoding='utf-8')
    write(OUT/'progress.json',dict(status='complete',report=str(OUT/'index.html')))
    print('REPORT',OUT/'index.html',flush=True)


if __name__ == '__main__':
    validate_neighbors()
    contributions()
    report()
