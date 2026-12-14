"""Native, paired diagnostics; does not modify the production renderer.

The conditional-RGB arm only measures final-gather conditional expectations at
actual anchors. Its copied non-anchor outputs are NOT a valid LF estimator.
Likewise, removing final MIS offline is a variance probe, not a proposed fix.
"""
import argparse
import difflib
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import benchmark_lf_anchor_rgb_shift as anchor
from benchmark_lf_point_primary_cache import read, write, rgb, IGNORE
from profile_lf_singleview_disk import runtime_hashes, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/lf-anchor-shift-diagnosis/20261013'
SOURCE = anchor.OUT
EQUAL = ROOT / 'build/lf-anchor-rgb-shift-equal-time/20261013'
REF = ROOT / 'build/lf-singleview-disk/20261013/campaign-v2'
SEEDS = [100000, 204729]


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'manifest.json').exists():
        return
    runtime = OUT/'conditional-runtime'
    assert not runtime.exists()
    shutil.copytree(SOURCE/'runtime', runtime, ignore=IGNORE)
    shutil.copy2(SOURCE/'worker.py', OUT/'worker.py')
    patches = []
    p = runtime/'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
    before = p.read_text()
    after = replace_once(before, '    float centralMIS = 1.f, confidence = central.M;',
        '    float3 diagnosticRGB = 0.f;\n    float centralMIS = 1.f, confidence = central.M;')
    after = replace_once(after,
        '        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);',
        '''        float diagnosticWeight = lfTarget(shifted.integrand, channel) * J * shifted.weight * (correction * mis);
        if (isfinite(diagnosticWeight) && diagnosticWeight > 0.f)
            diagnosticRGB += shifted.integrand * (J * shifted.weight * (correction * mis));
        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);''')
    after = replace_once(after,
        '    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);',
        '''    float diagnosticCentralWeight = lfTarget(central.integrand, channel) * central.weight * centralMIS;
    if (isfinite(diagnosticCentralWeight) && diagnosticCentralWeight > 0.f)
        diagnosticRGB += central.integrand * (central.weight * centralMIS);
    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);''')
    after = replace_once(after, '    gOutput[id] = result;',
        '''    // Diagnostic only: preserve ordinary rounds 0/1 and all round-2 draws.
    // The final pass below never transports this conditional-mean record.
    if (gRound == 2u)
    {
        result.integrand = diagnosticRGB / float(count + 1);
        result.weight = 1.f;
        result.lfSample.targetID = reusePhysicalTarget(id);
    }
    gOutput[id] = result;''')
    p.write_text(after)
    patches.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
        fromfile='original/LFReuse.cs.slang', tofile='diagnostic/LFReuse.cs.slang'))
    p = runtime/'shaders/ReSTIRPathTracing/LFFinalAnchorShift.cs.slang'
    before = p.read_text()
    after = replace_once(before, '    PathReservoir source = gSources[index];',
        '''    PathReservoir source = gSources[index];
    // Diagnostic: do not shift a conditional RGB mean with a selected path's
    // transport metadata. Only actual anchor samples will be scored.
    // Keep the ordinary branch reachable for unchanged resource reflection.
    if (gAnchorWeights.x > 0.f)
    {
        for (uint j = 0; j < group.count; ++j)
        {
            uint id = group.members[j];
            gIndirect[id] = source.integrand[id % 3u] * source.weight;
#if LF_CAPTURE_EXPANSION
            gExpansionRecords[id] = float4(source.integrand, 1.f);
#endif
        }
        return;
    }''')
    p.write_text(after)
    patches.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
        fromfile='original/LFFinalAnchorShift.cs.slang', tofile='diagnostic/LFFinalAnchorShift.cs.slang'))
    (OUT/'diagnostic-only.patch').write_text(''.join(patches))
    shutil.copy2(Path(__file__), OUT/Path(__file__).name)
    write(OUT/'manifest.json', dict(seeds=SEEDS, source=str(SOURCE),
        originalHashes=runtime_hashes(SOURCE/'runtime'), conditionalHashes=runtime_hashes(runtime),
        workerSHA256=sha(OUT/'worker.py'), referenceSHA256=sha(REF/'reference-16384spp.npy'),
        scope='Two native paired seeds; no timing, no valid new LF rendering method. Production untouched.'))


def render():
    prepare()
    for mode in ('original', 'conditional'):
        folder = OUT/mode
        cfg = anchor.config('shift')
        cfg['seeds'] = SEEDS
        cfg['options']['lightFieldOptions'].update(neighborDiagnosticSamples=8192,
            measureReuseSuccess=True, validateTransport=False)
        if (folder/'completion.json').exists():
            assert read(folder/'settings.json') == cfg
            continue
        assert not folder.exists(), f'Inspect incomplete run {folder}'
        busy = subprocess.run(['powershell', '-NoProfile', '-Command',
            '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
        assert not busy.stdout.strip(), 'Another renderer is running'
        folder.mkdir()
        write(folder/'settings.json', cfg)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_EQUAL_TIME'))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(folder), LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'), FALCOR_DEVMODE='0')
        runtime = SOURCE/'runtime' if mode == 'original' else OUT/'conditional-runtime'
        print('START', mode, flush=True)
        write(OUT/'progress.json', dict(mode=mode, status='rendering', time=time.time()))
        with (folder/'process.log').open('w') as log:
            p = subprocess.run([str(runtime/'Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                '--script', str(OUT/'worker.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        assert p.returncode == 0, (mode, p.returncode)
        assert read(folder/'completion.json')['complete']
        print('DONE', mode, flush=True)
    write(OUT/'progress.json', dict(status='renders-complete'))


def score(x, r, eps):
    d = x.astype('f8') - r
    relative = d/(r+eps)
    return dict(RMSE=float(np.sqrt(np.mean(d*d))), relRMSE=float(np.sqrt(np.mean(relative*relative))),
        MAPE=float(np.mean(abs(relative))), signedMean=float(np.mean(d)), count=int(len(d)))


def describe(x):
    return dict(mean=float(np.mean(x)), std=float(np.std(x)),
        quantiles=dict(zip(('min','p01','p10','p50','p90','p99','max'),
            map(float, np.quantile(x,[0,.01,.1,.5,.9,.99,1])))))


def analyze():
    ref_info = read(REF/'reference.json')
    ref = np.load(REF/'reference-16384spp.npy').reshape(-1)
    eps = ref_info['protocol']['mape_floor']
    ids = np.arange(len(ref)); colours = ids % 3
    lum = np.array([.299,.587,.114])
    report = dict(scope='Paired diagnostic probes, not an equal-time benchmark or validated replacement estimator.',
        reference=ref_info, seeds=SEEDS, perSeed=[])
    archived = {r['seed']:r for r in read(EQUAL/'matched-results.json')['rows']['reuse']['perSeed']}
    pt_rows = {r['seed']:r for r in read(EQUAL/'matched-results.json')['rows']['pt']['perSeed']}
    full_rows = {r['seed']:r for r in read(SOURCE/'quality/baseline/samples.json')}
    for row, cr in zip(read(OUT/'original/samples.json'), read(OUT/'conditional/samples.json')):
        assert row['seed'] == cr['seed']
        d = lambda suffix, dtype='<f4': anchor.data(OUT/'original', row, suffix, dtype)
        cd = lambda suffix, dtype='<f4': anchor.data(OUT/'conditional', cr, suffix, dtype)
        a = d('.anchors.u32','<u4'); g = d('.target-groups.u32','<u4'); n = np.bincount(g)
        r = d('.reservoirs.bin').reshape(-1,24)
        c = cd('.reservoirs.bin').reshape(-1,24)
        f = d('.expansion.f32').reshape(-1,4).astype('f8')
        di = d('.separate-di.f32').reshape(-1,4)[ids,colours]
        actual = rgb(OUT/'original'/row['image']).reshape(-1)
        assert np.array_equal(actual, rgb(Path(archived[row['seed']]['capture'])).reshape(-1))
        assert np.array_equal(a,cd('.anchors.u32','<u4')) and np.array_equal(g,cd('.target-groups.u32','<u4'))
        assert np.array_equal(d('.separate-di.f32'),cd('.separate-di.f32'))
        assert np.array_equal(np.fromfile(OUT/'original'/Path(row['neighbors']['path']).name,'<u4'),
            np.fromfile(OUT/'conditional'/Path(cr['neighbors']['path']).name,'<u4'))
        # Count-zero groups pass through; all positive groups retain selected path metadata.
        meta = [4]+list(range(9,24))
        assert np.array_equal(r[:,meta].view('u4'), c[:,meta].view('u4'))
        rawrgb = r[:,6:9].astype('f8')*r[:,5,None]
        condrgb = c[:,6:9].astype('f8')*c[:,5,None]
        delta_lum = rawrgb@lum-condrgb@lum
        assert abs(delta_lum).max() < 3e-5, abs(delta_lum).max()
        raw = rawrgb[np.arange(len(a)),a%3]+di[a]
        cond = condrgb[np.arange(len(a)),a%3]+di[a]
        h = r[:,6:9].astype('f8')@lum
        hdj = (f[:,:3]@lum)*f[:,3]
        denominator = hdj+h[g]/np.maximum(n[g]-1,1)
        comp = 1-np.divide(hdj,denominator,out=np.zeros_like(hdj),where=denominator>0)
        is_anchor = ids==a[g]; comp[is_anchor]=0
        compensation = np.bincount(g,weights=comp)
        denominator = h[g]+hdj/np.maximum(n[g]-1,1)
        coefficient = np.divide(h[g],denominator,out=np.zeros_like(hdj),where=denominator>0)
        coefficient[is_anchor] = 1+compensation[g[is_anchor]]
        # Uniform anchor weights imply n*alpha=1, including groups with <3 members.
        unweighted = f[ids,colours]*f[:,3]*r[g,5]
        expected = unweighted*coefficient
        assert np.allclose(expected, d('.final-indirect.f32'), rtol=4e-6,atol=2e-6)
        assert np.array_equal(actual, d('.final-indirect.f32')+di)
        unit = unweighted+di
        pt = rgb(Path(pt_rows[row['seed']]['capture'])).reshape(-1)
        fr = full_rows[row['seed']]
        full = rgb(SOURCE/'quality/baseline'/fr['image']).reshape(-1)
        masks = dict(all=np.ones(len(ref),bool), anchors=is_anchor, shiftedMembers=~is_anchor,
            red=colours==0, green=colours==1, blue=colours==2)
        regional = {name:{label:score(image[mask],ref[mask],eps) for label,image in
            [('production',actual),('unitCoefficient_UNVALIDATED',unit),('PT4',pt),('fullLF',full)]}
            for name,mask in masks.items()}
        positive = r[g,5]>0
        coeff_stats = {}
        for members in (1,2,3):
            mask = (n[g]==members)&positive
            for label,reg in [('anchor',is_anchor),('shifted',~is_anchor)]:
                use = mask&reg
                if use.any(): coeff_stats[f'{members}-{label}'] = dict(count=int(use.sum()),**describe(coefficient[use]))
        # Error difference decomposition; the unit coefficient is not unbiased in general.
        base_error = unit-ref; added = actual-unit
        decomposition = dict(baseMSE=float(np.mean(base_error**2)), addedSquared=float(np.mean(added**2)),
            crossTerm=float(2*np.mean(base_error*added)), actualMSE=float(np.mean((actual-ref)**2)))
        out = dict(seed=row['seed'], validation=dict(productionImageBitwiseEqual=True, sameAnchors=True,
            sameNeighbors=True, sameDI=True, sameSelectedPathMetadata=True, maxConditionalLuminanceDifference=float(abs(delta_lum).max())),
            statistics=row['statistics'], groupsByMemberCount={str(i):int((n==i).sum()) for i in (1,2,3)},
            anchorOnly=dict(selectedBeforeFinalMIS=score(raw,ref[a],eps), conditionalBeforeFinalMIS=score(cond,ref[a],eps),
                productionAfterFinalMIS=score(actual[a],ref[a],eps), PT4=score(pt[a],ref[a],eps),
                conditionalRGBSelectionDifference=describe(np.linalg.norm(rawrgb-condrgb,axis=1)),
                conditionalLuminanceDifference=describe(delta_lum)),
            regional=regional, coefficientStatistics=coeff_stats, unitCoefficientErrorDecomposition=decomposition)
        report['perSeed'].append(out)
        write(OUT/'results.json',report)
        print('ANALYZED',row['seed'],out['anchorOnly'],flush=True)
    # Two independent complete images separate DI and indirect variance without
    # inventing a DI reference. The covariance matters: DI variance is not a
    # mathematically guaranteed floor for the combined estimator.
    originals=read(OUT/'original/samples.json')
    d0=anchor.data(OUT/'original',originals[0],'.separate-di.f32').reshape(-1,4)[ids,colours].astype('f8')
    d1=anchor.data(OUT/'original',originals[1],'.separate-di.f32').reshape(-1,4)[ids,colours].astype('f8')
    i0=anchor.data(OUT/'original',originals[0],'.final-indirect.f32').astype('f8')
    i1=anchor.data(OUT/'original',originals[1],'.final-indirect.f32').astype('f8')
    dd=d0-d1; ii=i0-i1
    report['twoSeedVarianceDecomposition']=dict(DI=float(.5*np.mean(dd*dd)),
        indirect=float(.5*np.mean(ii*ii)), twiceCovariance=float(np.mean(dd*ii)),
        total=float(.5*np.mean((dd+ii)**2)),
        note='Spatial mean of two-seed sample variance, not error against a DI reference or a guaranteed DI noise floor.')
    report['meanDiagnosticMetrics']={region:{method:{metric:float(np.mean([
        x['regional'][region][method][metric] for x in report['perSeed']]))
        for metric in ('RMSE','relRMSE','MAPE')}
        for method in report['perSeed'][0]['regional'][region]}
        for region in report['perSeed'][0]['regional']}
    report['meanAnchorMetrics']={method:{metric:float(np.mean([
        x['anchorOnly'][method][metric] for x in report['perSeed']]))
        for metric in ('RMSE','relRMSE','MAPE')}
        for method in ('selectedBeforeFinalMIS','conditionalBeforeFinalMIS','productionAfterFinalMIS','PT4')}
    manifest=read(OUT/'manifest.json')
    assert manifest['originalHashes']==runtime_hashes(SOURCE/'runtime')
    assert manifest['conditionalHashes']==runtime_hashes(OUT/'conditional-runtime')
    report['runtimeHashesUnchanged']=True
    report['limitations']=[
        'Only two paired diagnostic seeds; use existing eight-seed campaign for benchmark claims.',
        'Conditional RGB was evaluated only at actual anchor rays; non-anchor copied pixels are never scored.',
        'Unit final coefficient is not a validated unbiased LF estimator and is only an offline variance probe.',
        'The selected-vs-conditional luminance identity is measured at the same RGB anchor ray, not across interlaced RGB views.',
        'Instrumentation timing is not used; all performance numbers come from the existing uninstrumented campaigns.'
    ]
    write(OUT/'results.json',report)
    shutil.copy2(Path(__file__), OUT/Path(__file__).name)
    print('COMPLETE',OUT/'results.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['render','analyze','all']);args=p.parse_args()
    if args.phase in ('render','all'):render()
    if args.phase in ('analyze','all'):analyze()
