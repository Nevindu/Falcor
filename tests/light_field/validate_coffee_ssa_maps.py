"""Private sampled CoffeeMaker SSA map audit; --prepare never launches a renderer.

Keeps the public validateTransport option OFF, retaining production shader
specializations. The only shader edit enables the existing reuse validation
body for destinations divisible by 257. One saved seed is compared bitwise.
"""
import argparse
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_rgb as coffee

b = coffee.b
ROOT = coffee.ROOT
BASE = coffee.OUT
OUT = ROOT.parent/'output/coffeemaker-ssa-investigation/map-validation'
REL = 'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
STRIDE = 257


def configuration():
    c = b.read(BASE/'ssa/diagnostic/settings.json')
    c['seeds'] = [b.read(BASE/'ssa/diagnostic/samples.json')[0]['seed']]
    lf = c['options']['lightFieldOptions']
    assert lf['validateTransport'] is False
    assert lf['measureReuseSuccess'] is False
    assert lf['rounds'] == 3 and lf['epiNeighbors'] == 6
    assert lf['interlacedReuseTarget'] == 'LuminanceRGB'
    assert lf['neighborDiagnosticSamples'] == 8192
    return c


def prepare():
    manifest_path = OUT/'manifest.json'
    if manifest_path.exists():
        m = b.read(manifest_path)
        assert b.hashes(OUT/'runtime') == m['runtimeHashes']
        assert b.sha(OUT/'worker.py') == m['workerSHA256']
        assert configuration() == b.read(OUT/'configuration.json')
        return
    base_manifest = b.read(BASE/'manifest.json')
    assert b.hashes(BASE/'runtime') == base_manifest['runtimeHashes']
    assert shutil.disk_usage(ROOT).free > 12*2**30
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BASE/'runtime', OUT/'runtime', ignore=b.IGNORE)
    path = OUT/'runtime'/REL
    source = path.read_text()
    begin = source.index('void validateReuseShift(')
    end = source.index('// These are geometry-only caches.', begin)
    old_body = source[begin:end]
    assert old_body.count('#if LF_VALIDATE_TRANSPORT') == 1
    assert old_body.count('if (gValidateTransport && J > 0.f)') == 1
    body = old_body.replace('#if LF_VALIDATE_TRANSPORT',
        '#if 1 // PRIVATE SAMPLED AUDIT: preserve all public production defines')
    body = body.replace('if (gValidateTransport && J > 0.f)',
        f'if (J > 0.f && (to % {STRIDE}u) == 0u)')
    path.write_text(source[:begin]+body+source[end:])
    # No production renderer files or previous benchmark files are changed.
    shutil.copy2(BASE/'worker.py', OUT/'worker.py')
    shutil.copy2(__file__, OUT/'controller.py')
    runtime_hashes = b.hashes(OUT/'runtime')
    changed = [k for k in runtime_hashes if runtime_hashes[k] != base_manifest['runtimeHashes'].get(k)]
    assert changed == [str(Path(REL))], changed
    b.write(OUT/'configuration.json', configuration())
    b.write(manifest_path, dict(camera=base_manifest['camera'], base=str(BASE),
        baselineRuntimeHashes=base_manifest['runtimeHashes'], runtimeHashes=runtime_hashes,
        workerSHA256=b.sha(OUT/'worker.py'), controllerSHA256=b.sha(__file__),
        changedRuntimeFiles=changed, publicValidateTransport=False,
        selection='Destination target ID modulo 257 equals zero; accepted J>0 directed shifts only, all three rounds',
        originalValidationFunction=old_body, patchedValidationFunction=body,
        counters='reuseInverseTests; reuseInverseFailures; reuseIdentityFailures. J==0 proposals are excluded.',
        seed=configuration()['seeds'][0], status='prepared; renderer not launched'))
    (OUT/'README.md').write_text(
        '# Sampled CoffeeMaker SSA map validation\n\n'
        'Prepared private runtime only. The public validateTransport flag stays false, '
        'preserving identity initialization, cached point-view and deferred gather specializations. '
        'The existing reuse validator executes only for accepted directed shifts whose destination '
        'ID is divisible by 257. It operates on local reservoir copies and independent replay RNGs; '
        'same-seed image and selected-ID parity still must be checked after execution.\n\n'
        'Run with tests/light_field/validate_coffee_ssa_maps.py --run. No benchmark timing should '
        'be taken from this instrumented run. Failed/noninvertible J=0 proposals do not count as '
        'inverse failures. Nonzero failure counters require inspection of the recorded magnitudes '
        'and path conditions before interpreting them as a transport bias.\n', encoding='utf8')


def analyze():
    f = OUT/'sampled'
    rows = b.read(f/'samples.json')
    assert len(rows) == 1 and rows[0]['seed'] == configuration()['seeds'][0]
    row = rows[0]
    baseline = b.read(BASE/'ssa/diagnostic/samples.json')[0]
    observed = b.rgb(f/row['image'])
    expected = b.rgb(BASE/'ssa/diagnostic'/baseline['image'])
    different = observed.view('u4') != expected.view('u4')
    errors = observed.astype('f8')-expected.astype('f8')
    ids = np.fromfile(row['neighbors']['path'], dtype='<u4')
    expected_ids = np.fromfile(baseline['neighbors']['path'], dtype='<u4')
    stats = row['statistics']
    counters = {k:int(stats[k]) for k in ('reuseInverseTests','reuseInverseFailures','reuseIdentityFailures')}
    assert counters['reuseInverseTests'] > 0, 'Private validation guard did not execute'
    assert stats['reuseTargetFunction'] == 'LuminanceRGB' and stats['conditionalPhysicalChannelShading']
    records = []
    raw = stats.get('reuseInverseDiagnostics', {})
    for i in range(min(32,counters['reuseInverseFailures'])):
        v = np.asarray([raw[str(8*i+j)] for j in range(7)],dtype='f8')
        delta = abs(v[2,:3]-v[0,:3])
        records.append(dict(sourceID=int(v[0,3]),destinationID=int(v[3,0]),roundZeroBased=int(v[3,1]),
            rcVertexLength=int(v[3,2]),pathLength=int(v[3,3]),sourceIntegrand=v[0,:3].tolist(),
            shiftedIntegrand=v[1,:3].tolist(),inverseIntegrand=v[2,:3].tolist(),
            forwardJ=float(v[1,3]),inverseJ=float(v[2,3]),jacobianProduct=float(v[1,3]*v[2,3]),
            maxAbsoluteIntegrandDifference=float(delta.max()),
            maxErrorOverTolerance=float(np.max(delta/(1e-5+1e-3*abs(v[0,:3])))),
            reconnectionJacobians=v[4,:3].tolist(),reconnectionWi=v[5,:3].tolist(),
            reconnectionIncidentRadiance=v[6,:3].tolist()))
    # Raw samples.json retains the exact diagnostic export including flags/seeds.
    # Sanitize any nonfinite failed values only in the convenience summary.
    def finite_json(x):
        if isinstance(x,float) and not np.isfinite(x):return str(x)
        if isinstance(x,list):return [finite_json(y) for y in x]
        if isinstance(x,dict):return {k:finite_json(v) for k,v in x.items()}
        return x
    result=dict(seed=row['seed'],sampleStride=STRIDE,publicValidateTransport=False,
        imageBitwiseIdentical=not bool(different.any()),differentPhysicalSubpixels=int(different.sum()),
        imageRMSEDifference=float(np.sqrt(np.mean(errors*errors))),maxImageAbsoluteDifference=float(abs(errors).max()),
        selectedIDsBitwiseIdentical=bool(np.array_equal(ids,expected_ids)),counters=counters,
        inverseFailureRate=counters['reuseInverseFailures']/counters['reuseInverseTests'],
        identityFailureRate=counters['reuseIdentityFailures']/counters['reuseInverseTests'],
        firstInverseFailures=finite_json(records),
        note='Only J>0 shifts tested. Accepted forward maps must admit inverse/identity within tolerances; rejected J=0 proposals are not failures. Instrumented timing is not a benchmark.')
    b.write(OUT/'results.json',result)
    lines=['# Sampled CoffeeMaker SSA map validation','',
        f"Seed {row['seed']}; native geometry/cameras and S6 S6 A6 retained; destination ID %257==0; host validateTransport=false.",'',
        f"Image bitwise identical: {result['imageBitwiseIdentical']}; selected IDs identical: {result['selectedIDsBitwiseIdentical']}.",
        f"Different physical subpixels: {result['differentPhysicalSubpixels']}; max absolute difference: {result['maxImageAbsoluteDifference']:.9g}.",'',
        f"Accepted-map inverse tests: {counters['reuseInverseTests']}; inverse failures: {counters['reuseInverseFailures']}; destination-identity failures: {counters['reuseIdentityFailures']}.",'',
        result['note'],'','Detailed failure records and image-difference magnitudes are in results.json. Raw flags/seeds remain in sampled/samples.json.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print({k:v for k,v in result.items() if k!='firstInverseFailures'},flush=True)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--analyze',action='store_true')
    args=ap.parse_args();b.OUT=OUT
    if args.analyze:analyze();return
    prepare()
    if args.prepare:
        print('Prepared private sampled-map audit; no renderer launched.',flush=True)
        return
    b.launch('sampled',configuration(),runtime=OUT/'runtime')
    analyze()
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']


if __name__=='__main__':main()
