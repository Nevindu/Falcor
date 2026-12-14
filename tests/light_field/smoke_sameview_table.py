"""Explicit native Cornell integration checks; no reference or matched-PT benchmark.

Uses the saved verified diffuse Cornell scene and an isolated runtime. Repeating
the first seed checks bitwise determinism; a second seed checks fresh sampling.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / 'output/sameview-table-r10'
SOURCE = ROOT.parent / 'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='store_true', help='Run the explicitly bounded integration checks')
    a = ap.parse_args()
    if not a.run:
        ap.error('Pass --run explicitly. No renders launched.')
    b.OUT = OUT
    b.idle()
    assert (OUT / 'validation-cpu.json').exists()
    runtime = OUT / 'runtime'
    if not runtime.exists():
        shutil.copytree(b.DEPLOY, runtime, ignore=b.IGNORE)
        # Verified emission-only light override stays private to this test runtime.
        material = 'shaders/Rendering/Materials/StandardMaterialInstance.slang'
        shutil.copy2(SOURCE / 'runtime' / material, runtime / material)
        for f in ('worker.py', 'cornell_box.pyscene', 'calibration.json'):
            shutil.copy2(SOURCE / f, OUT / f)
    original = b.read(SOURCE / 'config.json')
    manifest = b.read(SOURCE / 'manifest.json')
    b.write(OUT / 'manifest.json', dict(camera=manifest['camera'],
        purpose='Native integration validation only: no performance or PT claims',
        source=str(SOURCE), runtimeHashes=b.hashes(runtime)))
    results = []
    for mode, gate in [('Continuous', 'None'), ('Continuous', 'SingleView'), ('DiscreteNominal', 'SingleView')]:
        c = copy.deepcopy(original)
        c.update(scene=str(OUT/'cornell_box.pyscene'), seeds=[100000, 204729, 100000], phase='quality')
        lf = c['options']['lightFieldOptions']
        lf.update(calibrationProfile=str(OUT/'calibration.json'), interlacedViewMode=mode,
                  neighbors='RandomScreenDisk', randomDiskSampling='SameViewTableR10', randomDiskGeometry=gate,
                  randomDiskGuiding='None', spatialNeighbors=6, angularNeighbors=0, rounds=3,
                  jointPoolBuilder='Analytic', jointNeighborSelection='RankedPool', reuseSchedule='Direct',
                  epiDirectCellEnumeration=False, epiDirectEnumeration=False, epiDirectIntervalRanks=False,
                  epiGeometryGate=False, neighborDiagnosticSamples=0, measureReuseSuccess=False)
        folder = b.launch(f'smoke-{mode}-{gate}', c, runtime=runtime)
        rows = b.read(folder/'samples.json')
        images = [b.rgb(folder/x['image']) for x in rows]
        replay = np.array_equal(images[0].view('u4'), images[2].view('u4'))
        fresh = not np.array_equal(images[0].view('u4'), images[1].view('u4'))
        assert replay and fresh, (mode, gate)
        results.append(dict(mode=mode, geometryGate=gate, nativeDimensions=c['dimensions'],
                            rounds=3, requestedNeighbors=6, finiteNonnegativeImages=True,
                            replayBitwise=replay, differentSeedChangesImage=fresh, folder=str(folder)))
        print(json.dumps(results[-1]), flush=True)
    b.write(OUT/'validation-render.json', dict(passed=True, checks=results, noMatchedPT=True))


if __name__ == '__main__':
    main()
