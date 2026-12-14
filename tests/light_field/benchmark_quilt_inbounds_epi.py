"""Four-arm, 18.409167-mm quilt comparison; private frozen runtimes only.

The previous arm uses uniform without-replacement Pure EPI with OOB rejection.
Geometry instrumentation is isolated from quality and timing runtimes.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

OUT = b.ROOT / 'build/lf-quilt-inbounds-benchmark/20261028'
PARENT = b.ROOT / 'build/lf-quilt-pure-epi/20261027/18p409167mm'
PREVIOUS = b.ROOT / 'build/lf-quilt-inbounds-epi/20261028/before/Source/Modules/ReSTIRPathTracing/LFQuiltDisk.slang'
ARMS = ['spatial', 'disk66', 'previous', 'inbounds']
HIST_KEYS = ['anchorShifts', 'failedAnchorShifts', 'identityTests', 'identityFailures',
             'inverseTests', 'inverseFailures', 'repeatedIdentityFailures']


def geometry_shader(source):
    old = '    gQuiltDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, groups);'
    assert source.count(old) == 1
    new = '''    float2 auditGuidance = gNeighbors.depthGuidance(id);
    gQuiltDisk.select(gLF, id, auditGuidance.x, quiltRng, groups);
    uint2 auditInterval = gQuiltDisk.inBoundsViews(gLF, id, auditGuidance.x);
    uint auditEligible = auditInterval.y > 0u ? auditInterval.y - 1u : 0u;
    uint auditMismatch = 0u;
    if (id % gNeighborDiagnosticStride == 0u)
    {
        uint own = gLF.quiltView(gLF.pixel(id));
        uint exhaustive = 0u;
        for (uint view = 0u; view < gLF.params.viewCount; ++view)
        {
            bool valid = gQuiltDisk.target(gLF, id, view, auditGuidance.x, 0u) != kLFInvalid;
            bool inside = view >= auditInterval.x && view < auditInterval.x + auditInterval.y;
            auditMismatch += uint(valid != inside);
            exhaustive += uint(valid && view != own);
        }
        auditMismatch += uint(exhaustive != auditEligible);
    }
    uint auditWords[6] = {auditInterval.x, auditInterval.x + auditInterval.y,
        auditEligible, asuint(auditGuidance.x), asuint(auditGuidance.y), auditMismatch};'''
    source = source.replace(old, new)
    old = 'gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;'
    assert source.count(old) == 1
    source = source.replace(old, old.replace('= source;', '= auditWords[i];'))
    marker = '    lfCountWave(gReSTIR.lfStatistics, 80, kLFCandidateSlots);'
    assert source.count(marker) == 1
    source = source.replace(marker, '''    // PRIVATE GEOMETRY PROBE ONLY: counters 1..7 become the full-frame
    // valid-donor histogram. Counter 10 is underfill inconsistency; 11 is
    // nonfinite guidance. These are NOT transport-validation counters here.
    for (uint h = 0u; h <= 6u; ++h)
        lfCountWave(gReSTIR.lfStatistics, 4u * (h + 1u), uint(acceptedSlots == h));
    lfCountWave(gReSTIR.lfStatistics, 40, uint(acceptedSlots != min(6u, auditEligible)));
    lfCountWave(gReSTIR.lfStatistics, 44, uint(!isfinite(auditGuidance.x)));
''' + marker)
    return source


def prepare():
    if (OUT / 'manifest.json').exists():
        m = read(OUT / 'manifest.json')
        assert m['controllerHash'] == sha(Path(__file__))
        return m
    OUT.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(OUT).free > 15 * 2**30
    production = runtime_hashes(b.DEPLOY)
    for name in ('runtime', 'previous-runtime', 'geometry-runtime'):
        shutil.copytree(b.DEPLOY, OUT / name, ignore=IGNORE)
    rel = Path('shaders/ReSTIRPathTracing/LFQuiltDisk.slang')
    assert sha(b.ROOT / 'Source/Modules/ReSTIRPathTracing/LFQuiltDisk.slang') == sha(OUT / 'runtime' / rel)
    shutil.copy2(PREVIOUS, OUT / 'previous-runtime' / rel)
    assert 'uint count = window.y - 1u;' in PREVIOUS.read_text()
    assert 'uint ranks[kLFQuiltDiskNeighbors]' in PREVIOUS.read_text()
    geo = OUT / 'geometry-runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'
    geo.write_text(geometry_shader(geo.read_text()), encoding='utf-8')
    for name in ('cornell_box.pyscene', 'calibration.json'):
        shutil.copy2(PARENT / name, OUT / name)
    worker = (PARENT / 'worker.py').read_text()
    worker = worker.replace("if cfg['phase'] != 'diagnostics':", "if cfg['phase'] != 'diagnostics' or cfg.get('captureHDR', False):")
    (OUT / 'worker.py').write_text(worker, encoding='utf-8')
    shutil.copy2(Path(__file__), OUT / 'controller.py')
    profile = read(OUT / 'calibration.json')
    assert profile['camera']['viewSpacing'] == .018409167
    m = dict(createdUTC=datetime.now(timezone.utc).isoformat(), controllerHash=sha(Path(__file__)),
        arms=ARMS, spacing=.018409167, seeds=b.SEEDS, primaryEmissionSeparated=True,
        productionRuntimeHashes=production,
        runtimeHashes={n: runtime_hashes(OUT / n) for n in ('runtime', 'previous-runtime', 'geometry-runtime')},
        inputs={n: sha(OUT / n) for n in ('worker.py', 'cornell_box.pyscene', 'calibration.json')},
        previousSelectorSHA256=sha(PREVIOUS), diagnosticRequestedSamples=65300,
        geometryRecord=['firstView', 'endViewExclusive', 'eligibleOtherViews', 'shearFloatBits', 'nominalMissFloatBits', 'exhaustiveMismatch'],
        geometryHistogramCounters=dict(zip(HIST_KEYS, range(7))),
        geometryMismatchCounter='temporalDomains', geometryNonfiniteCounter='temporalForwardShifts',
        protocol=dict(dimensions=[4092,4092], tile=[372,682], views=66, proposalSlots=6,
            freshPathsPerPixel=1, rounds=1, temporal=False, filter='Point', shift='Hybrid', radius=10,
            referenceSPP=4096, qualitySeeds=8, timingRepetitions=3, warmup=24, measured=16,
            preconditioningSeconds=2, diagnosticsTimed=False,
            primaryComparison='inbounds/spatial', boundsComparison='inbounds/previous'))
    changed = [p for p in m['runtimeHashes']['runtime'] if m['runtimeHashes']['runtime'][p] != m['runtimeHashes']['previous-runtime'][p]]
    assert changed == [str(rel)], changed
    write(OUT / 'manifest.json', m)
    return m


class Experiment(b.Campaign):
    def __init__(self, manifest):
        self.out = OUT
        self.manifest = manifest
        self.runtime = 'runtime'

    def check_runtime(self):
        assert runtime_hashes(b.DEPLOY) == self.manifest['runtimeHashes'][self.runtime]
        for name, digest in self.manifest['inputs'].items():
            assert sha(OUT / name) == digest

    def launch(self, label, cfg):
        self.runtime = 'geometry-runtime' if cfg.get('geometryProbe') else ('previous-runtime' if cfg['arm'] == 'previous' else 'runtime')
        b.DEPLOY = OUT / self.runtime
        return super().launch(label, cfg)

    def cfg(self, arm, phase, spp=1, seeds=None, small=False):
        base = 'pt' if arm == 'pt' else ('quilt1' if arm == 'spatial' else 'quilt66')
        cfg = super().cfg(base, phase, spp, seeds, small)
        cfg['arm'] = arm
        cfg['options']['lightFieldOptions'].update(separatePrimaryEmission=True,
            quiltPureEPI=arm in ('previous', 'inbounds'),
            neighborDiagnosticSamples=65300 if phase == 'diagnostics' else 0)
        cfg['options']['reSTIRPathTracingOptions']['temporalUpdateForDynamicScene'] = False
        return cfg

    def validate(self):
        checks = []
        for arm in ARMS:
            folder = self.launch('validation/' + arm, self.cfg(arm, 'validation', seeds=[713,714,715], small=True))
            for row in read(folder / 'samples.json'):
                stats = row['statistics']
                assert stats['reuseInverseTests'] > 0 and stats['temporalDomains'] == 0
                assert all(stats[k] == 0 for k in b.FAILURES), (arm, row['seed'], stats)
                rgb(folder / row['image'], [352,192])
            checks.append(dict(arm=arm, strictTransportPassed=True))
        write(OUT / 'validation.json', checks)

    def measure(self):
        for repetition in range(3):
            for arm in ARMS[repetition:] + ARMS[:repetition]:
                self.launch(f'timing/{arm}/{repetition}', self.cfg(arm, 'timing', seeds=[]))
        timings = {a: b.summarize([read(OUT / f'timing/{a}/{i}/timing.json')['samplesMs'] for i in range(3)]) for a in ARMS}
        write(OUT / 'timings.json', timings)

    def diagnostics(self):
        for arm in ARMS:
            self.launch('diagnostics/' + arm, self.cfg(arm, 'diagnostics', seeds=b.SEEDS[:3]))
        cfg = self.cfg('inbounds', 'diagnostics', seeds=b.SEEDS[:1])
        cfg.update(geometryProbe=True, captureHDR=True)
        probe = self.launch('diagnostics/geometry', cfg)
        normal = OUT / 'quality/inbounds'
        a = read(probe / 'samples.json')[0]
        z = read(normal / 'samples.json')[0]
        assert np.array_equal(rgb(probe / a['image']), rgb(normal / z['image'])), 'Geometry probe changed HDR'
        write(OUT / 'geometry-probe-parity.json', dict(bitwiseEqual=True, seed=a['seed']))

    def run(self):
        self.validate()
        self.measure()
        for arm in ARMS:
            self.launch('quality/' + arm, self.cfg(arm, 'quality'))
        self.reference(2)
        self.diagnostics()
        self.check_runtime()
        assert runtime_hashes(b.ROOT / 'build/windows-ninja-msvc/bin/Release') == self.manifest['productionRuntimeHashes']
        write(OUT / 'render-completion.json', dict(complete=True, arms=ARMS, images=32,
            referenceSPP=4096, diagnosticSeedsPerArm=3, productionUnchanged=True))
        self.progress('Four-arm renders, timings, reference, and geometry probe complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'validate', 'run'), default='run')
    args = parser.parse_args()
    manifest = prepare()
    if args.stage != 'prepare':
        getattr(Experiment(manifest), args.stage)()
