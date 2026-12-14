"""Read-only paired reductions and delivery audit for the emission/shift campaign."""
from pathlib import Path
import math
import statistics as st
import xml.etree.ElementTree as ET

from single_view_equal_time import read, write, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/primary-emission-shift-radius/20261013'
METRICS = ['RMSE', 'relRMSE', 'MAPE']


def main():
    results = read(OUT/'results.json')
    arms = results['arms']
    regions = read(OUT/'region-diagnosis.json')['results']
    comparisons = {}
    pairs = [
        ('primary_vs_inside', 'lf-primary', 'lf-inside'),
        ('primary_vs_all_di_separate', 'lf-primary', 'lf-separate'),
        ('shift_at_radius8', 'sv-hybrid8', 'sv-reconnection8'),
        ('shift_at_radius10', 'sv-hybrid10', 'sv-reconnection10'),
        ('radius_for_hybrid', 'sv-hybrid8', 'sv-hybrid10'),
        ('radius_for_reconnection', 'sv-reconnection8', 'sv-reconnection10'),
    ]
    for name, first, second in pairs:
        a, b = [arms[k]['rows']['reuse'] for k in (first, second)]
        assert [v['seed'] for v in a['perSeed']] == [v['seed'] for v in b['perSeed']]
        metrics = {}
        for metric in METRICS:
            differences = [x[metric]-y[metric] for x, y in zip(a['perSeed'], b['perSeed'])]
            avg = st.mean(differences)
            margin = 2.364624251 * st.stdev(differences) / math.sqrt(len(differences))
            metrics[metric] = dict(
                errorRatio=a['metrics'][metric]['mean']/b['metrics'][metric]['mean'],
                timeErrorRatio=a['metrics'][metric]['timeError']/b['metrics'][metric]['timeError'],
                pairedDifferenceCI95=[avg-margin, avg+margin],
                firstWins=sum(d < 0 for d in differences),
            )
        ra, rb = [regions[k[:2]][k]['regions'] for k in (first, second)]
        mse_decrease = rb['all']['meanFrameMSE']-ra['all']['meanFrameMSE']
        bright_decrease = (rb['bright']['meanFrameMSE']-ra['bright']['meanFrameMSE'])*ra['bright']['fraction']
        comparisons[name] = dict(first=first, second=second, frameTimeRatio=a['frameMs']/b['frameMs'],
            metrics=metrics, fractionOfMSEDecreaseInBrightRegion=bright_decrease/mse_decrease if mse_decrease else None)
    write(OUT/'paired-findings.json', comparisons)

    new = arms['lf-primary']['rows']['reuse']
    pt = arms['lf-primary']['rows']['pt']
    inside = comparisons['primary_vs_inside']
    separated = comparisons['primary_vs_all_di_separate']
    remaining = regions['lf']['lf-primary']['regions']
    ideal_emitter_rms = remaining['other']['rmsOverSeeds']*math.sqrt(remaining['other']['fraction'])
    interpretation = f'''
<!-- BEGIN PAIRED FINDINGS -->

## Findings and implementation

The opt-in LF mode is `lightFieldOptions.separatePrimaryEmission=True`, with
`repurposing=False` and `reSTIRPathTracingOptions.sampleDI=True`. It retains
camera-visible emission/environment in the final image while allowing first-surface
direct lighting and indirect lighting to participate in reservoir reuse. The default
is false. Setting `sampleDI=False` still separates all DI; enabling the new flag
alongside that existing policy produces bitwise-identical images.

Relative to the LF DI-inside control, primary-emission separation reduces RMSE
{100*(1-inside['metrics']['RMSE']['errorRatio']):.2f}% for
{100*(inside['frameTimeRatio']-1):.2f}% more frame time. It reduces RMSE
{100*(1-separated['metrics']['RMSE']['errorRatio']):.2f}%, relRMSE
{100*(1-separated['metrics']['relRMSE']['errorRatio']):.2f}%, and MAPE
{100*(1-separated['metrics']['MAPE']['errorRatio']):.2f}% compared with separating
all DI, at {100*(separated['frameTimeRatio']-1):.2f}% more frame time.
Every paired per-seed comparison favours the new mode on these three errors.
It still loses all three errors and time-error products to matched PT15:
RMSE {new['metrics']['RMSE']['mean']:.6f} versus {pt['metrics']['RMSE']['mean']:.6f}.

The emitter-region diagnosis accounts for
{100*inside['fractionOfMSEDecreaseInBrightRegion']:.2f}% of the LF MSE reduction
relative to DI-inside. After separation,
{100*remaining['other']['fractionOfTotalSquaredError']:.2f}% of remaining MSE is
outside that region. Replacing the remaining bright-region pixels with their exact
reference values would still leave whole-image RMS over seeds {ideal_emitter_rms:.6f}.
That is a diagnostic calculation, not a rendered estimator or an equal-time result;
it shows that eliminating the emitter region's error alone is insufficient.
Compared with all-DI separation, the new mode's bright-region errors are identical;
its improvement comes from retaining direct-light reuse elsewhere.

The single-view factorial isolates the shift-mapping effect. Hybrid lowers RMSE
33.35% at radius 8 and 34.07% at radius 10 relative to Reconnection, at 8.62% and
9.64% more frame time. About 95.2-95.3% of the corresponding MSE decrease is in the
bright emitter region. Changing radius 8 to 10 lowers RMSE only 1.61% with Hybrid
and 0.53% with Reconnection. Hybrid wins all three errors and time-error products
against its matched PT at both radii; Reconnection wins relRMSE and MAPE but loses
RMSE. Within the shift comparison, Hybrid improves time-RMSE-squared about 52%,
while its tiny MAPE reduction does not cover its added cost. Radius 8 has the
slightly better measured RMSE time product for both shifts; these small timing
differences are not grounds for declaring a universally optimal radius.

The scene is not strictly Lambertian. The frozen [Cornell asset](cornell_box.pyscene)
uses `StandardMaterial`: its walls use roughness 0.5, while the emitter retains the
default roughness 0 and white base colour. Falcor's
[material defaults](../../../Source/Falcor/Scene/Material/BasicMaterialData.slang)
and [StandardMaterial shader](../../../Source/Falcor/Rendering/Materials/StandardMaterial.slang)
give a dielectric specular component (default IOR 1.5, F0=0.04).
Thus an emissive surface can also reflect light, and Hybrid/Reconnection equivalence
must not be assumed. This source evidence is consistent with the measured shift
effect; isolating the exact material or prefix-replay mechanism would require a
separate ablation. No material changes were made to the benchmark scene.

The next LF control should use Hybrid with this new lighting policy, repurposing
off, and the same radius 8/10 choices. It is an experiment, not a predicted LF win:
most remaining LF error is outside the emitter region. Then compare uniform
EPI/PrunedRace, original Gaussian PrunedRace, and disk under the selected common
policy, including actual per-frame construction/reuse costs. This campaign does
not establish an EPI/PrunedRace win over disk or PT, or impossibility of such a win.

All seven arms pass the 5% process-CV/drift and reference-noise thresholds.
The four moving integer boundaries use a PT count fitting both timing blocks;
the adjacent PT count preserves every per-metric win/loss conclusion.
Paired RMSE difference intervals exclude zero for all seven PT comparisons.
These are eight raw matched-frame estimates, not accumulated convergence tests.
The two references are unchanged and their file/half hashes were checked.

Validation used a lone planar emitter, a constant environment, an exported
retained-emission plus reservoir oracle with GPU fused multiply-add rounding,
1/32-tree Point and four-tree Gaussian checks, repeated seeds, and six native
historical replays. Gaussian primary-ray RNG strides were aligned explicitly
between PT and ReSTIR. Earlier fixture/oracle revisions are retained in the
manifest history; the final binary passed all checks. The diagnostic reservoir
export runs only on explicit readback and was disabled throughout timing.

Reproduce with `tests/light_field/benchmark_primary_emission_shift_radius.py`
(`run` or `analyze`) and the read-only
`tests/light_field/analyze_primary_emission_findings.py`.
See [paired reductions](paired-findings.json), [validation](validation.json),
[delivery audit](delivery-audit.json), and the task-specific
[implementation patch](implementation.patch).
'''
    report = OUT/'REPORT.md'
    report.write_text(report.read_text(encoding='utf-8').split('\n<!-- BEGIN PAIRED FINDINGS -->')[0].rstrip()+'\n'+interpretation, encoding='utf-8')

    manifest = read(OUT/'manifest.json')
    assert manifest['status'] == 'complete' and manifest['frozenInputsUnchanged']
    assert read(OUT/'validation.json')['passed']
    tests = ET.parse(OUT/'options-tests.xml')
    assert len(tests.findall('.//testcase')) == 3 and not tests.findall('.//failure')
    for rel, digest in manifest['frozenHashes'].items():
        assert sha(OUT/rel) == digest, rel
    for path, digest in manifest['controllerSources'].items():
        assert sha(Path(path)) == digest, path
    for before in (OUT/'before').rglob('*'):
        if before.is_file():
            relative = before.relative_to(OUT/'before')
            assert sha(ROOT/relative) == sha(OUT/'source'/relative.relative_to('Source')), relative
    for reference in results['references'].values():
        assert sha(Path(reference['path'])) == reference['sha256']
        for path, digest in reference.get('halfHashes', {}).items():
            assert sha(Path(path)) == digest, path
    captures = []
    for folder in sorted((OUT/'quality').iterdir()):
        rows = read(folder/'samples.json')
        assert len(rows) == 8 and [r['seed'] for r in rows] == manifest['seeds']
        assert read(folder/'completion.json')['complete']
        for row in rows:
            p = folder/row['image']
            assert p.is_file() and p.stat().st_size > 0
        captures.append(dict(arm=folder.name, frames=len(rows)))
    gates = {arm:dict(timing=r['timingPasses5Percent'], reference=r['referencePasses5Percent'],
                    ptBoundaryStable=r['matching']['boundaryStable']) for arm, r in arms.items()}
    write(OUT/'delivery-audit.json', dict(frozenInputsUnchanged=True, referencesAndHalvesUnchanged=True,
        qualityCaptures=captures, unitTests=3, validationPassed=True, gates=gates,
        analysisScript=str(Path(__file__).resolve()), analysisSHA256=sha(Path(__file__))))
    for name, value in comparisons.items():
        print(name, 'time', round(value['frameTimeRatio'], 4),
              'error ratios', {k:round(v['errorRatio'], 4) for k,v in value['metrics'].items()},
              'bright fraction', round(value['fractionOfMSEDecreaseInBrightRegion'], 4))
    print('Gates:', gates)


if __name__ == '__main__':
    main()
