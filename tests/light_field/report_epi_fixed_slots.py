"""Summarize production EPI fixed-slot validation and selector timing (no PT)."""
import difflib,shutil,statistics as st,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import validate_epi_fixed_slots as c

def main():
    out=c.OUT;d=c.d
    checks=[]
    for prefix,rounds in [('small',[1,2,3]),('quality',[3])]:
        for slots in [3,6]:
            for r in rounds:
                rows=d.read(out/f'{prefix}/equivalence-k{slots}-r{r}.json')
                assert len(rows)==(2 if prefix=='small' else 8)
                assert all(row['imageBitwiseEqual'] and row['neighborIDsBitwiseEqual'] and row['reservoirAndEmissionBitwiseEqual'] for row in rows)
                checks.append(dict(scale=prefix,slots=slots,rounds=r,seeds=len(rows),bitwiseEqual=True))
    tests=[]
    for path in [out/'unit-tests.xml',out/'uniform-tests.xml']:
        root=ET.parse(path).getroot();cases=root.findall('.//testcase')
        assert cases and not root.findall('.//failure') and not root.findall('.//error')
        tests.extend(t.attrib['name'] for t in cases)
    assert len(tests)==7 and any('FixedSlots' in s for s in tests)
    reference=np.load(d.read(d.SOURCE/'references.json')['lf']['path']).reshape(-1).astype('f8')
    epsilon=.01*reference.mean()
    result=[]
    for slots in [3,6]:
        errors=[]
        folder=out/f'quality/production-k{slots}-r3-0'
        for row in d.read(folder/'samples.json'):
            image=d.rgb(folder/row['image']).reshape(-1).astype('f8');err=image-reference
            errors.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(err**2))),
                relRMSE=float(np.sqrt(np.mean((err/(reference+epsilon))**2))),MAPE=float(np.mean(abs(err)/(reference+epsilon)))))
        arms={}
        for kind in ['baseline','production']:
            rows=[d.read(out/f'profile/{kind}-k{slots}-r3-{rep}/analysis.json') for rep in [0,1]]
            ms=st.mean(row['frameMs'] for row in rows)
            arms[kind]=dict(frameMs=ms,preselectionMs=st.mean(row['preselectionMs'] for row in rows),
                processFrameMedians=[row['frameMs'] for row in rows],processPreselectionMeans=[row['preselectionMs'] for row in rows],
                timeError={k:ms*st.mean(e[k]**2 for e in errors) for k in ['RMSE','relRMSE','MAPE']})
        result.append(dict(slots=slots,arms=arms,errorMean={k:st.mean(e[k] for e in errors) for k in ['RMSE','relRMSE','MAPE']},errors=errors,
            frameReduction=1-arms['production']['frameMs']/arms['baseline']['frameMs']))
    d.write(out/'results.json',dict(validation=checks,tests=tests,results=result,matchedPTRun=False))
    lines=['# Production EPI fixed slots: three and six neighbours','',
      'Integrated and deployed. Uniform EPI preselection automatically uses statically indexed selection slots for epiNeighbors=3 or 6 when targets have singleton ownership. Geometry stays shared across rounds; each round retains its original independent random-key stream and source-ID output ordering. Other configurations retain the general pool.','',
      'The specialization requires LF_EPI_MULTIROUND, LF_SINGLETON_INTERLACED, LF_EPI_UNIFORM_FAST, no compatibility/zero-weight tier, and LF_REUSE_SLOTS of 3 or 6. In public settings this is the shared-candidate, full-sampling interlaced uniform path with uniformNeighborFastPath enabled. Gaussian, compatibility weighting, grouped repurposing, unshared candidate construction and other capacities are unchanged. No new UI switch is needed.','',
      '## Validation','',
      '- All seven selected D3D12 GPU tests passed, including a new exhaustive-rank oracle for three/six slots, 1/3/8 reuse depths, guard routing, empty/short/full pools, reversed visits, equal keys and NaN/infinite scores.',
      '- Uniform inclusion-rate and distinct-per-round selection checks passed over 65,536 trials for each capacity.',
      '- End-to-end 144x256 comparisons passed for both capacities at 1/2/3 rounds, two paired seeds per case.',
      '- Native 1440x2560 comparisons passed for both capacities at three rounds, eight paired seeds per case. Images, full final reservoir/emission hashes and sampled source IDs in every round are bitwise equal to the former heap at the SAME capacity.',
      '- Three neighbours and six neighbours are different sampling configurations; their images are not asserted equal to each other.',
      '- Only EPI renders were launched. No matched-PT benchmark was run.','',
      'Native timing: Cornell, one tree, three rounds, Point, full sampling, Hybrid, temporal off; primary emission separate and DI reused. Eight bins, three rows, uniform weights. Two fresh profile processes per arm/capacity with reversed baseline/production order. Each process contains 32 GPU timestamp records plus 32 profiler-off wall samples; capture/readback and hashing are outside timed regions.','',
      '| Selected neighbours | Old preselection ms | New preselection ms | Old frame ms | New frame ms | Frame reduction |',
      '|---|---:|---:|---:|---:|---:|']
    for a in result:
        b=a['arms']['baseline'];p=a['arms']['production']
        lines.append(f"| {a['slots']} | {b['preselectionMs']:.3f} | {p['preselectionMs']:.3f} | {b['frameMs']:.3f} | {p['frameMs']:.3f} | {100*a['frameReduction']:.1f}% |")
    lines+=['','## Error and time-error','',
      'Errors use full-illumination physical LF channels against the existing 16,384-SPP Point reference with epsilon=0.01*mean(reference). Each capacity retains its own old-heap error exactly. Time-error is milliseconds times the mean squared per-seed metric; MAPE uses a fraction. This is selection-preserving performance validation, not a new held-out quality or matched-PT claim.','',
      '| Neighbours | RMSE | relRMSE | MAPE % | Old t RMSE² | New t RMSE² | Old/new t relRMSE² | Old/new t MAPE² |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in result:
        e=a['errorMean'];b=a['arms']['baseline']['timeError'];p=a['arms']['production']['timeError']
        lines.append(f"| {a['slots']} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {b['RMSE']:.6f} | {p['RMSE']:.6f} | {b['relRMSE']:.6f} / {p['relRMSE']:.6f} | {b['MAPE']:.6f} / {p['MAPE']:.6f} |")
    lines+=['','Large regenerated reservoir/emission sidecars were SHA-256 hashed and removed after export to bound disk usage. Hashes and byte sizes are saved in samples.json; images, sampled IDs, guide buffers, configuration audits and timing records are retained. All baseline/production pairs used the same frozen binary/runtime, varying only LFEPISelector.slang. Source and normal deployed selector match the tested production shader.','',
      'Implementation: Source/Modules/ReSTIRPathTracing/LFEPISelector.slang. Regression tests: LFEPIFixedSlotTests.cs.slang and LightFieldEPIFixedSlots in LFEPITests.cpp. Reproduction: validate_epi_fixed_slots.py small, quality, profile; report_epi_fixed_slots.py.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    m=d.read(out/'manifest.json')
    for rel,sha in m['runtimeHashes'].items():
        expected=m['productionSHA256'] if Path(rel).as_posix()==c.SHADER else sha
        assert d.sha(out/'runtime'/rel)==expected,rel
    source=c.ROOT/'Source/Modules/ReSTIRPathTracing/LFEPISelector.slang'
    assert d.sha(source)==d.sha(c.DEPLOY/c.SHADER)==m['productionSHA256']
    baseline=(out/'baseline.slang').read_text().splitlines(True);production=(out/'production.slang').read_text().splitlines(True)
    (out/'integration.patch').write_text(''.join(difflib.unified_diff(baseline,production,fromfile='baseline/LFEPISelector.slang',tofile='production/LFEPISelector.slang')),encoding='utf-8')
    for p in [Path(c.__file__),Path(__file__),c.ROOT/'tests/light_field/build_epi_fixed_slots.bat']:
        shutil.copy2(p,out/p.name)
    srcs=['Source/Modules/ReSTIRPathTracing/LFEPISelector.slang','Source/Tools/FalcorTest/Tests/Rendering/LFEPIFixedSlotTests.cs.slang',
        'Source/Tools/FalcorTest/Tests/Rendering/LFEPITests.cpp','Source/Tools/FalcorTest/CMakeLists.txt']
    m.update(status='complete',matchedPTRun=False,sourceHashes={p:d.sha(c.ROOT/p) for p in srcs},
        unitTestBinarySHA256=d.sha(c.DEPLOY/'FalcorTest.exe'),testsPassed=tests,productionDeployed=True)
    d.write(out/'manifest.json',m);d.write(out/'progress.json',dict(active=None,status='complete'))
    print('\n'.join(lines[18:27]))

if __name__=='__main__':main()
