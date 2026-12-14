"""Capture-only parity check and predefined error masks for the EPI gate study."""
import argparse
import csv
from datetime import datetime, timezone
import shutil
import numpy as np
import benchmark_epi_geometry_gate as c

b=c.b
OUT=c.OUT


def capture_only():
    result=OUT/'capture-only-validation.json'
    if result.exists():
        assert b.read(result)['passed']
        return
    runtime=OUT/'capture-only-runtime'
    if not runtime.exists():
        shutil.copytree(OUT/'runtime',runtime,ignore=b.IGNORE)
        shader=runtime/'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
        original=shader.read_text()
        needle='#if LF_SINGLEVIEW_GEOMETRY || LF_EPI_GEOMETRY_GATE'
        assert original.count(needle)==1
        shader.write_text(original.replace(needle,'#if LF_SINGLEVIEW_GEOMETRY // Private capture-only validation: suppress EPI rejection.'))
    seeds=b.SEEDS[:2]+b.SEEDS[:1]
    folder=b.launch('validation/capture-only',c.config('epi-gate',seeds=seeds),runtime=runtime)
    prior=c.PRIOR/c.LEVEL/'quality/epi'
    old={r['seed']:r for r in b.read(prior/'samples.json')}
    for row in b.read(folder/'samples.json'):
        assert np.array_equal(b.rgb(folder/row['image']).view('u4'),b.rgb(prior/old[row['seed']]['image']).view('u4')), 'Capturing primary geometry changed ungated EPI output'
    b.write(result,dict(passed=True,seeds=seeds,imagesBitwise=True,runtimeHashes=b.hashes(runtime),
        scope='Production gate-enabled configuration, private shader suppresses only EPI rejection. Primary geometry buffer allocation/capture stays enabled. All images match original ungated EPI.'))


def conditional():
    ids=None;flag=None;hit=None
    for si in range(4):
        z=np.load(c.PRIOR/f'{c.LEVEL}/diagnostics/epi-r2/compact-{si:02d}.npz')
        target=z['targetGeometry'];source=z['sourceGeometry'][1]
        gated=np.load(OUT/f'{c.LEVEL}/diagnostics/epi-gate-r2/compact-{si:02d}.npz')
        retained=gated['selected']!=0xffffffff
        assert np.array_equal(gated['sourceGeometry'][retained],z['sourceGeometry'][retained]), 'Retained source geometry differs'
        cam=np.array([0,.2800000011920929,1.2000000476837158])
        th=np.linalg.norm(target[:,3:],axis=-1)>0
        good=(np.linalg.norm(source[...,3:],axis=-1)>0)&th[:,None]
        good&=np.sum(source[...,3:]*target[:,None,3:],axis=-1)>=.5
        td=np.linalg.norm(target[:,:3]-cam,axis=-1)
        sd=np.linalg.norm(source[...,:3]-cam,axis=-1)
        good&=abs(sd-td[:,None])<.1*td[:,None]
        failed=np.any((z['selected'][1]!=0xffffffff)&th[:,None]&~good,axis=-1)
        if ids is None:ids=z['targetIDs'];flag=failed;hit=th
        else:assert np.array_equal(ids,z['targetIDs']);flag|=failed
    ref=np.load(b.read(OUT/f'references/{c.LEVEL}/metadata.json')['path']).reshape(-1)[ids]
    errors={}
    for arm in c.ARMS:
        folder=OUT/c.LEVEL/'quality'/arm
        errors[arm]=np.stack([b.rgb(folder/r['image']).reshape(-1)[ids]-ref for r in b.read(folder/'samples.json')[:8]])
    groups={}
    for label,mask in [('all_sampled',np.ones(len(ids),bool)),('baseline_epi_gate_failure',flag),('baseline_epi_all_pass',hit&~flag)]:
        groups[label]={}
        for split,sl in [('all_eight',slice(None)),('held_out_four',slice(4,8))]:
            mse={arm:float(np.mean(e[sl,mask]**2)) for arm,e in errors.items()}
            groups[label][split]=dict(targets=int(mask.sum()),MSE=mse,
                gatedOverOriginal=mse['epi-gate']/mse['epi'],gatedOverDisk=mse['epi-gate']/mse['disk'])
    b.write(OUT/'conditional-errors.json',dict(groups=groups,
        survivingSourceGeometryBitwise=True,
        mask='Fixed from original ungated EPI selections in the first four diagnostic seeds, not from gated image errors.',
        caveat='Regularly sampled targets; not whole-image metrics. Held-out four means quality seeds 5-8.'))
    print(groups)
    data=b.read(OUT/'results.json')
    columns=['method','frame_ms','RMSE','relRMSE','MAPE_fraction']
    columns += [convention+'_'+metric for convention in ['t_mean_square','t_square_mean'] for metric in b.METRICS]
    with (OUT/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for arm,r in data['rows'].items():
            writer.writerow([arm,r['frameMs']]+[r['mean'][k] for k in b.METRICS]+
                [r[convention][k] for convention in ['timeMeanSquare','timeSquareMean'] for k in b.METRICS])
    c.report()
    lines=['', '## Interpretation and additional validation', '',
        'The gate reduces all three errors in every quality seed, but does not close the gap to gated disk. '
        'It is a modest quality/time-error improvement over original EPI, with a small net frame-time increase. '
        'The option remains off by default; enable lightFieldOptions.epiGeometryGate for this variant.', '',
        'The geometry-only control retains gate-enabled buffer allocation/capture but suppresses rejection in a private shader. '
        'It reproduces original EPI images bitwise for two distinct seeds and a repeat. Retained source position/normal records '
        'also match original EPI bitwise in all four diagnostic seeds and both rounds.', '',
        '| Predefined sampled group | Targets | Gated/original EPI MSE (8 seeds) | Gated/original EPI MSE (held-out 4) |',
        '|---|---:|---:|---:|']
    for label in ['baseline_epi_gate_failure','baseline_epi_all_pass']:
        g=groups[label]
        lines.append(f"| {label} | {g['all_eight']['targets']} | {g['all_eight']['gatedOverOriginal']:.6f} | {g['held_out_four']['gatedOverOriginal']:.6f} |")
    stages=b.read(OUT/'stage-profiles.json')['summary']
    a=stages['epi'];g=stages['epi-gate']
    lines += ['', 'The shared EPI pool preselection is unchanged in cost: '
        f"{a['preselectionMs']:.3f} to {g['preselectionMs']:.3f} ms. Combined selection rises by "
        f"{g['selectionMs']-a['selectionMs']:.3f} ms; shifts fall by {a['shiftMs']-g['shiftMs']:.3f} ms and gather falls by "
        f"{a['mergeMs']-g['mergeMs']:.3f} ms. Initial tracing rises by {g['initialMs']-a['initialMs']:.3f} ms. "
        'These GPU changes mostly cancel. The separate profiler-OFF, fenced frame measurement is the headline timing; '
        'GPU scope differences do not account for every CPU/runtime cost or profiling effect.']
    lines+=['', 'Masks were fixed using original EPI neighbours, before scoring the gated variant; held-out seeds were not used '
        'to construct the masks. These sampled conditional errors do not substitute for whole-image results. '
        'The remaining disk advantage warrants investigating candidate coverage/diversity and EPI selection cost; no such change was made in this experiment.', '',
        'Full-precision table: results.csv. Both time-error conventions are supplied explicitly. Additional validation: '
        'capture-only-validation.json and conditional-errors.json.']
    with (OUT/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    shutil.copy2(__file__,OUT/'analyze_epi_gate_effect.py')
    manifest=b.read(OUT/'manifest.json')
    manifest.update(additionalValidationUTC=datetime.now(timezone.utc).isoformat(),
        captureOnlyParity=b.read(OUT/'capture-only-validation.json')['passed'],
        survivingSourceGeometryBitwise=True,postAnalysisSHA256=b.sha(__file__))
    manifest['resultHashes']={name:b.sha(OUT/name) for name in ['results.json','results.csv','REPORT.md','validation.json',
        'gate-validation.json','capture-only-validation.json','conditional-errors.json','stage-profiles.json']}
    b.write(OUT/'manifest.json',manifest)
    b.status('EPI gate comparison and additional validation complete',report=str(OUT/'REPORT.md'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['capture-only','conditional','all']);phase=p.parse_args().phase
    if phase in ['capture-only','all']:capture_only()
    if phase in ['conditional','all']:conditional()
