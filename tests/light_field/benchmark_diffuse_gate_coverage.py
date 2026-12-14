"""Private controlled gate ON/OFF investigation; no new PT matching campaign."""
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import traceback
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'build/lf-diffuse-four-selectors/20261028-t1-r3-k6'
OUT=ROOT/'build/lf-diffuse-gate-coverage/20261028-t1-r3-k6'
LEVEL='69p696mm'
ARMS=['cells-off','cells-on','epi-off','epi-on','disk-off','disk-on']
NEW=['cells-on','epi-on','disk-off']
OLD={'cells-off':'cells','epi-off':'epi','disk-on':'disk'}
b.OUT=OUT;b.ROOT=ROOT


def prepare():
    if (OUT/'manifest.json').exists():return
    b.idle()
    assert shutil.disk_usage(ROOT).free>9*2**30
    assert (OUT/'private-build/result.json').exists()
    shutil.copytree(PARENT/'runtime',OUT/'runtime',ignore=b.IGNORE)
    shutil.copy2(OUT/'private-build/PathTracer.dll',OUT/'runtime/plugins/PathTracer.dll')
    shutil.copytree(OUT/'runtime',OUT/'diagnostic-runtime',ignore=b.IGNORE)
    shutil.copy2(PARENT/'calibration.json',OUT/'calibration.json')
    shutil.copy2(PARENT/'cornell_box.pyscene',OUT/'cornell_box.pyscene')
    worker=(PARENT/'worker.py').read_text()
    marker="row['neighbors'] = renderer.writeLightFieldNeighborSelections(str(out/f'neighbors-{i:02d}.u32'))"
    assert worker.count(marker)==1
    worker=worker.replace(marker,marker+'''
                # These two generated full-bank scratch exports are not needed
                # for this sampled-neighbor study; remove immediately per seed.
                base=out/f'neighbors-{i:02d}.u32'
                removed=[]
                for suffix in ['.reservoirs.bin','.primary-emission.f32']:
                    scratch=Path(str(base)+suffix)
                    if scratch.exists():
                        removed.append(dict(path=str(scratch),bytes=scratch.stat().st_size))
                        scratch.unlink()
                row['removedFullBankScratch']=removed
''')
    (OUT/'worker.py').write_text(worker)
    original=b.read(PARENT/'configs.json');configs={}
    for arm in ARMS:
        kind,on=arm.split('-');c=copy.deepcopy(original[LEVEL+'/'+kind])
        c['scene']=str(OUT/'cornell_box.pyscene')
        lf=c['options']['lightFieldOptions'];lf['calibrationProfile']=str(OUT/'calibration.json')
        if kind=='disk':lf['randomDiskGeometry']='SingleView' if on=='on' else 'None'
        else:lf['epiGeometryGate']=on=='on'
        configs[LEVEL+'/'+arm]=c
    b.write(OUT/'configs.json',configs)
    m=b.read(PARENT/'manifest.json');ref=b.read(PARENT/f'references/{LEVEL}/metadata.json')
    assert b.sha(ref['path'])==ref['sha256']
    b.write(OUT/f'references/{LEVEL}/metadata.json',ref)
    b.write(OUT/'manifest.json',dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
        parent=str(PARENT),camera=m['camera'],settings=m['settings'],reference=ref,
        controllerSHA256=b.sha(__file__),workerSHA256=b.sha(OUT/'worker.py'),
        runtimeHashes=b.hashes(OUT/'runtime'),privateBuild=b.read(OUT/'private-build/result.json'),
        intervention='Same selected proposal stream; disk normal/depth gate ON/OFF. No refill, weighting or coverage changes within a pair.',
        quality='Eight paired seeds plus replay; existing off-cell/off-EPI/on-disk images reused after private-plugin and diagnostic parity validation.',
        timing='Three fresh rotated process medians per six arms, 24 warmup/16 fenced measured frames; no profiling or readback. No new matched PT.',
        diagnostics='One seed27182819,8192sampled targets,3rounds; geometry capture forced ON, gate bypassed only for OFF diagnostics. Full-bank scratch removed immediately.'))
    shutil.copy2(__file__,OUT/'controller.py')


def quality_folder(arm):
    return (PARENT/LEVEL/'quality'/OLD[arm]) if arm in OLD else OUT/LEVEL/'quality'/arm


def validate():
    if (OUT/'validation.json').exists():return
    result=[]
    for arm,old in OLD.items():
        f=b.launch('validation/'+arm,b.config(LEVEL,arm,seeds=[100000]))
        r=b.read(f/'samples.json')[0];prev=PARENT/'validation'/old
        pr=b.read(prev/'samples.json')[0]
        assert np.array_equal(b.rgb(f/r['image']).view('u4'),b.rgb(prev/pr['image']).view('u4')),arm
        result.append(dict(arm=arm,privatePluginImageBitwise=True))
    b.write(OUT/'validation.json',dict(passed=True,checks=result))


def quality():
    for arm in NEW:b.quality(LEVEL,arm)


def diagnostics():
    if (OUT/'diagnostic-parity.json').exists():return
    original=(OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang').read_text()
    marker='#if LF_SINGLEVIEW_GEOMETRY || LF_EPI_GEOMETRY_GATE'
    assert original.count(marker)==1
    checks=[]
    for arm in ARMS:
        apply=arm.endswith('-on')
        shader=original.replace(marker,marker if apply else '#if 0 // PRIVATE diagnostic: capture geometry without gating')
        target=OUT/'diagnostic-runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'
        target.write_text(shader)
        c=b.config(LEVEL,arm,seeds=[b.SEEDS[0]],diagnostic=True)
        lf=c['options']['lightFieldOptions']
        # Force initial-primary geometry capture and export independently of
        # the PRIVATE shader gate. These calls are untimed.
        if arm.startswith('disk'):lf['randomDiskGeometry']='SingleView'
        else:lf['epiGeometryGate']=True
        folder=b.launch('diagnostics/'+arm,c,runtime=OUT/'diagnostic-runtime')
        r=b.read(folder/'samples.json')[0];q=quality_folder(arm);qr=b.read(q/'samples.json')[0]
        assert np.array_equal(b.rgb(folder/r['image']).view('u4'),b.rgb(q/qr['image']).view('u4')),(arm,'diagnostic image changed')
        checks.append(dict(arm=arm,imageBitwise=True,applyGate=apply,shaderSHA256=b.sha(target)))
    b.write(OUT/'diagnostic-parity.json',dict(passed=True,checks=checks))


def timing():
    for i in range(3):
        order=ARMS[i:]+ARMS[:i]
        if i==1:order=order[::-1]
        for arm in order:b.timer(LEVEL,arm,'fresh',i)


def analyze():
    meta=b.read(OUT/f'references/{LEVEL}/metadata.json');ref=np.load(meta['path']).astype('f8')
    rows={}
    for arm in ARMS:
        errors=b.score_folder(quality_folder(arm),ref)
        times=[st.median(b.read(OUT/f'{LEVEL}/timing/fresh/{arm}-{i}/timing.json')['samplesMs']) for i in range(3)]
        t=st.median(times)
        rows[arm]=dict(frameMs=t,processMedians=times,errors=errors,
            mean={k:st.mean(e[k] for e in errors) for k in b.METRICS},
            timeSquareMean={k:t*st.mean(e[k] for e in errors)**2 for k in b.METRICS},
            timeMeanSquare={k:t*st.mean(e[k]**2 for e in errors) for k in b.METRICS})
    ids=np.random.default_rng(20261028).integers(0,8,(20000,8));comparisons={}
    pairs=[(k+'-on',k+'-off') for k in ('cells','epi','disk')]
    pairs += [(k+'-'+g,'disk-'+g) for g in ('off','on') for k in ('cells','epi')]
    for a,z in pairs:
        out={}
        for k in b.METRICS:
            av=np.array([e[k] for e in rows[a]['errors']]);zv=np.array([e[k] for e in rows[z]['errors']])
            out[k]=dict(errorRatio=float(av.mean()/zv.mean()),
                pairedSquaredError95=np.quantile((av[ids]**2).mean(1)/(zv[ids]**2).mean(1),[.025,.975]).tolist(),
                lowerErrorSeeds=int((av<zv).sum()))
        comparisons[a+'_vs_'+z]=out
    noise={k:meta['noise'][{'RMSE':'rmse_subpixel','relRMSE':'relrmse_subpixel','MAPE':'mape_subpixel'}[k]]/min(r['mean'][k] for r in rows.values()) for k in b.METRICS}
    b.write(OUT/'results.json',dict(rows=rows,comparisons=comparisons,reference=meta,referenceNoiseFraction=noise,referencePasses5Percent=max(noise.values())<=.05))
    lines=['# Diffuse Cornell: gate versus neighbor coverage','',
        b.read(OUT/'manifest.json')['settings'],'',
        'Normal/depth gate only: shading-normal dot >=0.5 and relative central-camera radial depth difference <10%. No refill. Eight paired quality seeds; three fresh timing processes per arm. Same matching 32768-SPP PT reference. No new PT matching campaign.','',
        '| Selector | Gate | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE)² |',
        '|---|---|---:|---:|---:|---:|---:|']
    for arm,r in rows.items():
        kind,g=arm.split('-');e=r['mean']
        lines.append(f"| {kind} | {g} | {r['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {r['timeSquareMean']['RMSE']:.6f} |")
    lines+=['','Errors score full-illumination physical subpixels independently. epsilon=.01 mean(reference). Time-error uses milliseconds and squared mean per-seed error; JSON also records mean squared per-seed error.','',
        '| Comparison (numerator / denominator) | RMSE change | relRMSE change | MAPE change |',
        '|---|---:|---:|---:|']
    for name,c in comparisons.items():
        lines.append('| '+name+' | '+' | '.join(f"{100*(c[k]['errorRatio']-1):+.3f}%" for k in b.METRICS)+' |')
    lines+=['','Reference noise/error fractions: '+str(noise)+'. Paired seed bootstrap intervals are in results.json; they exclude timing/reference uncertainty.',
        '', 'The private plugin changes only the option validation predicate to allow EPIDirect to use the already implemented EPI post-selection gate. Production code/runtime unchanged. Diagnostic shader changes capture guide geometry independently of applying the gate; all six diagnostic images must reproduce their quality capture bitwise.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    prepare();validate();quality();diagnostics();timing();analyze()
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    m=b.read(OUT/'manifest.json');m.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat());b.write(OUT/'manifest.json',m)
    b.status('Complete: diffuse gate coverage render investigation')


if __name__=='__main__':
    try:main()
    except Exception:b.status('FAILED',traceback=traceback.format_exc());raise
