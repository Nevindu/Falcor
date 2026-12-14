"""Untimed, private-runtime component exports after ON/OFF benchmark timing.

OFF is decomposed at the final gather's weighted sum, before its last random
selection. The physical-channel target makes this sum equal to final radiance
up to rounding. This avoids artificial component anticorrelation from labelling
the entire final value by its randomly selected path type.
"""
import argparse
import copy
import difflib
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from single_view_equal_time import read,write,sha,rgb,subset,IGNORE
from diagnose_lf_gaussian_primary import diagnostic_trace,primary_resolve,replace_one

R=Path(__file__).resolve().parents[2]
P=R/'build/lf-gaussian-emission-policy/20261014'
H=R/'build/lf-gaussian-primary-diagnosis/20261014'
O=P/'components'
TRACE='shaders/RenderPasses/PathTracer/PathTracer.slang'
RESOLVE='shaders/RenderPasses/PathTracer/ResolveLightField.cs.slang'
REUSE='shaders/ReSTIRPathTracing/LFReuse.cs.slang'


def progress(message):
    print(message,flush=True)
    write(O/'progress.json',dict(message=message,updated=time.time()))


def diagnostic_reuse(s):
    # Only the final round writes diagnostic M, after all transport/selection.
    # Temporal/repurposing OFF and exactly two rounds are mandatory. Final M is
    # otherwise unused by resolve; all earlier confidence values are untouched.
    s=replace_one(s,'    if (count == 0) { gOutput[id] = central; return; }',
'''    if (count == 0)
    {
#if !LF_SEPARATE_PRIMARY_EMISSION
        if (gRound == 1u) central.M = central.pathFlags.isVeryDirectLight() ? lfTarget(central.integrand, channel) * central.weight : 0.f;
#endif
        gOutput[id] = central; return;
    }
    float diagnosticPrimaryWeight = 0.f;''')
    # Gaussian benchmark disables deferred-gather specialization.
    s=replace_one(s,'        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);',
'''        float diagnosticBefore = result.weight;
        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);
#if !LF_SEPARATE_PRIMARY_EMISSION
        if (gRound == 1u && source.pathFlags.isVeryDirectLight())
            diagnosticPrimaryWeight += result.weight - diagnosticBefore;
#endif''')
    s=replace_one(s,'    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);',
'''    float diagnosticBefore = result.weight;
    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);
#if !LF_SEPARATE_PRIMARY_EMISSION
    if (gRound == 1u && central.pathFlags.isVeryDirectLight())
        diagnosticPrimaryWeight += result.weight - diagnosticBefore;
#endif''')
    s=replace_one(s,'    result.weight /= float(count + 1);',
'''    float diagnosticTotalWeight = result.weight;
    result.weight /= float(count + 1);''')
    s=replace_one(s,'    result.M = min(confidence, float(gHistoryCap));',
'''    result.M = min(confidence, float(gHistoryCap));
#if !LF_SEPARATE_PRIMARY_EMISSION
    if (gRound == 1u)
    {
        float fraction = diagnosticTotalWeight > 0.f ? diagnosticPrimaryWeight / diagnosticTotalWeight : 0.f;
        result.M = (lfTarget(result.integrand, channel) * result.weight) * fraction;
    }
#endif''')
    return s


def component_resolve(s):
    s=primary_resolve(s)
    return replace_one(s,'    return r.integrand * r.weight;',
                        '    return float3(r.M); // Untimed final weighted-primary contribution.')


def prepare():
    parent=read(P/'manifest.json')
    assert parent['status'] in ['benchmark-complete','complete']
    if (O/'manifest.json').exists():
        assert read(O/'manifest.json')['controllerSHA256']==sha(Path(__file__))
        return
    assert shutil.disk_usage(P).free>6*2**30
    O.mkdir(parents=True,exist_ok=True)
    source=Path(parent['runtime'])
    for rel,h in parent['runtimeHashes'].items():assert sha(source/rel)==h,rel
    shutil.copytree(source,O/'runtime',ignore=IGNORE)
    for f in [P/'worker.py',Path(__file__),Path(__file__).with_name('diagnose_lf_gaussian_primary.py')]:
        shutil.copy2(f,O/f.name)
    patch=[]
    for rel,transform in [(TRACE,diagnostic_trace),(RESOLVE,component_resolve),(REUSE,diagnostic_reuse)]:
        f=O/'runtime'/rel; old=f.read_text();new=transform(old)
        (O/('original-'+Path(rel).name)).write_bytes(f.read_bytes())
        (O/('diagnostic-'+Path(rel).name)).write_text(new,encoding='utf-8')
        patch.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=rel,tofile='diagnostic/'+rel))
    (O/'diagnostic-only.patch').write_text(''.join(patch),encoding='utf-8')
    write(O/'manifest.json',dict(status='prepared',controllerSHA256=sha(Path(__file__)),
        helperSHA256=sha(Path(__file__).with_name('diagnose_lf_gaussian_primary.py')),
        workerSHA256=sha(O/'worker.py'),sourceRuntime=str(source),runtimeHashes=parent['runtimeHashes'],
        referenceMetadata=read(H/'reference.json'),
        definition='ON retained primary. OFF final weighted-primary fraction times physical output, computed before final selection, stored in otherwise-unused final M after round 2. PT primary-only accumulation. Full images must replay bitwise. Remaining=full-primary, including roundoff. No timing claims from diagnostic runs.'))


def launch(label,c,mode):
    if c['options']['useReSTIRPT']:
        lf=c['options']['lightFieldOptions'];rs=c['options']['reSTIRPathTracingOptions']
        assert lf['rounds']==2 and lf['filter']=='Gaussian' and lf['representation']=='DirectInterlaced'
        assert not lf['repurposing'] and not rs['useTemporalResampling']
        assert lf['reuseSchedule']=='Direct' and rs['sampleDI']
    f=O/label
    if not (f/'completion.json').exists():
        assert not f.exists(),f
        assert shutil.disk_usage(O).free>4*2**30
        busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
        assert not busy.stdout.strip(),'Renderer already active'
        for rel in [TRACE,REUSE,RESOLVE]:
            prefix='original-' if mode=='full' and rel==RESOLVE else 'diagnostic-'
            shutil.copy2(O/(prefix+Path(rel).name),O/'runtime'/rel)
        f.mkdir(parents=True);write(f/'settings.json',c)
        write(f/'diagnostic.json',dict(mode=mode,shaderHashes={rel:sha(O/'runtime'/rel) for rel in [TRACE,REUSE,RESOLVE]}))
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(f),LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
        progress('Running '+label)
        with (f/'process.log').open('w') as log:
            p=subprocess.run([str(O/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(O/'worker.py')],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        assert p.returncode==0 and (f/'completion.json').exists(),f
    assert read(f/'settings.json')==c
    assert read(f/'diagnostic.json')['mode']==mode
    subset(read(f/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    assert read(f/'configuration.json')['camera']==read(P/'quality/on/configuration.json')['camera']
    assert read(f/'device.json')==read(P/'quality/on/device.json')
    assert '(Error)' not in (f/'process.log').read_text(errors='replace'),f
    return f


def parity(f,old):
    x,z=read(f/'samples.json'),read(old/'samples.json')
    assert len(x)==len(z)
    for a,b in zip(x,z):
        assert a['seed']==b['seed']
        assert np.array_equal(rgb(f/a['image']).view('u4'),rgb(old/b['image']).view('u4')),(f,a['seed'])
    write(f/'parity.json',dict(bitwiseEqual=True,images=len(x),comparison=str(old)))


def run():
    prepare();names=list(read(P/'results.json')['results'])
    c=copy.deepcopy(read(P/'quality/off/settings.json'))
    c.update(dimensions=[144,256],seeds=[100000,204729],scene=str(R/'build/primary-emission-shift-radius/20261013/emitter-only.pyscene'))
    full=launch('validation/emitter-full',c,'full')
    primary=launch('validation/emitter-primary',c,'primary')
    checks=[]
    for a,b in zip(read(full/'samples.json'),read(primary/'samples.json')):
        x,z=rgb(full/a['image']),rgb(primary/b['image'])
        diff=float(abs(x-z).max())
        assert np.allclose(x,z,rtol=2e-7,atol=2e-5),diff
        checks.append(dict(seed=a['seed'],maxAbs=diff))
    write(O/'export-validation.json',dict(passed=True,checks=checks,definition='Planar emitter has no reflected illumination; weighted-primary output must equal full output.'))
    for name in names:
        c=read(P/'quality'/name/'settings.json')
        f=launch('full/'+name,c,'full');parity(f,P/'quality'/name)
        f=launch('primary/'+name,c,'primary');rows=read(f/'samples.json')
        assert np.array_equal(rgb(f/rows[0]['image']).view('u4'),rgb(f/rows[-1]['image']).view('u4'))
        old=H/'primary'/('epi' if name=='on' else name)
        if name!='off' and old.exists():parity(f,old)
    for rel in [TRACE,REUSE,RESOLVE]:shutil.copy2(O/('original-'+Path(rel).name),O/'runtime'/rel)
    m=read(O/'manifest.json')
    for rel,h in m['runtimeHashes'].items():
        assert sha(O/'runtime'/rel)==h and sha(Path(m['sourceRuntime'])/rel)==h,rel
    m.update(status='captures-complete',sourceRuntimeUnchanged=True,privateRuntimeRestored=True,arms=names)
    write(O/'manifest.json',m)
    progress('Emission policy component captures complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:run()
