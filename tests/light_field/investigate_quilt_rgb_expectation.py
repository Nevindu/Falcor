"""Terminal-only RGB expectation control for the wide quilt experiment.

Private runtime only; never feed these synthetic terminal records into reuse.
Preserves initial paths, donor selection, shifts, pairwise MIS and scalar RIS.
"""
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_18mm import WideQuiltCampaign, OUT as BASE
from single_view_equal_time import read, write, rgb, sha

OUT = b.ROOT/'build/lf-quilt-wide-investigation/rgb-expectation'
CONTROLS = OUT.parent/'controls'
RUNTIME = CONTROLS/'runtime'
SHADER = RUNTIME/'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
ORIGINAL = b.DEPLOY/'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
REPLACEMENTS = [
    ('    float centralMIS = 1.f, confidence = central.M;',
     '    float centralMIS = 1.f, confidence = central.M;\n    float3 conditionalRGB = float3(0.f);'),
    ('        shifted.weight = source.weight;', '''        shifted.weight = source.weight;
        float rbHat = lfTarget(shifted.integrand, channel);
        float rbWeight = rbHat * J * source.weight * (correction * mis);
        rbWeight = (isnan(rbWeight) || isinf(rbWeight)) ? 0.f : rbWeight;
        if (rbHat > 0.f && rbWeight > 0.f)
            conditionalRGB += (shifted.integrand / rbHat) * rbWeight;'''),
    ('    float w = lfTarget(central.integrand, channel) * 1.f * central.weight * centralMIS;',
     '    float w = lfTarget(central.integrand, channel) * 1.f * central.weight * centralMIS;'),
    ('        confidence += source.M; // Confidence never divides the estimator.\n    }',
     '''        confidence += source.M; // Confidence never divides the estimator.
    }
    float rbCentralHat = lfTarget(central.integrand, channel);
    float rbCentralWeight = rbCentralHat * 1.f * central.weight * centralMIS;
    rbCentralWeight = (isnan(rbCentralWeight) || isinf(rbCentralWeight)) ? 0.f : rbCentralWeight;
    if (rbCentralHat > 0.f && rbCentralWeight > 0.f)
        conditionalRGB += (central.integrand / rbCentralHat) * rbCentralWeight;'''),
    ('    result.M = min(confidence, float(gHistoryCap));',
     '''    result.M = min(confidence, float(gHistoryCap));
    // Diagnostic terminal RGB estimate only. Payload is no longer a path.
    result.integrand = conditionalRGB / float(count + 1);
    result.weight = 1.f;''')]


def main():
    assert read(CONTROLS/'completion.json')['complete'], 'First selector controls must finish'
    assert read(CONTROLS/'restoration.json')['isolatedShaderRestored']
    parent = WideQuiltCampaign()
    original = ORIGINAL.read_text()
    patched = original
    for before, after in REPLACEMENTS:
        assert patched.count(before) == 1, before
        patched = patched.replace(before, after)
    if not (OUT/'manifest.json').exists():
        assert not OUT.exists()
        OUT.mkdir()
        for name in ('calibration.json','cornell_box.pyscene','native-device-camera.json','worker.py'):
            shutil.copy2(BASE/name, OUT/name)
        shutil.copy2(Path(__file__), OUT/'controller.py')
        (OUT/'LFReuse-terminal-expectation.cs.slang').write_text(patched)
        write(OUT/'manifest.json',dict(parent=str(BASE), rendererHashes=parent.manifest['rendererHashes'],
            controllerHash=sha(Path(__file__)), originalShaderHash=sha(ORIGINAL),
            patchedShaderHash=sha(OUT/'LFReuse-terminal-expectation.cs.slang'),seeds=b.SEEDS,
            arms=['quilt1','quilt66'], purpose='Conditional expectation of final RGB reservoir selection only',
            restrictions='One round, temporal OFF, repurposing OFF; synthetic terminal output is not reusable.'))
    manifest=read(OUT/'manifest.json')
    assert sha(Path(__file__)) == manifest['controllerHash']
    shared_deploy=b.DEPLOY

    class Terminal(b.Campaign):
        def __init__(self):
            self.out=OUT
            self.manifest=manifest

        def check_runtime(self):
            active=b.DEPLOY
            try:
                b.DEPLOY=shared_deploy
                parent.check_runtime()
            finally:
                b.DEPLOY=active
            assert SHADER.read_text()==patched
            assert sha(RUNTIME/'shaders/ReSTIRPathTracing/LFQuiltDisk.slang') == sha(shared_deploy/'shaders/ReSTIRPathTracing/LFQuiltDisk.slang')

        def cfg(self, arm, phase, seeds, small=False):
            cfg=parent.cfg(arm,phase,seeds=seeds,small=small)
            cfg['scene']=str(OUT/'cornell_box.pyscene')
            cfg['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
            lf=cfg['options']['lightFieldOptions']
            assert lf['rounds']==1 and not lf['repurposing'] and lf['separatePrimaryEmission']
            assert not cfg['options']['reSTIRPathTracingOptions']['useTemporalResampling']
            return cfg

    campaign=Terminal()
    b.DEPLOY=RUNTIME
    metrics={}
    validations={}
    try:
        SHADER.write_text(patched)
        reference=rgb(BASE/'reference.exr').astype('f8')
        epsilon=read(BASE/'reference.json')['epsilon']
        coefficients=np.array([.299,.587,.114])
        for arm in ('quilt1','quilt66'):
            validation=campaign.launch('validation/'+arm,campaign.cfg(arm,'validation',[713,714,715],True))
            for row in read(validation/'samples.json'):
                assert all(row['statistics'][k]==0 for k in b.FAILURES),row
            validations[arm]=read(validation/'samples.json')
            folder=campaign.launch('quality/'+arm,campaign.cfg(arm,'quality',b.SEEDS))
            baseline=BASE/'quality'/arm
            before=read(baseline/'samples.json')
            rows=[]
            for i,row in enumerate(read(folder/'samples.json')):
                result=rgb(folder/row['image']).astype('f8')
                original_rgb=rgb(baseline/before[i]['image']).astype('f8')
                y=result@coefficients
                original_y=original_rgb@coefficients
                delta=y-original_y
                mismatches=int((abs(delta) > 1e-5+1e-5*abs(original_y)).sum())
                assert mismatches==0,(arm,i,mismatches)
                error=result-reference
                rows.append(dict(seed=row['seed'],image=str(folder/row['image']),
                    **b.score_error(error,reference,epsilon),mse=float(np.mean(error*error)),
                    targetYMSE=float(np.mean((y-reference@coefficients)**2)),
                    yDifference=dict(maxAbs=float(abs(delta).max()),rms=float(np.sqrt(np.mean(delta*delta))),
                        mismatchPixels=mismatches),
                    finalSelectionDifferenceMSE=float(np.mean((result-original_rgb)**2))))
            metrics[arm]=rows
            write(OUT/'metrics.json',metrics)
            print(arm,{k:float(np.mean([r[k] for r in rows])) for k in ('mse','targetYMSE','finalSelectionDifferenceMSE')},flush=True)
        write(OUT/'validation.json',validations)
    finally:
        SHADER.write_text(original)
        b.DEPLOY=shared_deploy
        parent.check_runtime()
        write(OUT/'restoration.json',dict(sharedRendererUnchanged=True,isolatedShaderRestored=SHADER.read_text()==original))
    write(OUT/'completion.json',dict(complete=True))


if __name__=='__main__':
    main()
