"""Create glossy Cornell variant and qualitative4096-spp quilt PT reference."""
import argparse,copy,shutil,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
import benchmark_quilt_view_ablation as base
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE

ROOT=base.ROOT
PRIOR=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled'
OUT=ROOT/'build/lf-quilt-glossy/20261029-r020-reference'
SCENE=ROOT/'data/light_field/cornell_box_glossy_r020.pyscene'

def replace_once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert not OUT.exists() and not SCENE.exists();OUT.mkdir(parents=True)
    old=read(PRIOR/'manifest.json')['runtimeHashes']['runtime'];assert runtime_hashes(PRIOR/'runtime')==old
    shutil.copytree(PRIOR/'runtime',OUT/'runtime',ignore=IGNORE)
    stock=ROOT/'Source/Falcor/Rendering/Materials'
    instance=(stock/'StandardMaterialInstance.slang').read_text(encoding='utf-8')
    instance=replace_once(instance,'__init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission)',
        '__init(const ShadingFrame sf, const StandardBSDFData data, const float3 emission, const bool emissionOnly)')
    instance=replace_once(instance,'        this.emission = emission;','        this.emission = emission;\n        // Private light sentinel preserves the128-byte material interface.\n        this.data.roughness = emissionOnly ? -1.f : data.roughness;')
    guards={
        'float3 eval<S : ISampleGenerator>(const ShadingData sd, const float3 wo, inout S sg)':'if (emissionOnly) return float3(0.f);',
        'float3 evalAD<S : ISampleGenerator>(const DiffMaterialData diffData, const ShadingData sd, const float3 wo, inout S sg)':'if (emissionOnly) return float3(0.f);',
        'bool sample<S : ISampleGenerator>(const ShadingData sd, inout S sg, out BSDFSample result, bool useImportanceSampling = true)':'if (emissionOnly) { result = {}; return false; }',
        'float evalPdf(const ShadingData sd, const float3 wo, bool useImportanceSampling = true)':'if (emissionOnly) return 0.f;',
        'float2 getReflectionMotionVectorProbabilities(const ShadingData sd)':'if (emissionOnly) return float2(0.f);'}
    for signature,guard in guards.items():
        a='    '+signature+'\n    {\n';instance=replace_once(instance,a,a+'        '+guard.replace('emissionOnly','data.roughness < 0.f')+'\n')
    instance=replace_once(instance,'        p.emission = emission;','        p.emission = emission;\n        if (data.roughness < 0.f) return p;')
    instance=replace_once(instance,'uint getLobeTypes(const ShadingData sd) { return StandardBSDF::getLobeTypes(data); }',
        'uint getLobeTypes(const ShadingData sd) { return data.roughness < 0.f ? 0u : StandardBSDF::getLobeTypes(data); }')
    material=(stock/'StandardMaterial.slang').read_text(encoding='utf-8')
    call='StandardMaterialInstance(sf, d, emission)';assert material.count(call)==2
    material=material.replace(call,'StandardMaterialInstance(sf, d, emission, any(data.emissive > 0.f) && data.emissiveFactor > 0.f)')
    for name,s in [('StandardMaterialInstance.slang',instance),('StandardMaterial.slang',material)]:
        (OUT/'runtime/shaders/Rendering/Materials'/name).write_text(s,encoding='utf-8')
    hashes=runtime_hashes(OUT/'runtime');changed=[k for k in hashes if hashes[k]!=old.get(k)]
    assert set(changed)=={str(Path('shaders/Rendering/Materials')/n) for n in ['StandardMaterial.slang','StandardMaterialInstance.slang']}
    scene=(PRIOR/'cornell_box.pyscene').read_text(encoding='utf-8')
    scene=scene.replace('# Requires the verified emission-only StandardMaterial shader override.','# Glossy dielectric Cornell: roughness0.20, metallic0, IOR1.5.\n# Use render_quilt_glossy_reference.py for the isolated emission-only light override.')
    scene=replace_once(scene,"assert os.environ.get('LF_VERIFIED_EMISSION_ONLY') == '1', 'Use the strict Lambertian benchmark launcher; stock StandardMaterial is reflective.'",
        "assert os.environ.get('LF_GLOSSY_EMISSION_ONLY_LIGHT') == '1', 'Use the glossy Cornell launcher to preserve the emission-only light.'")
    assert scene.count('PBRTDiffuseMaterial(')==7;scene=scene.replace('PBRTDiffuseMaterial(','StandardMaterial(')
    for name in ['floor','backWall','ceiling','leftWall','rightWall','largeBox','smallBox']:
        line=next(x for x in scene.splitlines() if x.startswith(name+'.baseColor'))
        scene=replace_once(scene,line,line+f'\n{name}.roughness = 0.20\n{name}.metallic = 0.0\n{name}.indexOfRefraction = 1.5')
    assert scene.split('# Create geometry')[1]==(PRIOR/'cornell_box.pyscene').read_text().split('# Create geometry')[1]
    SCENE.write_text(scene,encoding='utf-8');(OUT/'cornell_box.pyscene').write_text(scene,encoding='utf-8')
    shutil.copy2(PRIOR/'calibration.json',OUT/'calibration.json');shutil.copy2(PRIOR/'native-device-camera.json',OUT/'native-device-camera.json')
    worker=(PRIOR/'worker.py').read_text(encoding='utf-8')
    worker=replace_once(worker,"os.environ['LF_VERIFIED_EMISSION_ONLY'] = '1'","os.environ['LF_GLOSSY_EMISSION_ONLY_LIGHT'] = '1'")
    worker=replace_once(worker,"    assert ('Standard' if name=='Light' else 'PBRTDiffuse') in kind","    assert 'Standard' in kind\n    if name!='Light':\n        assert abs(material.roughness-.20)<.0001 and material.metallic==0 and material.indexOfRefraction==1.5")
    worker=replace_once(worker,"assert sum('Standard' in x['type'] for x in material_audit)==1\nassert sum('PBRTDiffuse' in x['type'] for x in material_audit)>=3",
        "assert len(material_audit)==4 # Falcor merges the five identical neutral materials.\nfor row in material_audit:\n    mat=m.scene.get_material(row['name'])\n    row.update(roughness=mat.roughness,metallic=mat.metallic,indexOfRefraction=mat.indexOfRefraction)")
    # Scene.get_material is indexed in this binding; retain material values during enumeration.
    worker=worker.replace("for row in material_audit:\n    mat=m.scene.get_material(row['name'])\n    row.update(roughness=mat.roughness,metallic=mat.metallic,indexOfRefraction=mat.indexOfRefraction)",
        "for index,row in enumerate(material_audit):\n    mat=m.scene.get_material(index)\n    row.update(roughness=mat.roughness,metallic=mat.metallic,indexOfRefraction=mat.indexOfRefraction)")
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    plan=dict(scene=str(SCENE),surfaceModel='Falcor StandardMaterial: GGX specular plus Disney diffuse; not purely Lambertian',
        roughness=.20,metallic=0,ior=1.5,light='Same emission-only light [85,60,20], front emission and zero scattering on both sides',
        dimensions=[4092,4092],views=66,spacingMeters=.018409167,spp=4096,bounces=6,RR=True,NEE=True,MIS=True,
        reuse=False,temporal=False,denoising=False,accumulation='64 independent64-spp frames, double precision',
        purpose='Qualitative high-sample reference preview; not yet a noise-qualified benchmark ground truth',
        runtime='Copied frozen Falcor9 runtime. Restore stock StandardMaterial scattering for non-emissive surfaces; explicit emission-only flag for emissive materials. Only two private shaders changed; production and diffuse runtime unchanged.')
    write(OUT/'plan.json',plan)
    m=dict(runtimeHashes=hashes,parentRuntimeHashes=old,changedShaders=changed,stockShaderHashes={n:sha(stock/n) for n in ['StandardMaterial.slang','StandardMaterialInstance.slang']},
        inputs={n:sha(OUT/n) for n in ['cornell_box.pyscene','calibration.json','worker.py','plan.json']},sceneSHA256=sha(SCENE))
    write(OUT/'manifest.json',m);return m

class Experiment:
    def __init__(self):self.out=OUT;self.manifest=prepare()
    def check_runtime(self):
        assert runtime_hashes(OUT/'runtime')==self.manifest['runtimeHashes']
        for n,h in self.manifest['inputs'].items():assert sha(OUT/n)==h
        assert sha(SCENE)==self.manifest['sceneSHA256']
    def progress(self,msg):print(msg,flush=True);write(OUT/'progress.json',dict(message=msg,timeUTC=datetime.now(timezone.utc).isoformat()))
    def cfg(self,phase):
        c=copy.deepcopy(read(PRIOR.parent/'sss-decoupled-matched-pt/quality/PT-29/settings.json'))
        for k in ['compactQuality','analysisPython','analyzer']:c.pop(k,None)
        c.update(arm='glossy-PT',phase=phase,scene=str(OUT/'cornell_box.pyscene'),seeds=[310000007+15485863*i for i in range(64)] if phase=='reference' else [310000007])
        c['options'].update(samplesPerPixel=64,useReSTIRPT=False)
        c['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
        return c
    def launch(self,label,cfg):base.DEPLOY=OUT/'runtime';return base.Campaign.launch(self,label,cfg)

def preview(folder,record):
    path=folder/record['image'];im=rgb(path,[4092,4092]);assert np.isfinite(im).all() and im.min()>=0
    def display(x):return np.rint(255*(np.maximum(x,0)/(1+np.maximum(x,0)))**(1/2.2)).astype('u1')
    out=OUT/'analysis';out.mkdir(exist_ok=True);Image.fromarray(display(im)).save(out/'quilt.png')
    x=32%11*372;y=(5-32//11)*682;Image.fromarray(display(im[y:y+682,x:x+372])).save(out/'view32.png')
    m=read(OUT/'plan.json');m.update(referenceHDR=str(path),referenceSHA256=sha(path),render=record)
    write(out/'summary.json',m)
    (out/'report.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><title>Glossy Cornell PT reference</title><style>body{font:17px/1.6 system-ui;max-width:1200px;margin:32px auto;padding:20px;background:#f7f9fb;color:#203244}img{max-width:100%;height:auto}a{color:#165d99}</style><h1>Glossy Cornell: PT reference preview</h1><p>4096 spp ·4092×4092 quilt ·66 views ·18.409167mm/view ·6 surface bounces ·NEE/MIS/Russian roulette ·double-precision accumulation ·no reuse or denoising.</p><p>All seven non-light surfaces use Falcor StandardMaterial, roughness0.20, metallic0, IOR1.5. Cornell colors, geometry, camera and emission-only light are preserved. This is a qualitative high-sample preview, not yet a noise-qualified benchmark reference.</p><h2>View32</h2><img src="view32.png" alt="Glossy Cornell view32"><h2>Full quilt</h2><a href="quilt.png"><img src="quilt.png" alt="66-view glossy Cornell quilt"></a><p>Display: Reinhard x/(1+x), gamma1/2.2. <a href="../reference/reference.Accumulate.output.0.exr">Linear HDR EXR</a> ·<a href="../cornell_box.pyscene">Scene</a> ·<a href="summary.json">Settings and provenance</a></p><p>The scene uses the included isolated runtime to keep the light emission-only on both faces. <a href="../render_quilt_glossy_reference.py">Reproducible launcher</a> ·<a href="../reference/material-audit.json">Verified material parameters</a>.</p></html>''',encoding='utf-8')
    return out/'report.html'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','smoke','run'],default='run');args=p.parse_args();e=Experiment()
    if args.phase!='prepare':
        e.launch('smoke',e.cfg('quality'))
        if args.phase=='run':
            f=e.launch('reference',e.cfg('reference'));record=read(f/'reference.json');assert record['spp']==4096
            report=preview(f,record);e.check_runtime();assert runtime_hashes(PRIOR/'runtime')==e.manifest['parentRuntimeHashes']
            shutil.copy2(Path(__file__),OUT/Path(__file__).name)
            write(OUT/'completion.json',dict(complete=True,report=str(report)));e.progress('Glossy Cornell4096-spp PT reference complete')
