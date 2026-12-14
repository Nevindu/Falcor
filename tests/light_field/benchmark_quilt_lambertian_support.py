"""Five-arm strict Lambertian quilt benchmark. Production runtime is untouched."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE
from epi_transport_probe import instrument, read_rich, NATIVE_REQUESTED_SAMPLES

ROOT=b.ROOT
PARENT=ROOT/'build/lf-quilt-inbounds-benchmark/20261028'
OUT=ROOT/'build/lf-quilt-lambertian-support/20261028'
ARMS=['spatial_r10','epi_6','epi_12','epi_32','epi_65']
SUPPORT={'spatial_r10':1,'epi_6':7,'epi_12':13,'epi_32':33,'epi_65':66}


def replace_body(source, signature, body):
    assert source.count(signature)==1,signature
    start=source.index('{',source.index(signature)); depth=1; end=start+1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    return source[:start]+'{\n'+body+'\n    }'+source[end:]


def emission_only_shader(source):
    # The only StandardMaterial in the audited scene is the light. Make its
    # entire instance non-scattering on both front and back faces. Keep the
    # original material's emission evaluation/visibility and light sampling.
    bodies={
        'float3 eval<S : ISampleGenerator>':'        return float3(0.f);',
        'float3 evalAD<S : ISampleGenerator>':'        return float3(0.f);',
        'bool sample<S : ISampleGenerator>':'        result = {};\n        return false;',
        'float evalPdf(const ShadingData':'        return 0.f;',
        'BSDFProperties getProperties':'        BSDFProperties p = {};\n        p.guideNormal = sf.N;\n        p.emission = emission;\n        return p;',
        'float2 getReflectionMotionVectorProbabilities':'        return float2(0.f);',
        'uint getLobeTypes':'        return 0u;',
        'bool sampleReference<S : ISampleGenerator>':'        wo = {}; pdf = 0.f; weight = {}; lobeType = 0u;\n        return false;',
        'float evalPdfReference':'        return 0.f;',
    }
    for signature,body in bodies.items():source=replace_body(source,signature,body)
    return '// PRIVATE STRICT LAMBERTIAN BENCHMARK: StandardMaterial is emission-only.\n'+source


def prepare():
    if (OUT/'manifest.json').exists():
        m=read(OUT/'manifest.json');assert m['controllerSHA256']==sha(Path(__file__))
        return m
    assert shutil.disk_usage(ROOT).free>12*2**30
    OUT.mkdir(parents=True,exist_ok=False)
    production=runtime_hashes(ROOT/'build/windows-ninja-msvc/bin/Release')
    shutil.copytree(PARENT/'runtime',OUT/'runtime',ignore=IGNORE)
    material=OUT/'runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang'
    material.write_text(emission_only_shader(material.read_text()),encoding='utf-8')
    selector=OUT/'runtime/shaders/ReSTIRPathTracing/LFQuiltDisk.slang'
    source=selector.read_text();marker='            if (window.y == 0u) return;'
    assert source.count(marker)==1
    source=source.replace(marker,marker+'''
            // PRIVATE SUPPORT ABLATION: total window includes own view.
            uint width = min(window.y, viewCount == 0u ? lf.params.viewCount : viewCount);
            uint desired = own > width / 2u ? own - width / 2u : 0u;
            window.x = clamp(desired, window.x, window.x + window.y - width);
            window.y = width;''')
    selector.write_text(source,encoding='utf-8')
    shutil.copytree(OUT/'runtime',OUT/'probe-runtime',ignore=IGNORE)
    probe=OUT/'probe-runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'
    probe.write_text(instrument(probe.read_text()),encoding='utf-8')
    scene=(PARENT/'cornell_box.pyscene').read_text()
    for name in ['Floor','Back Wall','Ceiling','Left Wall','Right Wall','Large Box','Small Box']:
        old=f"StandardMaterial('{name}')";assert scene.count(old)==1
        scene=scene.replace(old,f"PBRTDiffuseMaterial('{name}')")
    scene='\n'.join(line for line in scene.splitlines() if '.roughness = 0.5' not in line)+'\n'
    scene=scene.replace("light = StandardMaterial('Light')", "light = StandardMaterial('Light')\nlight.baseColor = float4(0, 0, 0, 1)\nlight.roughness = 1.0")
    guard="\n# Requires the verified emission-only StandardMaterial shader override.\nimport os\nassert os.environ.get('LF_VERIFIED_EMISSION_ONLY') == '1', 'Use the strict Lambertian benchmark launcher; stock StandardMaterial is reflective.'\n"
    scene=scene.replace('# Create materials',guard+'\n# Create materials')
    (OUT/'cornell_box.pyscene').write_text(scene,encoding='utf-8')
    canonical=ROOT/'data/light_field/cornell_box_lambertian.pyscene'
    assert not canonical.exists()
    canonical.write_text(scene,encoding='utf-8')
    shutil.copy2(PARENT/'calibration.json',OUT/'calibration.json')
    worker=(PARENT/'worker.py').read_text()
    worker=worker.replace("m.loadScene(cfg['scene'])",'''os.environ['LF_VERIFIED_EMISSION_ONLY'] = '1'
m.loadScene(cfg['scene'])
material_audit=[]
for material_index in range(m.scene.stats['materialCount']):
    material=m.scene.get_material(material_index)
    name=material.name
    kind=str(material.type)
    assert ('Standard' if name=='Light' else 'PBRTDiffuse') in kind
    material_audit.append(dict(name=name,type=kind,baseColor=[material.baseColor.x,material.baseColor.y,material.baseColor.z],emissive=material.emissive))
    assert material.emissive == (name=='Light')
    if name=='Light':
        assert [material.emissiveColor.x,material.emissiveColor.y,material.emissiveColor.z]==[17,12,4]
        assert material.emissiveFactor==5
assert sum('Standard' in x['type'] for x in material_audit)==1
assert sum('PBRTDiffuse' in x['type'] for x in material_audit)>=3
save('material-audit.json',material_audit)''')
    worker=worker.replace("if cfg['phase'] != 'diagnostics' or cfg.get('captureHDR', False):", "if cfg['phase'] != 'diagnostics' or (cfg.get('captureHDR', False) and i == 0):")
    (OUT/'worker.py').write_text(worker,encoding='utf-8')
    shutil.copy2(ROOT/'docs/light_field/QUILT_LAMBERTIAN_SUPPORT_PLAN.json',OUT/'plan.json')
    shutil.copy2(Path(__file__),OUT/'controller.py')
    m=dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),controllerSHA256=sha(Path(__file__)),
        productionRuntimeHashes=production,parent=str(PARENT),arms=ARMS,seeds=b.SEEDS,
        runtimeHashes={name:runtime_hashes(OUT/name) for name in ['runtime','probe-runtime']},
        inputs={name:sha(OUT/name) for name in ['cornell_box.pyscene','calibration.json','worker.py','plan.json']},
        sceneSemantics='Seven PBRT Lambertian reflectors; StandardMaterial light has zero BSDF, zero PDF, no lobes and no BSDF samples; original emitted radiance [85,60,20].',
        modifications=['StandardMaterialInstance: emission-only benchmark light','LFQuiltDisk: clamp pure-EPI support to configured total viewCount','Probe runtime only: read-only gather diagnostics'])
    original=runtime_hashes(PARENT/'runtime')
    changed=[k for k,v in m['runtimeHashes']['runtime'].items() if original.get(k)!=v]
    assert set(changed)=={str(Path('shaders/Rendering/Materials/StandardMaterialInstance.slang')),str(Path('shaders/ReSTIRPathTracing/LFQuiltDisk.slang'))},changed
    write(OUT/'manifest.json',m)
    return m


class Experiment(b.Campaign):
    def __init__(self,m):self.out=OUT;self.manifest=m;self.runtime='runtime'
    def check_runtime(self):
        assert runtime_hashes(OUT/self.runtime)==self.manifest['runtimeHashes'][self.runtime]
        for name,digest in self.manifest['inputs'].items():assert sha(OUT/name)==digest
    def launch(self,label,cfg):
        self.runtime='probe-runtime' if cfg.get('richProbe') else 'runtime'
        b.DEPLOY=OUT/self.runtime
        return super().launch(label,cfg)
    def cfg(self,arm,phase,spp=1,seeds=None,small=False):
        c=super().cfg('pt' if arm=='pt' else 'quilt1' if arm=='spatial_r10' else 'quilt66',phase,spp,seeds,small)
        c['arm']=arm
        c['options']['lightFieldOptions'].update(separatePrimaryEmission=True,quiltViewCount=SUPPORT.get(arm,0),
            quiltPureEPI=arm.startswith('epi_'),neighborDiagnosticSamples=65300 if phase=='diagnostics' else 0)
        c['options']['reSTIRPathTracingOptions']['temporalUpdateForDynamicScene']=False
        return c
    def validate(self):
        if (OUT/'validation.json').exists():return
        checks=[]
        for arm in ARMS:
            f=self.launch('validation/'+arm,self.cfg(arm,'validation',seeds=[713,714],small=True))
            for r in read(f/'samples.json'):
                assert all(r['statistics'][k]==0 for k in b.FAILURES),(arm,r['statistics'])
                assert r['statistics']['reuseInverseTests']>0
            checks.append(dict(arm=arm,strictTransportPassed=True))
        write(OUT/'validation.json',checks)
    def measure(self):
        for rep in range(3):
            for arm in ARMS[rep:]+ARMS[:rep]:self.launch(f'timing/{arm}/{rep}',self.cfg(arm,'timing',seeds=[]))
        timings={a:b.summarize([read(OUT/f'timing/{a}/{i}/timing.json')['samplesMs'] for i in range(3)]) for a in ARMS}
        write(OUT/'timings.json',timings)
    def diagnostics(self):
        parity=[]
        for arm in ARMS:
            self.launch('neighbors/'+arm,self.cfg(arm,'diagnostics',seeds=b.SEEDS[:2]))
            c=self.cfg(arm,'diagnostics',seeds=b.SEEDS[:2]);c.update(richProbe=True,captureHDR=True)
            f=self.launch('probes/'+arm,c)
            rows=read(f/'samples.json');q=OUT/'quality'/arm
            image=rgb(f/rows[0]['image']);normal=rgb(q/read(q/'samples.json')[0]['image'])
            assert np.array_equal(image,normal),arm
            for i in range(2):read_rich(f/f'neighbors-{i:02d}.u32')
            parity.append(dict(arm=arm,bitwiseHDRParity=True))
        write(OUT/'probe-parity.json',parity)
    def run(self):
        self.validate()
        for arm in ARMS:self.launch('quality/'+arm,self.cfg(arm,'quality'))
        self.reference(2)
        self.measure()
        self.diagnostics()
        assert runtime_hashes(ROOT/'build/windows-ninja-msvc/bin/Release')==self.manifest['productionRuntimeHashes']
        write(OUT/'render-completion.json',dict(complete=True,arms=ARMS,productionUnchanged=True,referenceSPP=4096))
        self.progress('Strict Lambertian renders, timings, reference and probes complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','validate','run'],default='run');args=p.parse_args()
    m=prepare()
    if args.stage!='prepare':getattr(Experiment(m),args.stage)()
