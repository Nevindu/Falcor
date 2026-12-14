"""Private-runtime distance and Lambertian controls for quilt angular reuse."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

PARENT = b.ROOT/'build/lf-quilt-inbounds-benchmark/20261028'
OUT = b.ROOT/'build/lf-quilt-epi-investigation/20261028'
ARMS = ['near6','near12','near32','diffuse_spatial','diffuse_all','diffuse_near6']

def bounded(source, donors):
    marker = '            if (window.y == 0u) return;'
    assert source.count(marker)==1
    patch = marker + f'''
            // PRIVATE DISTANCE CONTROL: closest contiguous eligible window.
            // Preserve six proposals and never consult reservoir/visibility data.
            uint width = min(window.y, {donors+1}u);
            uint desired = own > width / 2u ? own - width / 2u : 0u;
            window.x = clamp(desired, window.x, window.x + window.y - width);
            window.y = width;'''
    return source.replace(marker,patch)

def prepare():
    if (OUT/'manifest.json').exists():
        m=read(OUT/'manifest.json');assert m['controllerSHA256']==sha(Path(__file__))
        return m
    OUT.mkdir(parents=True,exist_ok=False)
    assert shutil.disk_usage(OUT).free>20*2**30
    baseline=read(PARENT/'manifest.json')['runtimeHashes']['runtime']
    assert runtime_hashes(PARENT/'runtime')==baseline
    runtimes={'all':str(PARENT/'runtime')};hashes={'all':baseline}
    for n in (6,12,32):
        dst=OUT/f'runtime-near{n}'
        shutil.copytree(PARENT/'runtime',dst,ignore=IGNORE)
        p=dst/'shaders/ReSTIRPathTracing/LFQuiltDisk.slang'
        p.write_text(bounded(p.read_text(),n),encoding='utf-8')
        runtimes[f'near{n}']=str(dst);hashes[f'near{n}']=runtime_hashes(dst)
        assert [p for p in baseline if hashes[f'near{n}'][p]!=baseline[p]]==[str(Path('shaders/ReSTIRPathTracing/LFQuiltDisk.slang'))]
    for f in ('calibration.json','cornell_box.pyscene','worker.py'):
        shutil.copy2(PARENT/f,OUT/f)
    scene=(OUT/'cornell_box.pyscene').read_text()
    names=['Floor','Back Wall','Ceiling','Left Wall','Right Wall','Large Box','Small Box']
    for name in names:
        old=f"StandardMaterial('{name}')"; assert scene.count(old)==1
        scene=scene.replace(old,f"PBRTDiffuseMaterial('{name}')")
    lines=scene.splitlines(); assert sum('.roughness = 0.5' in s for s in lines)==7
    scene='\n'.join(s for s in lines if '.roughness = 0.5' not in s)+'\n'
    (OUT/'cornell_lambertian.pyscene').write_text(scene,encoding='utf-8')
    m=dict(createdUTC=datetime.now(timezone.utc).isoformat(),controllerSHA256=sha(Path(__file__)),
        parent=str(PARENT),arms=ARMS,runtimes=runtimes,runtimeHashes=hashes,
        inputs={f:sha(OUT/f) for f in ('calibration.json','cornell_box.pyscene','cornell_lambertian.pyscene','worker.py')},
        protocol=dict(seeds=b.SEEDS,slots=6,radius=10,spacing=.018409167,temporal=False,
            originalReference=str(PARENT/'reference.exr'),lambertianReferenceSPP=4096,
            purpose='Distance controls preserve all six slots; Lambertian controls use their own reference. No production changes.'))
    write(OUT/'manifest.json',m);shutil.copy2(Path(__file__),OUT/'controller.py')
    return m

class Experiment(b.Campaign):
    def __init__(self,m): self.out=OUT;self.manifest=m;self.runtime='all'
    def check_runtime(self):
        assert runtime_hashes(Path(self.manifest['runtimes'][self.runtime]))==self.manifest['runtimeHashes'][self.runtime]
        for f,h in self.manifest['inputs'].items(): assert sha(OUT/f)==h
    def launch(self,label,cfg):
        arm=cfg['arm']
        self.runtime='near6' if arm=='diffuse_near6' else arm if arm.startswith('near') else 'all'
        b.DEPLOY=Path(self.manifest['runtimes'][self.runtime])
        return super().launch(label,cfg)
    def cfg(self,arm,phase,spp=1,seeds=None,small=False):
        base='pt' if arm=='pt' else 'quilt1' if arm=='diffuse_spatial' else 'quilt66'
        c=super().cfg(base,phase,spp,seeds,small);c['arm']=arm
        c['options']['lightFieldOptions'].update(separatePrimaryEmission=True,
            quiltPureEPI=arm not in ('pt','diffuse_spatial'),neighborDiagnosticSamples=65300 if phase=='diagnostics' else 0)
        c['options']['reSTIRPathTracingOptions']['temporalUpdateForDynamicScene']=False
        if arm.startswith('diffuse') or arm=='pt':c['scene']=str(OUT/'cornell_lambertian.pyscene')
        return c
    def run(self):
        for arm in ('near6','diffuse_all'):
            f=self.launch('validation/'+arm,self.cfg(arm,'validation',seeds=[713],small=True))
            for r in read(f/'samples.json'):
                assert all(r['statistics'][k]==0 for k in b.FAILURES),(arm,r['statistics'])
        for arm in ARMS:
            self.launch('quality/'+arm,self.cfg(arm,'quality'))
        self.reference(2)
        for arm in ('near6','near12','near32'):
            self.launch('diagnostics/'+arm,self.cfg(arm,'diagnostics',seeds=b.SEEDS[:1]))
        write(OUT/'render-completion.json',dict(complete=True,qualitySeeds=8,lambertianReferenceSPP=4096))
        self.progress('Distance and Lambertian controls complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    m=prepare()
    if not args.prepare_only:Experiment(m).run()
