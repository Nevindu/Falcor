"""Go-quilt SSA8 matched PT on the original UV-grid Cornell, glossy roughness-0.20 variant.

Reuses the existing benchmark protocol and frozen renderer, never old-scene images.
"""
import argparse,os,shutil
from pathlib import Path
import numpy as np
import benchmark_textured_cornell_ssa8 as protocol
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE

PARENT=Path('D:/Falcor9-Benchmarks/cornell-textured-diffuse-ssa8-matched-pt/20261108T215620145451Z')
SCENES=protocol.ROOT/'data/light_field/uv_grid_cornell'
original_refs=protocol.refs
original_report=protocol.report

class Experiment(protocol.Experiment):
    def __init__(self,out):
        protocol.OUT=out;self.out=out
        if not (out/'manifest.json').exists():
            assert out.drive.upper()=='D:' and out.exists() and shutil.disk_usage(out).free>14*2**30
            expected=read(PARENT/'manifest.json')['runtimeHashes'];assert runtime_hashes(PARENT/'runtime')==expected
            shutil.copytree(PARENT/'runtime',out/'runtime',ignore=IGNORE)
            shutil.copytree(SCENES,out/'scenes')
            for n in ['calibration.json']:shutil.copy2(PARENT/n,out/n)
            worker=(PARENT/'worker.py').read_text()
            assert worker.count('assert len(material_audit)==8')==1
            worker=worker.replace('assert len(material_audit)==8',"assert 2 <= len(material_audit) <= 8 # Identical UV-grid materials may be merged.\nassert sum(r['emissive'] for r in material_audit)==1")
            (out/'worker.py').write_text(worker);(out/'analysis').mkdir();(out/'scratch').mkdir()
            plan=read(PARENT/'plan.json')
            plan.update(scene='Original Reservoir Splatting numbered UV-grid Cornell, seven StandardMaterial dielectric surfaces, roughness0.20 metallic0 IOR1.5, emission-only light',sceneFile='scenes/cornell_uv_glossy.pyscene',reference='Entirely new independently seeded PT halves: start8192spp, refine to max65536spp; pilot4.5% and final5% noiseRMSE/errorRMSE gates in all four metrics; no old-scene reference/capture reuse.',runtime='Exact frozen previous diffuse textured SSA8 runtime; scene assets and merged-material audit changed only.',storage='All output/private runtime/scratch on D:. Reserve4GiB; no deletion of existing benchmarks.',validation='Small strict transport and coupled/decoupled scalar-conservation checks; repeated native PT64 frame determinism. No parity claim against old scene.',estimatedStorageGiB='Approximately10–13 depending on PT rematching/reference refinement')
            write(out/'plan.json',plan)
            paths=list((out/'scenes').rglob('*'))+[out/'worker.py',out/'calibration.json',out/'plan.json']
            write(out/'manifest.json',dict(runtimeHashes=expected,inputs={str(p.relative_to(out)):sha(p) for p in paths if p.is_file()},parentRun=str(PARENT),parentManifestSHA256=sha(PARENT/'manifest.json'),controllerSHA256=sha(Path(__file__)),protocolSHA256=sha(Path(protocol.__file__)),helperSHA256=sha(Path(protocol.b.__file__))))
            shutil.copy2(__file__,out/Path(__file__).name)
            shutil.copy2(protocol.__file__,out/'protocol_snapshot.py')
        self.manifest=read(out/'manifest.json');protocol.b.DEPLOY=out/'runtime'
        os.environ.update(TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    def cfg(self,*args,**kwargs):
        c=super().cfg(*args,**kwargs);c['scene']=str(self.out/'scenes/cornell_uv_glossy.pyscene');c['materialKind']='glossy';return c
    def launch(self,*args):
        assert shutil.disk_usage(self.out).free>4*2**30,'D: reserve reached; preserve existing evidence'
        return super().launch(*args)

def validate(e):
    out=e.out
    if (out/'validation.json').exists():return
    f=e.launch('validation/SSA',e.cfg('SSA','validation',seeds=[713,714],small=True))
    g=e.launch('validation/coupled',e.cfg('SSA','validation',seeds=[713,714],small=True,decoupled=False))
    fails=[];scalar=[]
    for x,y in zip(read(f/'samples.json'),read(g/'samples.json')):
        s=x['statistics'];fails.append({k:s[k] for k in protocol.b.FAILURES if s[k]})
        assert s['reuseInverseTests']>0 and s['temporalDomains']==0 and s['reuseCandidateSlots']==6
        a=rgb(f/x['image']).astype('f8')@[.299,.587,.114];b=rgb(g/y['image']).astype('f8')@[.299,.587,.114]
        scalar.append(bool(np.allclose(a,b,rtol=5e-5,atol=2e-5)))
    assert all(scalar),'Decoupled scalar conservation failed'
    captures=[]
    for i in range(2):
        p=e.launch(f'parity/PT64-{i}',e.cfg('PT-64','quality',64,[410000007]));captures.append(p/read(p/'samples.json')[0]['image'])
    assert np.array_equal(rgb(captures[0]),rgb(captures[1])),'Native PT reproducibility failed'
    write(out/'validation.json',dict(strictTransportPassed=not any(fails),failures=fails,scalarConservation=scalar,nativePT64Bitwise=True,nativePTCheck='Same new scene and seed in two processes; not old-scene reference parity',provisional=any(fails),tolerancesUnchanged=True))

def refs(e,refine=False):
    out=e.out;p=out/'reference-level.json'
    if not p.exists():
        halves=[]
        for h in range(2):
            seeds=[2000000000+500000000*h+7919*i for i in range(64)]
            f=e.launch(f'reference/half{h}/batch0',e.cfg('PT-64','reference',64,seeds));halves.append([str(f)])
        write(p,dict(spp=8192,halves=halves))
    return original_refs(e,refine)

def report(*args):
    original_report(*args)
    p=protocol.OUT/'analysis/report.html';doc=p.read_text()
    doc=doc.replace('Textured diffuse Cornell','UV-grid glossy Cornell').replace('Textured diffuse Cornell','UV-grid glossy Cornell')
    doc=doc.replace('Lambertian reflectors,emission-only light','Glossy dielectric reflectors (roughness0.20, metallic0, IOR1.5),emission-only light')
    doc=doc.replace('native PT reference-parity','native PT repeatability')
    doc=doc.replace('<h2>Paired comparisons</h2>','<p>Original numbered UV-grid texture from Reservoir Splatting on all seven reflectors. New references and captures for this scene; frozen renderer matches the previous diffuse textured benchmark.</p><h2>Paired comparisons</h2>')
    p.write_text(doc)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);out=p.parse_args().out.resolve()
    protocol.validate=validate;protocol.refs=refs;protocol.report=report
    e=Experiment(out);protocol.run(e)

