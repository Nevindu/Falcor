"""Textured Lambertian/GGX Cornell scenes and two representative PT views each."""
import argparse,copy,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from single_view_equal_time import read,write,sha,rgb,exr,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes

ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'build/lf-quilt-glossy/20261029-r020-reference'
ASSETS=ROOT/'data/light_field/textured_cornell'
NAMES=['floor','backWall','ceiling','leftWall','rightWall','largeBox','smallBox']

def prepare(out):
    assert out.drive.upper()=='D:' and out.exists()
    if (out/'manifest.json').exists():return
    assert shutil.disk_usage(out).free>8*2**30
    ASSETS.mkdir(parents=True,exist_ok=True);tex=ASSETS/'textures';tex.mkdir(exist_ok=True)
    u,v=np.meshgrid(np.arange(512)/512,np.arange(512)/512)
    # Deterministic albedo-only textures, encoded as sRGB; no baked lighting.
    colors={n:np.array([.725,.71,.68]) for n in NAMES}
    colors.update(leftWall=np.array([.63,.065,.05]),rightWall=np.array([.14,.45,.091]))
    for n in NAMES:
        if n=='floor':
            f=np.where((np.floor(u*10)+np.floor(v*10))%2==0,.92,.28)
            f=np.where((u*10%1<.025)|(v*10%1<.025),.12,f)
        elif n=='backWall':
            f=.64+.15*np.cos(2*np.pi*u*12)*np.cos(2*np.pi*v*12)
        elif n=='ceiling':
            f=np.where((u*8%1<.035)|(v*8%1<.035),.35,.88)
        elif n=='leftWall':
            x=(u*8+.5*(np.floor(v*12)%2))%1;y=v*12%1
            f=np.where((x<.04)|(y<.06),.24,.82+.08*np.sin(2*np.pi*u*32)*np.sin(2*np.pi*v*24))
        elif n=='rightWall':
            f=.68+.19*np.sin(2*np.pi*u*8)*np.sin(2*np.pi*v*8)
        elif n=='largeBox':
            f=.6+.14*np.sin(2*np.pi*(u*14+.18*np.sin(v*2*np.pi)))+.07*np.sin(u*2*np.pi*41)
        else:
            f=np.where(((u+v)*9)%1<.5,.87,.32)
        linear=np.clip(f[...,None]*colors[n],0,1)
        srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
        Image.fromarray(np.rint(srgb*255).astype('u1')).save(tex/f'{n}.png')
    original=(PRIOR/'cornell_box.pyscene').read_text()
    for kind in ['diffuse','glossy']:
        s=original
        if kind=='diffuse':
            for n in NAMES:
                s=s.replace(f"{n} = StandardMaterial(",f"{n} = PBRTDiffuseMaterial(")
                for line in [f'{n}.roughness = 0.20\n',f'{n}.metallic = 0.0\n',f'{n}.indexOfRefraction = 1.5\n']:s=s.replace(line,'')
        insertion='\n# Albedo textures shared by diffuse and glossy variants.\nfrom pathlib import Path\n'
        insertion+="_textures = Path(__file__).resolve().parent / 'textures'\n"
        for n in NAMES:insertion+=f"assert {n}.loadTexture(MaterialTextureSlot.BaseColor, str(_textures / '{n}.png'), True)\n"
        s=s.replace('# Create geometry',insertion+'\n# Create geometry')
        s=s.replace('# Glossy dielectric Cornell: roughness0.20, metallic0, IOR1.5.',f'# Textured {kind} Cornell; use the recorded isolated emission-only runtime.')
        (ASSETS/f'cornell_{kind}_textured.pyscene').write_text(s)
    shutil.copytree(ASSETS,out/'scenes')
    shutil.copytree(PRIOR/'runtime',out/'runtime',ignore=IGNORE)
    shutil.copy2(PRIOR/'calibration.json',out/'calibration.json')
    worker=(PRIOR/'worker.py').read_text()
    start=worker.index('material_audit=[]');end=worker.index("save('material-audit.json',material_audit)")
    audit="""material_audit=[]
for i in range(m.scene.stats['materialCount']):
    mat=m.scene.get_material(i)
    kind=str(mat.type)
    expected='Standard' if mat.name=='Light' or cfg['materialKind']=='glossy' else 'PBRTDiffuse'
    assert expected in kind
    row=dict(name=mat.name,type=kind,emissive=mat.emissive)
    assert mat.emissive==(mat.name=='Light')
    if mat.name!='Light':
        assert mat.getTexture(MaterialTextureSlot.BaseColor) is not None
        row['baseColorTexture']=True
        if cfg['materialKind']=='glossy':
            assert abs(mat.roughness-.2)<.0001 and mat.metallic==0 and mat.indexOfRefraction==1.5
            row.update(roughness=mat.roughness,metallic=mat.metallic,ior=mat.indexOfRefraction)
    material_audit.append(row)
assert len(material_audit)==8
"""
    worker=worker[:start]+audit+worker[end:]
    (out/'worker.py').write_text(worker)
    (out/'scratch').mkdir()
    write(out/'plan.json',dict(sceneKinds=['diffuse','glossy'],textures='Deterministic sRGB base-color maps; identical between variants; no normal/roughness maps',diffuse='PBRTDiffuse Lambertian',glossy=dict(model='Standard GGX + Disney diffuse',roughness=.2,metallic=0,ior=1.5),views=[0,32],spp=4096,dimensions=[4092,4092],tileDimensions=[372,682],cameraSpacing=.018409167,emissionOnly=True,reference='Qualitative 4096-spp previews, not noise-qualified benchmark ground truth',method='Render native quilt with PT then extract exact view tiles; double accumulation, 6 bounces, NEE/MIS/RR, no reuse or denoising'))
    write(out/'manifest.json',dict(runtimeHashes=runtime_hashes(out/'runtime'),files={str(p.relative_to(out)):sha(p) for p in list((out/'scenes').rglob('*'))+[out/'worker.py',out/'calibration.json',out/'plan.json'] if p.is_file()},controllerSHA256=sha(Path(__file__))))
    shutil.copy2(__file__,out/Path(__file__).name)

def launch(out,kind,phase):
    f=out/kind/phase
    if (f/'completion.json').exists():return f
    assert not f.exists(),f
    cfg=copy.deepcopy(read(PRIOR/'reference/settings.json'))
    cfg.update(scene=str(out/f'scenes/cornell_{kind}_textured.pyscene'),materialKind=kind,phase=phase,arm=kind,seeds=[(410000007+15485863*i)%2**32 for i in range(64 if phase=='reference' else 1)])
    cfg['options']['lightFieldOptions']['calibrationProfile']=str(out/'calibration.json')
    f.mkdir(parents=True);write(f/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(f),LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'Another renderer is active'
    print('Rendering',kind,phase,flush=True);t=time.time()
    with (f/'process.log').open('w') as log:
        p=subprocess.run([str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    write(f/'process-result.json',dict(exitCode=p.returncode,seconds=time.time()-t))
    assert p.returncode==0 and (f/'completion.json').exists(),f
    assert '(Error)' not in (f/'process.log').read_text(errors='replace')
    preview(out,kind,phase,f)
    return f

def preview(out,kind,phase,f):
    meta=read(f/('reference.json' if phase=='reference' else 'samples.json'))
    if isinstance(meta,list):meta=meta[0]
    im=rgb(f/meta['image'],[4092,4092]);a=out/'analysis';a.mkdir(exist_ok=True)
    for v in [0,32]:
        x=v%11*372;y=(5-v//11)*682;tile=im[y:y+682,x:x+372]
        name=f'{kind}-{phase}-view{v}'
        Image.fromarray(np.rint(255*(tile/(1+tile))**(1/2.2)).astype('u1')).save(a/(name+'.png'))
        if phase=='reference':exr(a/(name+'.exr'),tile)
    write(f/'capture-provenance.json',dict(path=meta['image'],sha256=sha(f/meta['image'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--phase',choices=['smoke','reference'],default='smoke');args=p.parse_args();out=Path(args.out).resolve()
    prepare(out)
    for kind in ['diffuse','glossy']:launch(out,kind,'quality' if args.phase=='smoke' else 'reference')
    if args.phase=='reference':
        assert runtime_hashes(out/'runtime')==read(out/'manifest.json')['runtimeHashes']
        doc='<html><meta charset="utf-8"><title>Textured Cornell reference views</title><style>body{font:18px system-ui;max-width:1100px;margin:30px auto}img{width:45%;margin:1%}</style><h1>Textured Cornell: diffuse and glossy</h1><p>4096-spp PT, views 0 and 32. Identical base-color textures. Glossy: roughness 0.20, metallic 0, IOR 1.5. Lambertian diffuse. Emission-only light. No reuse or denoising. Common Reinhard + gamma 1/2.2 display. Qualitative references; not noise-qualified ground truth.</p>'
        for kind in ['diffuse','glossy']:
            doc+=f'<h2>{kind.title()}</h2>'
            for v in [0,32]:doc+=f'<a href="{kind}-reference-view{v}.exr"><img src="{kind}-reference-view{v}.png" title="View {v}"></a>'
        (out/'analysis/report.html').write_text(doc,encoding='utf-8')
        write(out/'completion.json',dict(complete=True,spp=4096,views=[0,32],scenes=['diffuse','glossy'],report=str(out/'analysis/report.html')))
