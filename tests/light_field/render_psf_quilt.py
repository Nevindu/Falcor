"""Freeze a D: run, render the authorized PSF quilt, and verify its projection."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from single_view_equal_time import write, read, sha, rgb, files, IGNORE, subset
from benchmark_quilt_pure_epi import runtime_hashes

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'

def prepare(out):
    assert out.drive.upper() == 'D:' and (out/'benchmark-registration.json').exists()
    if (out/'manifest.json').exists():return read(out/'manifest.json')
    assert shutil.disk_usage(out).free > 8 * 2**30
    print('Freezing runtime and PSF assets on D:', flush=True)
    shutil.copytree(DEPLOY, out/'runtime', ignore=IGNORE)
    assets=out/'data/light_field/psf_point'
    shutil.copytree(ROOT/'data/light_field/psf_point', assets)
    (out/'scripts').mkdir()
    script=(ROOT/'scripts/LightFieldPSF.py').read_text()
    assert script.count("'samplesPerPixel': 1,")==1
    script=script.replace("'samplesPerPixel': 1,", "'samplesPerPixel': 64,")
    script=script.replace("'autoReset': True, 'maxFrameCount': 4096", "'autoReset': False, 'maxFrameCount': 0")
    script=script.split("if 'm' in globals():")[0]
    ast.parse(script)
    (out/'scripts/LightFieldPSF.py').write_text(script)
    shutil.copy2(Path(__file__).with_name('render_psf_quilt_worker.py'), out/'worker.py')
    shutil.copy2(__file__, out/'controller.py')
    for name in ['scratch','analysis','local-appdata']:(out/name).mkdir()
    seeds=[1310000001 + 104729*i for i in range(64)]
    write(out/'plan.json',dict(scene=str(assets/'point_source.pyscene'), dimensions=[4092,4092], views=66,
        spp=4096, sppPerFrame=64, frames=64, seeds=seeds, method='Native PT', reuse=False, temporal=False,
        filter='Box', quiltFilter='Pixel2D', angularFiltering=False, apertureRadius=0,
        primaryEmissionIncluded=True, accumulation='Double', denoising=False, toneMapping=False,
        sourceSettings=read(assets/'settings.json'), timing='Fenced render duration only; not a comparative benchmark',
        reference='This run is the requested 4096-spp render; no external reference or reference-noise claim.'))
    sourceFiles=[ROOT/'scripts/LightFieldPSF.py',Path(__file__),Path(__file__).with_name('render_psf_quilt_worker.py')]
    sourceFiles += list((ROOT/'Source/RenderPasses/PathTracer').glob('*.cpp'))
    sourceFiles += list((ROOT/'Source/Modules/ReSTIRPathTracing').glob('LightField.*'))
    manifest=dict(runtimeSource=str(DEPLOY),runtimeHashes=runtime_hashes(out/'runtime'),
        inputs={str(p.relative_to(out)):sha(p) for p in list(assets.iterdir())+[out/'worker.py',out/'scripts/LightFieldPSF.py',out/'plan.json'] if p.is_file()},
        sourceHashes={str(p):sha(p) for p in sourceFiles},
        sourceScriptAdjustments='64 spp per frame; accumulator autoReset disabled and explicitly reset after warmup; worker owns loading.')
    write(out/'manifest.json',manifest)
    return manifest

def analyze(out):
    rec=read(out/'reference.json');assert rec['spp']==4096 and rec['frames']==64 and len(set(rec['seeds']))==64
    im=rgb(out/rec['image'],[4092,4092]);assert im.max()<=1.00001
    assert np.array_equal(im[:,:,0], im[:,:,1]) and np.array_equal(im[:,:,0],im[:,:,2])
    c=read(out/'data/light_field/psf_point/settings.json')
    b=read(out/'data/light_field/psf_point/calibration.json')['camera']['viewSpacing']
    w,h=372,682;z0=c['convergenceDistanceMeters'];z=z0+c['depthOffsetMeters'];f=h*c['focalLengthMillimeters']/c['frameHeightMillimeters']
    delta=f*b*(1/z0-1/z);rows=[];plots=[]
    for v in range(66):
        x0=v%11*w;y0=(5-v//11)*h;tile=im[y0:y0+h,x0:x0+w]
        lum=tile[:,:,0].astype('f8');ys,xs=np.nonzero(lum);assert len(xs)>0
        weights=lum[ys,xs];cx=float(np.sum(xs*weights)/weights.sum());cy=float(np.sum(ys*weights)/weights.sum())
        px=(w-1)/2+f*c['emitterXYMeters'][0]/z+(v-32.5)*delta;py=(h-1)/2-f*c['emitterXYMeters'][1]/z
        assert np.max(abs(xs-px))<3 and np.max(abs(ys-py))<3, ('unexpected signal',v)
        rows.append(dict(view=v,predictedCenter=[px,py],measuredCentroid=[cx,cy],positivePixels=len(xs),energy=float(weights.sum()),peak=float(weights.max())))
        if v in [0,16,32,49,65]:
            ix=int(round(px));iy=int(round(py));plots.append((v,tile[iy-4:iy+5,ix-4:ix+5]))
        if v==32:
            view32=tile.copy()
    def display(a):
        a=np.clip(a,0,1);return np.rint(255*np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)).astype('u1')
    a=out/'analysis'
    Image.fromarray(display(im)).save(a/'quilt.png')
    Image.fromarray(display(view32)).save(a/'view32.png')
    canvas=Image.new('RGB',(5*225,275),(24,24,24));draw=ImageDraw.Draw(canvas)
    for i,(v,p) in enumerate(plots):
        canvas.paste(Image.fromarray(display(p)).resize((216,216),Image.Resampling.NEAREST),(i*225,35))
        draw.text((i*225+8,10),f'View {v}: 9x9 crop',fill='white')
    canvas.save(a/'point-crops.png')
    centers=np.array([q['measuredCentroid'] for q in rows]);expected=np.array([q['predictedCenter'] for q in rows]);slope=float(np.polyfit(np.arange(66),centers[:,0],1)[0])
    assert abs(slope-delta)<.02 and np.max(abs(centers-expected))<.3
    result=dict(render=rec,referenceSHA256=sha(out/rec['image']),finiteNonnegative=True,
        whiteChannelsEqual=True,all66ViewsHaveSignal=True,backgroundOutsidePointFootprintsExactlyBlack=True,
        predictedPixelsPerView=delta,measuredPixelsPerView=slope,maxCentroidErrorPixels=float(np.max(abs(centers-expected))),
        views=rows,previewTransfer='Standard linear-to-sRGB; no tone mapping or auto exposure; nearest-neighbor crop enlargement')
    write(a/'summary.json',result)
    html=f'''<!doctype html><html><meta charset="utf-8"><title>PSF point: 4096-spp quilt</title>
<style>body{{font:17px system-ui;max-width:1200px;margin:30px auto;background:#eee}}img{{max-width:100%}}a{{color:#145b95}}</style>
<h1>Dark point-source quilt: 4096 spp</h1><p>4092×4092, 66 views; native PT, 64 frames × 64 spp, double accumulation. Primary emission included. Pixel-box antialiasing, no angular filter, no depth of field, no denoising, no tone mapping.</p>
<p>1.5 mm white source, depth 1.5 m; convergence 1.2 m; 18.409167 mm/view. All 66 views contain the point. Expected disparity {delta:.6f} px/view; measured centroid slope {slope:.6f} px/view.</p>
<p><a href="../{rec['image']}">Full-resolution linear HDR EXR</a> · <a href="quilt.png">Full-resolution sRGB PNG</a> · <a href="view32.png">View 32</a> · <a href="summary.json">Per-view checks</a> · <a href="../plan.json">Settings</a> · <a href="../manifest.json">Provenance</a></p>
<h2>Enlarged point crops</h2><p>9×9 native pixels per crop, nearest-neighbor enlargement; these are pixel-coverage values, not measured display blur.</p><img src="point-crops.png">
<h2>Full quilt</h2><p>The source is approximately one pixel wide in each tile; use the full-resolution file to inspect it. Preview uses the sRGB transfer function only.</p><a href="quilt.png"><img src="quilt.png"></a>
<p>Render time excluding setup/compilation/warmup/capture: {rec['renderSeconds']:.2f} s. The stimulus approximates a point; it is not itself a measured optical PSF.</p></html>'''
    (a/'report.html').write_text(html,encoding='utf8')
    return result

def run(out):
    manifest=prepare(out)
    assert runtime_hashes(out/'runtime')==manifest['runtimeHashes']
    if not (out/'worker-completion.json').exists():
        assert not (out/'process-result.json').exists(),'Previous failed attempt retained; inspect before retrying'
        env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_PSF_OUTPUT=str(out),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TEMP=str(out/'scratch'),TMP=str(out/'scratch'),LOCALAPPDATA=str(out/'local-appdata'))
        cmd=[str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'runtime/.shadercache'),'--script',str(out/'worker.py')]
        print('Rendering full quilt at 4096 spp',flush=True);begin=time.perf_counter()
        with (out/'process.log').open('w') as log:
            p=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
        write(out/'process-result.json',dict(exitCode=p.returncode,seconds=time.perf_counter()-begin,command=cmd))
        assert p.returncode==0 and (out/'worker-completion.json').exists(),'Worker failed; see process.log'
    assert runtime_hashes(out/'runtime')==manifest['runtimeHashes']
    assert all(sha(out/p)==h for p,h in manifest['inputs'].items())
    props=read(out/'effective-properties.json')
    subset(props,dict(samplesPerPixel=64,useReSTIRPT=False,useRTXDI=False,useNEE=False,
        lightFieldOptions=dict(representation='Quilt',filter='Box',quiltFilter='Pixel2D',separatePrimaryEmission=False)))
    print('Checking HDR output and all-view disparity',flush=True)
    result=analyze(out)
    write(out/'completion.json',dict(complete=True,spp=4096,dimensions=[4092,4092],views=66,report=str(out/'analysis/report.html'),image=str(out/result['render']['image']),runtimeUnchanged=True))
    subprocess.run([sys.executable,str(WORK/'benchmarks/manage.py'),'refresh'],cwd=WORK,check=True)
    print('COMPLETE '+str(out/'analysis/report.html'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);run(p.parse_args().out.resolve())
