"""Ordinary PT preview of the original Reservoir Splatting textured Cornell."""
import argparse,os,shutil,subprocess,time,json
from pathlib import Path
from single_view_equal_time import DEPLOY,IGNORE,sha,write,rgb
from benchmark_quilt_pure_epi import runtime_hashes

def main(out):
    workspace=Path(__file__).resolve().parents[3];rs=workspace/'Reservoir-Splatting'
    scene=rs/'data/restir_pt_scenes/CornellBoxTextured.pyscene';texture=scene.parent/'textures/checker-map.png'
    assert out.drive.upper()=='D:'
    (out/'scene/textures').mkdir(parents=True,exist_ok=True)
    shutil.copy2(scene,out/'scene/CornellBoxTextured.pyscene');shutil.copy2(texture,out/'scene/textures/checker-map.png')
    if not (out/'runtime').exists(): shutil.copytree(DEPLOY,out/'runtime',ignore=IGNORE)
    (out/'scratch').mkdir(exist_ok=True);shutil.copy2(__file__,out/'controller.py')
    worker='''from falcor import *
from pathlib import Path
import json,time
out=Path(__file__).resolve().parent
g=RenderGraph('CornellPreview')
g.addPass(createPass('VBufferRT', {'samplePattern':'Stratified','sampleCount':16,'useAlphaTest':True}), 'VBuffer')
pt=createPass('PathTracer', {'samplesPerPixel':16,'useReSTIRPT':False,'maxSurfaceBounces':10,'maxDiffuseBounces':10,'maxSpecularBounces':10,'maxTransmissionBounces':10,'useRussianRoulette':True,'fixedSeed':314159,'colorFormat':'RGBA32F'})
g.addPass(pt,'PT')
g.addPass(createPass('AccumulatePass',{'enabled':True,'precisionMode':'Single'}),'Accum')
g.addPass(createPass('ToneMapper',{'autoExposure':False,'exposureCompensation':0.0,'outputFormat':'RGBA8UnormSrgb'}),'Display')
g.addEdge('VBuffer.vbuffer','PT.vbuffer');g.addEdge('VBuffer.viewW','PT.viewW');g.addEdge('VBuffer.mvec','PT.mvec')
g.addEdge('PT.color','Accum.input');g.addEdge('Accum.output','Display.src')
g.markOutput('Accum.output');g.markOutput('Display.dst')
m.addGraph(g);m.loadScene(str(out/'scene/CornellBoxTextured.pyscene'));m.resizeFrameBuffer(1024,1024);m.ui=False;m.clock.pause()
props=dict(pt.properties);(out/'effective-settings.json').write_text(json.dumps(props,default=str,indent=2))
t=time.perf_counter()
for i in range(64):
    pt.fixedSeed=314159+104729*i
    m.renderFrame()
    if i%8==7:print('PREVIEW_SPP',16*(i+1),flush=True)
m.frameCapture.outputDir=str(out);m.frameCapture.baseFilename='CornellBoxTextured_1024spp';m.frameCapture.capture()
c=m.scene.camera
(out/'render-completion.json').write_text(json.dumps(dict(complete=True,frames=64,spp=1024,resolution=[1024,1024],elapsedSeconds=time.perf_counter()-t,camera=dict(position=[float(getattr(c.position,k)) for k in 'xyz'],target=[float(getattr(c.target,k)) for k in 'xyz'],focalLength=float(c.focalLength))),indent=2))
exit()
'''
    (out/'worker.py').write_text(worker)
    write(out/'manifest.json',dict(sceneSource=scene,sceneSHA256=sha(scene),textureSource=texture,textureSHA256=sha(texture),runtimeSource=DEPLOY,runtimeHashes=runtime_hashes(out/'runtime'),workerSHA256=sha(out/'worker.py'),renderer='Falcor 9 ordinary PathTracer; Reservoir Splatting scene unchanged',samplesPerPixel=1024,frames=64,resolution=[1024,1024],reuse=False,denoising=False,timing='Qualitative preview only; elapsed includes compilation, no performance comparison',sourceGit=subprocess.run(['git','-C',str(rs),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),gitStatus=subprocess.run(['git','-C',str(rs),'status','--short','--untracked-files=all'],capture_output=True,text=True).stdout))
    env=os.environ.copy();env.update(TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    if (out/'process.log').exists(): shutil.copy2(out/'process.log',out/'startup-failure.log')
    with (out/'process.log').open('w') as log:
        p=subprocess.run([str(out/'runtime/Mogwai.exe'),'--headless','--script',str(out/'worker.py')],cwd=out/'runtime',env=env,stdout=log,stderr=subprocess.STDOUT)
    assert p.returncode==0 and (out/'render-completion.json').exists(), 'Renderer failed; see process.log'
    time.sleep(1)
    raw=next(out.glob('*Accum.output*.exr'));im=rgb(raw,[1024,1024]);preview=next(out.glob('*Display.dst*.png'))
    write(out/'completion.json',dict(complete=True,raw=raw,preview=preview,finite=True,min=float(im.min()),max=float(im.max()),mean=float(im.mean()),shape=list(im.shape)))
    print(preview,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);main(a.parse_args().out)
