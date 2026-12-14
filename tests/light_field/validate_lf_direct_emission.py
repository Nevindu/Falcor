"""Emission/environment edge cases for the frozen separate-DI renderer."""
import argparse
import copy
from pathlib import Path
import numpy as np
import OpenEXR
import benchmark_lf_separate_di as bench


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    out=p.parse_args().output.resolve()
    manifest=bench.read_json(out/'manifest.json')
    inputs=dict(base=bench.read_json(out/'base.json'),hashes=manifest['rendererProvenance'],
        referenceConfig=dict(camera=manifest['camera']))
    assets=out/'validation-scenes'
    assets.mkdir(exist_ok=True)
    env_path=assets/'constant-env.exr'
    rgb=np.empty((16,32,3),dtype=np.float32)
    rgb[:]=[.25,.5,1.]
    with OpenEXR.File({},dict(RGB=rgb)) as exr: exr.write(str(env_path))
    camera="""
camera=Camera()
camera.position=float3(0,0.28,1.2)
camera.target=float3(0,0.28,0)
camera.up=float3(0,1,0)
camera.focalLength=35.
sceneBuilder.addCamera(camera)
"""
    background="""
mat=StandardMaterial('Offscreen')
sceneBuilder.addMeshInstance(sceneBuilder.addNode('Offscreen',Transform(translation=float3(1000,0,0))),sceneBuilder.addTriangleMesh(TriangleMesh.createCube(),mat))
"""+camera+f"sceneBuilder.envMap=EnvMap({env_path.as_posix()!r})\n"
    emitter="""
mat=StandardMaterial('Emitter')
mat.baseColor=float4(0,0,0,1)
mat.emissiveColor=float3(2,3,5)
mat.emissiveFactor=1.
sceneBuilder.addMeshInstance(sceneBuilder.addNode('Emitter',Transform(scaling=float3(100,1,100),rotationEulerDeg=float3(90,0,0))),sceneBuilder.addTriangleMesh(TriangleMesh.createQuad(),mat))
"""+camera
    scenes={'background':(background,[.25,.5,1.]),'primary-emitter':(emitter,[2.,3.,5.])}
    checks={}
    for name,(source,expected) in scenes.items():
        scene=assets/(name+'.pyscene')
        scene.write_text(source,encoding='utf-8')
        for trees in (1,32):
            cfg=bench.configuration(inputs['base'],'reuse','smoke')
            bench.no_reuse(cfg)
            cfg.update(scene=str(scene))
            cfg['options']['samplesPerPixel']=trees
            for k in ('maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces'): cfg['options'][k]=0
            folder=bench.launch(out,f'validation/{name}-{trees}',cfg,inputs)
            errors=[float(np.max(np.abs(image-np.asarray(expected)))) for image in bench.images(folder)]
            assert max(errors)<1e-5,(name,trees,errors)
            checks[f'{name}-{trees}']=dict(maxAbsoluteErrors=errors,expectedRGB=expected)
    scene=assets/'cornell-env.pyscene'
    scene.write_text((out/'cornell_box.pyscene').read_text()+f"\nsceneBuilder.envMap=EnvMap({env_path.as_posix()!r})\n",encoding='utf-8')
    arms={}
    for separate in (False,True):
        cfg=bench.configuration(inputs['base'],'reuse','smoke')
        bench.no_reuse(cfg)
        cfg['scene']=str(scene)
        cfg['options']['lightFieldOptions']['initialRISTarget']='Channel'
        cfg['options']['reSTIRPathTracingOptions']['sampleDI']=not separate
        folder=bench.launch(out,f'validation/env-partition-{int(separate)}',cfg,inputs)
        arms[separate]=bench.images(folder)
    deviations=[]
    for a,b in zip(arms[False],arms[True]):
        delta=np.abs(a.astype(np.float64)-b)
        assert np.all(delta<=2e-5+3e-5*np.abs(a)),float(delta.max())
        deviations.append(float(delta.max()))
    checks['environment-partition-equivalence']=dict(maxAbsoluteErrors=deviations)
    bench.write_json(out/'validation-emission.json',dict(passed=True,checks=checks,
        assets={str(x.relative_to(out)):bench.sha(x) for x in assets.iterdir() if x.is_file()}))
    print('EMISSION VALIDATION COMPLETE',flush=True)


if __name__=='__main__': main()
