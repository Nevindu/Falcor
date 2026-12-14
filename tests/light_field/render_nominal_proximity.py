"""Mogwai worker for the explicitly launched equal-count diagnostic."""
import os
import sys
import hashlib
from pathlib import Path
out=Path(os.environ['LF_PROXIMITY_OUT']).resolve()
sys.path.insert(0,str(out))
import nominal_proximity_experiment as experiment
import nominal_band_sweep as common
manifest=common.read(out/'manifest.json');config=common.read(out/'config.json');plan=common.read(out/'plan.json')
sys.path.insert(0,manifest['numpyPath'])
import numpy as np
from falcor import *

mode=os.environ['LF_PROXIMITY_MODE']
assert mode in ('plain','oracle','capture')
common.check_config(config)
graph=RenderGraph('NominalProximity')
renderer=createPass('PathTracer',config['options'])
graph.addPass(renderer,'PathTracer');graph.markOutput('PathTracer.color');m.addGraph(graph)
os.environ['LF_VERIFIED_EMISSION_ONLY']='1'
m.loadScene(config['scene']);m.resizeFrameBuffer(*config['dimensions'])
m.clock.pause();m.ui=False;m.profiler.enabled=False
camera=m.scene.camera
state={k:[getattr(camera,k).x,getattr(camera,k).y,getattr(camera,k).z] for k in ('position','target','up')}
state.update({k:getattr(camera,k) for k in ('aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius')})
assert state==manifest['camera'],'Camera differs from matching reference'
for index in range(m.scene.stats['materialCount']):
    mat=m.scene.get_material(index)
    assert ('Standard' if mat.name=='Light' else 'PBRTDiffuse') in str(mat.type)
    assert mat.emissive==(mat.name=='Light')
for i in range(3):renderer.fixedSeed=900000+i;m.renderFrame()
device=graph.get_output('PathTracer.color').device;device.wait()


def frame(seed):
    renderer.fixedSeed=int(seed);m.renderFrame();device.wait()
    image=np.asarray(graph.get_output('PathTracer.color').to_numpy())[...,:3]
    assert image.shape==(2560,1440,3) and np.isfinite(image).all()
    return hashlib.sha256(np.ascontiguousarray(image,dtype='<f4').tobytes()).hexdigest()


def capture(seed,folder):
    folder.mkdir(exist_ok=True);path=folder/f'{seed}.f32'
    # Same seed / no temporal reuse: validate that all forks and root sidecars leave
    # the normal production result unchanged. Each captured frame shares its S/S bank.
    renderer.captureLightFieldFinalFork(False);plain=frame(seed)
    renderer.captureLightFieldFinalFork(True);fork=frame(seed)
    assert plain==fork,'Fork changed the production image'
    meta=dict(renderer.writeLightFieldFinalFork(str(path)))
    assert meta['mode']=='nominal-proximity'
    meta.update(seed=int(seed),imageSHA256=plain,forkImageSHA256=fork,
        manifestID=common.identity(manifest),adapter=device.info.adapter_name)
    common.write(path.with_suffix('.json'),meta)
    _,head,inputs,emission=experiment.load_capture(path)
    assert np.all(head[...,0,2]==np.minimum(np.array([3,3,3,6,6,6])[:,None],head[...,0,3]))
    # Every arm shares the same canonical source and geometry. Verify recorded root/ID,
    # ratio and geometry, allowing only the canonical MIS weight to differ between arms.
    canonical=inputs[:,:,6].copy();canonical[:,:,0,0]=0
    assert np.array_equal(canonical.view('<u4'),np.broadcast_to(canonical[:1].view('<u4'),canonical.shape)), 'Prefix inputs changed between arms'
    assert np.array_equal(head[:,:,1:].view('<u4'),np.broadcast_to(head[:1,:,1:].view('<u4'),head[:,:,1:].shape))
    assert np.array_equal(head[:3,:,0,3],head[3:,:,0,3]),'Pool depends on requested K'
    assert np.all(np.diff(head[:3,:,0,3],axis=0)>=0),'Bands not nested'
    meta.update(passed=True,sharedCanonicalInputsBitwise=True)
    common.write(path.with_suffix('.json'),meta)
    return meta


if mode=='plain':
    common.write(out/'plain.json',dict(seed=plan['validationSeed'],imageSHA256=frame(plan['validationSeed'])))
elif mode=='oracle':
    meta=capture(plan['validationSeed'],out/'validation')
    assert meta['oracleEnabled']
    common.write(out/'oracle.json',meta)
else:
    for seed in plan['seeds']:
        common.check_space(out)
        path=out/f'captures/{seed}.json'
        if path.exists():
            old=common.read(path)
            assert old.get('passed') and old['manifestID']==common.identity(manifest)
            experiment.load_capture(path.with_suffix('.f32'))
            continue
        capture(seed,out/'captures')
        common.write(out/'progress.json',dict(completedSeed=seed,phase='capture'))
        print('CAPTURED',seed,flush=True)
exit()
