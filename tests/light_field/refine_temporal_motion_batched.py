"""Finish reference refinement with identical seeds, amortizing scene loading.

Existing 2048-SPP chunks are retained. Remaining chunks for each independent half
are rendered in one process with double accumulation, then combined by SPP.
No renderer settings or test images are changed. A group rounds its mean to EXR
once, rather than once per 2048-SPP chunk; this arithmetic distinction is recorded.
"""
import time
import numpy as np
import benchmark_interlaced_temporal_motion as c


def seeds(frame, half, chunk):
    return [600000000 + 100000000*half + 1000000*frame + 1000000*chunk + 7919*i
            for i in range(32)]


def main():
    c.prepare()
    initial = c.b.read(c.OUT/'render-results.json')
    c.b.write(c.OUT/'render-results-before-batched-refine.json', initial)
    for scene in c.SOURCES:
        for frame in c.CHECKPOINTS:
            folder = c.OUT/'campaign'/scene/'references'
            meta_path = folder/f'frame-{frame}.json'
            old = c.b.read(meta_path)
            if old['spp'] >= 65536:
                continue
            relevant = [r for r in initial[scene]['rows'] if r['frame']==frame]
            if max(v for r in relevant for v in r['referenceNoiseFraction'].values()) <= .05:
                continue
            halves=[];inputs=[]
            for half in range(2):
                acc=None;done=0
                for chunk in range(16):
                    suffix = f'-chunk-{chunk}' if chunk else ''
                    p=folder/f'frame-{frame}-half-{half}{suffix}'
                    if not p.exists():
                        break
                    # A child of the stopped controller is allowed to finish.
                    deadline=time.monotonic()+120
                    while not (p/'completion.json').exists() and time.monotonic()<deadline:
                        time.sleep(1)
                    assert (p/'completion.json').exists(), f'Inspect unfinished reference: {p}'
                    expected=c.config(scene,'pt','reference',spp=64)
                    expected['poseMM']=frame-3;expected['seeds']=seeds(frame,half,chunk)
                    assert c.b.read(p/'settings.json')==expected
                    r=c.b.read(p/'reference.json');assert r['spp']==2048
                    path=p/r['image'];im=c.b.rgb(path).astype('f8')
                    acc=im if acc is None else acc+im;done+=1
                    inputs.append(dict(path=str(path),sha256=c.b.sha(path),half=half,chunk=chunk,spp=2048))
                if done<16:
                    cfg=c.config(scene,'pt','reference',spp=64);cfg['poseMM']=frame-3
                    cfg['seeds']=[s for chunk in range(done,16) for s in seeds(frame,half,chunk)]
                    p=c.launch(f'{scene}/references/frame-{frame}-half-{half}-chunks-{done}-15',cfg)
                    r=c.b.read(p/'reference.json');assert r['spp']==2048*(16-done)
                    path=p/r['image'];im=c.b.rgb(path).astype('f8')
                    acc=im*(16-done) if acc is None else acc+im*(16-done)
                    inputs.append(dict(path=str(path),sha256=c.b.sha(path),half=half,
                                       chunks=list(range(done,16)),spp=r['spp']))
                halves.append(acc/16)
            ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;den=ref+.01*ref.mean()
            path=folder/f'frame-{frame}-65536.npy';np.save(path,ref.astype('f4'))
            c.b.write(folder/f'frame-{frame}-{old["spp"]}.json',old)
            c.b.write(meta_path,dict(path=str(path),spp=65536,inputs=inputs,
                accumulation='Identical planned per-frame seeds; existing 2048-SPP chunks plus one double-accumulated group per remaining half, combined by SPP. Group means round to float EXR once.',
                noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),
                    relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den)))))
            print('REFERENCE_COMPLETE',scene,frame,65536,flush=True)
    c.analyze()
    print('BATCHED_REFERENCE_REFINEMENT_COMPLETE',flush=True)


if __name__=='__main__':
    main()
