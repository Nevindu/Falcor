"""Offline reference-half sensitivity for the completed SSA RGB-target control."""
import numpy as np
import benchmark_ssa_rgb_target as s

results={}
for depth in (3,6):
    base=s.OUT/f'b{depth}';r=s.b.read(base/'results.json');meta=r['reference']
    halves=[]
    for half in (0,1):
        inputs=[x for x in meta['inputs'] if x['half']==half]
        total=sum(x['spp'] for x in inputs);ref=None
        for x in inputs:
            assert s.b.sha(x['path'])==x['sha256']
            v=s.b.rgb(x['path']).astype('f8')*(x['spp']/total)
            ref=v if ref is None else ref+v
        halves.append(ref)
    names=['rgb']+[f'pt{r["matching"]["matched"]["rgb"]+extra}' for extra in (0,1)]
    score={name:[[],[]] for name in names}
    for name in names:
        folder=base/name/'quality';rows=s.b.read(folder/'samples.json')[:8]
        for row in rows:
            im=s.b.rgb(folder/row['image']).astype('f8')
            for half,ref in enumerate(halves):
                e=im-ref;den=ref+.01*ref.mean()
                score[name][half].append(dict(RMSE=float(np.sqrt(np.mean(e**2))),
                    relRMSE=float(np.sqrt(np.mean((e/den)**2))),MAPE=float(np.mean(abs(e)/den))))
    means={name:[{k:float(np.mean([v[k] for v in rows])) for k in s.KEYS} for rows in values] for name,values in score.items()}
    comparisons={}
    for name in names[1:]:
        comparisons[name]=[{k:100*(means['rgb'][half][k]/means[name][half][k]-1) for k in s.KEYS} for half in (0,1)]
    results[str(depth)]=dict(meanErrorsByReferenceHalf=means,rgbVsPTPercentByHalf=comparisons,
        note='Same saved eight seeds scored against each independent PT reference half. This tests reference sensitivity; each half has half the full-reference SPP.')
    print(depth,comparisons,flush=True)
s.b.write(s.OUT/'reference-half-sensitivity.json',results)
