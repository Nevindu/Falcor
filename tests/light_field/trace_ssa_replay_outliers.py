"""Targeted immutable-runtime ancestry diagnostics for observed replay outliers."""
import argparse,copy,shutil
from pathlib import Path
import numpy as np
import diagnose_textured_ssa_categories as d
import epi_transport_probe as p
from single_view_equal_time import read,write,rgb,sha

PRIOR=Path('D:/Falcor9-Benchmarks/textured-cornell-ssa-shift-categories/20261109T125406003145Z')
original_instrument=d.instrument

def instrument(s,targets):
    s=original_instrument(s)
    start=s.index('    uint sample = id / 6200u;')
    end=s.index('    uint roundWords',start)
    # Sorted binary search avoids a long chain in every quilt thread.
    arr=', '.join(str(int(x))+'u' for x in targets)
    s=s[:start]+f'''    static const uint targets[{len(targets)}] = {{ {arr} }};
    uint lo=0u,hi={len(targets)}u;
    while(lo<hi) {{ uint mid=(lo+hi)/2u; if(targets[mid]<id) lo=mid+1u; else hi=mid; }}
    if(lo>={len(targets)}u || targets[lo]!=id) return false;
    uint sample=lo;
'''+s[end:]
    s=d.once(s,'gNeighborDiagnostic[epiProbeBase + 14u] = asuint(result.M);','gNeighborDiagnostic[epiProbeBase + 14u] = asuint(result.M);\n        gNeighborDiagnostic[epiProbeBase + 15u] = result.initRandomSeed;')
    return s

def decode(row,targets):
    capacity=row['neighbors']['sampleCount']*6
    a=np.fromfile(row['neighbors']['path'],dtype='<u4').reshape(3,capacity)[:,:len(targets)*d.RW].reshape(3,len(targets),d.RW)
    assert np.all(a[:,:,0]==p.MAGIC) and np.all(a[:,:,1]==targets)
    h=d.fields(a[:,:,:16],p.HEADER);n=d.fields(a[:,:,16:].reshape(3,len(targets),6,20),d.SLOT)
    return h,n

def main(out):
    out.mkdir(exist_ok=True);seed=27497006
    rows=read(PRIOR/'full/category2/glossy/samples.json');row=next(x for x in rows if x['seed']==seed)
    im=rgb(PRIOR/'full/category2/glossy'/row['image']);y=(im@np.array([.2126,.7152,.0722])).ravel()
    mask=np.load(d.ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].ravel();y[mask]=0
    top=np.argsort(y)[-8:][::-1];targets=np.sort(top.astype('u4'))
    write(out/'plan.json',dict(seed=seed,topTargets=top.tolist(),topY=y[top].tolist(),sourceRun=str(PRIOR),method='Trace eight largest full-replay component pixels in maximum-outlier seed; expand all candidate ancestors through three reuse rounds; preserve original HDR and RNG. Untimed.',controllerSHA256=sha(Path(__file__))))
    shutil.copy2(__file__,out/'controller.py')
    for stage in range(3):
        folder=out/f'ancestry{stage}';folder.mkdir(exist_ok=True)
        d.instrument=lambda s:instrument(s,targets)
        e=d.Experiment(folder);cfg=e.cfg('glossy',[seed]);cfg['captureHDR']=True
        f=e.launch('glossy',cfg);row=read(f/'samples.json')[0]
        h,n=decode(row,targets)
        old=next(x for x in read(d.RUNS['glossy']/'analysis/full-scores.json')['arms']['SSA']['perSeed'] if x['seed']==seed)
        assert np.array_equal(rgb(f/row['image']),rgb(old['source']['path'])),'HDR parity'
        np.savez_compressed(folder/'records.npz',targets=targets,**{'h_'+k:v for k,v in h.items()},**{'n_'+k:v for k,v in n.items()})
        write(folder/'verified.json',dict(HDRBitwise=True,targets=targets.tolist(),seed=seed))
        # Only rounds before the final merge are needed to reconstruct ancestry.
        targets=np.unique(np.concatenate([targets,n['sourceID'][1:].ravel()]))
        targets=targets[targets<4092**2]
        if stage < 2: assert len(targets)*136<=65300*6
        print('Verified stage',stage,'next target count',len(targets),flush=True)
    write(out/'capture-completion.json',dict(complete=True,stages=3,seed=seed,topTargets=top.tolist()))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);main(a.parse_args().out)
