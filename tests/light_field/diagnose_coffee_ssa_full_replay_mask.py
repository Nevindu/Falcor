"""Full-frame replay-presence mask without changing any physical RGB bits.

Privately tags the sign bit of the nonnegative final conditional channel. The
private resolve strips that bit before any RGB arithmetic and exports the
three channel tags through unused output alpha. A host readback saves alpha;
no production resource or shader is changed. All nine images per arm must
match the original benchmark bitwise before cohort analysis is accepted.
"""
import argparse
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_trees as t

b=t.b
OUT=t.OUT/'full-replay-mask'


def once(s,a,z):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,z)


def instrument(s):
    s=once(s,'void writeConditionalColor(uint id, float3 color)',
        'void writeConditionalColor(uint id, float3 color, bool coffeeReplay = false)')
    s=once(s,'gConditionalColor[id] = color[gLF.channel(id)];',
        'gConditionalColor[id] = asfloat(asuint(color[gLF.channel(id)]) | (coffeeReplay ? 0x80000000u : 0u));')
    s=once(s,'writeConditionalColor(id, central.integrand * central.weight);',
        'writeConditionalColor(id, central.integrand * central.weight, central.pathFlags.rcVertexLength() > 1 && central.integrand[gLF.channel(id)] * central.weight > 0.f);')
    s=once(s,'    float3 colorSum = 0.f;', '    float3 colorSum = 0.f;\n    bool coffeeReplay = false;')
    donor='            colorSum += lfDecoupledContribution(shifted.integrand, h, h * J * source.weight * (correction * mis));'
    s=once(s,donor,donor+'\n            coffeeReplay = coffeeReplay || (source.pathFlags.rcVertexLength() > 1 && lfDecoupledContribution(shifted.integrand, h, h * J * source.weight * (correction * mis))[gLF.channel(id)] > 0.f);')
    canonical='        colorSum += lfDecoupledContribution(central.integrand, h, h * 1.f * central.weight * centralMIS);'
    s=once(s,canonical,canonical+'\n        coffeeReplay = coffeeReplay || (central.pathFlags.rcVertexLength() > 1 && lfDecoupledContribution(central.integrand, h, h * 1.f * central.weight * centralMIS)[gLF.channel(id)] > 0.f);')
    s=once(s,'writeConditionalColor(id, colorSum / float(count + 1));',
        'writeConditionalColor(id, colorSum / float(count + 1), coffeeReplay);')
    return s


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    parent=b.read(t.BASE/'manifest.json')
    if (OUT/'manifest.json').exists():
        assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes'];return
    assert b.hashes(t.RUNTIME)==parent['runtimeHashes']
    shutil.copytree(t.RUNTIME,OUT/'runtime',ignore=b.IGNORE)
    root=OUT/'runtime/shaders'
    p=root/'ReSTIRPathTracing/LFReuse.cs.slang';p.write_text(instrument(p.read_text()))
    p=root/'RenderPasses/PathTracer/ResolveLightField.cs.slang';s=p.read_text()
    s=once(s,'float3 indirect = float3(gConditionalColor[id]);','float3 indirect = float3(asfloat(asuint(gConditionalColor[id]) & 0x7fffffffu));')
    s=once(s,'    gOutput[tid.xy] = float4(color, 1.f);',
        '''    uint coffeeMask = ((asuint(gConditionalColor[id]) >> 31) & 1u) |
        (((asuint(gConditionalColor[id+1]) >> 31) & 1u) << 1) |
        (((asuint(gConditionalColor[id+2]) >> 31) & 1u) << 2);
    gOutput[tid.xy] = float4(color, float(1u+coffeeMask));''')
    p.write_text(s)
    worker=once((t.BASE/'worker.py').read_text(),'graph.markOutput(output)',
        'graph.markOutput(output, TextureChannelFlags.RGBA)')
    (OUT/'worker.py').write_text(worker)
    b.write(OUT/'manifest.json',dict(camera=parent['camera'],runtimeHashes=b.hashes(OUT/'runtime'),
        parentRuntimeHashes=parent['runtimeHashes'],workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__),
        purpose='Full-frame positive final replay contribution mask,8seeds plus repeat,per physical channel. Sign bit removed before resolve RGB;unused alpha carries3bits. RGB parity required. No timing claim.'))
    shutil.copy2(__file__,OUT/'controller.py')


def analyze():
    result=b.read(t.OUT/'results.json');ref=np.load(result['reference']['path']);den=ref+.01*ref.mean()
    material=np.load(t.OUT.parent/'transport/primary-material-plus-one.npy')
    materials={m['index']+1:m['name'] for m in b.read(t.OUT.parent/'transport/validation.json')['materials']}
    validation=[];rows={a:b.read(OUT/a/'samples.json') for a in ('t1','t4')};stored={}
    for arm in rows:
        source=Path(result['arms'][arm]['folder']);original=b.read(source/'samples.json');stored[arm]=original
        assert len(rows[arm])==len(original)==9
        for i,(x,y) in enumerate(zip(rows[arm],original)):
            assert x['seed']==y['seed']
            assert np.array_equal(b.rgb(OUT/arm/x['image']).view('u4'),b.rgb(source/y['image']).view('u4')),(arm,i,'RGB changed')
            with b.OpenEXR.File(str(OUT/arm/x['image'])) as exr:
                alpha=exr.channels()['RGBA'].pixels[...,3].copy()
            assert np.isfinite(alpha).all() and ((alpha>=1)&(alpha<=8)&(alpha==np.round(alpha))).all()
            x['replayMask']=f'replay-mask-{i:02d}.u8'
            (alpha-1).astype('u1').tofile(OUT/arm/x['replayMask'])
            if i==8:assert (OUT/arm/x['replayMask']).read_bytes()==(OUT/arm/rows[arm][0]['replayMask']).read_bytes()
            validation.append(dict(arm=arm,seed=x['seed'],repeat=i==8,imageBitwiseIdentical=True))
    metrics={name:{} for name in materials.values()}
    for i in range(8):
        masks={};errors={}
        for arm in ('t1','t4'):
            row=rows[arm][i];packed=np.fromfile(OUT/arm/row['replayMask'],dtype='u1').reshape(2560,1440)
            assert packed.max()<=7
            masks[arm]=(packed[...,None] & np.array([1,2,4],dtype='u1'))!=0
            f=Path(result['arms'][arm]['folder']);errors[arm]=b.rgb(f/stored[arm][i]['image']).astype('f8')-ref
        for mid,name in materials.items():
            mm=material==mid
            populations={'all':mm,'t1 replay':mm&masks['t1'],'t1 no replay':mm&~masks['t1'],
                't4 replay':mm&masks['t4'],'t4 no replay':mm&~masks['t4'],
                'both replay':mm&masks['t1']&masks['t4'],'either replay':mm&(masks['t1']|masks['t4'])}
            for label,mask in populations.items():
                n=int(mask.sum())
                if not n:continue
                row=dict(seed=rows['t1'][i]['seed'],count=n,populationFraction=float(n/mm.sum()))
                for arm,e in errors.items():
                    se=e*e;row[arm]=dict(SSE=float(se[mask].sum()),MSE=float(se[mask].mean()),relSSE=float(((e/den)**2)[mask].sum()),
                        squaredErrorShare=float(se[mask].sum()/se[mm].sum()) if se[mm].sum()>0 else None)
                metrics[name].setdefault(label,[]).append(row)
    summaries={}
    for name,groups in metrics.items():
        summaries[name]={}
        for label,rr in groups.items():
            n=sum(x['count'] for x in rr);allcount=sum(x['count'] for x in groups['all'])
            q=dict(populationFraction=n/allcount,count=n)
            for arm in ('t1','t4'):
                sse=sum(x[arm]['SSE'] for x in rr);total=sum(x[arm]['SSE'] for x in groups['all'])
                q[arm]=dict(RMSE=float(np.sqrt(sse/n)),relRMSE=float(np.sqrt(sum(x[arm]['relSSE'] for x in rr)/n)),
                    materialMSEshare=sse/total if total>0 else None)
            q['RMSEChangePercent']=100*(q['t4']['RMSE']/q['t1']['RMSE']-1) if q['t1']['RMSE'] else None
            summaries[name][label]=q
    # The full mask must reproduce the earlier rich cohort classification exactly.
    richcheck=[]
    for arm in ('t1','t4'):
        folder=t.OUT.parent/'transport' if arm=='t1' else t.OUT/'transport'
        d=dict(np.load(folder/'records.npz'));ids=d['target_targetID'][0,-1].astype('i8')
        ch=ids%3
        shifted=np.stack([d['donor_shifted'+c][:,-1] for c in 'RGB'],-1)
        physical=np.take_along_axis(shifted,np.broadcast_to(ch[None,:,None,None],shifted.shape[:-1]+(1,)),-1)[...,0]
        pos=(physical>0)&(d['donor_jacobian'][:,-1]>0)&(d['donor_sourceWeight'][:,-1]>0)&(d['donor_forwardMIS'][:,-1]>0)&(d['donor_correction'][:,-1]>0)
        canonical=np.stack([d['target_central'+c][:,-1] for c in 'RGB'],-1)
        cp=np.take_along_axis(canonical,np.broadcast_to(ch[None,:,None],canonical.shape[:-1]+(1,)),-1)[...,0]
        cm=(cp>0)&(d['target_centralWeight'][:,-1]>0)&(d['target_centralMIS'][:,-1]>0)&(d['target_rcVertexLength'][:,-1]>1)
        expected=np.any(pos&(d['donor_rcVertexLength'][:,-1]>1),-1)|cm
        for i in range(2):
            packed=np.fromfile(OUT/arm/rows[arm][i]['replayMask'],dtype='u1')
            actual=(packed[ids//3] & (1 << ch))!=0
            assert np.array_equal(actual,expected[i]),'Full mask differs from reconstructed rich cohort'
            richcheck.append(dict(arm=arm,seed=rows[arm][i]['seed'],richCohortMaskExact=True))
    b.write(OUT/'results.json',dict(validation=validation,richValidation=richcheck,reference=result['reference'],
        perSeed=metrics,summaries=summaries,limitations='Presence of positive final replayed contribution,not a causal variance decomposition. Eight seeds,all native physical subpixels;each mask cohort is scored with both arms. Dynamic cohorts alone cannot measure improvement because membership changes. No performance claim for instrumented runs.'))
    print('Full masks passed;Floor:',summaries['Floor'],flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');a=ap.parse_args();b.OUT=OUT
    if a.analyze:analyze();return
    if not a.run:ap.error('Explicit --run required')
    prepare()
    for arm in ('t1','t4'):b.launch(arm,t.cfg(arm),runtime=OUT/'runtime')
    analyze()

if __name__=='__main__':main()
