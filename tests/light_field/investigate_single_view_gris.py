"""Non-destructive diagnostics of the completed single-view GRIS comparison.

All new render outputs live under investigation-gris; original results and
timings are read-only. New timings are exploratory, not a matched-time claim.
"""
import argparse
import statistics
from pathlib import Path
import numpy as np
from single_view_equal_time import Campaign, read, write, rgb

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / 'build/single-view-restir-equal-time/20261012-cornell'
OUT = CAMPAIGN / 'investigation-gris'
LUMA = np.array([.299,.587,.114])

class Investigation(Campaign):
    def progress(self, message, **extra):
        write(OUT/'progress.json',dict(message=message,**extra))
        print(message,flush=True)

def metrics(image, reference):
    e=image-reference
    y=e@LUMA
    ry=reference@LUMA
    den=reference+.01*reference.mean()
    # Euclidean RGB-error decomposition into the scalar-target direction and
    # its orthogonal plane. This is not a perceptual colour-difference metric.
    mse=float(np.mean(e*e))
    parallel=float(np.mean(y*y)/(3*np.dot(LUMA,LUMA)))
    return dict(RMSE=mse**.5,relRMSE=float(np.sqrt(np.mean((e/den)**2))),
                MAPE=float(np.mean(np.abs(e)/den)), luminanceRMSE=float(np.sqrt(np.mean(y*y))),
                grayscaleDenominatorMAPE=float(np.mean(np.abs(e)/(ry[...,None]+.01*ry.mean()))),
                targetOrthogonalErrorFraction=1-parallel/mse,
                meanRGB=image.mean(axis=(0,1)).tolist())

def summarize(folder,ref):
    rows=[]
    for sample in read(folder/'samples.json'):
        rows.append(dict(seed=sample['seed'],**metrics(rgb(folder/sample['image']).astype(np.float64),ref)))
    return dict(folder=str(folder),n=len(rows),perSeed=rows,
                mean={k:statistics.mean(x[k] for x in rows) for k in rows[0] if k not in ('seed','meanRGB')})

def main(render,followup=False):
    OUT.mkdir(exist_ok=True)
    c=Investigation(CAMPAIGN)
    ref=np.load(CAMPAIGN/'reference/16384/reference.npy')
    if (OUT/'original-colour-analysis.json').exists():
        original=read(OUT/'original-colour-analysis.json')
    else:
        original={}
        for trees in (1,32):
            comp=read(CAMPAIGN/f'timing-v2/trees-{trees}/comparison.json')
            for name,folder in comp['quality'].items():
                original[f'{trees}-{name}']=summarize(CAMPAIGN/folder,ref)
        write(OUT/'original-colour-analysis.json',original)
    for name,r in original.items(): print(name,r['mean'],flush=True)
    if not render and not followup:return
    specs=[
        ('initial-1',1,dict(useSpatialResampling=False)),
        ('initial-32',32,dict(useSpatialResampling=False)),
        ('radius10-32',32,dict(spatialGatherRadius=10)),
        ('separateDI-32',32,dict(sampleDI=False,spatialGatherRadius=10)),
        ('reconnection-32',32,dict(sampleDI=False,spatialGatherRadius=10,shiftMapping='Reconnection')),
        ('decoupled-32',32,dict(useDecoupledShading=True,spatialGatherRadius=10)),
    ]
    if followup:
        specs=[
            ('decoupled-1-radius8',1,dict(useDecoupledShading=True)),
            ('separateDI-decoupled-32',32,dict(sampleDI=False,useDecoupledShading=True,spatialGatherRadius=10)),
        ]
    results={}
    for name,trees,overrides in specs:
        cfg=c.config(True,trees,'quality',seeds=c.plan['qualitySeeds'][:8 if followup else 4])
        cfg['options']['reSTIRPathTracingOptions'].update(overrides)
        folder=c.worker('investigation-gris/'+name+'/quality',cfg)
        result=summarize(folder,ref)
        cfg=c.config(True,trees,'timing')
        cfg['options']['reSTIRPathTracingOptions'].update(overrides)
        medians=[]
        for repeat in range(3 if followup else 1):
            label='timing-r'+str(repeat) if followup else 'timing'
            timing=c.worker('investigation-gris/'+name+'/'+label,cfg)
            medians.append(statistics.median(read(timing/'timing.json')['samplesMs']))
        result['processMedianMs']=medians
        result['exploratoryMedianMs']=statistics.median(medians)
        result['overrides']=overrides
        results[name]=result
        write(OUT/('followup-results.json' if followup else 'ablation-results.json'),results)
        print(name,result['mean'],'ms',result['exploratoryMedianMs'],flush=True)
    c.progress('Diagnostic renders complete')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--render',action='store_true');p.add_argument('--followup',action='store_true')
    a=p.parse_args();main(a.render,a.followup)
