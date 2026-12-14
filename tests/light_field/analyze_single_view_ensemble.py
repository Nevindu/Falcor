"""Offline diagnostic: separate seed variation from error persisting in a mean.

The squared persistent component is an estimator conditional on a finite shared
reference; it is not proof of bias. No renderer or parameter search is run.
"""
import argparse
from pathlib import Path
import numpy as np
from single_view_equal_time import read, write, rgb


def analyze(root, spp):
    reference=np.load(root/f'reference/{spp}/reference.npy')
    rows=[]
    for trees in (1,32):
        config=read(root/f'timing-v2/trees-{trees}/comparison.json')
        for method,relative in config['quality'].items():
            folder=root/relative
            records=read(folder/'samples.json')
            total=np.zeros_like(reference)
            mse_sum=0.
            means=[]
            for row in records:
                image=rgb(folder/row['image']).astype(np.float64)
                total+=image
                mse_sum+=float(np.mean((image-reference)**2))
                means.append(float(image.mean()))
            n=len(records)
            mse=mse_sum/n
            mean_mse=float(np.mean((total/n-reference)**2))
            variance=n/(n-1)*(mse-mean_mse)
            persistent=mean_mse-variance/n
            rows.append(dict(trees=trees,method=method,seeds=n,
                rmsOfSingleFrameErrors=float(np.sqrt(mse)),rmseOfEightSeedMean=float(np.sqrt(mean_mse)),
                estimatedPerFrameVariance=variance,estimatedPersistentSquaredError=persistent,
                estimatedPersistentRms=float(np.sqrt(max(0,persistent))),
                meanRGBBySeed=means,meanReferenceRGB=float(reference.mean())))
    write(root/f'ensemble-diagnostics-{spp}.json',dict(referenceSPP=spp,records=rows,
        note='Persistent error includes reference noise and finite-ensemble uncertainty; do not interpret it as a proved bias.'))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--reference-spp',type=int,default=16384)
    args=parser.parse_args()
    for row in analyze(args.root,args.reference_spp):
        print({k:row[k] for k in ('trees','method','rmsOfSingleFrameErrors','rmseOfEightSeedMean','estimatedPersistentRms')})
