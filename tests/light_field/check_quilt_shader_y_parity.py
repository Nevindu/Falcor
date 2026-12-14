"""Measure pointwise shader-luminance differences without hiding tolerance failures."""
import argparse
from pathlib import Path
import numpy as np
from analyze_quilt_chromatic_noise import CAMPAIGN,OUT,W
from single_view_equal_time import read,write,rgb,sha

def captures(arm):
    if arm=='TSSA-8':return {r['seed']:Path(r['path']) for r in read(CAMPAIGN/'analysis/scores.json') if r['arm']==arm and r['frame']==90}
    folder=CAMPAIGN/'analysis/red-speckle-investigation/controls/quality'/arm
    return {r['seed']:folder/r['frames'][0]['image'] for r in read(folder/'trajectories.json')}

def main(a,b):
    left,right=captures(a),captures(b);seeds=sorted(set(left)&set(right));assert len(seeds)==8
    rows=[];ref=np.load(CAMPAIGN/'reference/pose-061/mean.npy',mmap_mode='r');yr=ref@W
    for i,seed in enumerate(seeds):
        xa=rgb(left[seed]).astype('f8')@W;xb=rgb(right[seed]).astype('f8')@W;d=xa-xb;ad=abs(d)
        amse=float(np.mean((xa-yr)**2));bmse=float(np.mean((xb-yr)**2));diffmse=float(np.mean(d*d))
        rows.append(dict(seed=seed,left=str(left[seed]),right=str(right[seed]),maxAbsDifference=float(ad.max()),
            absDifferenceQuantiles=np.percentile(ad,[50,90,99,99.9,99.99,100]).tolist(),
            RMSEDifference=float(np.sqrt(diffmse)),leftYMSE=amse,rightYMSE=bmse,
            differenceMSEOverMeanYMSE=diffmse/((amse+bmse)/2),
            fractionWithinConditionalTolerance=float(np.mean(ad<=2e-5+5e-5*abs(xb))),
            fractionWithin1e_5=float(np.mean(ad<=1e-5))))
        print(a,b,i+1,'maxAbs',rows[-1]['maxAbsDifference'],'RMSE',rows[-1]['RMSEDifference'],flush=True)
    result=dict(left=a,right=b,seeds=seeds,shaderY=W.tolist(),comparisons=rows,
        allWithinConditionalTolerance=all(r['fractionWithinConditionalTolerance']==1 for r in rows),
        maxAbsDifference=max(r['maxAbsDifference'] for r in rows),meanRMSEDifference=float(np.mean([r['RMSEDifference'] for r in rows])),
        scriptSHA256=sha(Path(__file__)))
    write(OUT/f'shader-y-parity-{a}-{b}.json',result)
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('left');p.add_argument('right');a=p.parse_args();main(a.left,a.right)
