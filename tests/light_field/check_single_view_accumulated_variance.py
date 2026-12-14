"""Diagnose repeat-image variance without changing the primary error formulas."""
import numpy as np
from single_view_equal_time import read,write,rgb
from single_view_accumulated import OUT


def main():
    results=read(OUT/'results.json')
    refinfo=results['reference']
    reference=np.load(OUT/f'reference/{refinfo["totalSPP"]}/reference.npy')
    output={}
    for arm,row in results['arms'].items():
        mean=None
        m2=None
        for n,trial in enumerate(row['trials'],1):
            folder=OUT/trial['folder']
            saved=read(folder/'result.json')
            image=rgb(folder/saved['images']['AccumulatePass.output']).astype(np.float64)
            if mean is None:
                mean=image.copy()
                m2=np.zeros_like(mean)
            else:
                delta=image-mean
                mean+=delta/n
                m2+=delta*(image-mean)
        noise_mse=float(np.mean(m2/(n-1)))
        group_mean_mse=float(np.mean((mean-reference)**2))
        excess=group_mean_mse-noise_mse/n-refinfo['noiseRMSE']**2
        output[arm]=dict(trials=n,betweenTrialNoiseRMSE=noise_mse**.5,
            betweenTrialNoiseMSE=noise_mse,trialGroupMeanMSE=group_mean_mse,
            expectedGroupMeanNoiseMSE=noise_mse/n+refinfo['noiseRMSE']**2,
            estimatedSquaredBiasUnclamped=excess,
            caveat='Finite-trial diagnostic; negative estimated squared bias is possible. This is not a proof of unbiasedness. Primary results score each five-second image separately.')
        del mean,m2,image
    write(OUT/'variance-diagnostic.json',output)
    for arm,row in output.items():
        print(arm,row['betweenTrialNoiseRMSE'],row['estimatedSquaredBiasUnclamped'],flush=True)


if __name__=='__main__':
    main()
