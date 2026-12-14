"""Offline shared-scale figures from a completed single-view campaign."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read, rgb, write, sha


def plot(root):
    root = root.resolve()
    results = read(root/'results.json')
    reference = np.load(root/f'reference/{results["referenceSPP"]}/reference.npy')
    epsilon = results['epsilon']
    paths=[]
    for comparison in results['comparisons']:
        trees = comparison['trees']
        candidates = list(root.glob(f'timing-v2/trees-{trees}*/comparison.json'))
        matches = [read(p) for p in candidates if read(p)['status'] in ('accepted','unresolved-integer-boundary')]
        assert len(matches)==1, 'Need one reported comparison per tree count'
        config=matches[0]
        images=[reference]
        labels=[f'Reference ({results["referenceSPP"]} SPP)',f'ReSTIR, {trees} tree(s)',f'PT, {comparison["ptSpp"]} SPP']
        methods = ('reuse','pt','ptNext') if 'ptNext' in config['quality'] else ('reuse','pt')
        if 'ptNext' in config['quality']:
            labels.append(f'PT, {comparison["ptSpp"]+1} SPP (boundary)')
        for method in methods:
            folder=root/config['quality'][method]
            sample=read(folder/'samples.json')[0]
            assert sample['seed']==100000
            images.append(rgb(folder/sample['image']).astype(np.float64))
        fig,axes=plt.subplots(3,len(images),figsize=(3*len(images),13),layout='constrained')
        for col,(label,image) in enumerate(zip(labels,images)):
            display=(image/(1+image))**(1/2.2)
            axes[0,col].imshow(display[::4,::4]); axes[0,col].set_title(label)
            error=np.mean(np.abs(image-reference),axis=2)
            relative=np.mean(np.abs(image-reference)/(reference+epsilon),axis=2)
            a=axes[1,col].imshow(error[::4,::4],cmap='magma',vmin=0,vmax=.5)
            b=axes[2,col].imshow(relative[::4,::4],cmap='magma',vmin=0,vmax=.5)
            for row in range(3):
                axes[row,col].set_xticks([]); axes[row,col].set_yticks([])
        axes[0,0].set_ylabel('Shared display transform')
        axes[1,0].set_ylabel('Mean RGB absolute error')
        axes[2,0].set_ylabel('Mean RGB relative error')
        fig.colorbar(a,ax=axes[1,:],label='Absolute error (clipped at 0.5)',shrink=.55)
        fig.colorbar(b,ax=axes[2,:],label='Relative error (clipped at 0.5)',shrink=.55)
        fig.suptitle(f'Single-view Cornell: {trees}-tree comparison; seed 100000\n'
                     'Identical exposure; fixed error scales across both comparisons')
        path=root/f'comparison-{trees}-tree.png'
        fig.savefig(path,dpi=150); plt.close(fig)
        paths.append(path)
    write(root/'figures.json',dict(seed=100000,display='Reinhard RGB then gamma 1/2.2; identical exposure',
          absoluteErrorRange=[0,.5],relativeErrorRange=[0,.5],previewStride=4,
          hashes={p.name:sha(p) for p in paths}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    plot(parser.parse_args().root)
