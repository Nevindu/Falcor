"""Extend newly rendered references when estimated noise exceeds the declared 5% gate."""
import shutil
import numpy as np
import benchmark_lf_baseline_ablation as b


def main():
    for level in b.SCALES:
        while not b.read(b.OUT/level/'results.json')['referencePasses5Percent']:
            root=b.OUT/f'references/{level}';meta=b.read(root/'metadata.json');spp=meta['spp']
            if spp>=65536:
                b.status('Reference remains limited; preserve and report '+level,referenceSPP=spp)
                break
            chunks=spp//16384
            # The historical full reference has no local half images. If its
            # noise gate fails, make fresh independent halves at the new budget.
            first_chunk=0 if level=='full' and not (root/'half-0/completion.json').exists() else chunks
            for half in range(2):
                for chunk in range(first_chunk,2*chunks):
                    seeds=[50000000+half*100000000+1000003*i for i in range(128*chunk,128*(chunk+1))]
                    name=f'half-{half}' if chunk==0 else f'half-{half}-chunk-{chunk}'
                    b.launch(f'references/{level}/{name}',b.config(level,'pt','reference',spp=64,seeds=seeds))
            halves=[]
            for half in range(2):
                total=None
                for chunk in range(2*chunks):
                    f=root/(f'half-{half}' if chunk==0 else f'half-{half}-chunk-{chunk}')
                    im=b.rgb(f/b.read(f/'reference.json')['image']).astype('f8')
                    total=im if total is None else total+im
                halves.append(total/(2*chunks))
            reference=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2
            eps=.01*reference.mean();denom=reference+eps
            shutil.copy2(root/'metadata.json',root/f'metadata-{spp}spp.json')
            shutil.copy2(root/'reference.npy',root/f'reference-{spp}spp.npy')
            np.save(root/'reference.npy',reference)
            b.write(root/'metadata.json',dict(spp=2*spp,path=str(root/'reference.npy'),sha256=b.sha(root/'reference.npy'),
                noise=dict(rmse_subpixel=float(np.sqrt(np.mean(noise*noise))),
                    relrmse_subpixel=float(np.sqrt(np.mean((noise/denom)**2))),mape_subpixel=float(np.mean(abs(noise)/denom))),
                estimator=f'A,B independent {spp}-SPP averages; R=(A+B)/2; noise=(A-B)/2',epsilon=float(eps),
                reason='Estimated reference noise exceeded 5% of smallest measured error; quality seeds and timings unchanged.'))
            b.analyze_level(level)


if __name__=='__main__':main()
