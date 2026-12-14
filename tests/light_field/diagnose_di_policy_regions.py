"""Read-only spatial error/variance reduction for the DI policy campaign."""
import numpy as np
import benchmark_di_policy_equal_time as b


def reduce(folder, reference, masks):
    mean=np.zeros_like(reference,dtype='f8');m2=np.zeros_like(mean);squared=np.zeros_like(mean)
    samples=b.read(folder/'samples.json')
    for n,row in enumerate(samples,1):
        image=b.rgb(folder/row['image']).astype('f8')
        delta=image-mean;mean+=delta/n;m2+=delta*(image-mean)
        squared+=(image-reference)**2
    mse=squared/len(samples);variance=m2/(len(samples)-1)
    regions={}
    for name,mask in masks.items():
        count=int(mask.sum())
        if not count:continue
        regions[name]=dict(components=count,fraction=count/reference.size,
            referenceMean=float(reference[mask].mean()),ensembleMean=float(mean[mask].mean()),
            meanFrameMSE=float(mse[mask].mean()),rmsOverSeeds=float(np.sqrt(mse[mask].mean())),
            fractionOfTotalSquaredError=float(mse[mask].sum()/mse.sum()),
            sampleVariance=float(variance[mask].mean()),ensembleMeanMSE=float(((mean-reference)[mask]**2).mean()))
    return dict(folder=str(folder),seeds=[x['seed'] for x in samples],regions=regions)


def main():
    references=b.read(b.OUT/'references.json');matches=b.read(b.OUT/'matching.json');out={}
    for kind,ref_meta in references.items():
        reference=np.load(ref_meta['path'])
        masks=dict(all=np.ones(reference.shape,dtype=bool),bright=reference>=10,other=reference<10)
        arms=[k for k in b.ARMS if k.startswith(kind)]
        labels=arms+[kind+'-pt'+str(matches[a]['ptSpp']) for a in arms]
        out[kind]={name:reduce(b.OUT/'quality'/name,reference,masks) for name in dict.fromkeys(labels)}
    b.write(b.OUT/'region-diagnosis.json',dict(
        definition='Physical components with reference >= 10; Cornell emitter radiance is (85,60,20). This brightness mask localizes the emitter region, not an altered primary quality metric. All main benchmark metrics still include the full image.',
        variance='Eight-seed unbiased sample variance per component, spatially averaged. Ensemble-mean MSE includes residual finite-seed noise; it is not a pure bias estimate.',
        results=out))
    for kind,rows in out.items():
        for name,r in rows.items():
            bright=r['regions']['bright'];other=r['regions']['other']
            print(name, 'bright MSE share',bright['fractionOfTotalSquaredError'],
                  'other RMS',other['rmsOverSeeds'], 'variance',r['regions']['all']['sampleVariance'])


if __name__=='__main__':main()
