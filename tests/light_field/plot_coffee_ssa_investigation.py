"""CPU-only saved-data analysis/figures for CoffeeMaker SSA. Never launches a renderer."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'output/coffeemaker-ssa-investigation'


def read(path):
    return json.loads(Path(path).read_text())


def coordinates(ids):
    pixel = ids // 3
    return pixel % 1440, pixel // 1440, ids % 3


def views(ids):
    """CPU reproduction of calibrated shader FP32 rounding, Continuous mode."""
    x, y, c = coordinates(ids)
    physical = (3*x+c).astype('f4')
    tilted = (3*y*np.float64(np.float32(.150359))).astype('f4')
    summed = (physical.astype('f8')+tilted.astype('f8')).astype('f4')
    numerator = (summed.astype('f8')-np.float64(np.float32(5.4876))).astype('f4')
    raw = (numerator.astype('f8')/np.float64(np.float32(18.449))).astype('f4')
    phase = (raw-np.floor(raw)).astype('f4')
    scaled = (66*phase.astype('f8')).astype('f4')
    return (33-scaled).astype('f4'), np.minimum(scaled.astype('i4'),65)


def cost_and_coverage():
    cases = [
        ('CoffeeMaker', ROOT/'output/coffeemaker-ssa-rgb-target/ssa', ROOT/'output/coffeemaker-ssa-rgb-target/results.json', .012366020899872604),
        ('CornellDiffuse6', ROOT/'output/ssa-rgb-target-control/b6/rgb', ROOT/'output/sss-aaa-rgb-target/b6/results.json', .018409167),
    ]
    result = {'cases': {}}
    for name, folder, summary, spacing in cases:
        d=read(folder/'diagnostic/samples.json')[0]
        m=d['neighbors'];r=read(summary)
        stages=r['stageGPUms'] if name=='CoffeeMaker' else r['arms']['ssa']['gpuStageMedianMs']
        count=np.array([[a['statistics'][k] for k in ('reuseForwardShifts','reuseReverseShifts')]
                        for a in read(folder/'quality/samples.json')[:-1]], dtype='f8')
        ids=np.fromfile(m['path'],dtype='<u4').reshape(3,m['sampleCount'],6).astype('i8')
        target=np.arange(m['sampleCount'])*m['sampleStride'];valid=ids!=0xffffffff
        tx,ty,tc=coordinates(target);tv,tbin=views(target)
        x,y,c=coordinates(ids);v,bins=views(ids)
        rounds=[]
        for n in range(3):
            mask=valid[n]
            arrays={'panelX':((3*x[n]+c[n])-(3*tx+tc)[:,None])/3.,
                    'rows':y[n]-ty[:,None], 'continuousViews':v[n]-tv[:,None]}
            means={k:float(abs(a[mask]).mean()) for k,a in arrays.items()}
            rounds.append(dict(round=n+1,meanAccepted=float(mask.sum(1).mean()),
                allSixFraction=float((mask.sum(1)==6).mean()),zeroFraction=float((mask.sum(1)==0).mean()),
                meanAbsoluteOffsets=means,
                p95AbsoluteOffsets={k:float(np.quantile(abs(a[mask]),.95)) for k,a in arrays.items()},
                sameChannelFraction=float((c[n]==tc[:,None])[mask].mean()),
                sameNominalViewBinFraction=float((bins[n]==tbin[:,None])[mask].mean()),
                meanAbsoluteCameraOriginOffset=spacing*means['continuousViews']))
        overlap={}
        for a,z in ((0,1),(0,2),(1,2)):
            counts=np.array([len((set(ids[a,i]) & set(ids[z,i]))-{0xffffffff}) for i in range(ids.shape[1])])
            overlap[f'{a+1} vs {z+1}']=dict(meanRepeatedIDs=float(counts.mean()),anyOverlapFraction=float((counts>0).mean()))
        result['cases'][name]=dict(frameMs=r['arms']['ssa']['frameMs'],stageGPUms=stages,
            meanActiveForwardShifts=float(count[:,0].mean()),meanActiveReverseShifts=float(count[:,1].mean()),
            meanActiveDirectedShifts=float(count.sum(1).mean()),
            shiftThroughputNanosecondsPerActiveDirectedShift=stages['LF path shifts']*1e6/count.sum(1).mean(),
            sampledTargets=m['sampleCount'],coverageSeed=d['seed'],rounds=rounds,overlap=overlap,
            sources={'results':str(summary),'diagnostic':str(folder/'diagnostic/samples.json'),
                     'quality':str(folder/'quality/samples.json'),'profile':str(folder/'profile/profile.json')})
    a=result['cases']['CoffeeMaker'];z=result['cases']['CornellDiffuse6']
    frame_delta=a['frameMs']-z['frameMs'];shift_delta=a['stageGPUms']['LF path shifts']-z['stageGPUms']['LF path shifts']
    result['comparison']=dict(frameIncreaseMs=frame_delta,shiftIncreaseMs=shift_delta,
        fractionOfFrameIncreaseInShiftStage=shift_delta/frame_delta,
        activeDirectedShiftCountRatio=a['meanActiveDirectedShifts']/z['meanActiveDirectedShifts'],
        shiftThroughputCostRatio=a['shiftThroughputNanosecondsPerActiveDirectedShift']/z['shiftThroughputNanosecondsPerActiveDirectedShift'])
    r=read(cases[0][2]);ssa=r['arms']['ssa'];pt=r['arms']['pt15'];break_even={}
    for k in ('RMSE','relRMSE'):
        ratio=(ssa['errors'][k]['mean']/pt['errors'][k]['mean'])**2
        t=pt['frameMs']/ratio
        break_even[k]=dict(requiredFrameMsAtFixedQuality=t,speedupFactor=ssa['frameMs']/t,
            requiredErrorReductionPercentAtFixedTime=100*(1-pt['errors'][k]['mean']/ssa['errors'][k]['mean']))
    result['timeErrorBreakEven']=break_even
    result['caveats']=[
        'GPU profile and eight-seed active-shift counts are separate captures; normalized nanoseconds are aggregate throughput, not serial per-ray latency.',
        'Cornell frame time is fresh from SSS/AAA campaign; its stage profile is the saved six-bounce SSA control.',
        'Coffee RR is OFF; Cornell RR is ON. Materials, geometry and camera also differ. This is not a one-variable material-cost experiment.',
        'measureReuseSuccess was false; positive-shift fields are unmeasured zeros, not observed failures.',
        'Benchmark worker removed sampled compatibility hit positions/normals and EPI guides along with the large reservoir scratch export. No saved Jacobian/prefix-length/material-per-target distribution exists in these original captures.',
        'Selected IDs establish panel/view coverage only. They do not establish world-space hit proximity, reconnection success or reservoir ancestry.',
        'Same nominal view bin does not imply identical Continuous camera. No material attribution is made by this artifact.',
        'Break-even timing is time-error arithmetic at fixed measured quality, not a measured faster implementation or a promise about PT scaling.',
    ]
    (OUT/'cost-and-coverage.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def figure():
    data=read(OUT/'saved-image-analysis.json')
    with np.load(OUT/'error-maps.npz') as maps:
        reference=maps['reference']
        error={name:np.sqrt(np.mean(maps[name+'_mse'],axis=-1,dtype='f8')) for name in ('ssa','pt15')}
    plt.rcParams.update({'font.size':11,'axes.titlesize':12,'axes.labelsize':11,'font.family':'DejaVu Sans'})
    fig=plt.figure(figsize=(12.8,11.8),layout='constrained')
    gs=fig.add_gridspec(3,6,height_ratios=[2.05,1.0,.23])
    image_axes=[fig.add_subplot(gs[0,2*i:2*i+2]) for i in range(3)]
    image_axes[0].imshow(np.clip(reference/(1+reference),0,1)**(1/2.2),interpolation='nearest')
    image_axes[0].set_title('PT reference · 16,384 SPP\nCommon display tone map')
    norm=LogNorm(vmin=1e-3,vmax=.5)
    for ax,name,title in zip(image_axes[1:],('ssa','pt15'),('SSA · 111.481 ms','PT15 · 111.169 ms')):
        im=ax.imshow(error[name],cmap='magma',norm=norm,interpolation='nearest')
        ax.set_title(title+'\nPer-panel-pixel RMSE map')
    for ax in image_axes:ax.set_axis_off()
    bar=fig.colorbar(im,ax=image_axes[1:],fraction=.035,pad=.015,shrink=.9)
    bar.set_label('RMSE (linear radiance; shared log scale)')
    colors={'ssa':'#D55E00','pt15':'#0072B2'};labels={'ssa':'SSA','pt15':'PT15'}
    q=np.asarray(data['quantileLevels'][:-1]);tail=100*(1-q)
    lower_axes=[fig.add_subplot(gs[1,:3]),fig.add_subplot(gs[1,3:])]
    for ax,key,title,ylabel in zip(lower_axes,('absErrorQuantiles','relativeAbsErrorQuantiles'),
        ('Absolute-error tail','Relative-error tail'),('|estimate − reference|','|estimate − reference| / (reference + ε)')):
        for name in ('ssa','pt15'):
            vals=np.array([r[key][:-1] for r in data['arms'][name]['tailsPerSeed']])
            ax.plot(tail,vals.mean(0),'o-',color=colors[name],label=labels[name],lw=2,ms=4)
            ax.fill_between(tail,vals.min(0),vals.max(0),color=colors[name],alpha=.13)
        ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(60,.008)
        ax.set_xticks([50,10,1,.1,.01],labels=['50','10','1','0.1','0.01'])
        ax.set_xlabel('Physical subpixels exceeding this error (%)')
        ax.set_ylabel(ylabel);ax.set_title(title);ax.grid(True,which='both',alpha=.18);ax.legend(frameon=False)
    fig.suptitle('CoffeeMaker: SSA reduces typical error but has a heavier error tail',fontsize=16,fontweight='bold')
    caption=('Eight independent seeds. Curves: mean per-seed quantiles; bands: seed min–max.\n'
             'Maps average squared errors over seeds and the three physical subpixels at each panel pixel;\n'
             'this is not luminance scoring. ε = 0.01 × mean(reference). No material attribution is implied.')
    footer=fig.add_subplot(gs[2,:]);footer.set_axis_off()
    footer.text(.5,.45,caption,ha='center',va='center',fontsize=9,transform=footer.transAxes)
    fig.savefig(OUT/'coffee-error-and-tails.png',dpi=190,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/'coffee-error-and-tails.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)
    meta=dict(source=str(OUT/'error-maps.npz'),tailSource=str(OUT/'saved-image-analysis.json'),
        mapDefinition='sqrt(mean over physical R/G/B subpixels of mean over eight seeds squared error))',
        colourScale=dict(kind='log',minimum=.001,maximum=.5),
        referenceDisplay='Reinhard x/(1+x), then gamma1/2.2; display only',
        outputs=[str(OUT/'coffee-error-and-tails.png'),str(OUT/'coffee-error-and-tails.pdf')])
    (OUT/'figure-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    cost_and_coverage();figure()
    print(OUT/'cost-and-coverage.json')
    print(OUT/'coffee-error-and-tails.png')
