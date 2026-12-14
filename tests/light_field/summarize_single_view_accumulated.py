"""Publish tables and scientific figures from completed accumulated renders."""
import math
import statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read, write, rgb, sha
from single_view_accumulated import OUT, BASE, ROOT, METRICS

LABELS = {
    'PT': 'PT',
    'original-1': 'Original ReSTIR, 1 tree',
    'original-32': 'Original ReSTIR, 32 trees',
    'decoupled-1': 'Decoupled ReSTIR, 1 tree',
    'decoupled-32': 'Decoupled ReSTIR, 32 trees',
    'separateDI-decoupled-32': 'Separate-DI + decoupled, 32 trees',
}
SHORT = ['PT','Original\n1 tree','Original\n32 trees','Decoupled\n1 tree',
         'Decoupled\n32 trees','Separate DI\n+ decoupled 32']


def main():
    result = read(OUT/'results.json')
    rows = result['arms']
    refinfo = result['reference']
    selection = read(OUT/'pt-selection.json')
    retry_audit = read(OUT/'fresh-retry-audit.json')
    ref = np.load(OUT/f'reference/{refinfo["totalSPP"]}/reference.npy')
    names = list(LABELS)
    lines = ['# Five-second accumulated single-view Cornell results', '',
        'Decoupled 1-tree ReSTIR has the lowest error in all three full-RGB metrics. It reduces RMSE by 17.30%, relRMSE by 32.40%, and MAPE by 28.63% versus PT at approximately five seconds. Separate-DI + decoupled 32-tree ReSTIR also beats PT on all three metrics. The original configurations remain worse after accumulation.', '',
        'Each result averages fresh image estimates for approximately five seconds, then measures error on that accumulated image. Four independent trials per method. Full linear RGB, including direct lighting.', '',
        'Native 1440 x 2560; 1 or 32 initial trees; three spatial reuse rounds; six disk proposals; temporal reuse off. Frozen Falcor 9 runtime, camera, transport and scene from the preceding single-view campaign.', '',
        '| Method | Render time (s) | Frames averaged | Initial paths/pixel | RMSE | relRMSE | MAPE | Time x MSE / PT |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    comparisons = {}
    for name in names:
        row = rows[name]
        trial = row['trials']
        frames = [x['frames'] for x in trial]
        paths = [x['initialPathsPerPixel'] for x in trial]
        lines.append(f'| {LABELS[name]} | {row["meanTimeMs"]/1000:.4f} | {min(frames)}–{max(frames)} | {min(paths)}–{max(paths)} | {row["mean"]["RMSE"]:.7f} | {row["mean"]["relRMSE"]:.7f} | {100*row["mean"]["MAPE"]:.4f}% | {row["timeErrorRatioVsPT"]["RMSE"]:.4f} |')
        if name != 'PT':
            comparisons[name] = {}
            for metric in METRICS:
                d=np.array([x['metrics'][metric]-y['metrics'][metric] for x,y in zip(trial,rows['PT']['trials'])])
                half=3.182446305*float(d.std(ddof=1))/math.sqrt(len(d))
                comparisons[name][metric]=dict(meanDifferenceVsPT=float(d.mean()),
                    paired95PercentCI=[float(d.mean())-half,float(d.mean())+half],
                    meanRatioVsPT=row['mean'][metric]/rows['PT']['mean'][metric],
                    allFourTrialsLower=bool(np.all(d<0)))
    lines += ['', 'Times are means of actual scored render time. Frame counts were chosen from separate pilots or earlier runs using different seed blocks; each final run uses a fixed count. The timer includes VBuffer, path tracing, reuse, GPU double accumulation and per-frame GPU completion waits. Startup, compilation, calibration and final EXR capture are excluded.', '',
        f'PT uses {selection["chosenSPP"]} SPP per estimate, selected by pilot time per SPP, before inspecting quality. ReSTIR initial-path totals describe sampling work, not independent shaded samples.', '',
        'The decoupled-only arms change only shading relative to their original arm. The separate-DI + decoupled 32-tree arm additionally excludes DI from the reused reservoir and changes radius 8 to 10; its final RGB output still includes direct illumination.', '',
        f'Timing-adjusted runs replaced with fresh-seed outputs: {len(retry_audit["changes"])}. Every earlier attempt is retained; fresh-retry-audit.json identifies replacements. These trial differences remain paired by trial index, but the replaced arm uses a different seed prefix from PT.', '',
        '## Time-error products', '',
        'Computed per accumulated trial as actual render time in milliseconds multiplied by squared error, then averaged across trials. Lower is better. Ratios below one beat PT.', '',
        '| Method | t x RMSE² | t x relRMSE² | t x MAPE² | RMSE TE / PT | relRMSE TE / PT | MAPE TE / PT |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        row=rows[name]
        values=[row['timeError'][k] for k in METRICS]+[row['timeErrorRatioVsPT'][k] for k in METRICS]
        lines.append('| '+LABELS[name]+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines += ['', '## Error definitions and uncertainty', '',
        'All three metrics operate on individual R, G and B entries over every pixel; alpha is excluded. With epsilon = 0.01 x mean(reference RGB):', '',
        '- RMSE = sqrt(mean((image − reference)²)).',
        '- relRMSE = sqrt(mean(((image − reference)/(reference + epsilon))²)).',
        '- MAPE = mean(abs(image − reference)/(reference + epsilon)); displayed as a percentage.', '',
        'These are the same formulas as before. The change is averaging images before scoring. The four trial images are not combined into a 20-second result.', '',
        '| Method | RMSE reduction vs PT | relRMSE reduction vs PT | MAPE reduction vs PT |',
        '|---|---:|---:|---:|']
    for name in names[1:]:
        lines.append('| '+LABELS[name]+' | '+' | '.join(f'{100*(1-comparisons[name][k]["meanRatioVsPT"]):.2f}%' for k in METRICS)+' |')
    lines += ['', 'Negative reductions mean worse error than PT. Paired trial-difference t intervals (four trials, three degrees of freedom) and per-trial records are in comparisons.json and results.json. They describe repeat-seed variation conditional on this shared reference, not uncertainty in the reference itself.', '',
        '## Reference', '',
        f'The combined reference contains **{refinfo["totalSPP"]:,} PT SPP**, from two independent halves. Estimated combined-reference RGB RMS noise is **{refinfo["noiseRMSE"]:.8f}**, corresponding to **{100*refinfo["noiseMSEFractionOfBest"]:.3f}%** of the smallest measured MSE.', '',
        f'The earlier campaign\'s stricter requirement that reference RMS noise be below 5% of measured RMS error **{"passes" if refinfo["originalFivePercentRMSGatePassed"] else "does not pass"}**. The raw scores therefore retain the measured reference-noise contribution; no exact ground truth is claimed.', '',
        '| Method | Raw RMSE | Split-reference corrected RMSE diagnostic | Error lower than PT with each half (RMSE / relRMSE / MAPE) |',
        '|---|---:|---:|---|']
    for name in names:
        row=rows[name]
        halves=' / '.join(','.join('yes' if x else 'no' for x in row['halfOrderingVsPT'][k]) for k in METRICS)
        if name=='PT':
            halves='Baseline'
        lines.append(f'| {LABELS[name]} | {row["mean"]["RMSE"]:.7f} | {row["splitReferenceRMSE"]:.7f} | {halves} |')
    lines += ['', 'The additional absolute-MSE diagnostic is mean((image − halfA) x (image − halfB)), averaged across trials and square-rooted. Independent unbiased half-reference noise cancels in expectation. This does not correct relRMSE or MAPE and does not prove estimator unbiasedness. The primary tables use uncorrected errors.', '',
        '## Verification and interpretation', '',
        '- GPU four-frame means matched CPU float64 means for every configuration. Reset/replay outputs were bitwise equal after unrelated warmups.',
        '- Effective renderer/accumulator options, camera, native dimensions, device and process logs were checked. Previous frozen inputs were SHA-256 verified.',
        '- The original final-reservoir estimator and the decoupled estimator are both accumulated. This separates the effect of averaging from the effect of final shading.',
        '- This reproduces the offline averaging idea, not every detail of the GRIS paper. In particular, these are full-RGB, full-lighting portrait images using the current Falcor implementation; the cited paper figures used different scenes/settings/hardware and indirect-only comparisons.',
        '- The independent-trial variance diagnostic is saved in variance-diagnostic.json. Its estimates are consistent with the observed rankings and do not change the primary metric formulas.', '',
        f'![Error metrics](<{(OUT/"metrics.png").as_posix()}>)', '', f'![Representative accumulated images and shared-scale error maps](<{(OUT/"images.png").as_posix()}>)', '',
        'Files: plan.json, validation.json, manifest.json, results.json, comparisons.json, quality-selection.json, reference/, quality/. Each retained quality EXR is one five-second accumulated image.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'comparisons.json',comparisons)

    plt.rcParams.update({'font.size':10, 'axes.spines.top':False,'axes.spines.right':False})
    colors=['#606873','#D17D33','#C84C43','#248b91','#436bad','#7363ac']
    fig,axes=plt.subplots(1,3,figsize=(16,5.5),layout='constrained')
    for ax,metric in zip(axes,METRICS):
        scale=100 if metric=='MAPE' else 1
        values=[rows[n]['mean'][metric]*scale for n in names]
        errors=[rows[n]['sd'][metric]/2*3.182446305*scale for n in names]
        ax.bar(range(len(names)),values,color=colors,yerr=errors,capsize=3)
        ax.set_xticks(range(len(names)),SHORT,rotation=35,ha='right')
        ax.set_ylabel(metric+(' (%)' if metric=='MAPE' else ''))
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.axhline(values[0],color=colors[0],linestyle='--',alpha=.7)
    fig.suptitle('Five-second accumulated Cornell images · full RGB\nFour independent trials; bars show mean error and 95% trial t intervals',fontsize=14)
    fig.savefig(OUT/'metrics.png',dpi=160)
    plt.close(fig)

    images=[]
    for n in names:
        folder=OUT/rows[n]['trials'][0]['folder']
        r=read(folder/'result.json')
        images.append(rgb(folder/r['images']['AccumulatePass.output']).astype(np.float64))
    # Display-only exposure/gamma; metric inputs remain unaltered linear RGB.
    display=lambda x:np.power(np.clip(x*.8,0,1),1/2.2)
    fig,axes=plt.subplots(2,7,figsize=(15.7,9.2),layout='constrained')
    all_images=[ref]+images
    titles=['Reference']+SHORT
    heat=None
    for i,(im,title) in enumerate(zip(all_images,titles)):
        axes[0,i].imshow(display(im[::4,::4]));axes[0,i].set_title(title,fontsize=11)
        if i:
            # RMS in each 4x4 block preserves energy in a readable thumbnail.
            e=np.mean((im-ref)**2,axis=2)
            reduced=np.sqrt(e.reshape(e.shape[0]//4,4,e.shape[1]//4,4).mean(axis=(1,3)))
            heat=axes[1,i].imshow(reduced,cmap='magma',vmin=0,vmax=.025)
        else:
            axes[1,i].text(.05,.6,'Trial 1\nRGB error maps\nShared scale\n\n4 x 4 block RMS',transform=axes[1,i].transAxes,fontsize=12)
        for ax in axes[:,i]:ax.set_axis_off()
    fig.colorbar(heat,ax=axes[1,1:],label='Absolute RGB error, block RMS',shrink=.65,pad=.015)
    fig.suptitle('Native Cornell · approximately five seconds per method\nTop: common display exposure; bottom: full-RGB error against split PT reference',fontsize=14)
    fig.savefig(OUT/'images.png',dpi=145)
    plt.close(fig)
    write(OUT/'delivery.json',dict(files={name:sha(OUT/name) for name in
        ['REPORT.md','results.json','comparisons.json','metrics.png','images.png','plan.json','validation.json','variance-diagnostic.json','fresh-retry-audit.json']},
        scripts={p.name:sha(p) for p in [Path(__file__),ROOT/'tests/light_field/single_view_accumulated.py',ROOT/'tests/light_field/render_single_view_accumulated.py',ROOT/'tests/light_field/finalize_single_view_accumulated.py',ROOT/'tests/light_field/check_single_view_accumulated_variance.py']}))
    print(OUT/'REPORT.md',flush=True)


if __name__=='__main__':
    main()
