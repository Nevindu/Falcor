"""Generate tables and scientific comparison figures from a completed quilt run."""
import argparse
import csv
import json
from pathlib import Path
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read, write, rgb


def report(out):
    scores=read(out/'quality-metrics.json')
    timing=read(out/'timings.json')
    reference=read(out/'reference.json')
    reference['processWallSeconds']=sum(read(p/'process-result.json')['seconds']
        for p in (out/'reference').glob('half*/batch*') if (p/'completion.json').exists())
    gate=read(out/'reference-noise-check.json')
    diagnostics=read(out/'diagnostics.json')
    device=read(out/'native-device-camera.json')['device']
    arms=['quilt8','quilt32','quilt66']
    pt_names=sorted((a for a in scores if a.startswith('pt')),key=lambda a:int(a[2:]))
    names=arms+pt_names
    labels={a:f'{a[5:]} views' for a in arms}
    labels.update({a:f'PT {a[2:]} spp' for a in pt_names})
    rows=[]
    for a in names:
        t=timing['reuse'][a] if a in arms else timing['pt'][a[2:]]
        s=scores[a]
        row=dict(method=labels[a],spp=1 if a in arms else int(a[2:]),
                 medianMs=t['medianMs'],p90Ms=t['p90Ms'],timingCV=t['processMedianCV'],
                 RMSE=s['RMSE'],relRMSE=s['relRMSE'],
                 timeMSE=t['medianMs']*st.mean(r['RMSE']**2 for r in s['samples']))
        rows.append(row)
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (out/'per-view-rmse.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['view']+[labels[a] for a in names])
        for v in range(66):writer.writerow([v]+[scores[a]['perViewRMSE'][v] for a in names])
    rng=np.random.default_rng(20261022)
    bootstrap=rng.integers(0,8,size=(20000,8))
    pairs={}
    for a in arms:
        for b in sorted(set(['quilt8','pt'+str(timing['matching'][a]['spp'])])-{a}):
            ea=np.array([s['RMSE']**2 for s in scores[a]['samples']])
            eb=np.array([s['RMSE']**2 for s in scores[b]['samples']])
            ratios=ea[bootstrap].mean(axis=1)/eb[bootstrap].mean(axis=1)
            pairs[a+'/'+b]=dict(mseRatio=float(ea.mean()/eb.mean()),
                pairedSeed95CI=np.percentile(ratios,[2.5,97.5]).tolist(),
                seedsWon=int((ea<eb).sum()))
    write(out/'paired-comparisons.json',pairs)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'quilt8':'#3578b5','quilt32':'#d27b20','quilt66':'#21966d'}
    fig,ax=plt.subplots(figsize=(11,4.3),layout='constrained')
    for a in names:
        ax.plot(range(66),scores[a]['perViewRMSE'],label=labels[a],color=colors.get(a,'#4e5358'),
                linestyle='-' if a in arms else '--',linewidth=1.7)
    ax.set(xlabel='Calibrated view index',ylabel='RGB RMSE (linear HDR)',
           title='Cornell quilt — radius 10 px, six proposals, temporal reuse off')
    ax.grid(alpha=.2);ax.legend(ncol=len(names))
    fig.savefig(out/'error-by-view.png',dpi=180);fig.savefig(out/'error-by-view.svg');plt.close(fig)
    images={'reference':rgb(out/'reference.exr')}
    images.update({a:rgb(out/scores[a]['samples'][0]['image']) for a in names})
    views=[0,32,65]
    def tile(image,v):
        y=(5-v//11)*682;x=(v%11)*372
        return image[y:y+682,x:x+372]
    def tone(x):return np.clip(x/(1+x),0,1)**(1/2.2)
    displayed=['reference']+names
    fig,axes=plt.subplots(len(displayed),3,figsize=(9,5.1*len(displayed)),squeeze=False)
    for i,a in enumerate(displayed):
        for j,v in enumerate(views):
            axes[i,j].imshow(tone(tile(images[a],v)));axes[i,j].axis('off')
            axes[i,j].set_title(('PT reference' if a=='reference' else labels[a])+f' · view {v}')
    fig.suptitle('Same seed, shared tone map: (L / (1 + L))^(1/2.2)',y=.997)
    fig.tight_layout();fig.savefig(out/'view-comparison.png',dpi=140);plt.close(fig)
    # Fixed ROI includes the box silhouettes, contact region, and surrounding wall.
    roi=(slice(280,650),slice(55,330))
    errs=[]
    for a in names:
        for v in views:
            errs.append(np.sqrt(np.mean((tile(images[a],v)[roi]-tile(images['reference'],v)[roi])**2,axis=2)))
    vmax=float(np.percentile(np.concatenate([x.ravel() for x in errs]),99))
    fig,axes=plt.subplots(len(names),3,figsize=(10,3.6*len(names)),squeeze=False,layout='constrained')
    for i,a in enumerate(names):
        for j,v in enumerate(views):
            im=axes[i,j].imshow(errs[i*3+j],cmap='magma',vmin=0,vmax=vmax)
            axes[i,j].axis('off');axes[i,j].set_title(labels[a]+f' · view {v}')
    fig.colorbar(im,ax=axes,label='Per-pixel RGB RMS error (linear HDR)',shrink=.65)
    fig.suptitle('Matched occlusion/contact crops · shared error scale · first seed')
    fig.savefig(out/'error-crops.png',dpi=150);plt.close(fig)
    lines=['# Quilt view-window ablation','',
        f"Cornell; 4092 × 4092; 66 rendered views; radius 10 per-view pixels; six proposals; one initial path and one reuse round; Point/Hybrid; temporal reuse off. GPU: {device['adapter']}; {device['api']}.",'',
        '| Method | Median ms/quilt | p90 ms | Timing CV | RGB RMSE | Relative RMSE | ms × MSE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {r['medianMs']:.2f} | {r['p90Ms']:.2f} | {100*r['timingCV']:.2f}% | {r['RMSE']:.6f} | {r['relRMSE']:.6f} | {r['timeMSE']:.6f} |")
    lines += ['', 'Window comparisons use the ratio of mean per-seed squared errors (below one favors the first setting):', '']
    for a in ['quilt32','quilt66']:
        p=pairs[a+'/quilt8']
        lines.append(f"- {labels[a]} / 8 views: {p['mseRatio']:.4f}; paired-seed 95% interval {p['pairedSeed95CI'][0]:.4f}–{p['pairedSeed95CI'][1]:.4f}.")
    lines += ['', 'Timings are synchronized whole-frame CPU-to-GPU completion latency, not GPU-only timestamps. Median of three process medians; 24 warmup and 16 measured frames per process; reuse order rotated. Compilation, captures, profiler and diagnostic readbacks excluded. Quality is the mean of eight independent per-seed errors, with paired seeds across methods. Lower error and ms × MSE are better.','',
              '## Matched-time PT','', '| Reuse | PT spp | PT ms | Unused time | Reuse/PT MSE ratio | Paired-seed 95% interval |',
              '|---|---:|---:|---:|---:|---|']
    for a in arms:
        m=timing['matching'][a];p=pairs[a+'/pt'+str(m['spp'])]
        lines.append(f"| {labels[a]} | {m['spp']} | {m['ptMs']:.2f} | {100*m['unusedTimeFraction']:.2f}% | {p['mseRatio']:.4f} | {p['pairedSeed95CI'][0]:.4f}–{p['pairedSeed95CI'][1]:.4f} |")
    near=[]
    for a in arms:
        m=timing['matching'][a]
        variability=max(timing['reuse'][a]['processMedianCV'],timing['pt'][str(m['spp'])]['processMedianCV'])
        if m['unusedTimeFraction']<variability:near.append(f"{labels[a]} / PT {m['spp']} spp")
    near_note=(' Timing gaps below process variability ('+', '.join(near)+') indicate approximately equal time, not robust strict budget boundaries.') if near else ''
    lines += ['', 'The next integer PT spp was timed and exceeded the corresponding reuse budget.'+near_note+' Confidence intervals resample eight paired seeds; they exclude timing and reference uncertainty.','',
              '## Reference','',f"Fresh {reference['spp']:,}-spp PT reference; two independent halves. Reference render work: {reference['renderSeconds']:.2f} seconds, excluding startup and captures; summed reference process wall time including those costs: {reference['processWallSeconds']:.2f} seconds. Estimated reference-noise / smallest measured error: RMSE {100*gate['fractions']['RMSE']:.2f}%, relative RMSE {100*gate['fractions']['relRMSE']:.2f}%. Both ≤5%: {gate['passed']}.",'',
              'All scores use full linear RGB. Relative RMSE divides channel error by reference channel + 0.01 × global mean reference. No reference-noise subtraction. The first-seed image comparisons share one display tone map.','',
              '## Untimed neighborhood diagnostics','', '| Views | Valid address proposals | Positive forward shifts |', '|---|---:|---:|']
    for a in arms:
        d=diagnostics[a]
        lines.append(f"| {a[5:]} | {100*st.mean(x['validProposalFraction'] for x in d):.2f}% | {100*sum(x['forwardPositive'] for x in d)/sum(x['forwardShifts'] for x in d):.2f}% |")
    lines += ['', 'Valid addresses: deterministic samples of up to 4096 targets × six slots, averaged over three seeds (actual count in each worker samples.json); self hits are reported separately in diagnostics.json. Positive shifts: positive destination target among attempted forward shifts across the whole quilt. These denominators differ. Diagnostic counters/captures were disabled in headline timings.','',
              '## Figures','', '![Error per view](error-by-view.png)','', '![Matched views](view-comparison.png)','', '![Error crops](error-crops.png)','',
              'This is a single static Cornell scene without temporal history. It does not establish performance on other scenes or animation. Renderer hashes and effective settings are preserved in the manifest and worker folders.']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    write(out/'summary.json',dict(rows=rows,comparisons=pairs,reference=reference,referenceNoiseCheck=gate))
    print(json.dumps(dict(rows=rows,comparisons=pairs,referenceSPP=reference['spp'],noise=gate),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    report(p.parse_args().output.resolve())
