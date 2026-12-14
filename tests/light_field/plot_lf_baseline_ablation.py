"""Standalone scientific plots from saved baseline-ablation JSON; no renderer calls."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'build/lf-baseline-ablation/20261021-continuous'
os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib-config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    data=json.loads((OUT/'results.json').read_text())
    levels=['full','half','quarter','near-zero'];labels=['Full','Half','Quarter','Near-zero']
    colors={'epi':'#17649b','disk':'#c56b20'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,metric in zip(axes,['RMSE','relRMSE','MAPE']):
        ax.axhline(1,color='#777777',lw=1,ls='--',label='Matched PT')
        for arm in ['epi','disk']:
            ratios=[];lower=[];upper=[]
            for s in levels:
                r=data[s];c=r['comparisons'][arm][metric];pt='pt'+str(r['matching'][arm]['ptSPP'])
                time_ratio=r['rows'][arm]['frameMs']/r['rows'][pt]['frameMs']
                ratios.append(c['timeErrorRatio']);lower.append(c['pairedMSE95'][0]*time_ratio);upper.append(c['pairedMSE95'][1]*time_ratio)
            ratios=np.array(ratios)
            ax.errorbar(np.arange(4),ratios,yerr=[ratios-lower,np.array(upper)-ratios],marker='o',capsize=3,color=colors[arm],label='Uniform EPI' if arm=='epi' else 'Gated disk')
        ax.set_xticks(range(4),labels);ax.set_title(metric+' time-error');ax.set_ylabel('Reuse / matched PT');ax.grid(axis='y',alpha=.18)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Continuous Point Cornell: baseline ablation · 4 trees / 2 rounds / 6 slots',fontsize=12)
    fig.supxlabel('95% intervals cover paired seeds only. Near-zero disk uses conservative PT18; PT19 sensitivity is reported separately.',fontsize=8)
    fig.savefig(OUT/'time-error-vs-baseline.png',dpi=180)
    fig.savefig(OUT/'time-error-vs-baseline.pdf')
    plt.close(fig)
    if (OUT/'reuse-diagnostics.json').exists():
        diag=json.loads((OUT/'reuse-diagnostics.json').read_text())
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
        for arm in ['epi','disk']:
            for ri in [0,1]:
                style='-' if ri==1 else '--'
                rows=[diag[s][arm]['rounds'][ri] for s in levels]
                name=('EPI' if arm=='epi' else 'Disk')+f', round {ri+1}'
                values=[[r['globalMeanFilled'] for r in rows],
                    [100*r['occludedFractionOfSegmentQueries'] for r in rows],
                    [1000*r['geometry']['surfaceDistanceMedianMeters'] for r in rows]]
                for ax,y in zip(axes,values):ax.plot(range(4),y,style,marker='o',color=colors[arm],label=name)
        for ax,title,ylabel in zip(axes,['Neighbour fill','Reconnection occlusion','Selected surface separation'],['Slots per target','% of visibility queries','Median distance (mm)']):
            ax.set_xticks(range(4),labels);ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.18)
        axes[0].legend(frameon=False,fontsize=8)
        fig.suptitle('Untimed reuse diagnostics · four seeds · global fill/visibility, sampled geometry',fontsize=12)
        fig.savefig(OUT/'reuse-diagnostics.png',dpi=180)
        fig.savefig(OUT/'reuse-diagnostics.pdf')
        plt.close(fig)


if __name__=='__main__':main()
