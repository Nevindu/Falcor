"""Plot measured GPU scope means, separately labelled from wall frame times."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main(out):
    data=json.loads((out/'results.json').read_text())
    rows=data['stages'][:-1]
    labels=['Target selection','Initial path tracing','Target initialization','Temporal reuse','Spatial S3','Angular A3','Other / queue gaps']
    colors=['#92a1af','#6797c7','#b98ac6','#e99a3f','#64a490','#426d9b','#d2d7dc']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(11,8),gridspec_kw={'height_ratios':[1,1.6]})
    fig.suptitle('Fast SpatialAngular: where temporal reuse adds time',x=.08,ha='left',fontsize=18,fontweight='bold')
    fig.text(.08,.925,'Cornell box  |  1440 × 2560  |  66 discrete views  |  general camera motion',color='#4b5563')
    ax=axes[0];left=np.zeros(2)
    for row,label,color in zip(rows,labels,colors):
        values=np.array([row['off']['meanMs'],row['on']['meanMs']])
        ax.barh([1,0],values,left=left,color=color,label=label,height=.52)
        for y,v,l in zip([1,0],values,left):
            if v>2.8:ax.text(l+v/2,y,f'{v:.1f}',ha='center',va='center',color='white' if label not in ('Temporal reuse','Other / queue gaps') else '#1f2937',fontsize=10)
        left+=values
    ax.set_yticks([1,0],['S3 → A3','T → S3 → A3'])
    for y,total in zip([1,0],left):ax.text(total+.45,y,f'{total:.2f} ms',va='center',fontweight='bold')
    ax.set_xlim(0,47);ax.set_xlabel('GPU frame time (ms); mean of 40 aligned moving frames')
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.39),ncol=3,frameon=False,fontsize=9)
    ax=axes[1];deltas=[row['deltaMeanMs'] for row in rows]
    ax.barh(range(7),deltas,color=colors,height=.62)
    ax.set_yticks(range(7),labels);ax.invert_yaxis();ax.axvline(0,color='#6b7280',lw=.8)
    for i,v in enumerate(deltas):ax.text(v+(.12 if v>=0 else -.12),i,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=10)
    ax.set_xlim(-2.1,11.4);ax.set_xlabel('Change when temporal reuse is enabled (GPU ms)')
    ax.xaxis.grid(True,alpha=.16);ax.set_axisbelow(True)
    fig.text(.08,.035,f"Separate profiler-OFF wall measurement: {data['timing']['off']['frameMs']:.2f} → {data['timing']['on']['frameMs']:.2f} ms (+{data['addedFrameMs']:.2f} ms).\nGPU scope means and wall-clock medians are different measurements; their deltas need not match.",fontsize=10,color='#4b5563')
    fig.subplots_adjust(left=.23,right=.96,top=.87,bottom=.14,hspace=.9)
    for ext in ('png','svg'):fig.savefig(out/f'pipeline-breakdown.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    completion=json.loads((out/'completion.json').read_text())
    completion['plotSHA256']={ext:hashlib.sha256((out/f'pipeline-breakdown.{ext}').read_bytes()).hexdigest() for ext in ('png','svg')}
    (out/'completion.json').write_text(json.dumps(completion,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);main(parser.parse_args().out)
