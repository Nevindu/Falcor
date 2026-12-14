"""Publication-style timing/error summary and native interlaced frame crops."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
out=p.parse_args().out
data=json.loads((out/'results.json').read_text())
arms=['profile-refined','profile-exhaustive','spatial-angular']
labels=['Improved Profile','Exhaustive Profile','SpatialAngular']
colors=['#247f91','#777b88','#ba7130']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10,4.7))
fig.subplots_adjust(left=.08,right=.99,bottom=.22,top=.82,wspace=.28)
times=[data['summary'][a]['frameMs'] for a in arms]
errors=[data['summary'][a]['moving']['relativeRMSE'] for a in arms]
for ax,values,title,ylabel in zip(axes,[times,errors],['Total moving-frame time','Moving-frame image error'],['Milliseconds (lower is better)','Relative RMSE (lower is better)']):
    ax.bar(labels,values,color=colors,width=.6)
    ax.set_title(title,loc='left',fontweight='bold');ax.set_ylabel(ylabel)
    ax.tick_params(axis='x',labelsize=9);ax.set_ylim(0,max(values)*1.22)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    for i,v in enumerate(values):ax.text(i,v+max(values)*.025,f'{v:.3f}',ha='center')
lo=[data['summary'][a]['processMedianRange'][0] for a in arms]
hi=[data['summary'][a]['processMedianRange'][1] for a in arms]
axes[0].errorbar(range(3),times,yerr=[np.array(times)-lo,np.array(hi)-times],fmt='none',color='#20242c',capsize=4)
fig.suptitle('Cornell • T → S3 → A3 • general camera motion',fontsize=14,fontweight='bold')
fig.text(.5,.025,'1440 × 2560 native interlaced · 8 paired seed trajectories · 4096-SPP references\nTime: median of 3 process medians; whiskers show their range. Error: 4 moving checkpoints.',ha='center',fontsize=9)
fig.savefig(out/'comparison.png',dpi=180,bbox_inches='tight');fig.savefig(out/'comparison.pdf',bbox_inches='tight');plt.close(fig)

frame=48
ref=np.load(out/f'reference-frame-{frame}.npy')
images=[ref]
for arm in arms:
    job=out/'jobs/quality'/arm
    rows=json.loads((job/'trajectories.json').read_text())[0]['frames']
    row=next(r for r in rows if r['frame']==frame)
    images.append(np.load(job/row['image']))
def display(x):
    x=np.maximum(x,0);return (x/(1+x))**(1/2.2)
# A fixed physical-pixel crop, with RGB interlacing left intact.
y0,y1,x0,x1=1150,1510,540,900
fig,axes=plt.subplots(2,4,figsize=(12,7),layout='constrained')
for col,(label,im) in enumerate(zip(['4096-SPP reference']+labels,images)):
    axes[0,col].imshow(display(im),interpolation='nearest');axes[0,col].set_title(label,fontweight='bold')
    axes[0,col].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='white',linewidth=.6))
    axes[1,col].imshow(display(im[y0:y1,x0:x1]),interpolation='nearest')
    for ax in axes[:,col]:ax.set_axis_off()
fig.suptitle('Frame 48 • identical seed and camera • native interlaced channels',fontweight='bold')
fig.text(.5,-.02,'Display only: Reinhard RGB/(1+RGB), gamma 2.2; no reconstruction or denoising. Metrics use unmodified linear values.',ha='center',fontsize=9)
fig.savefig(out/'frame-comparison.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(out/'comparison.png');print(out/'frame-comparison.png')
