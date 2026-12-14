"""Create static, source-linked figures from an existing sweep. Never renders Falcor."""
from pathlib import Path
import argparse, collections, hashlib, json, shutil, sqlite3, sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'build/epi-analysis-deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

DEFAULT = 'v4-y1-r8-m0'
BEST = 'v8-y0-r8-m0'
LOW_RMSE = 'v4-y2-r4-m0'
LOW_REL = 'v8-y1-r4-m0'
METRICS = ['RMSE', 'relRMSE', 'MAPE']
COLORS = {DEFAULT:'#455269', BEST:'#008877', LOW_RMSE:'#4779bd', LOW_REL:'#c06634'}
NAMES = {DEFAULT:'Default', BEST:'Best time-error', LOW_RMSE:'Best RMSE', LOW_REL:'Best relRMSE'}
plt.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':12, 'axes.titlesize':15,
    'axes.labelsize':13, 'xtick.labelsize':11, 'ytick.labelsize':11,
    'axes.spines.top':False, 'axes.spines.right':False,
    'axes.edgecolor':'#aab2ba', 'axes.labelcolor':'#243345',
    'text.color':'#243345', 'xtick.color':'#435268', 'ytick.color':'#435268',
    'axes.titleweight':'normal', 'figure.facecolor':'white', 'savefig.facecolor':'white',
    'svg.fonttype':'none', 'pdf.fonttype':42, 'axes.unicode_minus':True,
})
CMAP = LinearSegmentedColormap.from_list('sweep', ['#f1f8ed','#c1dece','#71b1aa','#337f92','#19334e'])
HIGHLIGHT = '#d68a00'

def mark_minima(ax, z, overall):
    """Rank full-precision values, never their rounded cell labels."""
    minimum=float(np.min(z))
    for i,j in np.argwhere(np.isclose(z,minimum,rtol=1e-12,atol=0)):
        ax.add_patch(Rectangle((j-.455,i-.455),.91,.91,fill=False,
                              edgecolor=HIGHLIGHT,linewidth=2.5,zorder=5))
    for i,j in np.argwhere(np.isclose(z,overall,rtol=1e-12,atol=0)):
        ax.plot(j+.32,i+.31,marker='*',markersize=9,color=HIGHLIGHT,
                markeredgecolor='#654000',markeredgewidth=.5,zorder=6,clip_on=False)

def best_star(ax, x, y):
    ax.plot(x,y,marker='*',markersize=16,color=HIGHLIGHT,
            markeredgecolor='#654000',markeredgewidth=.7,zorder=8)

def map_legend(fig):
    fig.text(.07,.015,'Gold: panel best · ★: overall best · Dark: default',fontsize=10,color='#657384')
    fig.text(.98,.015,'Masks: rows > 1, residual ≤ 2 px',ha='right',fontsize=9,color='#657384')

def band_id(row):
    b=row['band']
    return f"v{b['views']}-y{b['rows']}-r{b['residual']:.9g}-m{b['mask']}"

def main(run, preview):
    source=run/'summary.json'
    summary=json.loads(source.read_text())
    screen=[r for r in summary['rows'] if r['phase']=='screen']
    confirm=[r for r in summary['rows'] if r['phase']=='confirm']
    assert len(screen)==252 and len(confirm)==10
    assert all(r['seedCount']==2 and r['timingComplete'] for r in screen)
    assert all(r['seedCount']==8 and r['timingComplete'] for r in confirm)
    byid={r['band']:r for r in confirm}
    base=byid[DEFAULT]
    screen_base=next(r for r in screen if r['band']==DEFAULT)
    for r in screen:
        for metric in METRICS:
            assert abs(r['frameMs']*r[metric]**2-r['tMean'+metric+'Squared'])<1e-10
    conn=sqlite3.connect(f'file:{(run/"results.sqlite").as_posix()}?mode=ro',uri=True)
    data=[json.loads(r[0]) for r in conn.execute('select body from results')]
    conn.close()
    medians={r['band']:[] for r in confirm}
    for r in data:
        if r['phase']=='confirm-timing':medians[band_id(r)].append(float(np.median(r['samplesMs'])))
    assert all(len(t)==3 for t in medians.values())
    # Independent reconstruction prevents plotting an accidentally mixed aggregate.
    for r in confirm:
        assert abs(np.median(medians[r['band']])-r['frameMs'])<1e-10
        for metric in METRICS:
            values=[x['metrics'][metric] for x in data if x['phase']=='confirm-quality' and band_id(x)==r['band']]
            assert len(values)==8 and abs(np.mean(values)-r[metric])<1e-12
            assert abs(r['frameMs']*r[metric]**2-r['tMean'+metric+'Squared'])<1e-11
    out=run/'plots';out.mkdir(exist_ok=True)
    artifacts=[]
    combined=PdfPages(out/'all-plots.pdf')
    def save(fig,name):
        combined.savefig(fig,bbox_inches='tight',pad_inches=.16)
        for ext in ['png','svg','pdf']:
            p=out/(name+'.'+ext)
            fig.savefig(p,dpi=180,bbox_inches='tight',pad_inches=.16)
            artifacts.append(p)
        plt.close(fig)
    views=[0,1,2,4,8,16]; ry=[0,1,2,4,8,20]; rx=[1/3,2/3,1,2,4,8,16]
    rxlabels=['⅓','⅔','1','2','4','8','16']
    heat_records=[]
    for metric,name,title,ticks,fmt in [
        ('RMSE','01_rmse_map','RMSE',[.085,.10,.125,.16,.20],'.3f'),
        ('tMeanrelRMSESquared','02_cost_map','Time × relRMSE²',[1,1.5,2,3,4,6],'.2f'),
        ('tMeanRMSESquared','02_rmse_cost_map','Time × RMSE²',[1,1.5,2,3,4,6],'.2f'),
    ]:
        divisor=screen_base[metric] if metric!='RMSE' else 1
        values=[r[metric]/divisor for r in screen]
        norm=LogNorm(vmin=min(values),vmax=max(values))
        fig,axes=plt.subplots(2,3,figsize=(14,8.5))
        fig.subplots_adjust(left=.07,right=.90,bottom=.12,top=.85,wspace=.16,hspace=.26)
        fig.suptitle(title,fontsize=22,x=.07,ha='left',y=.98)
        fig.text(.90,.96,'Screening · 2 seeds',ha='right',fontsize=11,color='#657384')
        for ax,v in zip(axes.flat,views):
            subset={(r['rows'],r['residual']):r for r in screen if r['views']==v}
            z=np.array([[subset[y,x][metric]/divisor for x in rx] for y in ry])
            im=ax.imshow(z,cmap=CMAP,norm=norm,aspect='auto',origin='lower',interpolation='nearest')
            ax.set_title(f'±{v} views',pad=9)
            ax.set_xticks(range(7),rxlabels);ax.set_yticks(range(6),[str(y) for y in ry])
            ax.tick_params(length=0,pad=6)
            for spine in ax.spines.values():spine.set_visible(False)
            for i,y in enumerate(ry):
                for j,x in enumerate(rx):
                    val=z[i,j]
                    ax.text(j,i,format(val,fmt),ha='center',va='center',fontsize=9.5,
                            color='white' if norm(val)>.58 else '#203449')
                    heat_records.append(dict(plot=name,views=v,rowRadius=y,residualPx=x,value=float(val)))
            if v==4:
                ax.add_patch(Rectangle((4.5,.5),1,1,fill=False,edgecolor='#101c2b',linewidth=2.4))
            mark_minima(ax,z,min(values))
        fig.text(.49,.055,'Residual radius (px)',ha='center',fontsize=14)
        fig.text(.018,.49,'Row radius',va='center',rotation=90,fontsize=14)
        cax=fig.add_axes([.925,.18,.015,.62]);cb=fig.colorbar(im,cax=cax)
        cb.set_ticks(ticks);cb.set_ticklabels([f'{t:g}' for t in ticks]);cb.minorticks_off()
        cb.outline.set_visible(False)
        cb.set_label('RMSE' if metric=='RMSE' else '× default',labelpad=10)
        map_legend(fig)
        save(fig,name)

    # Show every confirmed point, and a separate labelled zoom. No hidden outlier.
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.5),gridspec_kw={'width_ratios':[.75,1.25]})
    fig.subplots_adjust(left=.075,right=.98,bottom=.15,top=.76,wspace=.22)
    fig.suptitle('Error vs time',x=.075,ha='left',y=.98,fontsize=22)
    fig.text(.98,.96,'Confirmed · 8 seeds',ha='right',fontsize=11,color='#657384')
    for ax,zoom in zip(axes,[False,True]):
        for r in confirm:
            if zoom and r['band']=='v0-y0-r1-m0':continue
            color=COLORS.get(r['band'],'#a2abb4')
            lo,hi=min(medians[r['band']]),max(medians[r['band']])
            ci=r['relRMSECI95'];x=r['frameMs'];y=r['relRMSE']
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],yerr=[[y-ci[0]],[ci[1]-y]],fmt='o',
                        color=color,ecolor=color,elinewidth=1.2,capsize=2.5,
                        markersize=8 if r['band'] in COLORS else 6,zorder=4 if r['band'] in COLORS else 2)
        ax.grid(alpha=.22,linewidth=.7);ax.set_axisbelow(True)
        ax.set_xlabel('Frame time (ms)');ax.set_ylabel('relRMSE')
        ax.set_title('Detail' if zoom else 'All',loc='left')
        winner=min(confirm,key=lambda r:r['relRMSE'])
        best_star(ax,winner['frameMs'],winner['relRMSE'])
    axes[0].set_xlim(39,61);axes[0].set_ylim(.19,.505)
    empty=byid['v0-y0-r1-m0']
    axes[0].annotate('Empty A',(empty['frameMs'],empty['relRMSE']),xytext=(12,-6),
                     textcoords='offset points',fontsize=11,color='#657384')
    axes[1].set_xlim(50.4,59.2);axes[1].set_ylim(.2015,.2325)
    offsets={DEFAULT:(10,12),BEST:(-69,-26),LOW_RMSE:(-17,13),LOW_REL:(-56,-24)}
    for ident,offset in offsets.items():
        r=byid[ident]
        axes[1].annotate(f"{r['views']}/{r['rows']}/{r['residual']:g}",(r['frameMs'],r['relRMSE']),
                        xytext=offset,textcoords='offset points',color=COLORS[ident],fontsize=11,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1.5))
    fig.legend([Line2D([],[],marker='o',linestyle='none',color=COLORS[k],markersize=7) for k in COLORS],
               [NAMES[k] for k in COLORS],loc='upper center',bbox_to_anchor=(.53,.90),ncol=4,frameon=False)
    fig.text(.075,.025,'★: lowest relRMSE · Labels: view / row / residual radii · Whiskers: x = timing range, y = 95% CI',fontsize=10,color='#657384')
    save(fig,'03_confirmed_tradeoff')

    # Selected confirmed alternatives: short band labels, all three metrics.
    selected=['v2-y1-r8-m0','v4-y1-r4-m0',LOW_RMSE,BEST,LOW_REL]
    paired={(p['band'],p['metric']):p for p in summary['pairedHoldoutVsDefault']}
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharey=True)
    fig.subplots_adjust(left=.15,right=.98,bottom=.12,top=.85,wspace=.16,hspace=.42)
    fig.suptitle('Change vs default',x=.05,ha='left',y=.98,fontsize=22)
    fig.text(.98,.96,'Confirmed · 8 seeds',ha='right',fontsize=11,color='#657384')
    change_records=[]
    for j,metric in enumerate(METRICS):
        axes[0,j].set_title(metric,pad=12)
        axes[1,j].set_title('Time × '+metric+'²',pad=12)
        for i,ident in enumerate(selected):
            p=paired[ident,metric];value=p['changePercent'];lo,hi=p['pairedCI95']
            color=COLORS.get(ident,'#7f8e9d')
            axes[0,j].errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt='o',color=color,
                              markersize=7,capsize=3,elinewidth=1.6)
            value2=100*(byid[ident]['tMean'+metric+'Squared']/base['tMean'+metric+'Squared']-1)
            axes[1,j].plot(value2,i,'o',color=color,markersize=8)
            change_records.append(dict(band=ident,metric=metric,errorChangePercent=value,
                pairedCI95=[lo,hi],timeErrorChangePercent=value2))
        # Global confirmed minima are included in the focused subset for all six panels.
        win_error=min(confirm,key=lambda r:r[metric])
        win_cost=min(confirm,key=lambda r:r['tMean'+metric+'Squared'])
        assert win_error['band'] in selected and win_cost['band'] in selected
        best_star(axes[0,j],paired[win_error['band'],metric]['changePercent'],selected.index(win_error['band']))
        best_star(axes[1,j],100*(win_cost['tMean'+metric+'Squared']/base['tMean'+metric+'Squared']-1),selected.index(win_cost['band']))
        for ax in axes[:,j]:
            ax.axvline(0,color='#8793a2',linewidth=1,linestyle='--',zorder=0)
            ax.grid(axis='x',alpha=.20);ax.set_axisbelow(True)
            ax.set_xlabel('Change (%)');ax.set_ylim(4.6,-.6)
            ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        axes[0,j].set_xlim(-2.7,1.45);axes[0,j].set_xticks([-2,-1,0,1])
        axes[1,j].set_xlim(-4.3,6);axes[1,j].set_xticks([-4,-2,0,2,4,6])
    labels=[f"{byid[i]['views']} / {byid[i]['rows']} / {byid[i]['residual']:g}" for i in selected]
    for ax in axes[:,0]:ax.set_yticks(range(5),labels);ax.set_ylabel('View / row / residual')
    fig.text(.15,.035,'★: best metric · Left is better · Top: paired 95% CI · Bottom: measured time-error',fontsize=10,color='#657384')
    save(fig,'04_confirmed_changes')

    # Companion heatmap for timing is useful when explaining broad support cost.
    fig,axes=plt.subplots(2,3,figsize=(14,8.5))
    fig.subplots_adjust(left=.07,right=.90,bottom=.12,top=.85,wspace=.16,hspace=.26)
    fig.suptitle('Frame time',fontsize=22,x=.07,ha='left',y=.98)
    fig.text(.90,.96,'Screening',ha='right',fontsize=11,color='#657384')
    norm=LogNorm(min(r['frameMs'] for r in screen),max(r['frameMs'] for r in screen))
    for ax,v in zip(axes.flat,views):
        lookup={(r['rows'],r['residual']):r for r in screen if r['views']==v}
        z=np.array([[lookup[y,x]['frameMs'] for x in rx] for y in ry])
        im=ax.imshow(z,cmap=CMAP,norm=norm,aspect='auto',origin='lower',interpolation='nearest')
        ax.set_title(f'±{v} views',pad=9);ax.set_xticks(range(7),rxlabels);ax.set_yticks(range(6),[str(y) for y in ry]);ax.tick_params(length=0,pad=6)
        for sp in ax.spines.values():sp.set_visible(False)
        for i in range(6):
            for j in range(7):ax.text(j,i,f'{z[i,j]:.1f}',ha='center',va='center',fontsize=9.5,color='white' if norm(z[i,j])>.58 else '#203449')
        if v==4:ax.add_patch(Rectangle((4.5,.5),1,1,fill=False,edgecolor='#101c2b',linewidth=2.4))
        mark_minima(ax,z,min(r['frameMs'] for r in screen))
    fig.text(.49,.055,'Residual radius (px)',ha='center',fontsize=14);fig.text(.018,.49,'Row radius',va='center',rotation=90,fontsize=14)
    cax=fig.add_axes([.925,.18,.015,.62]);cb=fig.colorbar(im,cax=cax);cb.set_ticks([45,60,90,120,180,240]);cb.set_ticklabels(['45','60','90','120','180','240']);cb.minorticks_off();cb.outline.set_visible(False);cb.set_label('ms',labelpad=10)
    map_legend(fig)
    save(fig,'05_time_map')
    combined.close();artifacts.append(out/'all-plots.pdf')

    (out/'plot-data.json').write_text(json.dumps(dict(heatmaps=heat_records,confirmedChanges=change_records,
        confirmedProcessMediansMs=medians,screen=screen,confirmed=confirm),indent=2)+'\n')
    notes='''# Band sweep plots

Cornell diffuse · 1440×2560 · DiscreteNominal point · SSA 6/6/6 · 1 tree.
S uses SameViewRect. Only the final A band varies. All renders use the existing matching reference.

## Figures

1. **01_rmse_map:** all 252 screening configurations. Each facet fixes angular radius; axes show row radius and residual radius. The outlined cell is default: ±4 views, ±1 row, ±8 px. Numbers are mean RMSE over two screening seeds.
2. **02_cost_map:** the same grid, time × relRMSE² divided by the screening default. Below 1 is better. Uses t × (mean per-seed error)², not t × mean(error²). Default denominator comes from screening, never confirmation.
   **02_rmse_cost_map:** time × RMSE² divided by the screening default, using the same convention, full-precision values and minimum highlights.
3. **03_confirmed_tradeoff:** all ten confirmed finalists (left) and a detailed view of the nine nonempty A bands (right). Vertical whiskers are saved 95% bootstrap intervals over eight held-out seeds. Horizontal whiskers are the observed minimum/maximum of three timing-process medians, **not** confidence intervals. The fastest control has zero accepted A neighbours; it is shown in the full panel, not hidden. Four highlighted labels use V / Ry / Rx.
4. **04_confirmed_changes:** five useful confirmed alternatives against default. Top: paired error changes and saved paired 95% bootstrap intervals. Bottom: point estimates of time-error changes; timing uncertainty is not included in an error bar. Negative means better. This is a focused subset; all ten finalists remain in the tradeoff plot and source data.
5. **05_time_map:** complete screening frame times, profiler disabled.

## Reading the figures

- Gold outlines mark the minimum in each heatmap view panel; a gold star marks the overall minimum across all 252 screening bands. Dark outlines mark default. Minima are computed from full-precision values; displayed rounding does not create ties. On confirmed plots, stars mark the lowest plotted error/time-error metric among all ten confirmed finalists. These are measured minima, not claims of statistically significant superiority.
- V and Ry are symmetric radii, not total counts. Total rows = 2Ry+1. Rx is in **logical pixels**, so 1 px = 3 horizontal subpixel-address units. Nominal view differences do not wrap.
- Grid cells are discrete tested settings. Equal display spacing is categorical, not a continuous physical coordinate. No interpolation or fitted optimum is implied. Heatmaps use a shared logarithmic colour scale within each figure, with every measured value printed.
- Screening uses two seeds; confirmation uses eight independent held-out seeds. Screening plots and confirmed plots are not pooled.
- Row-mask tile 4 is enabled when Ry>1 and Rx≤2; otherwise mask culling is disabled. Therefore timing maps include this fixed execution-policy switch and kernel specializations, not only geometric work. All selected confirmation finalists use mask 0.
- Quality CIs exclude timing and finite-reference uncertainty and are not family-wise intervals. The reference is 16,384 SPP. Small measured time-error gains are not a claim of robust hardware-independent speedup.
- Timing excludes setup, readback and scoring. All figures use profiler-OFF frame timing; separate stage profiles are not mixed in.
- No PT comparison, new render or new reference was run to create these plots.

## Main observations

- The best confirmed measured time-error is V8 / Ry0 / Rx8: RMSE effectively unchanged, relRMSE 1.08% lower, time 1.39% lower than default. Time-error improves 1.36%, 3.50%, and 2.11% for RMSE, relRMSE, and MAPE respectively.
- V4 / Ry2 / Rx4 has the lowest RMSE; V8 / Ry1 / Rx4 has the lowest relRMSE and MAPE. Their extra cost outweighs these small error reductions.
- Extremely narrow support is not automatically useful: V0 / Ry0 / Rx1 has zero A fill and much worse error.

## Files and provenance

Each figure is provided as PNG, editable-text SVG, and vector PDF. `all-plots.pdf` contains all six figures. `plot-data.json` retains plotted full-precision values. `manifest.json` contains source and artifact hashes. The plotting script is analysis-only; it never imports or launches the renderer.
'''
    (out/'README.md').write_text(notes,encoding='utf-8')
    shutil.copy2(__file__,out/Path(__file__).name)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(sourceRun=str(run),sourceHashes={n:sha(run/n) for n in ['summary.json','results.sqlite','REPORT.md']},
        matplotlib=matplotlib.__version__,numpy=np.__version__,createdArtifacts=[p.name for p in artifacts],
        artifactHashes={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'},rendererLaunched=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if preview:
        preview.mkdir(parents=True,exist_ok=True)
        for p in artifacts:
            if p.suffix=='.png':shutil.copy2(p,preview/p.name)
    print(json.dumps(dict(output=str(out),figures=6,formats=['png','svg','pdf'],validatedScreenRows=len(screen),validatedConfirmedRows=len(confirm))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--preview',type=Path)
    args=parser.parse_args();main(args.run,args.preview)
