"""Plots and concise conclusions for a completed SSA camera-mode comparison."""
from pathlib import Path
import argparse, json, hashlib, shutil, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'build/epi-analysis-deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    r=json.loads((root/'results.json').read_text());a=r['arms'];p=r['protocol'];b=p['band']
    assert json.loads((root/'completion.json').read_text())['complete']
    names={'continuous':'Continuous optimized EPIDirect','nominal-tiles':'DiscreteNominal rank tiles'}
    colors={'continuous':'#2373ac','nominal-tiles':'#d46d22'}
    fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    for mode in a:
        d=np.load(root/mode/'diagnostic/distributions.npz');v=np.sort(abs(d['deltaView']))
        grid=np.linspace(0,b['viewRadius'],int(32*b['viewRadius'])+1)
        axes[0].step(grid,100*np.searchsorted(v,grid,side='right')/len(v),where='post',
                     label=names[mode],color=colors[mode],linewidth=1.8)
        for ax,values,edges in ((axes[1],abs(d['residualSubpixels']),np.linspace(0,b['residualSubpixels'],13)),
                               (axes[2],d['deltaRow'],np.arange(-b['rowRadius']-.5,b['rowRadius']+1.5))):
            counts,_=np.histogram(values,bins=edges)
            ax.stairs(100*counts/counts.sum(),edges,color=colors[mode],linewidth=1.8)
    for ax,label in zip(axes,['Absolute view offset (views)','Absolute EPI residual (subpixels)','Signed row offset (rows)']):
        ax.set_xlabel(label);ax.set_ylabel('Selected neighbours (%)');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Cumulative selected neighbours (%)');axes[0].legend(fontsize=8)
    axes[0].set_xlim(0,b['viewRadius']*1.02)  # Keep the nominal endpoint jump visible.
    axes[1].set_xlim(0,b['residualSubpixels']);axes[2].set_xlim(-b['rowRadius']-.5,b['rowRadius']+.5)
    fig.suptitle(f"Final A selections: ±{b['viewRadius']} views, ±{b['rowRadius']} rows, ±{b['residualSubpixels']} subpixels",fontsize=13)
    fig.savefig(root/'neighbour-distributions.png',dpi=180);fig.savefig(root/'neighbour-distributions.svg');plt.close(fig)
    n=a['nominal-tiles'];c=a['continuous'];delta=100*(n['frameMs']/c['frameMs']-1)
    lines=['# SSA comparison: conclusions','',
        f"Native diffuse Cornell; one tree; S6 -> S6 -> A6; ±{b['viewRadius']} views, ±{b['rowRadius']} rows, ±{b['residualSubpixels']} physical subpixels residual. Eight seeds, Point, 18.409167 mm/view. Each camera mode uses its own matching reference.",'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE | A selection ms | A fill / 6 |','|---|---:|---:|---:|---:|---:|---:|']
    for mode,v in a.items():
        lines.append(f'| {names[mode]} | {v["frameMs"]:.3f} | '+' | '.join(f'{v["errors"][k]["mean"]:.6f}' for k in ('RMSE','relRMSE','MAPE'))+f' | {v["roundProfile"]["3"]["LF neighbor selection"]:.3f} | {v["diagnostics"]["meanFilledByRound"][2]:.5f} |')
    lines+=['',f'Nominal rank tiles changed frame time by **{delta:+.2f}%** relative to Continuous. Angular selection is measured in separate profiler-ON captures; frame timing is profiler OFF. Do not subtract the stages directly from the frame times.','',
        '| Metric | Nominal vs Continuous | Paired seed-bootstrap 95% |','|---|---:|---|']
    for k,d in r['nominalVsContinuous'].items():lines.append(f'| {k} | {d["nominalChangePercent"]:+.3f}% | [{d["pairedBootstrap95"][0]:+.3f}%, {d["pairedBootstrap95"][1]:+.3f}%] |')
    lines+=['','Intervals exclude reference and timing uncertainty. The two arms change both camera rays and the angular sampling implementation. No equal-time PT comparison was run.','',
        '## Effect of reducing the angular radius','',
        'Only the view radius differs from the saved ±16-view campaign. Runtime, references, seeds and other settings match. S1 and S2 selected IDs are bitwise identical between radius settings for every sampled target and seed.','',
        '| Mode | Frame time change | A selection change | RMSE change | relRMSE change | MAPE change |','|---|---:|---:|---:|---:|---:|']
    for mode,d in r['versusView16']['arms'].items():lines.append(f'| {names[mode]} | {d["frameChangePercent"]:+.2f}% | {d["angularSelectionChangePercent"]:+.2f}% | '+' | '.join(f'{d["errors"][k]["changePercent"]:+.2f}%' for k in ('RMSE','relRMSE','MAPE'))+' |')
    lines+=['','## Selected-neighbour distributions','',
        '| Mode | Eligible mean | Mean abs view offset | Mean abs residual (subpixels) | Mean abs row offset | Underfilled targets |','|---|---:|---:|---:|---:|---:|']
    for mode,v in a.items():
        d=v['diagnostics'];lines.append(f'| {names[mode]} | {d["eligiblePopulation"]["mean"]:.3f} | {d["absViewOffset"]["mean"]:.3f} | {d["absResidualSubpixels"]["mean"]:.3f} | {d["absRowOffset"]["mean"]:.3f} | {100*d["underfilledAngularFraction"]:.3f}% |')
    lines+=['','![Neighbour distributions](neighbour-distributions.png)','',
        'The view panel is a cumulative distribution sampled every 1/32 view; the two histograms use 0.25-subpixel and one-row bins. Every plotted neighbour passed exact support/RNG replay. Instrumented images and repeated quality seeds are bitwise validated.','',
        'REPORT.md contains full error intervals, both time-error conventions, per-round stage costs and reference-noise estimates. results.json and diagnostic/distributions.npz preserve the numerical evidence.','']
    (root/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8');shutil.copy2(__file__,root/Path(__file__).name)
    manifest={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
              ('SUMMARY.md','neighbour-distributions.png','neighbour-distributions.svg',Path(__file__).name)}
    (root/'summary-artifacts.json').write_text(json.dumps(manifest,indent=2)+'\n');print(root/'SUMMARY.md')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();main(args.out)
