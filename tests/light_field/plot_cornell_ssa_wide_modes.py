"""Plot completed fixed-sample SSA measurements. Analysis only; no rendering."""
from pathlib import Path
import argparse, json, hashlib, shutil, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'build/epi-analysis-deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    result=json.loads((root/'results.json').read_text());arms=result['arms']
    assert json.loads((root/'completion.json').read_text())['complete']
    fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    colors={'continuous':'#2373ac','nominal-tiles':'#d46d22'}
    labels={'continuous':'Continuous optimized EPIDirect','nominal-tiles':'DiscreteNominal rank tiles'}
    for arm in arms:
        data=np.load(root/arm/'diagnostic/distributions.npz')
        # CDF avoids an artificial endpoint-bin advantage for nominal |dv|=16.
        values=np.sort(abs(data['deltaView']));grid=np.linspace(0,16,513)
        axes[0].step(grid,100*np.searchsorted(values,grid,side='right')/len(values),where='post',
                     label=labels[arm],color=colors[arm],linewidth=1.8)
        values=[abs(data['residualSubpixels']),data['deltaRow']]
        edges=[np.linspace(0,3,13),np.arange(-20.5,21.5)]
        for ax,v,edge in zip(axes[1:],values,edges):
            counts,_=np.histogram(v,bins=edge)
            ax.stairs(100*counts/counts.sum(),edge,label=labels[arm],color=colors[arm],linewidth=1.8)
    for ax,label in zip(axes,['Absolute view offset (views)','Absolute EPI residual (subpixels)','Signed row offset (rows)']):
        ax.set_xlabel(label);ax.set_ylabel('Selected neighbours (%)');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Cumulative selected neighbours (%)')
    axes[0].legend(fontsize=8);axes[0].set_xlim(0,16);axes[1].set_xlim(0,3);axes[2].set_xlim(-20.5,20.5)
    fig.suptitle('Final A-pass selections: 4,095 targets × 8 seeds per mode',fontsize=13)
    fig.savefig(root/'neighbour-distributions.png',dpi=180);fig.savefig(root/'neighbour-distributions.svg');plt.close(fig)
    c=arms['continuous'];n=arms['nominal-tiles'];slow=100*(n['frameMs']/c['frameMs']-1)
    lines=['# Wide-band SSA comparison: conclusions','',
        f'At fixed one-tree SSA settings, nominal rank tiles took **{slow:.2f}% more frame time** with very similar measured errors. The shader modes use different camera rays and matching references.','',
        '**Band:** +/-16 views, +/-20 rows (41 rows), +/-3 physical subpixels horizontal residual. Native diffuse Cornell, Point, S6 -> S6 -> A6.','',
        '| Method | Frame ms | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|---:|']
    for arm,r in arms.items():lines.append(f'| {labels[arm]} | {r["frameMs"]:.3f} | '+' | '.join(f'{r["errors"][k]["mean"]:.6f}' for k in ('RMSE','relRMSE','MAPE'))+' |')
    lines+=['','- Nominal RMSE changed by -0.113% (paired seed-bootstrap 95%: -0.186% to -0.029%). relRMSE changed by +0.005% (-0.376% to +0.404%); MAPE by +0.029% (+0.008% to +0.050%). These intervals exclude reference uncertainty; they should not be read as a meaningful overall quality advantage.',
        '- Underfill is negligible: A averages 5.99585/6 neighbours for Continuous and 5.99756/6 for nominal tiles. Exact membership/count/uniqueness/RNG checks pass on all 32,760 target-seed pairs per mode.',
        '- The profiles identify selection as the dominant measured stage: final A selection is 150.11 versus 171.10 ms. A shifts are 9.15 versus 9.18 ms. Profiling changes timing, so these stage values cannot explain the entire unprofiled frame-time difference by subtraction.',
        '- The average eligible populations are 94.05 and 97.88. More than six candidates are available for almost every sampled target; having a larger eligible pool does not increase the six shifted inputs.',
        '- Mean offsets are similar: absolute view offset 7.33 versus 7.43; residual 1.49 versus 1.50 subpixels; row offset 10.32 versus 10.04 rows. Their shapes differ: Continuous residuals concentrate more near zero and the cutoff; nominal residuals are closer to flat, while its row histogram is more uneven. Nominal view offsets are integer camera steps, whereas Continuous offsets are fractional. These shape differences have not produced a substantial measured quality advantage.',
        '- These timings do not establish register spilling or a particular hardware bottleneck. Both selectors must still process a wide set of cells or row/view groups. No matched-SPP PT comparison was run.','',
        '![Selected-neighbour distributions](neighbour-distributions.png)','',
        'The view panel is a cumulative distribution (evaluated every 1/32 view), avoiding a misleading last histogram bin for exact nominal offsets of 16. Residual bins have width 0.25 subpixel, and row bins one row. The two histograms are normalized independently.','',
        'See REPORT.md for complete metrics, reference-noise estimates, timing protocol and per-round profiles; results.json and diagnostic/distributions.npz retain full numerical evidence.','']
    (root/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')
    shutil.copy2(__file__,root/Path(__file__).name)
    manifest={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
              ('SUMMARY.md','neighbour-distributions.png','neighbour-distributions.svg',Path(__file__).name)}
    (root/'summary-artifacts.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(root/'SUMMARY.md')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);a=p.parse_args();main(a.out)
