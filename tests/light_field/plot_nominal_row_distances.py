"""Plot saved hit-distance quantiles by absolute row offset; no rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'build/epi-analysis-deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main(source, out, preview):
    raw = source.read_bytes()
    data = json.loads(raw)
    keys = [('v4-y20-r1', '±4 views', '#008877', 'o', '-'),
            ('v16-y20-r1', '±16 views', '#cf6c24', 's', '--')]
    assert len(data['seeds']) == 8 and data['sampledTargets'] == 4095
    assert data['rendererLaunched'] is False
    plot_data = {}
    for key, *_ in keys:
        arm = data['arms'][key]
        assert arm['band']['rowRadius'] == 20 and arm['band']['residualPixels'] == 1
        rows = arm['exactRows']
        assert [r['absRow'] for r in rows] == list(range(21))
        assert sum(r['pairs'] for r in rows) == arm['overall']['pairs']
        assert all(r['pairs'] > 0 and 0 <= r['medianMm'] <= r['p95Mm'] for r in rows)
        plot_data[key] = rows
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#b2bbc4', 'text.color':'#253448',
                         'axes.labelcolor':'#253448', 'xtick.color':'#536174',
                         'ytick.color':'#536174', 'svg.fonttype':'none', 'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharex=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.16, top=.73, wspace=.23)
    fig.suptitle('Primary-hit distance', x=.075, y=.98, ha='left', fontsize=21)
    handles = [Line2D([], [], label=label, color=color, marker=marker, linestyle=style,
                      linewidth=2, markersize=5, markerfacecolor='white')
               for _,label,color,marker,style in keys]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.065,.91),
               ncol=2,frameon=False,handlelength=2.6,columnspacing=2)
    for ax, metric, title, ymax in zip(axes, ['medianMm','p95Mm'], ['Median','95th percentile'], [8.5,40]):
        for key,label,color,marker,style in keys:
            rows = plot_data[key]
            ax.plot([r['absRow'] for r in rows], [r[metric] for r in rows],
                    color=color, linestyle=style, marker=marker, linewidth=1.9,
                    markersize=4.5, markerfacecolor='white', markeredgewidth=1.2,
                    label=label, zorder=3)
        ax.set_title(title, fontsize=15, pad=12)
        ax.set(xlabel='|Row offset|', xlim=(-.3,20.3), ylim=(0,ymax))
        ax.set_xticks(range(0,21,4))
        ax.set_xticks(range(21), minor=True)
        ax.grid(axis='y', color='#dfe5ea', linewidth=.8, zorder=0)
    axes[0].set_ylabel('Distance (mm)')
    axes[0].set_yticks(range(0,9,2))
    axes[1].set_yticks(range(0,41,10))
    out.mkdir(parents=True, exist_ok=True)
    stem = 'hit-distance-vs-row-offset'
    artifacts = []
    for ext in ['png','svg','pdf']:
        path = out/f'{stem}.{ext}'
        fig.savefig(path, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=.14)
        artifacts.append(path)
    plt.close(fig)
    record = dict(source=str(source), sourceSHA256=hashlib.sha256(raw).hexdigest(),
                  rendererLaunched=False, fixed=data['fixed'], population=data['population'],
                  seeds=data['seeds'], samplesPerSeed=data['sampledTargets'],
                  note='Absolute row offsets pool positive and negative offsets. Quantiles pool accepted pairs over eight seeds; P95 is a distribution quantile, not a confidence interval. Lines connect measured integer offsets without fitting. Panels use different y-axis ranges.',
                  data=plot_data, artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts})
    (out/f'{stem}.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    shutil.copy2(__file__,out/Path(__file__).name)
    if preview:
        preview.mkdir(parents=True,exist_ok=True)
        shutil.copy2(out/f'{stem}.png',preview/f'{stem}.png')
    print(json.dumps({'artifacts':[str(p) for p in artifacts], 'rowsPerArm':21, 'rendererLaunched':False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--preview',type=Path)
    args = parser.parse_args()
    main(args.source,args.out,args.preview)
