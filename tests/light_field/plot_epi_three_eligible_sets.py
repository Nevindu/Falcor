"""Offline illustration of three EPI bands using saved native Cornell guides.

No renderer is launched. Reuses the validated full-row CPU membership oracles.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'build/epi-analysis-deps'))
import numpy as np
import analyze_ea_angular_sampler as continuous
import validate_epi_wide_band as nominal

RUN = Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-view4-continuous-vs-rank-tiles/20261112T044131783952Z')
WIDE = Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-wide-continuous-vs-rank-tiles/20261112T041633680019Z')
VALID = Path('D:/Falcor9-Benchmarks/epi-direct-wide-band-validation/20261112T040041617731Z')
MODES = ('continuous', 'nominal-tiles')
NAMES = ('Continuous', 'DiscreteNominal')
BANDS = (('Original', 4, 1, 8), ('Wide views + rows', 16, 20, 1), ('Narrow views + many rows', 4, 20, 1))


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out):
    assert out.drive.upper() == 'D:'
    out.mkdir(exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(RUN / 'scratch/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    views = np.fromfile(VALID/'order1.views.u32', '<u4').view('u1')[:11059200]
    display = continuous.Display(read(RUN/'calibration.json')['optics'])
    assert display.optics['reverseViews']
    guides, sources = {}, []
    for mode in MODES:
        meta = read(RUN/mode/'diagnostic/samples.json')[0]['neighbors']
        p = Path(meta['path'] + '.epi-guide.f32')
        guides[mode] = np.fromfile(p, '<f4').reshape(-1, 4)
        sources.append(dict(path=str(p), sha256=digest(p)))
    targets = np.arange(len(guides['continuous'])) * meta['sampleStride']
    assert meta['sampleCount'] == len(targets) == 4095

    # A reproducible spatial choice, independent of candidate fill or image error.
    g = guides['continuous']; n = targets % 4320; y = targets // 4320
    valid = np.isfinite(g).all(1) & (abs(g[:, 2]) < 14) & (g[:, 3] > .5) & (g[:, 3] < 20)
    distance = ((n+.5)/3-720)**2 + (y+.5-1280)**2
    index = int(np.argmin(np.where(valid, distance, np.inf)))
    target = int(targets[index]); target_n, target_y = target % 4320, target // 4320
    result = dict(rendererLaunched=False, sourceRun=str(RUN), sources=sources,
                  populationScope='4095 unique saved target guides per camera mode; no new renders',
                  targetSelection='Nearest to panel centre among finite Continuous guides with |centred view|<14 and .5<disparity<20 px/view',
                  target=dict(id=target, x=target_n//3, y=target_y, channel=target_n%3,
                              center=[(target_n+.5)/3, target_y+.5],
                              guides={k:v[index].tolist() for k,v in guides.items()}), bands=[])
    examples = {}
    for name, V, Ry, R in BANDS:
        item = dict(name=name, viewRadius=V, rowRadius=Ry, rows=2*Ry+1,
                    residualPixels=R, residualSubpixels=3*R, modes={})
        for mode in MODES:
            counts = []
            for i, (t, guide) in enumerate(zip(targets, guides[mode])):
                if not np.isfinite(guide).all():
                    pool = np.empty(0, dtype='u4')
                elif mode == 'continuous':
                    pool = display.pool(int(t), guide, R, V, Ry)
                else:
                    case = np.zeros((), nominal.base.DT)
                    case['guide'] = guide; case['key'] = (t, 0, 2, 6); case['band'] = (V, Ry, R, 0)
                    pool = np.asarray(nominal.gpu_pool(case, views), dtype='u4')
                counts.append(len(pool))
                if i == index:
                    examples[mode, name] = pool
            counts = np.asarray(counts)
            if Ry == 20:
                saved = np.load((WIDE if V == 16 else RUN)/mode/'diagnostic/distributions.npz')['counts']
                assert np.array_equal(counts, saved[0]), (mode, name, 'Saved population mismatch')
            population = dict(mean=float(counts.mean()), median=float(np.median(counts)),
                              p05=float(np.quantile(counts,.05)), p95=float(np.quantile(counts,.95)),
                              min=int(counts.min()), max=int(counts.max()),
                              fractionBelowSix=float(np.mean(counts<6)))
            pool = examples[mode, name]; guide = guides[mode][index]
            ns, ys, vc, _, _ = display.coordinates(pool)
            dv = np.float32(vc-guide[2]) if mode == 'continuous' else (views[pool].astype('i4')-int(views[target])).astype('f4')
            rho = np.float32(np.float32(ns.astype('f4')-guide[0])-np.float32(np.float32(3*guide[3])*dv))
            assert len(set(map(int,pool))) == len(pool) and target not in pool
            assert np.all(abs(dv)<=V) and np.all(abs(ys-target_y)<=Ry) and np.all(abs(rho)<=3*R)
            item['modes'][mode] = dict(population=population, exampleCount=len(pool), ids=pool.tolist(),
                                       dxPixels=((ns-target_n)/3).tolist(), dyRows=(ys-target_y).tolist(),
                                       deltaView=dv.tolist(), residualSubpixels=rho.tolist())
            print(name, mode, 'mean', population['mean'], 'example', len(pool), flush=True)
        result['bands'].append(item)

    # All comparisons use common axes. Every dot is an eligible physical address.
    xlim = max(abs(float(guides[m][index,3]))*V+R for m in MODES for _,V,_,R in BANDS)+1
    for kind in ('panel', 'xu'):
        fig, axes = plt.subplots(2,3,figsize=(14,7.2),layout='constrained',sharex=True,sharey=True)
        norm = Normalize(-16,16) if kind == 'panel' else Normalize(-20,20)
        for ri, mode in enumerate(MODES):
            a = float(guides[mode][index,3])
            for ci, item in enumerate(result['bands']):
                ax = axes[ri,ci]; data = item['modes'][mode]; V=item['viewRadius']; R=item['residualPixels']; Ry=item['rowRadius']
                dx=np.asarray(data['dxPixels']); dy=np.asarray(data['dyRows']); dv=np.asarray(data['deltaView'])
                if kind == 'panel':
                    ax.axhspan(-Ry-.3,Ry+.3,facecolor='#a2b4c4',alpha=.12,zorder=0)
                    sc=ax.scatter(dx,dy,c=dv,cmap='coolwarm',norm=norm,s=34,edgecolors='#263440',linewidths=.35)
                    ax.set_ylim(21.5,-21.5)
                    ax.set_ylabel(f'{NAMES[ri]}\nRow offset' if ci==0 else 'Row offset')
                else:
                    vv=np.linspace(-V,V,100)
                    ax.fill_betweenx(vv,a*vv-R,a*vv+R,color='#8598aa',alpha=.16)
                    ax.plot(a*vv,vv,color='#394956',lw=1.1,label='Ideal EPI')
                    sc=ax.scatter(dx,dv,c=dy,cmap='coolwarm',norm=norm,s=30,edgecolors='#263440',linewidths=.3,alpha=.85)
                    ax.set_ylim(-17.5,17.5)
                    ax.set_ylabel(f'{NAMES[ri]}\nView offset' if ci==0 else 'View offset')
                ax.scatter([0],[0],marker='*',s=125,c='#202020',zorder=5)
                ax.set_xlim(-xlim,xlim); ax.grid(alpha=.18); ax.set_axisbelow(True)
                ax.set_xlabel('Horizontal panel offset (logical pixels)')
                ax.set_title(f"{item['name']}\n±{V} views · {2*Ry+1} rows · ±{R} px residual\n{data['exampleCount']} eligible addresses",fontsize=10)
        label='View offset' if kind=='panel' else 'Row offset (projection includes all rows)'
        fig.colorbar(sc,ax=axes,shrink=.84,pad=.015,label=label)
        fig.suptitle(f"All eligible neighbours — saved target ({target_n//3}, {target_y}, {'RGB'[target_n%3]})\nBlack star = target (excluded); dots = every eligible address, not the six selected neighbours",fontsize=13)
        for suffix in ('png','svg'):
            fig.savefig(out/f'eligible-sets-{kind}.{suffix}',dpi=170)
        plt.close(fig)
    (out/'eligible-sets.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    lines=['# Three EPI eligible neighbourhoods','',
           'Offline reconstruction from saved Cornell guides; no renderer launched. Candidate membership uses the same full-row oracles used in the completed validation. Counts below use the same 4,095 unique targets in each camera mode. The two wide configurations reproduce the saved population counts exactly.','',
           '| Configuration | View radius | Rows | Residual radius | Mean eligible: Continuous | Mean eligible: Nominal |',
           '|---|---:|---:|---:|---:|---:|']
    for b in result['bands']:
        lines.append(f"| {b['name']} | ±{b['viewRadius']} | {b['rows']} | ±{b['residualPixels']} px = ±{b['residualSubpixels']} subpixels | {b['modes']['continuous']['population']['mean']:.2f} | {b['modes']['nominal-tiles']['population']['mean']:.2f} |")
    lines+=['','Eligibility: |Δv|≤V, |Δy|≤Ry, |Δx−aΔv|≤Rx; physical calibrated panel address; target excluded. In Continuous, v is the calibrated continuous ray coordinate; in Nominal, v is the actual integer camera ID. Angular candidates are ungated: neither same surface nor shift success is guaranteed. The same nominal view is allowed.','',
            'Original support is short in rows and thick around the EPI. Wide support is tall, thin and long in view. Latest support retains the tall thin profile but shortens its view extent. The latest set is a subset of the wide set within each camera model, but is not a subset of the original because it adds rows while removing large residuals.','',
            f"Example target: {result['target']}. Candidate counts in figure titles describe this one target; the table describes all sampled targets.",'',
            '![Panel addresses](eligible-sets-panel.png)','',
            '![Horizontal position/view projection](eligible-sets-xu.png)','',
            'The panel figure uses equal axes and colours points by view offset. The x–u projection collapses rows; coincident dots can overlap. Its grey strip is the allowed view/residual support and its centre line is the ideal EPI; colours show rows. Every point is an actual eligible address.','']
    (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    shutil.copy2(__file__,out/Path(__file__).name)
    (out/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'},indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=RUN/'eligible-set-comparison')
    main(ap.parse_args().out)
