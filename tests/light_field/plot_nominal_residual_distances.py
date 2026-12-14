"""Offline primary-hit distance versus actual nominal EPI residual; no renders."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'build/epi-analysis-deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


def main(run, camera_map, out, preview):
    hashes = {}
    def read(path):
        raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw

    cameras = np.frombuffer(read(camera_map), dtype='u1')
    assert len(cameras) == 11059200 and int(cameras.max()) < 66
    prior = json.loads(read(run/'primary-hit-row-analysis/results.json'))
    shader = run/'runtime/shaders/ReSTIRPathTracing/LFEPINominal.slang'
    read(shader)
    read(run/'calibration.json')
    edges = np.linspace(0., 1., 11)
    arms = {}
    styles = [('wide4', 4, '±4 views', '#008877', 'o', '-'),
              ('wide16', 16, '±16 views', '#cf6c24', 's', '--')]

    for name, radius, *_ in styles:
        folder = run/name/'nominal-tiles/diagnostic'
        samples = json.loads(read(folder/'samples.json'))
        assert [s['seed'] for s in samples] == prior['seeds']
        distances, residuals, offsets = [], [], []
        target_reference, guide_reference = None, None
        for sample in samples:
            meta, settings = sample['neighbors'], sample['statistics']
            assert settings['epiDirectNominalRankTiles'] and settings['epiGeometryGate']
            assert settings['randomDiskSampling'] == 'SameViewTableR10'
            assert settings['epiDirectViewRadius'] == radius and settings['epiDirectResidualRadius'] == 1
            assert meta['compatibilityGeometry'] == 'InitialPrimaryHit'
            n = meta['sampleCount']
            assert (meta['rounds'], n, meta['slots']) == (3, 4095, 6)
            path = folder/Path(meta['path']).name
            ids = np.frombuffer(read(path), dtype='<u4').reshape(3,n,6)[2]
            guide = np.frombuffer(read(Path(str(path)+'.epi-guide.f32')), dtype='<f4').reshape(n,4)
            target = np.frombuffer(read(Path(str(path)+'.compat-target.f32')), dtype='<f4').reshape(n,6).astype('f8')
            source = np.frombuffer(read(Path(str(path)+'.compat-source.f32')), dtype='<f4').reshape(3,n,6,6)[2].astype('f8')
            if target_reference is None:
                target_reference, guide_reference = target.copy(), guide.copy()
            assert np.array_equal(target, target_reference)
            assert np.array_equal(guide.view('u4'), guide_reference.view('u4'))
            targets = np.arange(n, dtype='i8')*meta['sampleStride']
            valid = ids != meta['invalidId']
            safe = np.where(valid, ids, 0).astype('i8')
            assert np.array_equal(guide[:,2], cameras[targets].astype('f4')-np.float32(32.5))
            # Preserve the saved shader's staged FP32 predicate, in address units.
            dv = (cameras[safe].astype('i4')-cameras[targets,None].astype('i4')).astype('f4')
            h = np.float32(np.float32(3)*guide[:,3,None])
            shift = np.float32(h*dv)
            dx = np.float32((safe % 4320).astype('f4')-guide[:,0,None])
            rho = np.float32(dx-shift)
            dy = np.abs(safe//4320-(targets//4320)[:,None])
            assert np.all(np.isfinite(rho[valid]))
            assert np.all(np.abs(rho[valid]) <= 3) and np.all(np.abs(dv[valid]) <= radius)
            assert np.all(dy[valid] <= 20) and np.all(safe[valid] < 11059200)
            assert np.all(np.sum(target[:,3:]**2,axis=-1)[np.any(valid,axis=1)] > .5)
            assert np.all(np.sum(source[...,3:]**2,axis=-1)[valid] > .5)
            delta = source[...,:3]-target[:,None,:3]
            distance = np.linalg.norm(delta,axis=-1)*1000
            assert np.all(np.isfinite(distance[valid]))
            distances.append(distance[valid])
            residuals.append(np.abs(rho[valid].astype('f8'))/3)
            offsets.append(dy[valid])
        d, r, y = map(np.concatenate, (distances, residuals, offsets))
        previous = prior['arms'][f'v{radius}-y20-r1']['overall']
        assert len(d) == previous['pairs']
        assert abs(float(d.mean())-previous['meanMm']) < 1e-12
        assert abs(float(np.median(d))-previous['medianMm']) < 1e-12
        assert abs(float(np.quantile(d,.95))-previous['p95Mm']) < 1e-12
        # [lo,hi), with the last bin including the exact upper support boundary.
        index = np.searchsorted(edges,r,side='right')-1
        index[r == edges[-1]] = len(edges)-2
        assert np.all((index >= 0) & (index < 10))
        bins = []
        for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            take = index == i
            assert np.any(take)
            bins.append(dict(lowerPx=float(lo),upperPx=float(hi),centerPx=float((lo+hi)/2),
                             count=int(take.sum()),medianMm=float(np.median(d[take])),
                             p95Mm=float(np.quantile(d[take],.95)),meanMm=float(d[take].mean()),
                             meanAbsRows=float(y[take].mean()),medianAbsRows=float(np.median(y[take]))))
        assert sum(b['count'] for b in bins) == len(d)
        arms[name] = dict(viewRadius=radius,rowRadius=20,residualRadiusPx=1,
                          pairs=len(d),residualMinPx=float(r.min()),residualMaxPx=float(r.max()),bins=bins)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#b2bbc4','text.color':'#253448',
                         'axes.labelcolor':'#253448','xtick.color':'#536174',
                         'ytick.color':'#536174','svg.fonttype':'none','pdf.fonttype':42})
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.9),sharex=True)
    fig.subplots_adjust(left=.075,right=.98,bottom=.16,top=.73,wspace=.23)
    fig.suptitle('Primary-hit distance',x=.075,y=.98,ha='left',fontsize=21)
    handles = [Line2D([],[],label=label,color=color,marker=marker,linestyle=style,
                      linewidth=2,markersize=5,markerfacecolor='white')
               for _,_,label,color,marker,style in styles]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.065,.91),ncol=2,
               frameon=False,handlelength=2.6,columnspacing=2)
    for ax,metric,title in zip(axes,['medianMm','p95Mm'],['Median','95th percentile']):
        largest = 0
        for name,_,label,color,marker,style in styles:
            bins = arms[name]['bins']
            values = [b[metric] for b in bins]
            largest = max(largest,max(values))
            ax.plot([b['centerPx'] for b in bins],values,color=color,linestyle=style,
                    marker=marker,linewidth=1.9,markersize=5,markerfacecolor='white',markeredgewidth=1.2)
        ax.set_title(title,fontsize=15,pad=12)
        ax.set(xlabel='|EPI residual| (px)',xlim=(0,1),ylim=(0,largest*1.15))
        ax.xaxis.set_major_locator(MultipleLocator(.2))
        ax.xaxis.set_minor_locator(MultipleLocator(.1))
        ax.grid(axis='y',color='#dfe5ea',linewidth=.8,zorder=0)
    axes[0].set_ylabel('Distance (mm)')
    out.mkdir(parents=True,exist_ok=True)
    stem = 'hit-distance-vs-epi-residual'
    artifacts = []
    for ext in ['png','svg','pdf']:
        path = out/f'{stem}.{ext}'
        fig.savefig(path,dpi=200,facecolor='white',bbox_inches='tight',pad_inches=.14)
        artifacts.append(path)
    plt.close(fig)
    record = dict(rendererLaunched=False,fixed=prior['fixed'],seeds=prior['seeds'],
                  samplesPerSeed=4095,population=prior['population'],
                  residual='abs(FP32(FP32(n-guideN)-FP32(FP32(3*shear)*FP32(j-j0)))) / 3 in logical pixels',
                  binning='0.1-pixel bins [lower,upper), final upper inclusive; symbols at bin centers; quantiles pooled over pairs and seeds, not averaged per-seed quantiles',
                  caveats=['All row offsets are pooled; the plot does not isolate horizontal residual from vertical separation, depth, or surface orientation.',
                           'P95 is a distribution percentile, not a confidence interval. No fitted curves.',
                           'These R10 spatial-prefix captures are separate from the later rectangular-spatial sweep.'],
                  sourceHashes=hashes,validation='All residuals in exact band; guide camera IDs verified; aggregate pair counts and distance statistics reproduce prior row analysis',
                  arms=arms,artifactHashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts})
    (out/f'{stem}.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    shutil.copy2(__file__,out/Path(__file__).name)
    if preview:
        preview.mkdir(parents=True,exist_ok=True)
        shutil.copy2(out/f'{stem}.png',preview/f'{stem}.png')
    print(json.dumps({'output':str(out),'rendererLaunched':False,'arms':arms}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--camera-map',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--preview',type=Path)
    args = parser.parse_args()
    main(args.run,args.camera_map,args.out,args.preview)
