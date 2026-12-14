"""Geometry-aligned surface/noise inspection from saved one- and three-round EXRs."""
from pathlib import Path
import html
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read, write, rgb, sha
from benchmark_quilt_round3 import OUT, DEST, SEEDS
from analyze_quilt_lambertian_support import geometry
from analyze_quilt_noise_correlation import pixel_id, moment_matrices, with_uncertainty
from visualize_quilt_round3_captures import display, font, tile, board

VIEWS=list(range(30,35))
ANCHOR=32
SIZE=96
PATCHES=[dict(key='wall',name='Back wall',x=128,y=176,object=3),
         dict(key='box',name='Large box face',x=80,y=320,object=6)]
ARMS=['spatial_r10','epi_8']
LABELS=['Spatial-only','EPI-8']
LUMA=np.array([.299,.587,.114])
LIMIT=.5
OUTPUTS={1:OUT/'epi8-extension/analysis/aligned-noise',3:DEST/'analysis/aligned-noise'}


def mappings():
    m,g,_=geometry()
    # Revalidate the analytic scene against the campaign's saved GPU depths.
    dep,obj,_,_=m.hit(g['target']);valid=(obj>0)&~g['miss']
    depth_error=float(abs(dep[valid]-g['depth'][valid]).max())
    mismatches=int(np.sum((obj!=0)!=~g['miss']))
    assert mismatches<10 and depth_error<1e-3
    result=[]
    for patch in PATCHES:
        xx,yy=np.meshgrid(np.arange(patch['x'],patch['x']+SIZE),np.arange(patch['y'],patch['y']+SIZE))
        target=pixel_id(xx.ravel(),yy.ravel(),ANCHOR)
        depth,obj,pos,norm=m.hit(target)
        assert np.all(obj==patch['object'])
        # Derived by projecting the same 3-D point through the calibrated off-axis cameras.
        shear=m.F*m.B*(1/1.2-1/depth)
        ids=[];validation=[]
        for view in VIEWS:
            projected=xx.ravel()+shear*(view-ANCHOR)
            x=np.floor(projected+.5).astype('i8');y=yy.ravel()
            assert np.all((x>=0)&(x<372)&(y>=0)&(y<682))
            source=pixel_id(x,y,view)
            _,so,sp,sn=m.hit(source)
            same=(so==obj)&(np.sum(sn*norm,axis=1)>.999)
            assert np.all(same),(patch['key'],view,'Surface mismatch')
            delta=np.linalg.norm(sp-pos,axis=1)
            ids.append(source.reshape(SIZE,SIZE))
            validation.append(dict(view=view,sameSurfaceFraction=float(same.mean()),
                uniqueNativePixels=int(len(np.unique(source))),anchorPixels=SIZE*SIZE,
                projectedXRange=[float(projected.min()),float(projected.max())],
                maxPixelRoundingError=float(abs(x-projected).max()),
                medianWorldMismatchMM=float(np.median(delta)*1000),maxWorldMismatchMM=float(delta.max()*1000)))
        result.append(dict(patch=patch,ids=np.stack(ids),validation=validation,
            shearRange=[float(shear.min()),float(shear.max())]))
    return result,dict(sampledGPUHitMismatches=mismatches,maxSampledGPUDepthErrorMeters=depth_error)


def folder(rounds,arm):
    if rounds==3:return DEST/'quality'/arm
    return OUT/('epi8-extension/quality/epi_8' if arm=='epi_8' else 'quality/spatial_r10')


def color_noise(a):
    colors=matplotlib.colormaps['RdBu_r'](np.clip((a+LIMIT)/(2*LIMIT),0,1))[...,:3]
    return Image.fromarray(np.round(colors*255).astype('u1'))


def strip(values,labels,title,footer,path,noise=False):
    scale=2;cell=SIZE*scale;left=145;gap=10;top=75;bottom=55
    result=Image.new('RGB',(left+len(VIEWS)*(cell+gap),top+len(labels)*(cell+35)+bottom),'#edf2f5')
    draw=ImageDraw.Draw(result);draw.text((14,12),title,font=font(22),fill='#203342')
    for j,view in enumerate(VIEWS):draw.text((left+j*(cell+gap),top-28),f'View {view}',font=font(18),fill='#203342')
    for i,label in enumerate(labels):
        y=top+i*(cell+35);draw.text((12,y+cell//2-10),label,font=font(18),fill='#203342')
        for j in range(len(VIEWS)):
            image=color_noise(values[i,j]) if noise else display(values[i,j])
            image=image.resize((cell,cell),Image.Resampling.NEAREST)
            result.paste(image,(left+j*(cell+gap),y))
    draw.text((14,result.height-37),footer,font=font(15),fill='#203342');result.save(path)


def correlation(values):
    luminance=values.astype('f8')@LUMA # [seed,view,y,x]
    centered=luminance-luminance.mean(axis=0,keepdims=True)
    v=centered.transpose(1,0,2,3).reshape(len(VIEWS),-1)
    covariance=v@v.T/((len(SEEDS)-1)*SIZE*SIZE)
    diagonal=np.diag(covariance)
    rho=covariance/np.sqrt(diagonal[:,None]*diagonal[None,:])
    a=luminance[:,:-1].reshape(len(SEEDS),-1);b=luminance[:,1:].reshape(len(SEEDS),-1)
    adjacent=with_uncertainty(moment_matrices(a,b),a.shape[1])
    return centered,dict(viewCorrelationMatrix=rho.tolist(),viewCovarianceMatrix=covariance.tolist(),
        pooledAdjacent=adjacent,observationsPerSeed=int(a.shape[1]),
        note='Patch-local descriptive statistic; same reference-view pixels across all views, centered separately per view/pixel across eight seeds. Approximate whole-seed jackknife intervals; no independent-pixel significance assumption.')


def main():
    mapping,validation=mappings();all_ids=np.stack([v['ids'] for v in mapping])
    reference=rgb(OUT/'reference.exr')
    refpatches=reference.reshape(-1,3)[all_ids]
    refview=display(tile(reference,ANCHOR));context=refview.resize((744,1364),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(context)
    for p,c in zip(PATCHES,['#ff3bb5','#36e1ff']):
        draw.rectangle([2*p['x'],2*p['y'],2*(p['x']+SIZE)-1,2*(p['y']+SIZE)-1],outline=c,width=3)
        draw.text((2*p['x']+5,2*p['y']+4),p['name'],fill=c,font=font(20))
    reference_hash=sha(OUT/'reference.exr');del reference
    historical={r['arm']:r for r in read(OUT/'epi8-extension/analysis/summary.json')['rows']}
    recent={r['arm']:r for r in read(DEST/'analysis/summary.json')['rows']}
    all_results={}
    for rounds,destination in OUTPUTS.items():
        round_label=f'{rounds} round'+('s' if rounds!=1 else '')
        destination.mkdir(exist_ok=True);context.save(destination/'patch-context.png')
        samples={};sources={};views={}
        for arm in ARMS:
            f=folder(rounds,arm);rows=read(f/'samples.json');assert [r['seed'] for r in rows]==SEEDS
            configuration=read(f/'configuration.json')
            assert configuration['options']['lightFieldOptions']['rounds']==rounds
            assert not configuration['options']['reSTIRPathTracingOptions']['useTemporalResampling']
            frames=[];sources[arm]=[]
            for i,row in enumerate(rows):
                path=f/row['image'];image=rgb(path)
                frames.append(image.reshape(-1,3)[all_ids])
                if i==0:views[arm]=display(tile(image,ANCHOR))
                sources[arm].append(dict(seed=row['seed'],path=str(path),sha256=sha(path)))
                del image
            samples[arm]=np.stack(frames)
            print(f'Loaded {rounds} rounds {arm}, eight paired captures',flush=True)
        board([views[a] for a in ARMS]+[refview],[f'{l} | {round_label}' for l in LABELS]+['PT | 4096 spp'],
            f'Central view 32 | seed {SEEDS[0]}',
            'Actual single-frame captures. Fixed -1 EV plus sRGB. No denoising or accumulation.',destination/'central-view-comparison.png')
        results={};html_patches=''
        npz={}
        for pi,mapping_row in enumerate(mapping):
            p=mapping_row['patch'];key=p['key'];centered=[];results[key]={}
            beauty=np.stack([samples[a][0,pi] for a in ARMS])
            errors=np.stack([(samples[a][0,pi].astype('f8')-refpatches[pi])@LUMA for a in ARMS])
            strip(beauty,LABELS,f'{p["name"]}: aligned surface | {round_label}',
                'Same world patch, nearest camera pixel; 2x nearest display; common -1 EV plus sRGB.',destination/f'{key}-beauty.png')
            strip(errors,LABELS,f'{p["name"]}: signed PT error | {round_label}',
                'Seed 27182819. Blue below PT, red above PT; common linear luminance range -0.5 to +0.5.',destination/f'{key}-error.png',True)
            for arm in ARMS:
                noise,stats=correlation(samples[arm][:,pi]);centered.append(noise);results[key][arm]=stats
                npz[f'{key}_{arm}_rgb']=samples[arm][:,pi]
                npz[f'{key}_{arm}_centered_luminance']=noise.astype('f4')
            centered=np.stack(centered) # [method,seed,view,y,x]
            for si,seed in enumerate(SEEDS):
                strip(centered[:,si],LABELS,f'{p["name"]}: aligned noise | {round_label} | seed {seed}',
                    'Per-pixel mean over 8 seeds removed. Blue negative, red positive; common range -0.5 to +0.5.',destination/f'{key}-noise-seed{si}.png',True)
            fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
            for ax,arm,label in zip(axes,ARMS,LABELS):
                matrix=np.array(results[key][arm]['viewCorrelationMatrix'])
                im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis')
                ax.set(xticks=range(5),yticks=range(5),xticklabels=VIEWS,yticklabels=VIEWS,title=label,xlabel='View',ylabel='View')
                for y in range(5):
                    for x in range(5):ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',color='white' if matrix[y,x]<.6 else 'black',fontsize=10)
            fig.colorbar(im,ax=axes,label='Seed-centered correlation (negative values shown at minimum color)')
            fig.suptitle(f'{p["name"]} | {round_label} | all eight seeds');fig.savefig(destination/f'{key}-correlation.png',dpi=150);plt.close(fig)
            stats_table=''.join(f'<tr><td>{label}</td><td>{results[key][arm]["pooledAdjacent"]["rho"]:.4f}</td><td>[{results[key][arm]["pooledAdjacent"]["rhoCI95"][0]:.4f}, {results[key][arm]["pooledAdjacent"]["rhoCI95"][1]:.4f}]</td></tr>' for arm,label in zip(ARMS,LABELS))
            seed_links=' · '.join(f'<a href="{key}-noise-seed{i}.png">Seed {i+1}: {seed}</a>' for i,seed in enumerate(SEEDS))
            max_distance=max(v['maxWorldMismatchMM'] for v in mapping_row['validation'])
            html_patches+=f'''<section id="{key}"><h2>{p['name']}: aligned across views 30–34</h2>
<p>Anchor view 32, x={p['x']}–{p['x']+SIZE-1}, y={p['y']}–{p['y']+SIZE-1}. Every displayed sample hits the same object and surface plane in the analytic scene check. Maximum distance from the anchor's intended world point after nearest-pixel projection: {max_distance:.3f} mm.</p>
<h3>Noise with static shading removed</h3><p>Top: spatial-only. Bottom: EPI-8. Each column is the same geometrically aligned surface patch in another view. The first saved seed is shown. Repeated red/blue features across columns indicate shared angular noise.</p>
<img src="{key}-noise-seed0.png" alt="Aligned seed-centered noise for the {p['name']}">
<p>Inspect every saved seed at full resolution: {seed_links}.</p>
<h3>Appearance and reference error</h3><img src="{key}-beauty.png" alt="Aligned appearance patches at common exposure"><img src="{key}-error.png" alt="Aligned signed errors against the same view's PT pixels">
<details><summary>Patch-local correlation across all eight seeds</summary><p>These describe this chosen patch; they are not replacements for the benchmark's full geometric pair population. Intervals use a whole-seed jackknife with t(7), are approximate and unadjusted. Pixels are not treated as independent repetitions.</p><table><tr><th>Method</th><th>Pooled adjacent-view ρ</th><th>Approximate 95% interval</th></tr>{stats_table}</table><img src="{key}-correlation.png" alt="Pairwise correlation matrix for the aligned views"></details></section>'''
        np.savez_compressed(destination/'aligned-samples.npz',sourcePixelIDs=all_ids,referenceRGB=refpatches,**npz)
        summary=dict(rounds=rounds,anchorView=ANCHOR,views=VIEWS,patchSize=SIZE,seeds=SEEDS,
            displaySeed=SEEDS[0],patches=[{k:v for k,v in row.items() if k!='ids'} for row in mapping],
            mapping='Project anchor primary-hit world points through calibrated horizontal off-axis cameras. Nearest pixel, no bilinear interpolation. Same object and face normal verified in every displayed view.',
            analyticGeometryValidation=validation,statistics=results,sources=sources,
            reference=dict(path=str(OUT/'reference.exr'),sha256=reference_hash,spp=4096),
            noiseDefinition='Luminance(frame,view,pixel) minus its mean over the eight frame seeds, separately at each view/pixel. No averaging between views or neighboring pixels.',
            errorDefinition='Frame luminance minus PT luminance at the same selected source pixel in that view; reference is warped by exactly the same nearest-pixel map.',
            noiseDisplayRange=[-LIMIT,LIMIT],errorDisplayRange=[-LIMIT,LIMIT],beautyExposureEV=-1,
            magnification=2,displayInterpolation='nearest',primaryEmission='Retained in beauty; neither selected patch is emissive; fixed components cancel under centering.',
            controllerSHA256=sha(Path(__file__)))
        write(destination/'summary.json',summary);all_results[rounds]=summary
        comparison=[]
        for a,label in zip(ARMS,LABELS):
            o=historical[a] if rounds==1 else recent[a]
            mse=o['MSE'];delta=o['MSEChangePercent'] if rounds==1 else o['relativeMSEPercent']
            ms=o['medianMs'] if rounds==1 else o['timing']['medianMs']
            comparison.append(f'<tr><td>{label}</td><td>{mse:.7f}</td><td>{delta:+.2f}%</td><td>{ms:.2f}</td></tr>')
        other=OUTPUTS[3 if rounds==1 else 1]/'index.html'
        outcome='EPI-8 reduced whole-quilt MSE by 10.81% versus spatial-only in this one-round experiment.' if rounds==1 else 'EPI-8 had 21.98% higher whole-quilt MSE than spatial-only after three rounds.'
        page=f'''<!doctype html><meta charset="utf-8"><title>{rounds}-round quilt: aligned angular noise</title>
<style>body{{font:16px/1.6 system-ui;max-width:1250px;margin:32px auto;padding:0 22px;color:#203342}}img{{max-width:100%;display:block;margin:22px auto}}a{{color:#17658c}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{padding:10px;border-bottom:1px solid #ccd6dd;text-align:right}}td:first-child,th:first-child{{text-align:left}}nav,.note{{padding:16px;background:#edf2f5}}summary{{cursor:pointer;font-weight:600}}h2{{margin-top:42px}}.context{{max-height:650px;width:auto}}</style>
<h1>{rounds}-round quilt reuse: aligned angular noise</h1>
<nav><a href="#wall">Back wall</a> · <a href="#box">Box face</a> · <a href="#method">Alignment and noise definitions</a> · <a href="{other.as_uri()}">Open {3 if rounds==1 else 1}-round counterpart</a></nav>
<p>Actual saved Falcor 9 captures: fully Lambertian Cornell, emission-only light, 66 views at 18.409 mm per view, one initial path tree per pixel, six neighbors per round, temporal reuse off. This page compares the same EPI-8 and spatial R=10 policies at {rounds} reuse round{'s' if rounds!=1 else ''}. <b>{outcome}</b></p>
<table><tr><th>Method</th><th>Whole-quilt MSE</th><th>vs spatial at {rounds} round{'s' if rounds!=1 else ''}</th><th>ms/frame</th></tr>{''.join(comparison)}</table>
<p>These numbers are the saved benchmark results, not a score selected from the displayed patches. Timing comes from that round count's own campaign. The visual first seed and surface regions are fixed across methods and round counts.</p>
<h2>Full central view for context</h2><img src="central-view-comparison.png" alt="Actual full view: spatial-only, EPI-8 and PT at identical exposure">
<details><summary>Where the two surface patches are located</summary><img class="context" src="patch-context.png" alt="PT reference with back-wall and box-face patch outlines"></details>
{html_patches}
<section id="method"><h2>How to interpret this comparison</h2>
<p><b>Geometry alignment:</b> intersect each pixel in the view-32 patch with the known Cornell geometry. Project that world point into every camera in views 30–34. In these horizontal off-axis cameras, x′=x+F·B·(1/C−1/z)·(v′−32), y′=y, with F in pixels, spacing B, convergence distance C and camera-space depth z. Select floor(x′+0.5). The flat wall shifts uniformly; the tilted box face uses depth at every anchor pixel. Object and plane agreement is checked after projection. Selection depends only on geometry, never on noisy colors.</p>
<p><b>Finite pixel sampling:</b> alignment identifies the same surface patch to nearest-pixel precision, not an exact continuous sample at every world point. No bilinear interpolation is used, since it would smooth the noise and alter its covariance. The remaining subpixel/world mismatch is reported above. Mapping the tilted box into view 30 repeats one native-pixel column: 9,120 unique pixels for 9,216 anchor locations. All other patch/view maps have 9,216 unique pixels. The same mapping is used for both methods and round counts. Each selected native pixel is enlarged by a factor of two using nearest-neighbor display. Browser downscaling can still hide detail; open the linked PNG at 100% for inspection.</p>
<p><b>Noise:</b> for each selected pixel in each view independently, subtract its mean luminance over the eight saved seeds from the first seed's luminance. This removes persistent shading and does not mix neighboring views or image pixels. Since that mean includes the displayed seed, the result is a centered noise realization rather than an unbiased estimate of its total squared error. The same operation and fixed ±0.5 linear-luminance color scale are used for both methods and both round counts. No per-patch contrast normalization is applied.</p>
<p><b>PT error:</b> subtract the PT reference at that same source-view pixel before alignment. This keeps geometric/shading variation from masquerading as correlated error. It includes finite PT reference noise and any estimator bias. Noise centering does not use the PT image, so shared reference noise cannot create the centered-noise correlation.</p>
<p><b>Appearance:</b> all beauty images use fixed −1 EV, clipping to [0,1], then the sRGB transfer. Error and noise maps use original unclipped HDR values. No denoising or additional rendering was performed. A repeatable pattern across aligned views is angular coherence; a single displayed seed alone does not establish statistical significance. The optional correlation matrices use all eight seeds.</p>
<p><a href="summary.json">Inputs, geometry checks, definitions and local statistics</a> · <a href="aligned-samples.npz">Numeric aligned samples and exact source-pixel IDs</a> · <a href="{(DEST/'analysis/report.html').as_uri()}">Full implementation and one/three-round benchmark report</a></p></section>'''
        (destination/'index.html').write_text(page,encoding='utf-8')
        (destination/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        print('Created '+str(destination/'index.html'),flush=True)
    # Add discoverable links to the already-open visual comparison, without changing its captures.
    old=DEST/'analysis/visual-comparison/index.html';text=old.read_text(encoding='utf-8')
    marker='<h2>Central view at native pixel resolution</h2>'
    block='<p id="aligned-noise-links"><b>New: geometry-aligned angular noise</b> — <a href="../aligned-noise/index.html">Three rounds</a> · <a href="'+(OUTPUTS[1]/'index.html').as_uri()+'">One round, where EPI-8 beats spatial-only</a>.</p>\n'
    if 'id="aligned-noise-links"' not in text:
        assert text.count(marker)==1;old.write_text(text.replace(marker,block+marker),encoding='utf-8')
    print({r:{p:{a:round(v['pooledAdjacent']['rho'],4) for a,v in s.items()} for p,s in row['statistics'].items()} for r,row in all_results.items()},flush=True)


if __name__=='__main__':main()
