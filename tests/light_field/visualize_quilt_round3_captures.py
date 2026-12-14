"""Display actual paired benchmark captures with a common fixed transform."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_round3 import OUT, DEST
from single_view_equal_time import rgb, read, write, sha

D=DEST/'analysis/visual-comparison'
VIEW=32
LUMA=np.array([.299,.587,.114])


def tile(a,v):
    x=(v%11)*372;y=(5-v//11)*682
    return a[y:y+682,x:x+372]


def display(a):
    linear=np.clip(a*.5,0,1)
    srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    return Image.fromarray(np.round(srgb*255).astype('uint8'))


def font(size):return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)


def board(images,labels,title,footer,path,columns=3):
    w,h=images[0].size;gap=14;top=78;bottom=52;rows=(len(images)+columns-1)//columns
    result=Image.new('RGB',(columns*w+(columns+1)*gap,rows*(h+38)+top+bottom),'#edf2f5')
    draw=ImageDraw.Draw(result);draw.text((gap,15),title,font=font(23),fill='#203342')
    for i,(im,label) in enumerate(zip(images,labels)):
        x=gap+(i%columns)*(w+gap);y=top+(i//columns)*(h+38)
        draw.text((x,y-28),label,font=font(19),fill='#203342');result.paste(im,(x,y))
    draw.text((gap,result.height-35),footer,font=font(15),fill='#203342')
    result.save(path)


def main():
    D.mkdir(exist_ok=True)
    sources={};images={};seed=None
    for arm in ['spatial_r10','epi_8']:
        folder=DEST/'quality'/arm;row=read(folder/'samples.json')[0]
        if seed is None:seed=row['seed']
        assert seed==row['seed']
        path=folder/row['image'];images[arm]=rgb(path)
        sources[arm]=dict(path=str(path),sha256=sha(path),seed=seed)
    images['pt']=rgb(OUT/'reference.exr');sources['pt']=dict(path=str(OUT/'reference.exr'),sha256=sha(OUT/'reference.exr'),spp=4096)
    names=['spatial_r10','epi_8','pt'];labels=['Spatial-only | 3 rounds','EPI-8 | 3 rounds','PT reference | 4096 spp']
    native={a:display(tile(images[a],VIEW)) for a in names}
    for a in names:
        native[a].save(D/f'{a}-view32.png')
        display(images[a]).save(D/f'{a}-quilt.png')
    board([native[a] for a in names],labels,f'Central view 32 | same seed {seed}',
        'Native 372 x 682 pixels per view. Fixed -1 EV then sRGB; no denoising or spatial filtering.',D/'central-view-comparison.png')
    # Fixed flat-surface regions selected from the PT reference, not method noise.
    crops=[dict(name='Back wall',box=[112,166,240,294]),dict(name='Large box face',box=[64,304,192,432])]
    crop_images=[];crop_labels=[]
    for crop in crops:
        for a,label in zip(names,labels):
            im=native[a].crop(tuple(crop['box'])).resize((384,384),Image.Resampling.NEAREST)
            crop_images.append(im);crop_labels.append(crop['name']+' | '+label.split(' | ')[0])
    board(crop_images,crop_labels,'Identical flat-surface crops | view 32',
        'Each 128 x 128 crop is enlarged 3x with nearest-neighbor display. Same fixed exposure.',D/'surface-crops.png')
    angular_images=[];angular_labels=[]
    for a,label in zip(names[:2],labels[:2]):
        for v in [31,32,33]:
            angular_images.append(display(tile(images[a],v)))
            angular_labels.append(label.split(' | ')[0]+f' | view {v}')
    board(angular_images,angular_labels,'Adjacent views | same seed and exposure',
        'Spatial-only on top; EPI-8 below. Camera motion changes geometry positions; images are not warped.',D/'adjacent-views.png')
    fig,axes=plt.subplots(1,2,figsize=(8.8,8),layout='constrained')
    for ax,a,label in zip(axes,names[:2],labels[:2]):
        error=(tile(images[a],VIEW).astype('f8')-tile(images['pt'],VIEW))@LUMA
        im=ax.imshow(error,cmap='RdBu_r',vmin=-.5,vmax=.5,interpolation='nearest')
        ax.set_title(label);ax.set_axis_off()
    fig.colorbar(im,ax=axes,label='Signed luminance error in linear HDR units (clipped display at +/-0.5)',shrink=.8)
    fig.suptitle('View 32: raw error against PT | no smoothing',fontsize=14)
    fig.savefig(D/'signed-error.png',dpi=150);plt.close(fig)
    rawlinks=' · '.join(f'<a href="{Path(sources[a]["path"]).as_uri()}">{label} EXR</a>' for a,label in zip(names,labels))
    html=f'''<!doctype html><meta charset="utf-8"><title>Actual quilt captures: spatial-only and EPI-8</title>
<style>body{{font:16px/1.6 system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#203342}}img{{display:block;max-width:100%;height:auto;margin:20px auto}}a{{color:#21618b}}h2{{margin-top:40px}}</style>
<h1>Actual captures: spatial-only versus EPI-8</h1>
<p>Three reuse rounds, six neighbors per round, one fresh initial path tree per pixel, temporal reuse off. Same fully Lambertian Cornell scene and 18.409 mm/view spacing. EPI-8 has the highest measured incoming-neighbor and adjacent-view output correlation among these three-round methods.</p>
<p>First saved seed <b>{seed}</b>, central view <b>32</b> (zero-based). These are existing single-frame benchmark outputs; no rendering was repeated. The PT reference is 4096 spp. Display applies the same fixed -1 EV exposure, clips RGB to [0,1], and converts linear RGB to sRGB. Primary emission is retained in the beauty images. No denoising, smoothing, resampling of native views, or per-image exposure adjustment is used.</p>
<p id="aligned-noise-links"><b>Geometry-aligned angular noise</b> — <a href="../aligned-noise/index.html">Three rounds</a> · <a href="{(OUT/'epi8-extension/analysis/aligned-noise/index.html').as_uri()}">One round, where EPI-8 beats spatial-only</a>.</p>
<h2>Central view at native pixel resolution</h2><img src="central-view-comparison.png" alt="Actual spatial-only, EPI-8 and PT central-view images at common exposure">
<p>Open original PNGs at 100% to avoid browser downscaling: <a href="spatial_r10-view32.png">Spatial-only</a> · <a href="epi_8-view32.png">EPI-8</a> · <a href="pt-view32.png">PT reference</a>.</p>
<h2>Matched surface crops</h2><p>The crops were selected from the PT reference. Back wall: x=112–239, y=166–293. Large-box face: x=64–191, y=304–431. Each 128×128 region is magnified 3× using nearest-neighbor display.</p><img src="surface-crops.png" alt="Same wall and box-face regions magnified without interpolation">
<h2>Signed error against the reference</h2><p>Computed from unclipped linear-HDR captures using luminance weights (0.299, 0.587, 0.114). Blue is below PT; red is above PT. Both methods use the same ±0.5 display range. Primary emission cancels in the subtraction. This is one-frame error, including finite-reference noise, rather than the seed-centered correlation estimator.</p><img src="signed-error.png" alt="Signed luminance errors at identical scale">
<h2>Compare neighboring views</h2><p>Spatial-only is the top row and EPI-8 is the bottom row. The cameras differ, so scene features and their noise patterns can move along the EPI. These displayed views are not geometrically aligned or warped.</p><img src="adjacent-views.png" alt="Views 31, 32 and 33 for each method">
<p>High angular correlation means that noise repeats across views; it does not by itself establish larger visible blotches within one view. For these methods, measured adjacent-pixel output correlation is 0.121 for spatial-only and 0.112 for EPI-8, while adjacent-view correlation is 0.003 and 0.887 respectively. Inspect the crops and adjacent views separately; a single image cannot establish covariance across random seeds.</p>
<p>Full-resolution quilt PNGs: <a href="spatial_r10-quilt.png">Spatial-only</a> · <a href="epi_8-quilt.png">EPI-8</a> · <a href="pt-quilt.png">PT reference</a>. These are large atlases; zooming out can hide noise.</p>
<p>Unmodified HDR sources: {rawlinks}</p><p><a href="../report.html">Return to the implementation and benchmark report</a> · <a href="provenance.json">Display settings and source hashes</a></p>'''
    (D/'index.html').write_text(html,encoding='utf-8')
    write(D/'provenance.json',dict(view=VIEW,adjacentViews=[31,32,33],seed=seed,rounds=3,
        displayExposureEV=-1,transfer='linear RGB * 0.5; clip [0,1]; standard sRGB transfer; uint8 PNG',
        smoothing=False,crops=crops,cropMagnification=3,cropInterpolation='nearest',errorLuminanceWeights=LUMA.tolist(),errorRange=[-.5,.5],sources=sources,
        controllerSHA256=sha(Path(__file__))))
    print('Visual comparison saved: '+str(D/'index.html'),flush=True)


if __name__=='__main__':main()
