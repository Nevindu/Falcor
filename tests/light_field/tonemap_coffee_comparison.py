"""Deterministic common-exposure display exports of the saved CoffeeMaker HDRs."""
from pathlib import Path
import hashlib
import html
import json

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'build/lf-coffee-selection/20260929T011239Z'
OUT=RUN/'tonemapped'
OUT.mkdir(exist_ok=True)
jobs=[('PT-4096spp',next((RUN/'PT').glob('pt-4096spp.*.exr')))]
jobs += [(f'{method}-{rounds}round',next((RUN/f'{method}-{rounds}round').glob('sample-00.*.exr')))
         for rounds in [1,3] for method in ['Disk16','PrunedRace','Envelope']]
records=[]
for name,path in jobs:
    with OpenEXR.File(str(path)) as source:
        rgb=next(iter(source.channels().values())).pixels[...,:3].copy()
    assert rgb.shape==(2560,1440,3) and np.isfinite(rgb).all() and np.min(rgb)>=0
    # Preserve the earlier preview's exact curve and exposure for every method.
    display=np.power(rgb/(1.+rgb),1./2.2)
    pixels=np.uint8(np.clip(display,0.,1.)*255.)
    image=Image.fromarray(pixels)
    target=OUT/(name+'.png')
    image.save(target)
    with Image.open(target) as check:
        assert check.size==(1440,2560) and np.array_equal(np.asarray(check),pixels)
    records.append(dict(name=name,source=str(path),sourceSHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        png=target.name,dimensions=[1440,2560],seed=None if name.startswith('PT') else 100000))

font_path=Path('C:/Windows/Fonts/segoeui.ttf')
font=ImageFont.truetype(str(font_path),23) if font_path.exists() else ImageFont.load_default()
small=ImageFont.truetype(str(font_path),19) if font_path.exists() else font
w,h,pad,header,label=360,640,20,90,42
sheet=Image.new('RGB',(4*w+5*pad,header+2*(h+label+pad)+pad),'#f1f3f5')
draw=ImageDraw.Draw(sheet)
draw.text((pad,12),'CoffeeMaker | Falcor 9 Hybrid | static camera',font=font,fill='#111827')
draw.text((pad,48),'Same exposure: Reinhard + gamma 2.2. Reuse images: one frame, seed 100000.',font=small,fill='#374151')
for row,rounds in enumerate([1,3]):
    for col,method in enumerate(['PT','Disk16','PrunedRace','Envelope']):
        name='PT-4096spp' if method=='PT' else f'{method}-{rounds}round'
        x=pad+col*(w+pad); y=header+row*(h+label+pad)
        title='PT reference | 4096 spp' if method=='PT' else f'{method} | {rounds} reuse round'+('s' if rounds>1 else '')
        draw.text((x,y+6),title,font=small,fill='#111827')
        with Image.open(OUT/(name+'.png')) as img:
            sheet.paste(img.resize((w,h),Image.Resampling.LANCZOS),(x,y+label))
sheet.save(OUT/'comparison.png')
manifest=dict(exposureMultiplier=1.,curve='display = (linearRGB / (1 + linearRGB)) ** (1/2.2)',
    quantization='uint8(clip(display,0,1)*255), matching prior preview',
    nativeInterlaced=True,fullResolutionPNGs=True,perImageNormalization=False,
    methods='First common seed (100000), raw single-frame output; no eight-seed averaging, denoising or reconstruction.',
    reference='Conventional LF PT, 4096 spp',contactSheet='Only the contact sheet is resized; Lanczos in display space.',
    purpose='Visual previews only. All benchmark metrics use original linear HDR EXRs.',images=records)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
cards='\n'.join(f'<a href="{html.escape(r["png"])}"><img loading="lazy" src="{html.escape(r["png"])}" alt="{html.escape(r["name"])}"><span>{html.escape(r["name"])}</span></a>' for r in records)
(OUT/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CoffeeMaker tone-mapped images</title>
<style>body{margin:32px;background:#f1f3f5;color:#111827;font:16px system-ui}h1{font-size:26px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:20px}a{color:inherit;background:white;text-decoration:none;padding:12px;border-radius:8px}img{width:100%;height:auto}span{display:block;padding-top:10px}p{line-height:1.5;max-width:1000px}</style>
<h1>CoffeeMaker · Falcor 9 Hybrid · Static camera</h1><p>All seven images use the same exposure and Reinhard + gamma 2.2 curve. Click an image for its native 1440×2560 PNG. Candidate images are the same first independent seed (100000), one fresh spp per physical subpixel, with no temporal reuse or repurposing. The PT reference has 4096 spp. These are interlaced panel buffers, not reconstructed individual views. Metrics were computed on the original linear HDR data.</p><p><a href="comparison.png">Open comparison sheet</a> · <a href="manifest.json">Export details</a></p><div class="grid">'''+cards+'</div></html>',encoding='utf-8')
print(json.dumps(dict(output=str(OUT),nativePNGs=len(records),contactSheet=str(OUT/'comparison.png')),indent=2))
