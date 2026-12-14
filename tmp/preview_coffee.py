from pathlib import Path
import numpy as np
import OpenEXR
from PIL import Image

root=Path(__file__).resolve().parents[1]/'build/lf-coffee-selection/20260929T011239Z'
paths=list((root/'PT').glob('pt-4096spp.*.exr')) or list((root/'PrunedRace-1round').glob('sample-00.*.exr'))
with OpenEXR.File(str(paths[0])) as f:
    rgb=next(iter(f.channels().values())).pixels[...,:3].copy()
assert np.isfinite(rgb).all() and np.any(rgb>0)
print(dict(source=str(paths[0]),mean=float(rgb.mean()),maximum=float(rgb.max()),minimum=float(rgb.min())))
mapped=np.power(rgb/(1+rgb),1/2.2)
Image.fromarray(np.uint8(np.clip(mapped,0,1)*255)).resize((432,768),Image.Resampling.LANCZOS).save(root/'preview.png')
