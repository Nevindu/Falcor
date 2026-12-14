"""Analyze scalar-per-physical-target EXRs from investigate_joint_fallback.py."""
import argparse
import json
from pathlib import Path
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
out = args.directory
(out/'analyzer.py').write_bytes(Path(__file__).read_bytes())
def load(name):
    pixels = next(iter(OpenEXR.File(str(next(out.glob(name + '.*.exr')))).channels().values())).pixels[..., :3].copy()
    assert pixels.shape == (2560, 1440, 3) and np.isfinite(pixels).all(), name
    return pixels

alpha, depth, gamma, reason, instance, view, errors = [load(name) for name in ['shear','depth','gamma','reason','instance','view','pool-errors']]
fallback, hit = reason != 0, depth > 0
assert np.isin(reason, [0, 1, 2, 3]).all()
assert np.all((instance > 0) == hit)
assert np.all((reason == 3) == (gamma > 1.25))
def quantiles(data):
    return {str(q): float(v) for q,v in zip([0,1,25,50,75,99,100], np.percentile(data,[0,1,25,50,75,99,100]))} if data.size else {}
def category(mask):
    selected = mask & fallback
    return dict(targets=int(mask.sum()), fallbackTargets=int(selected.sum()),
        fallbackPercent=float(100*selected.sum()/max(1,mask.sum())),
        shear=quantiles(alpha[selected]), depth=quantiles(depth[selected]), gamma=quantiles(gamma[selected]))
report = dict(targets=alpha.size, fallbackTargets=int(fallback.sum()), fallbackPercent=float(fallback.mean()*100),
    reasons={str(int(k)): int(v) for k,v in zip(*np.unique(reason, return_counts=True))},
    categories={name: category(mask) for name,mask in {
        'miss': ~hit, 'hit':hit, 'hitBeforeConvergence':hit & (depth<1.2),
        'hitAfterConvergence':hit & (depth>=1.2)}.items()},
    channelFallbacks=[int(fallback[:,:,i].sum()) for i in range(3)],
    instances={str(int(i)):category(instance==i) for i in np.unique(instance)},
    allHitDepth=quantiles(depth[hit]), allShear=quantiles(alpha), allGamma=quantiles(gamma))
checked = errors >= 0
assert checked.any() and np.all(fallback[checked])
poolErrors = np.floor(errors[checked]/32)
poolCounts = errors[checked]%32
report['uncheckedAnalyticVsIndexed'] = dict(checked=int(checked.sum()), failed=int((poolErrors>0).sum()),
    maximumPoolErrors=float(poolErrors.max()), nonemptyPools=int((poolCounts>0).sum()),
    poolCounts=quantiles(poolCounts), checkedHits=int((checked&hit).sum()),
    checkedMisses=int((checked&~hit).sum()), shear=quantiles(alpha[checked]), gamma=quantiles(gamma[checked]))
panelEdge=np.zeros(alpha.shape,dtype=bool)
panelEdge[[0,-1],:,:]=True
panelEdge[:,[0,-1],:]=True
report['uncheckedAnalyticVsIndexed'].update(checkedPanelEdges=int((checked&panelEdge).sum()),
    checkedPhaseEdges=int((checked&(abs(view)>32.997)).sum()),
    checkedChannels=[int(checked[:,:,i].sum()) for i in range(3)])
if list(out.glob('actual-reason.*.exr')):
    actualReason = load('actual-reason')
    report['productionMissFix'] = dict(actualFallbackTargets=int((actualReason!=0).sum()),
        actualMissFallbackTargets=int(((actualReason!=0)&~hit).sum()),
        productionAnalyticPoolChecks=report['uncheckedAnalyticVsIndexed'],
        note='reason/gamma classifications retain the historical cutoff for comparison; actual-reason uses the production miss flag.')
    assert report['productionMissFix']['actualMissFallbackTargets'] == 0
    assert report['productionMissFix']['productionAnalyticPoolChecks']['failed'] == 0
denominator = 1/1.2 - 1/depth[hit].astype(np.float64)
valid = abs(denominator) > .01
C = float(np.median(alpha[hit][valid]/denominator[valid]))
profile = json.loads((out/'calibration.json').read_text())
optics = profile['optics']
L,N,tilt,offset = [float(np.float32(optics[k])) for k in ['lineCount','viewCount','tanTilt','offset']]
guard = 32*2**-24
rawError = guard*((4319+abs(3*2559*tilt)+abs(offset))/L+1)
viewError = N*(2*rawError+guard)
intercept = 1.00001+guard*(4319/3+1)/8+viewError/4
slope = (guard*N+viewError)/8
threshold = (1.25-intercept)/slope
report['guardModel'] = dict(rawError=rawError, viewError=viewError, gammaIntercept=intercept,
    gammaSlope=slope, shearThreshold=threshold, shearDepthCoefficient=C,
    nearDepthThreshold=1/(1/1.2+threshold/C), farDepthThreshold=1/(1/1.2-threshold/C),
    maxGammaModelDifference=float(np.max(abs(gamma-intercept-slope*abs(alpha)))))
report['spatialRadiusSensitivity']={}
for radius in [4,8,16,32]:
    interceptR=1.00001+guard*(4319/3+1)/radius+viewError/4
    slopeR=(guard*N+viewError)/radius
    report['spatialRadiusSensitivity'][str(radius)]=dict(shearThreshold=(1.25-interceptR)/slopeR,
        predictedFallbackTargets=int((interceptR+slopeR*abs(alpha)>1.25).sum()),
        note='Guard-only prediction using captured rays; not a rendered configuration test.')
# Check proximity to the cutoff and identify reproducible physical target IDs.
flat_alpha, flat_depth, flat_gamma, flat_reason = [v.ravel() for v in [alpha,depth,gamma,reason]]
ids = np.argpartition(abs(abs(flat_alpha)-threshold), 16)[:16]
ids = ids[np.argsort(abs(abs(flat_alpha[ids])-threshold))]
report['nearThresholdTargets'] = [dict(id=int(i),pixel=[int(i//3%1440),int(i//3//1440)],channel=int(i%3),
    shear=float(flat_alpha[i]),depth=float(flat_depth[i]),gamma=float(flat_gamma[i]),reason=int(flat_reason[i])) for i in ids]
report['nearThresholdCounts'] = {str(e):int((abs(abs(alpha)-threshold)<e).sum()) for e in [.001,.01,.1,1]}
# Compare GPU calibrated views to ideal continuous phase using binary32 profile
# constants. Circular distance handles phase wraps; record wraps separately.
yy,xx,cc = np.indices((2560,1440,3), dtype=np.float32)
idealRaw=(3*xx.astype(np.float64)+cc+3*yy.astype(np.float64)*tilt-offset)/L
idealView=-(N*(idealRaw-np.floor(idealRaw))-.5*N)
directError=view.astype(np.float64)-idealView
circularError=(directError+N*.5)%N-N*.5
report['calibrationDifference'] = dict(circularViewError=quantiles(abs(circularError)),
    maximumFallbackCircularViewError=float(np.max(abs(circularError[fallback]))),
    wrapCrossings=int((abs(directError)>N*.5).sum()), fallbackWrapCrossings=int(((abs(directError)>N*.5)&fallback).sum()),
    checkedWrapCrossings=int(((abs(directError)>N*.5)&checked).sum()), boundViewError=viewError,
    note='GPU forward calibration versus ideal phase with FP32 profile constants; not a full interval-bound proof.')
del yy,xx,cc,idealRaw,idealView,directError,circularError
(out/'analysis.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ['fallbackTargets','fallbackPercent','categories','uncheckedAnalyticVsIndexed','guardModel','calibrationDifference']},indent=2))
# Scientific diagnostic map: category fractions across the three subpixel targets.
rgb = np.zeros((2560,1440,3),np.float32)+np.array([24,29,38])
missFraction=(fallback&~hit).mean(axis=2)
hitFraction=(fallback&hit).mean(axis=2)
rgb += missFraction[...,None]*np.array([25,130,210])+hitFraction[...,None]*np.array([220,60,20])
panel=Image.fromarray(np.uint8(np.clip(rgb,0,255))).resize((450,800),Image.Resampling.LANCZOS)
figure=Image.new('RGB',(800,890),'#f5f6f8')
figure.paste(panel,(24,64))
draw=ImageDraw.Draw(figure)
fontPath='C:/Windows/Fonts/segoeui.ttf'
title=ImageFont.truetype(fontPath,23)
font=ImageFont.truetype(fontPath,17)
caption = 'Native LF targets exceeding the former cutoff' if 'productionMissFix' in report else 'Native LF targets triggering indexed fallback'
draw.text((24,18),caption,font=title,fill='#152033')
draw.text((495,80),'Blue: ray misses scene',font=font,fill='#237da9')
draw.text((495,115),'Orange: ray hits geometry',font=font,fill='#b64e20')
draw.text((495,170),f'{report["fallbackPercent"]:.2f}% of all targets',font=font,fill='#152033')
draw.text((495,205),f'Misses: {int((fallback&~hit).sum()):,}',font=font,fill='#152033')
draw.text((495,240),f'Hits: {int((fallback&hit).sum()):,}',font=font,fill='#152033')
draw.text((495,295),'RGB target fractions averaged',font=font,fill='#48566b')
draw.text((495,325),'per physical panel pixel.',font=font,fill='#48566b')
draw.text((495,385),'1440 x 2560 panel',font=font,fill='#48566b')
draw.text((495,415),'Cornell, nominal LF rays',font=font,fill='#48566b')
if 'productionMissFix' in report:
    draw.text((495,460),f'Current fallbacks: {report["productionMissFix"]["actualFallbackTargets"]}',font=font,fill='#152033')
figure.save(out/'fallback-map.png')
