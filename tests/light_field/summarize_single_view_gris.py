"""Reproducible summary and figure for the isolated GRIS investigation."""
from pathlib import Path
import statistics as st
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from investigate_single_view_gris import CAMPAIGN,OUT
from single_view_equal_time import read,write,sha

old=read(OUT/'original-colour-analysis.json')
follow=read(OUT/'followup-results.json')
ablations=read(OUT/'ablation-results.json')
controls=read(OUT/'pt-controls/results.json')
benchmark=read(CAMPAIGN/'results.json')
comparisons={}
for label,key,pt in [('1 tree','decoupled-1-radius8','1-ptNext'),('32 trees','separateDI-decoupled-32','32-pt')]:
    a=follow[key];b=old[pt]
    t=a['exploratoryMedianMs'];tp=controls['22' if label=='1 tree' else '69']['medianMs']
    metrics={}
    for metric in ('RMSE','relRMSE','MAPE','luminanceRMSE'):
        x=[r[metric] for r in a['perSeed']];y=[r[metric] for r in b['perSeed']]
        assert [r['seed'] for r in a['perSeed']]==[r['seed'] for r in b['perSeed']]
        delta=[u-v for u,v in zip(x,y)]
        margin=2.364624251*st.stdev(delta)/math.sqrt(8)
        te=t*st.mean(v*v for v in x);tep=tp*st.mean(v*v for v in y)
        metrics[metric]=dict(restirMean=st.mean(x),ptMean=st.mean(y),
            reductionFraction=1-st.mean(x)/st.mean(y),restirTimeError=te,ptTimeError=tep,
            timeErrorRatio=te/tep,pairedDifferenceCI95=[st.mean(delta)-margin,st.mean(delta)+margin])
    comparisons[label]=dict(configuration=key,ptSpp=22 if label=='1 tree' else 69,
        restirFrameMs=t,ptFrameMs=tp,restirProcessCV=st.stdev(a['processMedianMs'])/st.mean(a['processMedianMs']),
        metrics=metrics)

noiseFractions={k:benchmark['referenceNoise'][k]/min(v['mean'][k] for v in follow.values()) for k in ('RMSE','relRMSE')}
manifest=read(CAMPAIGN/'manifest.json')
bad=[name for name,digest in manifest['frozenHashes'].items() if sha(CAMPAIGN/name)!=digest]
assert not bad,bad
result=dict(status='diagnostic-complete',comparisons=comparisons,
    referenceSPP=16384,referenceNoiseFractions=noiseFractions,referenceGatePassed=False,
    frozenInputsUnchanged=True,
    limitations=['Exploratory settings selected after inspection; not a pre-registered campaign.',
                 'PT quality images reused from unchanged frozen renderer and identical seeds; PT timing freshly measured.',
                 'Nearby budgets, not a new strict largest-integer equal-time search; PT22 and PT69 are slightly slower than revised ReSTIR.',
                 'Finite-reference noise gate remains unmet. Paired intervals condition on the same finite reference.',
                 'Full-colour tests still do not replicate the paper indirect-only offline comparison.',
                 'No production renderer source or default was changed; settings were changed only in diagnostic configurations.'],
    files={'original':'original-colour-analysis.json','ablations':'ablation-results.json',
           'followup':'followup-results.json','profiling':'profiles/summary.json',
           'pairedLuminanceCheck':'decoupled-paired-luminance-check.json',
           'ensembleValidation':'followup-ensemble-validation.json'})
write(OUT/'conclusions.json',result)

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(12,7.6),layout='constrained')
colors=['#c55948','#667787','#218a79']
for col,(trees,key,pt) in enumerate([(1,'decoupled-1-radius8','1-ptNext'),(32,'separateDI-decoupled-32','32-pt')]):
    methods=[old[f'{trees}-reuse'],old[pt],follow[key]]
    labels=[f'Original ReSTIR-{trees}',f'PT{22 if trees==1 else 69}',f'Revised ReSTIR-{trees}']
    for row,metric in enumerate(('RMSE','luminanceRMSE')):
        ax=axs[row,col]
        vals=[v['mean'][metric] for v in methods]
        sem=[st.stdev(r[metric] for r in v['perSeed'])/math.sqrt(v['n']) for v in methods]
        bars=ax.bar(labels,vals,color=colors,yerr=sem,capsize=3,width=.6)
        ax.set_ylim(0,.14 if row==0 else .09)
        ax.set_ylabel('RGB RMSE' if row==0 else 'Luminance RMSE')
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
        ax.bar_label(bars,labels=[f'{v:.4f}' for v in vals],padding=5,fontsize=11)
        if row==0:ax.set_title(f'{trees}-tree comparison | eight seeds',fontweight='bold')
fig.suptitle('ReSTIR reduces brightness noise; final colour estimation determines the RGB result',fontsize=15,fontweight='bold')
fig.supxlabel('Revised: decoupled shading; 32-tree also separates direct lighting and uses radius 10.\nSame 16,384-SPP reference. Nearby time budgets; reference-noise gate remains unmet.',fontsize=10)
fig.savefig(OUT/'colour-variance-diagnosis.png',dpi=170)
plt.close(fig)

lines=['Single-view GRIS investigation','',
'Conclusion: The original full-RGB loss is primarily residual colour variance from the final single-path selection. Existing decoupled-shading options reverse the measured comparison at nearby time budgets. This is not evidence that GRIS generally fails to beat PT.','',
'Paper audit: GRIS section 6.5 recommends averaging independent frames and explicitly discusses colour noise from grayscale target functions. Section 9.1 uses grayscale, three-bounce indirect-light Cornell convergence tests. Section 9.3 offline figures 16/17 measure indirect light, with 5-second images and convergence up to 640 seconds. Section 8.3 uses 32 trees, 3 rounds, 6 neighbours, radius 10. Our original test used full RGB including direct light, one fresh output, radius 8 and Hybrid shifts. The current code uses newer ray-footprint shift criteria, not an exact port of the 2022 distance threshold.','',
'Primary source: https://graphics.cs.utah.edu/research/projects/gris/sig22_GRIS.pdf',
'Local paper: C:/Users/nevi/workspace/Light field rendering/Papers/GRIS.pdf','',
'Mechanism: toScalar(C) = dot(C, (0.299, 0.587, 0.114)). Thirty-two initial trees are resampled into one path, not retained as 32 independent shaded outputs. Better luminance importance sampling does not eliminate the selected path\'s chromaticity variance. For fixed final-stage candidates c_i (including MIS, Jacobian and reservoir weight), standard resampling has conditional RGB expectation sum(c_i); its luminance already equals sum(luminance(c_i)). Decoupled shading directly returns sum(c_i), removing conditional variance of the final selection without tracing additional candidate paths.','',
'Evidence from the original eight images per arm:',
'  ReSTIR-1 / PT22 luminance RMSE: 0.035623 / 0.074437.',
'  ReSTIR-32 / PT69 luminance RMSE: 0.015812 / 0.042089.',
'  93.07% / 98.52% of ReSTIR RGB squared error is orthogonal to the luminance target direction. This Euclidean decomposition is not a perceptual colour metric.',
'  The radius-10 control and decoupled-32 output have per-pixel luminance differences below 4.63e-6 over four seeds. RGB RMSE falls 0.112392 -> 0.049806: about 80% of MSE removed by changing final colour evaluation alone.','',
'Ablations (first four fixed seeds, one exploratory timing process each):']
for k,v in ablations.items():
    e=v['mean'];lines.append(f"  {k}: {v['exploratoryMedianMs']:.3f} ms; RMSE {e['RMSE']:.6f}; relRMSE {e['relRMSE']:.6f}; MAPE {100*e['MAPE']:.3f}%")
lines+=['','Follow-up (eight fixed seeds; three timing processes per revised setting and fresh PT controls):']
for k,v in comparisons.items():
    lines.append(f"  {k}: ReSTIR {v['restirFrameMs']:.3f} ms, PT{v['ptSpp']} {v['ptFrameMs']:.3f} ms")
    for metric,m in v['metrics'].items():
        lines.append(f"    {metric}: {m['restirMean']:.8f} vs {m['ptMean']:.8f}; improvement {100*m['reductionFraction']:.2f}%; time-error ratio {m['timeErrorRatio']:.4f}; paired difference CI {m['pairedDifferenceCI95']}")
lines+=['',
'GPU cost audit (profile-enabled runs separate from unprofiled timing): ReSTIR-1 initial trace 1.087 ms, spatial rounds 14.813 ms; ReSTIR-32 initial trace 32.541 ms, spatial rounds 14.877 ms. Within the 32-tree spatial total: workload 1.256 ms, retrace 0.903 ms, shifted evaluation/visibility/MIS/resampling 12.717 ms. Timings are inclusive and must not be double-counted. PT69 trace cost 49.223 ms. The dominant spatial stage does substantially more than choosing neighbours.','',
'Accumulation alone is not an explanation for a reversal: both estimators benefit from independent averaging. With fixed per-frame cost and finite variance, time times MSE remains the relevant efficiency proxy; merely accumulating the original configuration would not remove its relative RGB inefficiency.','',
'Metric mismatch: our original MAPE divides each RGB channel error by its own reference channel plus epsilon. The paper footnote uses a grayscale reference denominator. Recomputing a paper-style denominator with the shader luminance weights flips the small 1-tree MAPE ordering (0.1530 vs PT22 0.1552), but does not fix the original 32-tree result (0.1323 vs PT69 0.0905). We retain the original full-RGB metrics for the diagnostic improvements.','',
'Validation: all frozen hashes verified unchanged. New captures have finite nonnegative RGB and audited settings. Eight-image means have estimated persistent RMS 0.002713 and 0.002833, near the 0.002846 reference-noise floor. This supports variance reduction rather than a large brightness bias, but is not a proof of unbiasedness.','',
f"Reference noise / smallest revised RMS errors: {noiseFractions}; the 5% reference gate remains unmet.",'',
'Recommended action: use decoupled shading for the final RGB estimate. For 32 trees, separate direct-light integration from the indirect reservoir. Keep RGB and luminance metrics side by side. Reproduce the paper with an additional indirect-only, accumulated equal-time comparison if paper-equivalence is required. Do not expect simply adding initial trees to cure single-selected-path colour noise.','',
'Scope and limits:']+['  '+s for s in result['limitations']]
(OUT/'FINDINGS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
write(OUT/'delivery.json',dict(scripts={p.name:sha(p) for p in Path(__file__).parent.glob('*single_view_gris*.py')},
    outputs={p.name:sha(p) for p in (OUT/'FINDINGS.txt',OUT/'conclusions.json',OUT/'colour-variance-diagnosis.png')},
    frozenInputsUnchanged=True,diagnosticRenderingFinished=True))
write(OUT/'progress.json',dict(message='Investigation complete',findings='FINDINGS.txt'))
print(result,flush=True)
