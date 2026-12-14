"""Summarize saved-data analysis and the controlled primary-emission toggle."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read,write,sha
from benchmark_quilt_view_ablation import ROOT,provenance

OUT=ROOT/'build/lf-quilt-view-investigation'
BASE=ROOT/'build/lf-quilt-view-ablation/20261022'
regions=read(OUT/'regions/results.json')
old=regions['methods'];new=read(OUT/'emission-separated/results.json')
diag=read(OUT/'diagnostics/analysis.json')['arms']
color=read(OUT/'color/results.json')['methods']
arms=['quilt8','quilt32','quilt66']
rng=np.random.default_rng(20261023);bs=rng.integers(0,8,size=(20000,8))
pairs={}
for arm in arms:
    a=np.array([s['regions']['all']['mse'] for s in new[arm]['samples']])
    b=np.array([s['regions']['all']['mse'] for s in old[arm]['samples']])
    ratios=a[bs].mean(axis=1)/b[bs].mean(axis=1)
    pairs[arm+'/original']=dict(mseRatio=float(a.mean()/b.mean()),ci95=np.percentile(ratios,[2.5,97.5]).tolist())
    b=np.array([s['regions']['all']['mse'] for s in new['quilt8']['samples']])
    ratios=a[bs].mean(axis=1)/b[bs].mean(axis=1)
    pairs[arm+'/quilt8']=dict(mseRatio=float(a.mean()/b.mean()),ci95=np.percentile(ratios,[2.5,97.5]).tolist())
write(OUT/'controlled-comparisons.json',pairs)

# The two stacks partition total image MSE exactly; areas are fixed by reference.
fraction=regions['masks']['emitter']['fraction']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for ax,separated in zip(axes,[False,True]):
    names=arms+['pt7'];em=[];other=[]
    for a in names:
        if separated and a!='pt7':
            e=new[a]['regions']['emitter']['mse'];n=new[a]['regions']['non_emitter']['mse']
        else:
            e=old[a]['summary']['emitter']['meanMSE'];n=old[a]['summary']['non_emitter']['meanMSE']
        em.append(e*fraction);other.append(n*(1-fraction))
    x=np.arange(4)
    ax.bar(x,other,label='Other pixels',color='#367cad',width=.65)
    ax.bar(x,em,bottom=other,label='Visible emitter pixels',color='#e7ac3b',width=.65)
    ax.set_xticks(x,['8 views','32 views','66 views','PT 7 spp'])
    ax.set_ylim(0,.13);ax.set_ylabel('Contribution to whole-image RGB MSE')
    ax.set_title('Primary emission separated' if separated else 'Original: primary emission in reservoir')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=2)
fig.suptitle('Same Cornell quilt, eight seeds, radius 10 px, six proposals')
fig.savefig(OUT/'error-decomposition.png',dpi=180)
fig.savefig(OUT/'error-decomposition.svg');plt.close(fig)

lines=['# Why widening the quilt view window changed error little','',
    'The setting works. The fixed six-proposal budget was already drawing from about five to six different views at N=8. Broader angular support adds no candidate paths, while out-of-bounds proposals and unusable shifted contributions increase. A large, weakly view-count-dependent primary-emission variance component obscured the surface-error trend in the original whole-image RGB metric.','',
    '## Verify actual sampling','',
    '| Window | Mean absolute view separation | Distinct selected views per target | Valid addresses | Positive forward shifts per pixel |',
    '|---|---:|---:|---:|---:|']
for a in arms:
    d=diag[a]
    lines.append(f"| {a[5:]} | {d['absViewOffset']['mean']:.3f} | {d['sampledUniqueViewsPerTarget']['mean']:.3f} | {d['validAddressPercent']:.3f}% | {d['forwardPositivePerTarget']:.3f} |")
lines += ['', 'View-separation/distinct-view statistics come from 4095 deterministic sampled targets over three seeds. Valid-address and positive-shift counts cover every quilt pixel over those seeds. A positive shift is a positive destination target value, not a final reservoir win or an independent effective sample. Only 1.686% of mutually valid paired slots choose the same source address between N=8 and N=66; the parameter is emphatically active.','',
    'EPI alignment compensates primary-hit parallax before applying the same 10-pixel disk. On this rough Cornell scene, nearby views already address similar local transport. This is a code/scene explanation for limited improvement, not a measured classification of every sampled path. N=66 produces about 4.6% fewer positive shifted candidates per quilt pixel, consistent with modest degradation.','',
    '## The original metric hides surface degradation','',
    f"A reference-defined visible-emitter mask occupies {100*fraction:.4f}% of the quilt. It is unambiguous here: maximum non-emitter reference channel is {regions['masks']['rangeGap']['maxNonEmitter']:.3f}, minimum emitter maximum-channel is {regions['masks']['rangeGap']['minEmitter']:.3f}; the mask threshold is 20. The mask is fixed across methods and seeds.",'',
    '| Window | Full RGB RMSE | Non-emitter RGB RMSE | Emitter share of total squared error |',
    '|---|---:|---:|---:|']
for a in arms:
    s=old[a]['summary']
    lines.append(f"| {a[5:]} | {s['all']['meanRMSE']:.6f} | {s['non_emitter']['meanRMSE']:.6f} | {100*s['emitter']['meanSSEShare']:.2f}% |")
lines += ['', 'Outside the visible emitter, N=32 increases MSE by 2.13% versus N=8 (paired-seed 95% interval 1.89–2.30%); N=66 increases it by 9.08% (8.85–9.30%). Thus there is no hidden surface improvement from the wider support. The emitter contribution is large and has noisier seed-to-seed variation, making the full-image difference less clear.','',
    '## Controlled primary-emission separation','',
    'Rendered 24 additional native images: the same eight seeds for each window, changing only separatePrimaryEmission from false to true. sampleDI remains true: direct-light reuse is still enabled. Scene, camera, reference, radius, proposal count, round count, Hybrid mapping, renderer and all other settings were held fixed. No production defaults were changed.','',
    '| Window | Original RGB RMSE | Separated RGB RMSE | Reduction in mean MSE | Separated relative RMSE |',
    '|---|---:|---:|---:|---:|---:|']
for a in arms:
    lines.append(f"| {a[5:]} | {old[a]['summary']['all']['meanRMSE']:.6f} | {new[a]['RMSE']:.6f} | {100*(1-pairs[a+'/original']['mseRatio']):.2f}% | {new[a]['relRMSE']:.6f} |")
lines += ['', 'After separation, visible-emitter pixels contribute only 4.3–4.7% of total squared error. The reflected-light contribution on the emissive material remains stochastic, so this region is not expected to have zero error.','',
    'Within the separated variants:']
lines.append('')
for a in arms[1:]:
    p=pairs[a+'/quilt8']
    lines.append(f"- {a[5:]} versus 8 views: MSE ratio {p['mseRatio']:.5f}, paired-seed 95% interval {p['ci95'][0]:.5f}–{p['ci95'][1]:.5f}.")
lines += ['', 'The original 8/32 tie becomes a small, consistent advantage for 8 after emission separation. Increasing to 66 still brings no quality gain. These controlled runs were quality captures, not a new warmed timing campaign; do not assign the original timings to the changed configuration.','',
    '![Error decomposition](error-decomposition.png)','',
    '## Remaining variance and interpretation limits','',
    'Quilt merges RGB paths using one scalar luminance target and retains one selected RGB path. That mechanism can retain chromatic noise even when candidates have similar luminance. On non-emitter pixels in the original benchmark, error perpendicular to the reference RGB direction accounts for 25–27% of ReSTIR SSE versus 7.45% for PT7. Its absolute magnitude changes little with the view window. This is evidence of a common color-error component, consistent with scalar RGB resampling, not a causal proof that it explains all remaining error. The separate color analysis avoids mislabeling ordinary brightness noise on colored surfaces as color-selection noise.','',
    'PT7 remains lower-error (RGB RMSE 0.157184). Separating primary emission substantially reduces the gap but does not eliminate it. The original repeated-seed variance decomposition places almost all error in sample variance; it does not prove global unbiasedness.','',
    'The current ablation measures the benefit of widening support from eight eligible views. It does not measure angular reuse versus same-view-only reuse; that needs N=1. The most useful next comparison would keep primary emission separated and include N=1 alongside N=8.','',
    '## Evidence and reproduction','',
    '- [Saved-neighbor and counter analysis](diagnostics/findings.md)',
    '- [Region analysis results](regions/results.json)',
    '- [Region paired comparisons](regions/paired-regions.json)',
    '- [Primary-emission control settings](emission-separated/protocol.json)',
    '- [Primary-emission control results](emission-separated/results.json)',
    '- [Control paired comparisons](controlled-comparisons.json)',
    '- [Color decomposition](color/report.md)','',
    'Code locations: LFQuiltDisk.slang:16–22,48–54 (window and six fixed proposals); ReSTIRPathTracingLF.cpp:572–577 (host binding); LFNeighbors.slang:323–333 (depth/EPI guidance); ReSTIRPT.slang:506–557 (primary-emission RIS versus retained emission); PathReservoir.slang:487–510,561–564,661–700 (RGB reservoir merge/normalization); ResolveLightField.cs.slang:28–35 (adding retained emission).','',
    'All results use the same 4096-spp PT reference that passed the 5% noise-to-error gate. Confidence intervals resample eight paired seeds and exclude reference uncertainty. The full raw control images and settings are retained.']
(OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')

assert read(OUT/'emission-separated/completion.json')['complete']
assert provenance()==read(BASE/'manifest.json')['rendererHashes']
for a in arms:
    before=read(BASE/'quality'/a/'settings.json')
    after=read(OUT/'emission-separated/quality'/a/'settings.json')
    after['options']['lightFieldOptions']['separatePrimaryEmission']=False
    assert before==after
    assert len(new[a]['samples'])==8 and [s['seed'] for s in new[a]['samples']]==before['seeds']
    effective=read(OUT/'emission-separated/quality'/a/'effective-properties.json')
    assert effective['lightFieldOptions']['separatePrimaryEmission'] and effective['reSTIRPathTracingOptions']['sampleDI']
write(OUT/'verification.json',dict(passed=True,onlyControlledSettingChanged=True,rendererUnchanged=True,
      originalImagesAnalyzed=32,controlledImagesRendered=24,referenceSPP=4096,
      hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'tests/light_field/analyze_quilt_view_regions.py',
      ROOT/'tests/light_field/investigate_quilt_primary_emission.py',OUT/'report.md',OUT/'error-decomposition.png']}))
print(pairs)
print('INVESTIGATION_VERIFIED')
