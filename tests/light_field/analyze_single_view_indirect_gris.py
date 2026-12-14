"""Post-campaign uncertainty and reference-free variance diagnostics. No renders."""
import json
import math
from pathlib import Path
import statistics as st
import numpy as np
import single_view_indirect_gris_control as c

OUT=c.OUT
T7=2.364624251


def paired(values,baseline):
    d=np.array(values)-np.array(baseline)
    assert len(d)==8
    delta=float(d.mean());half=T7*float(d.std(ddof=1))/math.sqrt(len(d))
    return dict(meanDifference=delta,paired95CI=[delta-half,delta+half],lowerErrorTrials=int((d<0).sum()))


def main():
    result=c.read(OUT/'results.json');ref=np.load(OUT/f"reference/{result['reference']['totalSPP']}/reference.npy")
    rows=result['arms'];yweights=np.array([.2126,.7152,.0722]);targetweights=np.array([.299,.587,.114]);targetref=ref@targetweights
    data={}
    for name,r in rows.items():
        ys=[];targets=[];targeterrors=[];sumrgb=np.zeros_like(ref);sumsq=0.
        for tr in r['trials']:
            folder=OUT/tr['folder'];rr=c.read(folder/'result.json')
            im=c.rgb(folder/rr['images']['AccumulatePass.output']).astype('f8')
            ys.append(im@yweights);targets.append(im@targetweights)
            targeterrors.append(float(np.mean((targets[-1]-targetref)**2)))
            sumrgb+=im;sumsq+=float(np.mean(im*im))
        n=len(ys);s=np.sum(ys,axis=0);ss=sum(float(np.mean(y*y)) for y in ys)
        var=(ss-float(np.mean(s*s))/n)/(n-1)
        np.testing.assert_allclose(var,r['grayVariance'],rtol=1e-10,atol=1e-14)
        loo=[(ss-float(np.mean(y*y))-float(np.mean((s-y)**2))/(n-1))/(n-2) for y in ys]
        rgbvar=(sumsq-float(np.mean(sumrgb*sumrgb))/n)/(n-1)
        rgbmsemean=float(np.mean((sumrgb/n-ref)**2))
        data[name]=dict(grayVariance=var,grayVarianceLeaveOneOut=loo,
            rgbVariance=rgbvar,targetGrayVariance=float(np.var(np.stack(targets),axis=0,ddof=1).mean()),
            targetGrayMSE=st.mean(targeterrors),targetGrayTrialMSE=targeterrors,
            targetGrayTimeMSE=st.mean(tr['renderMs']*e for tr,e in zip(r['trials'],targeterrors)),
            rgbSquaredBiasProxy=rgbmsemean-rgbvar/n-result['reference']['noiseRMSE']**2,
            graySquaredBiasProxy=r['grayMeanImageMSE']-var/n-result['reference']['grayNoiseMSE'],
            graySplitReferenceRMSE=math.sqrt(max(0,st.mean(tr['graySplitMSE'] for tr in r['trials']))),
            meanFrameMs=st.mean(tr['renderMs']/tr['frames'] for tr in r['trials']))
    comparisons={};pt=rows['PT']
    for name,r in rows.items():
        if name=='PT':continue
        tests={}
        for k in c.a.METRICS:
            tests[k]=paired([tr['metrics'][k] for tr in r['trials']],[tr['metrics'][k] for tr in pt['trials']])
            tests['timeError-'+k]=paired([tr['timeError'][k] for tr in r['trials']],[tr['timeError'][k] for tr in pt['trials']])
        tests['grayMSE']=paired([tr['grayMSE'] for tr in r['trials']],[tr['grayMSE'] for tr in pt['trials']])
        tests['grayTimeMSE']=paired([tr['renderMs']*tr['grayMSE'] for tr in r['trials']],[tr['renderMs']*tr['grayMSE'] for tr in pt['trials']])
        ratio=data[name]['grayVariance']/data['PT']['grayVariance']
        loo=np.log(np.array(data[name]['grayVarianceLeaveOneOut'])/np.array(data['PT']['grayVarianceLeaveOneOut']))
        se=math.sqrt(7/8*float(np.sum((loo-loo.mean())**2)))
        tests['grayVarianceRatio']=dict(ratio=ratio,approximatePairedJackknife95CI=[math.exp(math.log(ratio)-T7*se),math.exp(math.log(ratio)+T7*se)])
        tests['rgbVarianceRatio']=data[name]['rgbVariance']/data['PT']['rgbVariance']
        comparisons[name]=tests
    output=dict(armDiagnostics=data,comparisonsVsPT=comparisons,
        caveats='Eight paired trial-level units; t intervals and log-ratio jackknife intervals are approximate and not corrected for multiple comparisons. Variance is reference-free. Squared-bias proxies subtract finite-ensemble and estimated reference noise; they are diagnostics, can be negative, and are not established bias measurements.')
    c.write(OUT/'uncertainty.json',output)
    lines=['# Additional uncertainty and variance diagnostics','',output['caveats'],'',
        '| Method | Mean frame ms | Gray variance ratio/PT (95% jackknife CI) | RGB variance ratio/PT | RGB split-reference RMSE | Gray split-reference RMSE |',
        '|---|---:|---|---:|---:|---:|']
    for name,r in rows.items():
        d=data[name]
        v='1.000' if name=='PT' else '{:.3f} [{:.3f}, {:.3f}]'.format(comparisons[name]['grayVarianceRatio']['ratio'],*comparisons[name]['grayVarianceRatio']['approximatePairedJackknife95CI'])
        lines.append(f"| {name} | {d['meanFrameMs']:.4f} | {v} | {d['rgbVariance']/data['PT']['rgbVariance']:.3f} | {r['splitReferenceRMSE']:.7f} | {d['graySplitReferenceRMSE']:.7f} |")
    lines+=['','Negative paired differences favor ReSTIR. Intervals describe seed variability conditional on this common reference.','',
        '| Method | Metric | Mean difference vs PT | Paired 95% CI | Lower-error trials / 8 |',
        '|---|---|---:|---|---:|']
    for name,tests in comparisons.items():
        for k,t in tests.items():
            if k.endswith('Ratio'):continue
            lo,hi=t['paired95CI'];lines.append(f"| {name} | {k} | {t['meanDifference']:.7g} | [{lo:.7g}, {hi:.7g}] | {t['lowerErrorTrials']} |")
    lines+=['','| Method | Paper-style MAPE % (grayscale reference denominator) |','|---|---:|']
    lines += [f"| {name} | {100*r['paperMAPE']:.5f} |" for name,r in rows.items()]
    lines+=['','## Secondary target-matched grayscale diagnostic','',
        'Added after inspecting the frozen shader: PathRISState::toScalar uses 0.299 R + 0.587 G + 0.114 B. These are additional output metrics, not a change to the prespecified BT.709 grayscale metric or the rendered RGB scene.','',
        '| Method | Target-gray variance | Variance ratio/PT | Target-gray MSE | Time-MSE ratio/PT |',
        '|---|---:|---:|---:|---:|']
    for name,d in data.items():
        lines.append(f"| {name} | {d['targetGrayVariance']:.8g} | {d['targetGrayVariance']/data['PT']['targetGrayVariance']:.3f} | {d['targetGrayMSE']:.8g} | {d['targetGrayTimeMSE']/data['PT']['targetGrayTimeMSE']:.3f} |")
    (OUT/'UNCERTAINTY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    report=OUT/'REPORT.md';marker='\n## Post-campaign interpretation\n'
    report.write_text(report.read_text(encoding='utf-8').split(marker)[0]+marker+'''
Standard Hybrid wins against PT on grayscale variance and grayscale MSE, but
loses on all three RGB error metrics. Hybrid with decoupled shading wins all
three RGB metrics in every one of the eight trials, including time-error;
paired 95% seed-level intervals exclude zero. Reconnection loses in both
RGB and grayscale. This is a spatial-only single-view win, not evidence of
an LF joint-selector win.

The 1,048,576-SPP reference fails the strict 5% RMS noise threshold. Estimated
reference noise accounts for 2.56% of the best RGB MSE and 6.07% of the best
BT.709 grayscale MSE (16.0% and 24.6% RMS fractions). Raw metrics remain
reference-limited. Both independent halves and split-reference corrected
absolute MSE preserve the RGB ranking. Empirical variance does not use the
reference. See [uncertainty and secondary diagnostics](UNCERTAINTY.md).

The additional target-matched grayscale diagnostic uses 0.299R+0.587G+0.114B,
the frozen reservoir shader's scalar target. Standard and decoupled Hybrid
have nearly identical variance in that measure: ratios to PT 0.293 and
0.295, versus RGB variance ratios 3.331 and 0.837. This supports final color
resampling as a significant source of the RGB penalty. The prespecified
BT.709 metric is retained; neither diagnostic changes the rendered RGB scene.
''',encoding='utf-8')
    import shutil
    script=Path(__file__).resolve();shutil.copy2(script,OUT/'scripts'/script.name)
    c.write(OUT/'post-analysis-manifest.json',dict(script=str(script),scriptSHA256=c.sha(script),
        resultsSHA256=c.sha(OUT/'results.json'),uncertaintySHA256=c.sha(OUT/'uncertainty.json'),
        reportSHA256=c.sha(report),uncertaintyReportSHA256=c.sha(OUT/'UNCERTAINTY.md')))
    print(json.dumps({name:{k:v for k,v in d.items() if k!='grayVarianceLeaveOneOut'} for name,d in data.items()},indent=2))


if __name__=='__main__':main()
