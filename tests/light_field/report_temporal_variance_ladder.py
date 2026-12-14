"""Report the completed native temporal variance campaign; never renders."""
import json
from pathlib import Path
import numpy as np
from diagnose_temporal_variance_ladder import OUT,STAGES,SEEDS

def read(p):return json.loads(Path(p).read_text())
def get(scene,arm):return read(OUT/'campaign'/scene/(arm+'-variance')/'summary.json')

rng=np.random.default_rng(11022026)
W=rng.multinomial(16,np.full(16,1/16),size=4096).astype('f8')
def variance_samples(row,key='gramC'):
    G=np.array(row[key]);v=(W@np.diag(G)-np.einsum('bi,ij,bj->b',W,G,W)/16)/15
    return np.maximum(0,v)
def interval(v):return np.percentile(v,[2.5,97.5]).tolist()
def compare(base,row):
    out={}
    for key in ['RMSE','relRMSE','MAPE']:
        a=np.array([r[key] for r in base['perSeedMetrics']]);b=np.array([r[key] for r in row['perSeedMetrics']])
        boot=(W@b)/(W@a)-1
        out[key]=dict(percentChange=100*(b.mean()/a.mean()-1),ci95=(100*np.array(interval(boot))).tolist())
    for key,gram in [('varianceC','gramC'),('relativeVarianceC','gramRelativeC')]:
        vb=variance_samples(base,gram);vr=variance_samples(row,gram)
        out[key]=dict(percentChange=100*(row['groups']['all'][key]/base['groups']['all'][key]-1),
            ci95=(100*np.array(interval(vr/vb-1))).tolist())
    return out

def main():
    data={s:{a:get(s,a) for a in ['off','profile18','sa30']} for s in ['cornell','coffee']}
    paired=[]
    for scene,arms in data.items():
        # Exact fresh data match across modes for every paired seed/frame.
        fresh={}
        for arm,summary in arms.items():
            for check in summary['checks']:
                key=(check['seed'],check['frame'])
                value=(check['freshSHA256'],check['emissionSHA256'])
                if key in fresh:assert fresh[key]==value,(scene,arm,key,'fresh parity')
                fresh[key]=value
        for frame in ['4','35']:
            base=arms['off']['frames'][frame]['stages']
            for arm in ['profile18','sa30']:
                for i,row in enumerate(arms[arm]['frames'][frame]['stages']):
                    paired.append(dict(scene=scene,frame=int(frame),arm=arm,stage=STAGES[i],comparison=compare(base[i],row)))
    (OUT/'paired-comparisons.json').write_text(json.dumps(paired,indent=2))
    lines=['# Native interlaced temporal reuse: amplitude/ratio variance and stage ladder','',
        '## Scope and validation','',
        'Falcor 9; native Go 1440×2560, 11,059,200 physical subpixels; Continuous Point; full sampling; one initial tree; S6/S6/A6; common luminance target (0.299 R + 0.587 G + 0.114 B); conditional physical-channel shading; camera-visible emission separated and DI reused. Cornell is strictly diffuse with the validated emission-only light override; CoffeeMaker keeps its original materials. Hybrid shifts, six bounces, original scene-specific baseline and camera-right trajectory, history cap 20. No image accumulation.',
        '', 'Three arms: SSA (T off), TSSA Profile18 (original profile-metric lookup), TSSA SpatialAngular30 (position/view-metric lookup). Frames 4 and 35 are 1 mm and 32 mm camera translations, respectively; they are different poses and cannot isolate history age.',
        '', 'Cornell uses 18.409167 mm per view and 1.2 m convergence distance, with Russian roulette enabled. CoffeeMaker uses 12.366021 mm per view and 0.806078 m convergence distance, with Russian roulette disabled. S uses the same-view R10 table clipped to radius 8 with the existing normal/depth gate; A uses optimized EPIDirect, uniform selection, ±4 continuous views, ±1 row and ±8 logical-pixel EPI residual, without that gate. No neighbour settings were retuned.',
        '', 'Sixteen independent trajectory seeds per arm, paired across arms. Every variance is first computed across seeds at a fixed physical target, then averaged over targets. All native targets are included. R/G/B groups refer to physical subpixels, not conversion of interlaced RGB into luminance.',
        '', 'The production gather shaders and RNG are unchanged. Separate read-only checkpoint passes reconstruct the conditional estimate after fresh sampling, T, S1, S2 and A. Two native trajectories per scene/arm were checked against saved baseline images before the campaign (24 checkpoint images). Every campaign checkpoint also checks the final conditional probe bitwise against the production conditional-color buffer. Point primary emission is bitwise seed-independent. Fresh estimates and emission agree across modes for paired seeds/frames.',
        '', 'No new reference or PT render was run. Saved 65,536-SPP physical-channel references are used only for the error ladder. Diagnostic pass/readback times are not performance measurements. Raw full-target dumps were streamed through RAM and deleted after consumption; per-seed errors, full-target moments, seed Gram matrices and a 1/64-pixel inspection sample are retained.',
        '', '## Estimator and decomposition','',
        r'$C_c=A\rho_c$, where $A=\sum_i w_i/D$ and $\rho_c=C_c/A$ for $A>0$. Set $\rho_c=0$ at $A=0$ without removing those realizations. $w_i$ includes the actual MIS, source weight, categorical correction and shift Jacobian. Spatial/angular $D$ is the number of available neighbors plus one; temporal merge has no extra slot-count divisor. The full image is $I_c=E_c+C_c$.',
        '',r'With sample means $a,r$, the delta terms are $r^2s_A^2$, $a^2s_\rho^2$ and $2ar\,s_{A\rho}$. All variances/covariances use the $n-1$ denominator. We directly measure $s_C^2$ and report the signed remainder $R=s_C^2-r^2s_A^2-a^2s_\rho^2-2ar\,s_{A\rho}$.',
        '',r'The exact centered identity is $C-\bar C=rX+aZ+(XZ-\overline{XZ})$, with $X=A-a$, $Z=\rho-r$. The implementation independently verifies that $R=\mathrm{Var}(XZ)+2\mathrm{Cov}(rX+aZ,XZ)$ numerically. Thus a large remainder or covariance prevents reading the first two terms as independent noise budgets.',
        '', 'The ratio term is a measured sensitivity term, not proof of an irreducible colour floor. History can change both factors and their covariance. Across-seed variance also omits any bias; reference-based errors remain necessary. A larger fractional TSSA advantage immediately after T than after A alone does not prove that later stages add noise: SSA can improve faster in the intervening stages.',
        '', '## Final image results','',
        '| Scene | Frame | Arm | RMSE | relRMSE | MAPE | Mean physical-channel variance |',
        '|---|---:|---|---:|---:|---:|---:|']
    labels={'off':'SSA','profile18':'TSSA Profile18','sa30':'TSSA SpatialAngular30'}
    for scene,arms in data.items():
        for frame in ['4','35']:
            for arm,s in arms.items():
                r=s['frames'][frame]['stages'][-1];m=r['meanMetrics']
                lines.append(f"| {scene} | {frame} | {labels[arm]} | {m['RMSE']:.6f} | {m['relRMSE']:.6f} | {m['MAPE']:.6f} | {r['groups']['all']['varianceC']:.8g} |")
    lines+=['','Errors are means of the 16 per-trajectory errors; physical-channel reference epsilon is 0.01×mean(reference). Variance is reference-free and is not RMSE squared.','',
        '## Paired final comparisons against SSA','',
        'Negative change is an improvement. Intervals are paired trajectory bootstrap 95% percentile intervals (4,096 resamples); they describe this 16-seed experiment and can miss rare tails.',
        '', '| Scene | Frame | Arm | RMSE change [95% interval] | relRMSE change [95% interval] | Variance change [95% interval] |',
        '|---|---:|---|---|---|---|']
    for p in paired:
        if p['stage']!='A':continue
        def cell(k):
            z=p['comparison'][k];return f"{z['percentChange']:+.1f}% [{z['ci95'][0]:+.1f}, {z['ci95'][1]:+.1f}]"
        lines.append(f"| {p['scene']} | {p['frame']} | {labels[p['arm']]} | {cell('RMSE')} | {cell('relRMSE')} | {cell('varianceC')} |")
    lines+=['','## Amplitude and ratio response to temporal reuse','',
        'All changes compare the same frame and stage with SSA. Raw amplitude and ratio variances are averages over physical targets; their weighted terms, covariance and remainder determine output variance. A shrinking relative advantage does not mean absolute variance increased.',
        '', '| Scene | Frame | Arm | Output variance change just after T | Output variance change after A | Final amplitude variance change | Final ratio variance change | Final weighted ratio-term change |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for scene,arms in data.items():
        for frame in ['4','35']:
            base=arms['off']['frames'][frame]['stages']
            for arm in ['profile18','sa30']:
                r=arms[arm]['frames'][frame]['stages'];b=base[-1]['groups']['all'];g=r[-1]['groups']['all']
                vals=[100*(r[1]['groups']['all']['varianceC']/base[1]['groups']['all']['varianceC']-1)]
                vals+=[100*(g[k]/b[k]-1) for k in ['varianceC','varianceA','varianceRho','ratioTerm']]
                lines.append(f"| {scene} | {frame} | {labels[arm]} | "+' | '.join(f'{v:+.1f}%' for v in vals)+' |')
    lines+=['','## Stage ladder','',
        'All stages use conditional physical-channel shading of that stage’s candidates. They are probes of the original chain, not reordered or independently restarted algorithms. T-off is a fresh-estimate passthrough.','',
        '| Scene | Frame | Arm | Stage | RMSE | relRMSE | MAPE | Variance |',
        '|---|---:|---|---|---:|---:|---:|---:|']
    for scene,arms in data.items():
        for frame in ['4','35']:
            for arm,s in arms.items():
                for r in s['frames'][frame]['stages']:
                    m=r['meanMetrics'];lines.append(f"| {scene} | {frame} | {labels[arm]} | {r['stage']} | {m['RMSE']:.6f} | {m['relRMSE']:.6f} | {m['MAPE']:.6f} | {r['groups']['all']['varianceC']:.8g} |")
    lines+=['','## Final decomposition by physical channel','',
        'Terms below are divided by measured channel variance, in percent. They sum to 100% including the signed nonlinear remainder. They can be negative or exceed 100%; these are algebraic terms, not fractions of independently attributable causes. Full absolute moments and positive-support-only/mixed-support groups are in each arm’s summary.json.','',
        '| Scene | Frame | Arm | Channel | Amplitude term / variance | Ratio term / variance | Covariance / variance | Nonlinear remainder / variance |',
        '|---|---:|---|---|---:|---:|---:|---:|']
    for scene,arms in data.items():
        for frame in ['4','35']:
            for arm,s in arms.items():
                r=s['frames'][frame]['stages'][-1]
                for ch in ['R','G','B']:
                    g=r['groups'][ch];t=[100*g[k]/g['varianceC'] for k in ['amplitudeTerm','ratioTerm','covarianceTerm','nonlinearRemainder']]
                    lines.append(f"| {scene} | {frame} | {labels[arm]} | {ch} | "+' | '.join(f'{x:.1f}%' for x in t)+' |')
    lines+=['','## Zero-amplitude support','',
        '| Scene | Frame | Arm | Final zero-A draws | Targets with mixed zero/positive support | Targets positive in all seeds |',
        '|---|---:|---|---:|---:|---:|']
    for scene,arms in data.items():
        for frame in ['4','35']:
            for arm,s in arms.items():
                r=s['frames'][frame]['stages'][-1];z=r['zeroHandling'];n=s['frames'][frame]['targetCount']
                lines.append(f"| {scene} | {frame} | {labels[arm]} | {100*z['zeroDrawFraction']:.3f}% | {100*z['mixedSupportTargets']/n:.3f}% | {100*z['allPositiveTargets']/n:.3f}% |")
    lines+=['','## Sources','',
        '- `manifest.json`: frozen runtime hashes, settings, seeds and conventions.',
        '- `campaign/<scene>/<arm>-parity/summary.json`: saved-image and resolve parity.',
        '- `campaign/<scene>/<arm>-variance/summary.json`: full-target stage moments, per-seed errors, variance Gram matrices, support and parity checks.',
        '- `campaign/<scene>/<arm>-variance/frame-<frame>-inspection.npz`: all stages/seeds for a fixed 1/64-pixel inspection subset, all three physical channels.',
        '- `paired-comparisons.json`: paired confidence intervals for every stage and metric.',
        '- `validation.json`: 24 baseline image checks, 192 production-conditional checks, variance identities and independent saved-image metric checks (maximum difference 1.67e-16).',
        '- `Falcor/tests/light_field/diagnose_temporal_variance_ladder.py` and `report_temporal_variance_ladder.py`: orchestration, analysis and reporting.',
        '- `Falcor/Source/Modules/ReSTIRPathTracing/LFVarianceProbe.cs.slang`: read-only probe shader.','']
    lines+=['## Instrumentation controls','',
        'The probes are opt-in: set `LF_TEMPORAL_VARIANCE_DIAGNOSTICS=1` before creating the renderer. After initialization, call `renderer.captureLightFieldVariance(True)` before a checkpoint frame and `renderer.writeLightFieldVariance(path)` after rendering it. Disable capture on other frames. The export includes five float2(A,C) stage arrays, the actual final conditional-channel buffer for verification, and the retained physical-channel primary emission.',
        '', 'The supported diagnostic domain is full-sampling Point LuminanceRGB, luminance initial RIS, three unfused reuse rounds and separated primary emission with DI reused. A final host-side guard explicitly rejects channel-initialized runs; this guard was added and compiled after the campaign and does not change its supported settings. Frozen campaign runtime hashes identify the exact measured binary. The production gather/shift shaders and RNG were not edited.','']
    if (OUT/'FINDINGS.md').exists():lines[2:2]=[(OUT/'FINDINGS.md').read_text(encoding='utf-8'),'']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(OUT/'REPORT.md')

if __name__=='__main__':main()
