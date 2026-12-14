"""Build an offline report from the saved textured Cornell error diagnosis."""
import argparse,json,html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read,write,sha

def main(out):
    data=read(out/'results.json');labels=['0–25','25–50','50–75','75–90','90–95','95–99','99–100']
    fig,axs=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
    for ax,(scene,z) in zip(axs,data.items()):
        a,b=z['arms'].values();x=np.arange(7)
        for shift,key,title in [(-.18,'RGB','RGB MSE'),(.18,'Y','Luminance MSE')]:
            aa=np.array(a['metrics'][key]['binContributions'][:7]);bb=np.array(b['metrics'][key]['binContributions'][:7]);ax.bar(x+shift,100*(aa/bb-1),.35,label=title)
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,labels,rotation=30);ax.set_title(scene.title()+' textured Cornell');ax.set_xlabel('Reference luminance percentile (non-emitter, non-black pixels)');ax.legend()
    axs[0].set_ylabel('SSA MSE change versus matched PT (%)\nnegative = SSA better');fig.tight_layout();fig.savefig(out/'brightness-comparison.png',dpi=160);plt.close(fig)
    doc='''<!doctype html><html><meta charset="utf-8"><title>Why textured glossy SSA loses absolute error</title><style>body{font:17px/1.55 system-ui;max-width:1200px;margin:36px auto;color:#18242c}td,th{padding:9px 14px;text-align:right;border-bottom:1px solid #ccd}td:first-child,th:first-child{text-align:left}img{max-width:100%}.note{padding:16px;background:#fff1d9}code{font-size:14px}a{color:#176a91}</style><h1>Textured glossy SSA: where the error comes from</h1>
<p>Offline reanalysis of the existing 16 independent seed captures per method. No renderer runs or shader changes. Same 4092² quilt,66 views,one tree,S→S→A,six neighbors per round,R10,eight eligible angular views,decoupled shading on,temporal off. Primary emission excluded. All rescored full-quilt metrics reproduce the saved benchmark to relative tolerance 10⁻¹⁰; image SHA256 values verified.</p>
<p class="note"><strong>Measured:</strong> the glossy loss is predominantly seed variance in the brighter midrange. SSA still improves dark regions, which dominate relative error. <strong>Not established:</strong> how much each reuse round, shift branch, or neighbor correlation causes the loss. The glossy implementation still fails strict transport checks.</p>
<h2>Whole-quilt comparison</h2><table><tr><th>Scene</th><th>Matched PT</th><th>RGB MSE change</th><th>Y MSE change</th><th>RGB relMSE change</th><th>Y relMSE change</th></tr>'''
    for scene,z in data.items():
        a,b=z['arms'].values();pt=list(z['arms'])[1];values=[100*(a['metrics'][k]['MSE']/b['metrics'][k]['MSE']-1) for k in ['RGB','Y','RGBrel','Yrel']]
        doc+=f'<tr><td>{scene}</td><td>{pt}</td>'+''.join(f'<td>{v:+.2f}%</td>' for v in values)+'</tr>'
    doc+='''</table><p>Percent changes above are MSE (squared RMSE), not RMSE. All four original adjusted paired confidence intervals exclude zero in both scenes. Glossy RGB loss appears in all16 seeds and59/66 individual views; luminance loss in14/16 seeds and38/66 views. Reference noise contributes at most0.13% of measured MSE, far below the observed differences. Glossy PT28 uses97.67% of SSA time; nearby PT29 gives the same qualitative split. Different reference sample counts do not explain it.</p>
<h2>Brightness-stratified evidence</h2><img src="brightness-comparison.png"><p>Each scene uses its own reference-luminance quantiles; these are not identical world-space masks across scenes. Percent changes are descriptive post-hoc strata, not additional pre-registered significance tests. MSE contributions retain the original full-quilt denominator.</p>
<table><tr><th>Glossy reference-luminance percentile</th><th>RGB MSE change</th><th>Luminance MSE change</th></tr>'''
    a,b=data['glossy']['arms'].values()
    for i,label in enumerate(labels):
        doc+='<tr><td>'+label+'</td>'+''.join(f'<td>{100*(a["metrics"][k]["binContributions"][i]/b["metrics"][k]["binContributions"][i]-1):+.2f}%</td>' for k in ['RGB','Y'])+'</tr>'
    doc+='''</table><p>The75th–99th percentiles contribute111% of the net RGB MSE deficit; improvements elsewhere offset part of that loss. The brightest1% improves, so “a few brightest highlights dominate” is not an adequate explanation. Brightness is only a diagnostic partition: it does not identify individual specular paths or establish that every pixel in the band is a reflection.</p>
<p>The darkest quarter contributes106% of the net RGB relative-MSE improvement (other regions partly offset it), and97% of the luminance relative-MSE improvement. The metric is <code>mean(((I−R)/(R+ε))²)</code>, with <code>ε=.01*mean(R)</code>; RGB uses per-channel reference values, and Rec709 luminance is evaluated separately. Thus a smaller absolute improvement in dark regions can outweigh a larger absolute loss in bright regions. Relative error does not merely rescale the whole image.</p>
<p>The diffuse result already had an RGB tradeoff: SSA loses RGB MSE above the75th luminance percentile, but wins sufficiently below it. Diffuse luminance improves in every measured brightness band. Glossy removes much of that broad luminance advantage and worsens brighter-midrange variance enough to reverse whole-image absolute RMSE.</p>
<h2>Variance versus persistent error</h2><table><tr><th>Glossy method</th><th>RGB MSE</th><th>Seed variance</th><th>Finite-seed-corrected squared mean error</th></tr>'''
    for arm,z in data['glossy']['arms'].items():
        m=z['metrics']['RGB'];doc+=f'<tr><td>{arm}</td><td>{m["MSE"]:.9f}</td><td>{m["variance"]:.9f}</td><td>{m["finiteSeedCorrectedSquaredBiasPlusReference"]:.9f}</td></tr>'
    doc+='''</table><p>99.98% of the RGB MSE gap is accounted for by the difference in estimated seed variance;99.99% for luminance. Unbiased sample variance uses denominator15. The squared mean error is corrected by subtracting variance/16, and still includes reference noise (RGB≈0.000004424). Its scale is consistent with reference noise. This is evidence for a variance-dominated deficit, not proof of unbiasedness:16 seeds cannot rule out rare failures or small/localized bias, and strict glossy transport failures remain.</p>
<h2>What the implementation tells us</h2><ol>
<li><strong>Angular neighbors cease to be equivalent diffuse estimates.</strong> The scene changes from Lambertian PBRTDiffuse to Standard GGX + Disney diffuse,roughness0.20,metallic0,IOR1.5. Even at the same EPI-reprojected surface point, the outgoing glossy response depends on view direction. Correct shifting evaluates destination transport; it does not guarantee low-variance reuse. Spatial shifts also change position, textures and visibility.</li>
<li><strong>The exact Hybrid branch matters.</strong> Packed roughness is0.199951171875; the specular threshold is0.20000000298. StandardMaterialInstance classifies sampled diffuse lobes as rough and glossy lobes here as smooth. Hybrid replays path prefixes until eligible reconnection vertices, with footprint and inverse-support conditions. This is not unrestricted same-point reconnection for every glossy path.</li>
<li><strong>Textures affect the lobe mixture.</strong> The dielectric F0 stays0.04 while textures vary diffuse albedo. Dark texels increase the relative probability of the specular lobe in the existing BSDF sampler. This is a plausible interaction with reuse and Hybrid branching; the present captures do not quantify it or establish a texture-loading bug.</li>
<li><strong>Decoupled shading helps only part of the problem.</strong> The final round sums weighted RGB contributions from the target and neighbors; the earlier spatial rounds still retain a selected reservoir path. Averaging final contributions cannot remove all inherited variance or make shifted glossy paths equally useful.</li></ol>
<h2>Correctness qualification and limits</h2><p>The frozen runtime retains the previously diagnosed NEE endpoint-direction convention mismatch. Separate352×192 checks reported roughly0.72–0.76% initial identity failures and0.45% reuse-inverse failures. Those are validation-event percentages, not percentages of native image error. In the older untextured glossy diagnosis, an endpoint+visibility correction changed three-seed mean MSE by about+0.0024%; that cautions against attributing this18.5% deficit entirely to the known failure, but is not a bound for the textured scene.</p>
<p>Native quality captures disabled neighbor diagnostics and shift-success measurement. They cannot establish acceptance rates, weight tails, winner distributions, replay frequencies, or neighbor correlation. Consequently the brightness/variance explanation is measured, while the specific transport/reuse mechanism is a supported hypothesis.</p>
<h2>Targeted next test</h2><p>Keep this exact glossy scene and seeds and instrument the S→S→A prefixes: initial,S,SS,SSA, plus SSS as a control. Record per-round lobe/shift-branch counts, successful shifts, contribution-weight tails and error by the same brightness masks. This separates inherited spatial variance from a final angular-pass loss. A small paired test of the recorded endpoint correction and a threshold moved safely off0.20 would then isolate numerical/Hybrid-branch sensitivity. A same-material textured/untextured control is necessary before blaming textures themselves. No such renders were performed in this investigation.</p>
<h2>View32 spatial evidence</h2><p>Mean images and per-pixel error ratios use16 seeds. Red means SSA worse; blue means SSA better. Per-pixel ratios are noisy; the quantitative conclusions use full strata, not isolated colored pixels.</p><img src="glossy-diagnosis.png"><img src="diffuse-diagnosis.png"><h2>Evidence</h2><ul>'''
    for scene,z in data.items():
        run=Path(z['run']);doc+=f'<li><a href="{(run/"analysis/report.html").as_uri()}">{scene} source benchmark</a></li>'
    run=Path(data['glossy']['run'])
    for label,path in [('Material audit','quality/SSA/material-audit.json'),('Effective shift settings','quality/SSA/effective-properties.json'),('Roughness classification','runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang'),('Hybrid LF shift','runtime/shaders/ReSTIRPathTracing/LFShift.slang'),('Final decoupled shading','runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang'),('Transport validation','validation.json')]:
        doc+=f'<li><a href="{(run/path).as_uri()}">{label}</a></li>'
    doc+='</ul><p><a href="results.json">All measurements and per-seed strata</a> · <a href="provenance.json">Analysis provenance</a></p></html>'
    (out/'report.html').write_text(doc,encoding='utf8')
    write(out/'completion.json',dict(complete=True,type='offline-analysis',newRenders=0,report=str(out/'report.html'),reportScriptSHA256=sha(Path(__file__))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
