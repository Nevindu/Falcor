"""Consolidate the UV-grid SSA diagnosis without rerendering or altering evidence."""
import argparse, html, json
from pathlib import Path
import numpy as np
from single_view_equal_time import read, write, sha

def check_weights(out):
    a=np.load(out/'identity-shared-records/analysis/trace.npz')['words']
    z=a.view('<f4'); slots=a[:,:,16:136].reshape(3,8,6,20); q=slots.view('<f4')
    H=np.array([.299,.587,.114]); ch=z[:,:,4:7].astype('f8')@H
    sh=q[:,:,:,4:7].astype('f8')@H; fh=q[:,:,:,8:11].astype('f8')@H
    valid=slots[:,:,:,0]!=0xffffffff; J=q[:,:,:,7]; rev=q[:,:,:,11]
    den=sh+fh*J/6; mis=np.divide(sh,den,out=np.zeros_like(sh),where=den>0)
    rd=ch[:,:,None]/6+rev
    correction=np.divide(ch[:,:,None]/6,rd,out=np.ones_like(rd),where=rd>0)
    cm=1+np.where(valid,correction,1).sum(2)
    total=(ch*z[:,:,2]*cm+np.where(valid,fh*J*q[:,:,:,3]*mis,0).sum(2))/7
    result=z[:,:,11:14].astype('f8')@H
    weight=np.divide(total,result,out=np.zeros_like(total),where=result>0)
    checks=dict(targets=8,rounds=3,maxForwardMISError=float(np.abs(mis[valid]-q[:,:,:,12][valid]).max()),
        maxCentralMISError=float(np.abs(cm-z[:,:,9]).max()),
        maxFinalizedWeightRelativeError=float((np.abs(weight-z[:,:,10])/np.maximum(np.abs(weight),1e-6)).max()),
        interpretation='Independent double-precision recomputation of stored pairwise MIS and finalized scalar weights, eight traced targets across three rounds; not independent verification of every transported integrand.')
    assert checks['maxFinalizedWeightRelativeError']<1e-5 and checks['maxCentralMISError']<1e-5
    write(out/'identity-shared-records/analysis/weight-checks.json',checks)
    return checks

def main(out):
    offline=read(out/'offline/results.json'); endpoint=read(out/'endpoint/summary.json')
    glossy=offline['glossy']; s=glossy['arms']['SSA']; p=glossy['arms']['PT-27']
    doc='''<!doctype html><meta charset="utf-8"><title>Glossy UV-grid SSA diagnosis</title>
    <style>body{font:17px system-ui;max-width:1150px;margin:35px auto;line-height:1.5;color:#17212c}table{border-collapse:collapse}td,th{padding:9px 14px;border-bottom:1px solid #ccd3da;text-align:right}h1,h2{line-height:1.2}img{max-width:100%}code{font-size:90%}.note{background:#fff3cd;padding:14px}</style>
    <h1>Why glossy UV-grid SSA loses to matched PT</h1>
    <p>4092×4092 Go quilt; 66 views; glossy dielectric roughness0.20, numbered UV texture; one tree, S→S→A, six neighbors, R10, eight other-view support; decoupled shading on, temporal off. Original16 paired seeds, matched PT27 and16384spp reference reused. Emission excluded, full-quilt denominators. New diagnostic renders are untimed.</p>'''
    doc+='<h2>1. Whole-image error is dominated by rare large samples</h2><table><tr><th>Metric</th><th>SSA MSE</th><th>PT MSE</th><th>SSA seed variance</th><th>PT seed variance</th><th>SSA worst0.01% error share</th><th>PT worst0.01% error share</th></tr>'
    for k in ['RGB','Y']:
        a,b=s['metrics'][k],p['metrics'][k]
        doc+=f'<tr><td>{k}</td><td>{a["MSE"]:.8f}</td><td>{b["MSE"]:.8f}</td><td>{a["variance"]:.8f}</td><td>{b["variance"]:.8f}</td><td>{100*s["tails"][k]["0.0001"]["shareOfPooledError"]:.2f}%</td><td>{100*p["tails"][k]["0.0001"]["shareOfPooledError"]:.2f}%</td></tr>'
    doc+='</table><p>Worst-pixel ranks are calculated independently in each method and seed, among non-emitter pixels with nonzero reference luminance. They measure error concentration, not a common-mask comparison or a proposal to clamp samples. Across-seed variance nearly equals MSE. The finite-seed-corrected squared-mean-error estimate is near the independent reference-noise estimate; this does not prove unbiasedness or exclude sparse bugs with only16 seeds.</p>'
    doc+='<h2>2. Controlled endpoint correction</h2><p>Only NEE direction and visibility light endpoints were matched to the initial sampler in a private frozen runtime. The original shader/runtime were unchanged. No threshold or tolerance changes. Validation at352×192 uses seeds713/714; image impact uses three original full-quilt quality seeds.</p><table><tr><th>Check</th><th>Before</th><th>After</th></tr>'
    for k in ['identityFailures','reuseInverseFailures','reuseIdentityFailures']:
        doc+=f'<tr><td>{k}</td><td>{sum(r["before"][k] for r in endpoint["validation"])}</td><td>{sum(r["after"][k] for r in endpoint["validation"])}</td></tr>'
    doc+='</table><table><tr><th>Metric</th><th>Paired mean MSE change</th></tr>'
    for k,v in endpoint['meanMSEChangePercent'].items():doc+=f'<tr><td>{k}</td><td>{v:+.8f}%</td></tr>'
    doc+='</table><p>The known endpoint defect is real, but correcting it does not materially reduce error in these three seeds. This is stronger evidence than interpreting failure counts as error contribution, and does not rule out every other transport problem.</p>'
    rfile=out/'replay-shared/analysis/summary.json'
    if rfile.exists():
        r=read(rfile)
        doc+='<h2>3. Full-quilt replay-category attribution</h2>'
        doc+=f'<p>Replay-classified contributions provide {100*r["replayMeanLuminanceShare"]:.3f}% of mean luminance. Stored rcVertexLength=255 means no reconnection endpoint; this includes the target’s retained own path as well as shifted neighbors.</p><table><tr><th>Metric</th><th>Replay covariance allocation</th><th>Share of total SSA variance</th><th>Allocation / SSA−PT variance</th></tr>'
        for k,v in r['metrics'].items():doc+=f'<tr><td>{k}</td><td>{v["replayCovarianceAllocation"]:.8f}</td><td>{100*v["replayShareOfSSAVariance"]:.2f}%</td><td>{100*v["replayAllocationOverExcessVariance"]:.2f}%</td></tr>'
        doc+='</table><p>Allocation is Cov(C_replay,F_total) across16 seeds, averaged over the complete quilt. It includes cross-component covariance. Allocation divided by the excess expresses its magnitude relative to the gap; it is not the fraction of the gap causally eliminated by disabling replay. PT can also have analogous rare paths. Full first-seed output parity passed; all16 component images are nonnegative and no larger than their saved total output within numerical tolerance.</p>'
        doc+='<p>'+('Independent component+complement reconstruction passed.' if r['parity'].get('componentComplementPassed') else 'Independent complement-output reconstruction was not performed because of the storage reserve; see parity.json.')+'</p>'
    else:doc+='<p class="note">Full-replay category attribution is pending. Heavy-tail concentration alone cannot identify the responsible path category.</p>'
    ip=out/'identity-shared-records/analysis/summary.json'
    if ip.exists():
        checks=check_weights(out); identity=read(ip); traces=read(ip.parent/'identity-results.json'); top=max(traces,key=lambda r:r['finalReplayY'])
        doc+='<h2>4. Targeted outlier identity traces</h2>'
        doc+=f'<p>Eight largest replay-component pixels in the seed containing the overall maximum were traced. All eight retain the same initial own path across both spatial rounds; their final replay-component contribution is entirely the own path, not replayed neighbors. All eight identity checks pass with J=1; maximum relative radiance discrepancy {identity["maxIdentityRelativeError"]:.3g}. Largest example: initial weighted luminance {top["initialOwnWeightedY"]:.3f}, final own contribution {top["finalReplayY"]:.3f}. Its explicit path trace reaches the emitter after a glossy bounce. Five of six final reverse target densities are zero, so own-path weight remains high; final own MIS coefficient {top["rounds"][-1]["centralMIS"]:.6f} before division by7.</p>'
        doc+=f'<p>Independent pairwise-MIS/finalized-weight arithmetic agrees within {checks["maxFinalizedWeightRelativeError"]:.3g} relative error. This is consistent with rare light-hit samples preserved by reuse, not newly invented radiance or an observed weight arithmetic error. Eight targeted paths do not certify all tails.</p>'
        doc+='<p>Records-only mode: reconstructed final RGB agrees at all eight targets with saved original images. A new full-image capture was not made.</p><p><a href="identity-shared-records/analysis/identity-results.json">Per-bounce traces</a> · <a href="identity-shared-records/analysis/weight-checks.json">Independent weight checks</a></p>'
    doc+='<h2>Images and evidence</h2><img src="offline/glossy-diagnosis.png"><p>Seed-mean images and spatial error ratios; red indicates higher SSA error.</p><p><a href="offline/results.json">Offline scores/variance/tails</a> · <a href="endpoint/summary.json">Endpoint paired comparison</a> · <a href="endpoint/endpoint.patch">Private endpoint patch</a>'
    if rfile.exists():doc+=' · <a href="replay-shared/analysis/summary.json">Replay attribution</a>'
    doc+='</p><p class="note">Original glossy results remain qualified by their failed strict validation. Diagnostic evidence isolates one defect and its observed image impact; it does not certify the entire estimator. No production changes were made.</p>'
    (out/'report.html').write_text(doc,encoding='utf8')
    write(out/'report-provenance.json',dict(controllerSHA256=sha(Path(__file__)),inputs={str(p.relative_to(out)):sha(p) for p in [out/'offline/results.json',out/'endpoint/summary.json',rfile,ip] if p.exists()}))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);main(a.parse_args().out)
