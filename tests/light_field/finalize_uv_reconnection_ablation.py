"""Common-reference rescoring, independent confirmation, and consolidated report."""
import argparse,html,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import benchmark_uv_reconnection_ablation as c
from single_view_equal_time import read,write,sha,rgb
from analyze_quilt_schedules import paired

def preview(e,ref,mask,results):
    import matplotlib.pyplot as plt
    path=e.out/'analysis/view32.png';stamp=e.out/'analysis/view32-reference.json'
    fingerprint=sha(e.out/'reference-provenance.json')
    if stamp.exists() and read(stamp)['referenceFingerprint']==fingerprint:return
    if path.exists() and not (e.out/'analysis/view32-before-common-reference.png').exists():
        shutil.copy2(path,e.out/'analysis/view32-before-common-reference.png')
    view=32;ys=slice((5-view//11)*682,(6-view//11)*682);xs=slice(view%11*372,(view%11+1)*372)
    r=ref[ys,xs].copy();r[mask[ys,xs]]=[85,60,20]
    images=[r]+[rgb(v['perSeed'][0]['source']['path'])[ys,xs].copy() for v in results.values()]
    fig,axs=plt.subplots(1,len(images),figsize=(12,6))
    for ax,im,name in zip(axs,images,['Reference']+list(results)):
        ax.imshow((im/(1+im))**(1/2.2));ax.set_title(name);ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
    write(stamp,dict(referenceFingerprint=fingerprint,spp=read(e.out/'reference-level.json')['spp'],view=32,seed=results['SSA']['perSeed'][0]['seed']))

def common_reference(root):
    p=c.p;p.SEEDS=c.SEEDS
    for name,trees,rough,foot in read(root/'matrix-plan.json')['arms']:
        e=c.Experiment(root,name,trees,rough,foot)
        shutil.copy2(root/'shared-reference-level.json',e.out/'reference-level.json')
        ref,noise,mask=p.refs(e);n=read(e.out/'matching.json')['spp']
        results,gate=p.quality(e,n,ref,noise,mask)
        assert max(v for a in gate.values() for v in a.values())<=.05
        c.report(results,read(e.out/'matching.json')['timing'],n,gate)
        preview(e,ref,mask,results)
        plan=read(e.out/'plan.json')
        plan.update(referenceSPP=read(e.out/'reference-level.json')['spp'],referenceProvenance=str(e.out/'reference-provenance.json'))
        write(e.out/'plan.json',plan)
        del ref,noise,mask
    c.consolidate(root)
    arms=read(root/'analysis/summary.json')['arms'];base=arms[0]
    contrasts={}
    for a in arms[1:]:
        x=read(root/a['name']/'analysis/full-scores.json')['arms']['SSA']['perSeed'];b=read(root/'baseline/analysis/full-scores.json')['arms']['SSA']['perSeed']
        assert [r['seed'] for r in x]==[r['seed'] for r in b]
        contrasts[a['name']]={k:paired([r['metrics'][k] for r in x],[r['metrics'][k] for r in b],contrasts=16) for k in c.p.KEYS}
    write(root/'analysis/paired-vs-baseline.json',contrasts)
    return arms

def confirm(root,arms):
    assert (root/'diagnostics-completion.json').exists()
    eligible=[a for a in arms if a['validation']['strictTransportPassed'] and not read(root/a['name']/'diagnostics/full-validation.json')['failures']]
    if not eligible:
        write(root/'confirmation.json',dict(performed=False,reason='No arm passed both small and full-quilt strict transport validation.'));return
    selected=min(eligible,key=lambda a:a['rows'][0]['timeMSE']['RGB'])
    if selected['name']=='baseline':
        write(root/'confirmation.json',dict(performed=False,reason='No screened alternative improved RGB time×MSE.'));return
    seeds=[610000019+104729*i for i in range(16)]
    write(root/'confirmation-plan.json',dict(selection='Minimum screening RGB time×MSE among arms passing small and full-quilt strict validation; independent16 seeds, baseline and selected arm, separately matchedPT; four metrics retained',selected=selected['name'],seeds=seeds))
    c.p.SEEDS=seeds;c.p.validate=c.uv.validate;c.p.report=c.report
    for a in [arms[0],selected]:
        pl=a['plan'];e=c.Experiment(root,'confirmation-'+a['name'],pl['trees'],pl['roughnessGate'],pl['footprintGate'])
        # Experiment plans default to screening seeds; correct before launches.
        plan=read(e.out/'plan.json');plan.update(seeds=seeds,stage='independent confirmation');write(e.out/'plan.json',plan)
        if not (e.out/'validation.json').exists():
            original=root/a['name']/'validation.json'
            shutil.copy2(original,e.out/'validation.json')
            write(e.out/'validation-provenance.json',dict(reused=str(original),sha256=sha(original),
                reason='Same immutable runtime,scene,and exact configuration; only independent quality seeds change.'))
        if not (e.out/'completion.json').exists():c.p.run(e)
        shutil.copy2(e.out/'reference-level.json',root/'shared-reference-level.json')
    for a in [arms[0],selected]:
        pl=a['plan'];e=c.Experiment(root,'confirmation-'+a['name'],pl['trees'],pl['roughnessGate'],pl['footprintGate'])
        plan=read(e.out/'plan.json');plan.update(seeds=seeds,stage='independent confirmation');write(e.out/'plan.json',plan)
        shutil.copy2(root/'shared-reference-level.json',e.out/'reference-level.json')
        ref,noise,mask=c.p.refs(e);n=read(e.out/'matching.json')['spp']
        scores,gate=c.p.quality(e,n,ref,noise,mask)
        assert max(v for a in gate.values() for v in a.values())<=.05
        c.report(scores,read(e.out/'matching.json')['timing'],n,gate)
        del ref,noise,mask
    results={a['name']:read(root/('confirmation-'+a['name'])/'analysis/summary.json') for a in [arms[0],selected]}
    base=read(root/'confirmation-baseline/analysis/full-scores.json')['arms']['SSA']['perSeed']
    test=read(root/('confirmation-'+selected['name'])/'analysis/full-scores.json')['arms']['SSA']['perSeed']
    comparison={k:paired([r['metrics'][k] for r in test],[r['metrics'][k] for r in base],contrasts=4) for k in c.p.KEYS}
    write(root/'confirmation.json',dict(performed=True,selected=selected['name'],results=results,pairedVsBaseline=comparison,seeds=seeds))
    common_reference(root)

def final_report(root):
    c.consolidate(root);s=(root/'analysis/report.html').read_text(encoding='utf8');result=read(root/'analysis/summary.json');rows=result['arms']
    indexed={a['name']:a for a in rows}
    four=indexed['trees4']['rows'];base=indexed['baseline']['rows'][0]
    vbase=read(root/'baseline/diagnostics/analysis/summary.json')['metrics']['RGB']
    vfour=read(root/'trees4/diagnostics/analysis/summary.json')['metrics']['RGB']
    vboth=read(root/'both/diagnostics/analysis/summary.json')['metrics']['RGB']
    finding=(f'<p><strong>Screening result:</strong> Four initial trees with the original gates reduced RGB MSE by {100*(1-four[0]["MSE"]["RGB"]/four[1]["MSE"]["RGB"]):.1f}% and luminance MSE by {100*(1-four[0]["MSE"]["Rec709"]/four[1]["MSE"]["Rec709"]):.1f}% versus its separately matched PT. Replay RGB covariance allocation fell {100*(1-vfour["replayCovarianceAllocation"]/vbase["replayCovarianceAllocation"]):.1f}% versus the one-tree baseline. Lowering both gates nearly removed replay-category variance, but total RGB variance rose {100*(vboth["SSAVariance"]/vbase["SSAVariance"]-1):.1f}%. Reducing the replay category alone is therefore insufficient; the other categories can become noisier. The independent confirmation and metric-specific confidence intervals are below.</p>')
    s=s.replace('<h2>RGB</h2>',finding+'<h2>RGB</h2>',1)
    s+='<h2>Gate diagnostic</h2><p>The gate was measured before choosing the lower footprint setting. For the largest traced outlier, regular reconnection required a configured footprint threshold below approximately 0.000198; 0.005 would still be too high. The tested lower setting is therefore 0.0001 (baseline 0.020). The host divides these configured values by 100 before shader evaluation. Relative footprint jitter remains 20%; material roughness remains 0.20 in every arm. These eight selected outliers diagnose gate behavior, not population frequencies. <a href="../gate/analysis/report.html">Detailed gate report</a>.</p>'
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    x=np.arange(len(rows));names=[a['name']+('*' if read(root/a['name']/'diagnostics/full-validation.json')['failures'] else '') for a in rows]
    vals=[read(root/a['name']/'diagnostics/analysis/summary.json')['metrics']['RGB'] for a in rows]
    replay=[v['replayCovarianceAllocation'] for v in vals];other=[v['otherAllocation'] for v in vals]
    axs[0].bar(x,replay,label='Replay covariance allocation');axs[0].bar(x,other,bottom=replay,label='Other allocation')
    axs[0].set_xticks(x,names,rotation=20);axs[0].set_ylabel('RGB variance');axs[0].set_title('Full-quilt variance across 16 seeds');axs[0].legend()
    ratio=[a['rows'][0]['timeMSE']['RGB']/a['rows'][1]['timeMSE']['RGB'] for a in rows]
    axs[1].bar(x,ratio,color=['#269a56' if r<1 else '#bb6442' for r in ratio]);axs[1].axhline(1,color='black',linestyle='--')
    axs[1].set_xticks(x,names,rotation=20);axs[1].set_ylabel('SSA / matched PT (time × RGB MSE)');axs[1].set_title('Lower is better; below 1 beats matched PT')
    fig.suptitle('Glossy UV-grid Cornell · SSA8 · decoupled shading (* strict validation failures)')
    fig.tight_layout();fig.savefig(root/'analysis/variance-and-efficiency.png',dpi=150);plt.close(fig)
    s+='<p><img src="variance-and-efficiency.png" style="width:100%" alt="Absolute variance components and equal-time efficiency"></p>'
    s+='<h2>Whole-quilt replay and tail diagnostics</h2><p>Covariance allocations include the final-round central reservoir. It may hold a path acquired in an earlier round; this is not original-path ancestry. These are variance accounting, not a prediction of the benefit of removing replay.</p><table><tr><th>Arm</th><th>Replay share of RGB variance</th><th>Replay mean Y share</th><th>Central replay Y covariance</th><th>Neighbor replay Y covariance</th><th>Top0.01% RGB error share</th><th>Strict validation</th></tr>'
    for a in rows:
        d=root/a['name']/'diagnostics';r=read(d/'analysis/summary.json');own=read(d/'own-vs-neighbor.json');tail=read(d/'tails.json')
        if tail.get('referenceFingerprint')!=sha(root/a['name']/'reference-provenance.json'):
            import diagnose_uv_reconnection_ablation as diag
            pl=a['plan'];e=c.Experiment(root,a['name'],pl['trees'],pl['roughnessGate'],pl['footprintGate'])
            diag.full_tails(e,read(e.out/'analysis/full-scores.json')['arms']);tail=read(d/'tails.json')
        fullValidation=read(d/'full-validation.json')
        stats=read(d/'full-validation-v2/samples.json')[0]['statistics']
        assert stats['identityTests']>0 and stats['reuseInverseTests']>0
        fullValidation['tests']={k:v for k,v in stats.items() if k.endswith('Tests')}
        write(d/'full-validation.json',fullValidation)
        strict=a['validation']['strictTransportPassed'] and not fullValidation['failures']
        a['fullResolutionValidation']=fullValidation
        a['provisional']=not strict
        armSummaryPath=root/a['name']/'analysis/summary.json'
        armSummary=read(armSummaryPath)
        armSummary.update(fullResolutionValidation=fullValidation,provisional=not strict)
        write(armSummaryPath,armSummary)
        if not strict:
            armReport=root/a['name']/'analysis/report.html'
            armReport.write_text(armReport.read_text(encoding='utf8')+'<p><strong>Provisional: subsequent full-quilt strict transport validation has nonzero failure counters.</strong> '+html.escape(json.dumps(fullValidation['failures']))+' <a href="../../analysis/report.html">Consolidated validation details</a>.</p>',encoding='utf8')
        a['diagnostics']=dict(replaySummary=str(d/'analysis/summary.json'),ownVsNeighbor=str(d/'own-vs-neighbor.json'),
            tails=str(d/'tails.json'),sampledShiftOutcomes=str(d/'records/summary.json'))
        s+=f'<tr><td>{a["name"]}</td><td>{100*r["metrics"]["RGB"]["replayShareOfSSAVariance"]:.2f}%</td><td>{100*r["replayMeanLuminanceShare"]:.3f}%</td><td>{own["Rec709OwnCovarianceAllocation"]:.7f}</td><td>{own["Rec709NeighborCovarianceAllocation"]:.7f}</td><td>{100*tail["arms"]["SSA"]["pooledErrorShare"]["RGB"]["0.0001"]:.2f}%</td><td>{strict}</td></tr>'
    s+='</table><h2>Absolute RGB variance allocation</h2><p>Across the 16 independent screening seeds, averaged over the full quilt. Replay and other covariance allocations add to total output variance. A lower replay-category count alone does not establish lower variance.</p><table><tr><th>Arm</th><th>Total variance</th><th>Replay allocation</th><th>Other allocation</th></tr>'
    for a in rows:
        v=read(root/a['name']/'diagnostics/analysis/summary.json')['metrics']['RGB']
        s+=f'<tr><td>{a["name"]}</td><td>{v["SSAVariance"]:.8f}</td><td>{v["replayCovarianceAllocation"]:.8f}</td><td>{v["otherAllocation"]:.8f}</td></tr>'
    s+='</table><h2>Sampled shift outcomes</h2><p>Descriptive counts from 2,701 hashed targets per seed, 16 seeds. The category is the source reservoir branch; rejected shifts are reported separately. These sparse counts are not used to estimate whole-quilt tail variance.</p><table><tr><th>Arm</th><th>Round</th><th>Category</th><th>Active slots</th><th>Positive shifts</th><th>Rejected J</th><th>Positive J, zero RGB</th></tr>'
    for a in rows:
        for r in read(root/a['name']/'diagnostics/records/summary.json')['rows']:
            s+=f'<tr><td>{a["name"]}</td><td>{r["round"]}</td><td>{r["category"]}</td><td>{r["activeSlots"]}</td><td>{r["positiveShifts"]}</td><td>{r["rejectedJ"]}</td><td>{r["positiveJZeroRadiance"]}</td></tr>'
    s+='</table><h2>Full-quilt strict validation</h2><p>One fresh full-resolution seed per arm, in addition to two small validation seeds. Tolerances are unchanged. A pass covers these sampled checks, not a proof of estimator correctness.</p><table><tr><th>Arm</th><th>Identity tests</th><th>Inverse tests</th><th>Nonzero failure counters</th></tr>'
    for a in rows:
        v=a['fullResolutionValidation']
        s+=f'<tr><td>{a["name"]}</td><td>{v["tests"]["identityTests"]:,}</td><td>{v["tests"]["reuseInverseTests"]:,}</td><td>{html.escape(json.dumps(v["failures"]))}</td></tr>'
    s+='</table><h2>Paired screening contrasts</h2><p>16 Bonferroni-adjusted contrasts: four alternatives × four error metrics.</p><details><summary>Intervals versus baseline</summary><pre>'+html.escape(json.dumps(read(root/'analysis/paired-vs-baseline.json'),indent=2))+'</pre></details>'
    confirmation=read(root/'confirmation.json')
    s+='<h2>Independent confirmation</h2>'
    if confirmation['performed']:
        s+='<p>16 new paired seeds; separately timed and matched PT for the baseline and selected configuration. Selection used screening RGB time × MSE among configurations passing strict validation.</p><table><tr><th>Configuration</th><th>Method</th><th>ms</th><th>RGB MSE</th><th>Luminance MSE</th></tr>'
        for name,summary in confirmation['results'].items():
            for r in summary['rows']:
                s+=f'<tr><td>{name}</td><td>{r["arm"]}</td><td>{r["ms"]:.3f}</td><td>{r["MSE"]["RGB"]:.8f}</td><td>{r["MSE"]["Rec709"]:.8f}</td></tr>'
        s+='</table>'
    s+='<details><summary>Full confirmation metrics and intervals</summary><pre>'+html.escape(json.dumps(confirmation,indent=2))+'</pre></details>'
    result.update(provisional=any(a['provisional'] for a in rows),diagnosticsComplete=True,
        commonReferenceSPP=read(root/'shared-reference-level.json')['spp'],confirmation=read(root/'confirmation.json'))
    write(root/'analysis/summary.json',result)
    if result['provisional']:
        s=s.replace('<h1>Glossy UV-grid SSA: reconnection ablation</h1>','<h1>Glossy UV-grid SSA: reconnection ablation</h1><p><b>Some configurations fail strict full-quilt validation. Their quality measurements are provisional; inspect the validation table and saved counters.</b></p>')
    (root/'analysis/report.html').write_text(s,encoding='utf8')
    for arm in root.iterdir():
        reportPath=arm/'analysis/report.html'
        if reportPath.exists():
            doc=reportPath.read_text(encoding='utf8')
            if 'href="../manifest.json"' in doc and not (arm/'manifest.json').exists():
                reportPath.write_text(doc.replace('href="../manifest.json"','href="../../manifest.json"'),encoding='utf8')
    sources=[Path(c.__file__),Path(__file__),Path(__file__).with_name('diagnose_uv_reconnection_ablation.py'),Path(__file__).with_name('evaluate_uv_gate_records.py'),Path(c.p.__file__)]
    helpers=['trace_uv_glossy_replay_identity.py','trace_ssa_replay_identity.py','trace_ssa_replay_outliers.py',
        'diagnose_textured_ssa_categories.py','epi_transport_probe.py','diagnose_uv_glossy_replay_component.py',
        'benchmark_uv_glossy_cornell_ssa8.py','benchmark_quilt_view_ablation.py','benchmark_quilt_pure_epi.py',
        'single_view_equal_time.py','analyze_quilt_schedules.py','analyze_quilt_lambertian_support.py','analyze_uv_glossy_ssa_error.py']
    sources += [Path(__file__).with_name(n) for n in helpers]
    for source in sources:shutil.copy2(source,root/('final-'+source.name))
    gateShader=root/'gate/probe-v2/generated-LFReuse.cs.slang'
    gateShader.write_text(c.gate_instrument((root/'gate/LFReuse-original.slang').read_bytes().decode()))
    assert sha(gateShader)==read(root/'gate/instrumented-hashes.json')[str(c.tr.REUSE)]
    assets=[x for x in (root/'scenes').rglob('*') if x.is_file()]+[root/'calibration.json']
    same={str(x.relative_to(root)):sha(x)==sha(c.SOURCE/x.relative_to(root)) for x in assets}
    assert all(same.values())
    write(root/'final-provenance.json',dict(scripts={str(x):sha(x) for x in sources},
        assets={str(x.relative_to(root)):sha(x) for x in assets},originalSceneAndCalibrationParity=same,
        reference=read(root/'shared-reference-level.json')))
    write(root/'completion.json',dict(complete=True,gate=True,screeningArms=5,diagnosticArms=5,provisional=result['provisional'],confirmation=read(root/'confirmation.json')['performed'],report=str(root/'analysis/report.html')))
    subprocess.run([sys.executable,str(c.p.WORK/'benchmarks/manage.py'),'refresh'],cwd=c.p.WORK,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['confirm','finish'],required=True);a=p.parse_args()
    if a.stage=='confirm':confirm(a.out,common_reference(a.out))
    else:
        c.p.SEEDS=c.SEEDS
        # Confirmation already rescored every arm. Verify those cache inputs
        # rather than repeatedly decoding the same full-quilt reference.
        ready=(a.out/'confirmation.json').exists() and (a.out/'analysis/paired-vs-baseline.json').exists()
        for name,*_ in read(a.out/'matrix-plan.json')['arms']:
            dest=a.out/name
            ready=ready and sha(dest/'reference-level.json')==sha(a.out/'shared-reference-level.json')
            fingerprint=sha(dest/'reference-provenance.json')
            scores=read(dest/'analysis/full-scores.json')['arms']
            ready=ready and all([r['seed'] for r in arm['perSeed']]==c.SEEDS and all(r['referenceFingerprint']==fingerprint for r in arm['perSeed']) for arm in scores.values())
        if not ready:common_reference(a.out)
        final_report(a.out)
