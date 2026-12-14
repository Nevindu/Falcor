"""Record exact validation, matched timing blocks and deployment provenance."""
import difflib, statistics as st
from pathlib import Path
import experiment_lf_replay_gather as t

def timing(kind,repeats):
    frames=[];gpu=[]
    for rep in repeats:
        f=t.OUT/f'native/profile/{kind}-{rep}'
        assert t.d.read(f/'completion.json')['complete']
        w=t.d.read(f/'wall-times.json');p=t.d.read(f/'profile.json')
        assert p['frame_count']==32
        frames.append(st.median(w['beforeMs']+w['afterMs']))
        gpu.append({k:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
    def stage(name):return st.mean(sum(v for k,v in g.items() if k.endswith('/'+name+'/gpu_time')) for g in gpu)
    return dict(frameMs=st.mean(frames),processMedians=frames,shiftMs=stage('LF path shifts'),
        gatherMs=stage('LF reservoir gather'),initMs=stage('LF initialize targets'),
        prefixMs=stage('LF prefix replay'),finishMs=stage('LF replay connection'))

def main():
    for case in ['native','glass','three','ssat']:t.compare('production',case)
    archived=t.OUT/'native/quality/baseline-0'
    reference_image=t.d.rgb(archived/t.d.read(archived/'samples.json')[0]['image'])
    for kind,rep in [('original',0),('production',2),('production',3),('original',1)]:
        folder=t.OUT/f'native/profile/{kind}-{rep}'
        actual=t.d.rgb(folder/t.d.read(folder/'validation.json')['image'])
        assert t.np.array_equal(reference_image.view('u1'),actual.view('u1')),(kind,rep)
    hashes={}
    for f in t.FILES:
        assert t.d.sha(t.ROOT/t.MODULE/f)==t.d.sha(t.OUT/'production'/f),f
        if f.endswith('.slang'):
            assert t.d.sha(t.ROOT/t.MODULE/f)==t.d.sha(t.DEPLOY/'shaders/ReSTIRPathTracing'/f)==t.d.sha(t.OUT/'runtime/shaders/ReSTIRPathTracing'/f),f
        hashes[f]=t.d.sha(t.ROOT/t.MODULE/f)
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        assert t.d.sha(t.DEPLOY/rel)==t.d.sha(t.OUT/'production'/Path(rel).name)==t.d.sha(t.OUT/'runtime'/rel),rel
        hashes[rel]=t.d.sha(t.DEPLOY/rel)
    m=t.d.read(t.OUT/'manifest.json');allowed={'plugins/PathTracer.dll','shaders/ReSTIRPathTracing/LFReuse.cs.slang','shaders/ReSTIRPathTracing/LFInitial.cs.slang'}
    for rel,h in m['runtimeHashes'].items():
        if rel.replace('\\','/') not in allowed:assert t.d.sha(t.OUT/'runtime'/rel)==h,rel
    old=timing('original',[0,1]);new=timing('production',[2,3])
    assert new['frameMs']<old['frameMs']
    quality=t.d.read(t.OUT/'errors.json');errs=quality['results']['production']
    assert all(e['differenceRMSE']==0 for e in errs)
    mean={k:st.mean(e[k] for e in errs) for k in ['RMSE','relRMSE','MAPE']}
    for row in [old,new]:row['timeError']={k:row['frameMs']*st.mean(e[k]**2 for e in errs) for k in mean}
    result=dict(baseline=old,production=new,frameReduction=1-new['frameMs']/old['frameMs'],
        errors=mean,reference=quality['reference'],epsilon=quality['epsilon'],sourceAndDeploymentHashes=hashes,
        nativeSeeds=8,smallCases=['glass','three','ssat'],smallSeedsPerCase=2,matchedPTRun=False,
        hardwareCaptureRun=False,reservoirAllocationChanged=False)
    t.d.write(t.OUT/'results.json',result)
    patch=''.join(''.join(difflib.unified_diff((t.OUT/'original'/f).read_text().splitlines(True),(t.ROOT/t.MODULE/f).read_text().splitlines(True),fromfile='before/'+f,tofile='after/'+f)) for f in t.FILES)
    (t.OUT/'integration.patch').write_text(patch,encoding='utf-8')
    lines=['','## LF execution experiments and retained optimizations (2026-10-14)','',
        'Implemented and screened separate Hybrid-prefix replay, deferred gather payload loading, cached point-view lookup, and identity-initialization bypass. Retained the latter initialization change and deferred gathering, after isolated and combined validation. No matched PT or new hardware-counter capture was run.','',
        'Native Cornell 1440x2560, four RIS trees, three rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid, repurposing and temporal off, primary emission separate, DI reused. Coverage, RNG, MIS, target functions and emission policy are unchanged.','',
        '### Final production comparison','',
        'Fresh processes in original/production/production/original order, using the archived pre-change DLL and byte-identical original shaders for the control (no experimental host hooks). Each process has 32 fenced profiler-off wall-time trials split around a separate 32-frame GPU timestamp segment. Table values average the two process medians for wall time, and the timestamp means for stages; they need not sum.','',
        '| Version | Frame ms | Shift GPU ms | Gather GPU ms | Initialization GPU ms |','|---|---:|---:|---:|---:|']
    for name,row in [('Baseline',old),('Retained production',new)]:lines.append(f"| {name} | {row['frameMs']:.3f} | {row['shiftMs']:.3f} | {row['gatherMs']:.3f} | {row['initMs']:.3f} |")
    lines+=['',f"Frame reduction: **{100*result['frameReduction']:.2f}%**. Process medians: baseline {old['processMedians']}, production {new['processMedians']}.",'',
        '| Version | RMSE | relRMSE | MAPE % | ms * mean(RMSE squared) | ms * mean(relRMSE squared) | ms * mean(MAPE squared) |','|---|---:|---:|---:|---:|---:|---:|']
    for name,row in [('Baseline',old),('Retained production',new)]:
        e=row['timeError'];lines.append(f"| {name} | {mean['RMSE']:.8f} | {mean['relRMSE']:.8f} | {100*mean['MAPE']:.5f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {e['MAPE']:.6f} |")
    lines+=['','Errors remain bitwise unchanged. Scoring uses every physical LF channel against the existing 16,384-SPP Point reference, epsilon=0.01*mean(reference); MAPE is a fraction in the time-error formula. Eight seeds are exact replay validation, not held-out quality tuning. No equal-time PT win is established.','',
        '### What the isolated experiments established','',
        '| Variant | Frame ms | Relevant GPU costs ms | Disposition |','|---|---:|---|---|']
    screen={k:timing(k,[0,1]) for k in ['baseline','split','late','cached','init']}
    for k,desc,decision in [('baseline','Reference','Reference'),('split','Common shift + prefix + replay connection','Rejected: slower and not bitwise'),('late','Gather','Retained with initialization'),('cached','Shift','Rejected: numerical output changes'),('init','Initialization','Retained')]:
        r=screen[k];cost=f"{r['shiftMs']:.3f} + {r['prefixMs']:.3f} + {r['finishMs']:.3f}" if k=='split' else f"{r['gatherMs'] if k=='late' else r['initMs'] if k=='init' else r['shiftMs']:.3f}"
        lines.append(f"| {k} | {r['frameMs']:.3f} | {desc}: {cost} | {decision} |")
    init=timing('init',[2,3]);combined=timing('combined',[0,1])
    lines+=['',f"The separate initialization/combined/combined/initialization block measured {init['frameMs']:.3f} versus {combined['frameMs']:.3f} ms. This supports the combined change beyond initialization alone. Small standalone frame gains should be interpreted alongside the saved per-process variation.",'',
        'Native histograms over eight seeds show 3.42-3.52% of active directed shifts have rcVertexLength>1, depending on round/direction. This counts replay eligibility; actual replay additionally requires a valid destination primary hit. The split shader reduced common-connection time, but its two additional passes, queue and scratch costs outweighed the saving. Its maximum image difference was 7.63e-6 and neighbour IDs matched; reservoir hashes did not. This rejects this particular split layout, not every possible replay schedule. No register/spill reduction or lower single-view register count is claimed.','',
        'The correct point-view cache is the EPI primary-guide buffer, not the general joint-guidance buffer (unused in this configuration). The corrected cached-view variant saved time but changed output: mean paired image-difference RMSE about 4.73e-6, worst absolute difference 0.0558 across eight native seeds, with identical neighbour IDs. The precise source of the numerical difference has not been localized, so it was not integrated. The initial wrong-buffer trial is explicitly excluded.','',
        '### Retained implementation and validation','',
        '- Gathering keeps the scalar selection sum and winning source/slot, then retrieves the final path payload once. Candidate order, RNG calls, operation order, invalid-weight handling, confidence and final normalization are preserved.','- Point full-sampling initialization reads its identity-shift input directly from the fresh reservoir, avoiding the full-reservoir scratch write/read and empty anchor-shift dispatches. The original channel conversion and merge still run.','- Both optimizations are restricted to interlaced Point, repurposing off, temporal off and transport validation off; gather additionally requires Direct/eligible Auto scheduling. Other configurations retain the general paths. No persistent cache was added and four-bank allocation is unchanged.','- Production images, full final-reservoir/emission hashes and sampled neighbour IDs match the old implementation for eight native Cornell seeds, plus two seeds each for small glass, three-neighbour EPI and original Gaussian PrunedRace with six neighbours. The experimental baseline also matches all eight archived production images.','- Release build succeeded. Source, deployed shaders, isolated runtime and DLL hashes were checked. Experimental host fields, replay buffers, environment switches and changes to LFShift.slang were removed from production. An initial integration launch with stale objects after restoring header timestamps was excluded; header dependencies were rebuilt before accepted validation.','',
        'Evidence: [final measurements and hashes](../../build/lf-execution-audit/20261014/results.json), [all timing arms](../../build/lf-execution-audit/20261014/timings.json), [per-seed errors](../../build/lf-execution-audit/20261014/errors.json), [replay histograms](../../build/lf-execution-audit/20261014/replay-histogram.json), [exact patch](../../build/lf-execution-audit/20261014/integration.patch). Reproduction: `tests/light_field/experiment_lf_replay_gather.py` and `finalize_lf_execution_audit.py`; frozen original, experimental and accepted sources are retained beside the artifacts. The experiment generator refuses to overwrite unrelated source changes.','']
    report='\n'.join(lines)
    doc=t.ROOT/'docs/light_field/FULL_SAMPLING_RESEARCH_STATUS.md'
    marker='\n## LF execution experiments and retained optimizations (2026-10-14)'
    doc.write_text(doc.read_text().split(marker)[0]+report,encoding='utf-8')
    m.update(status='complete',retained=['identity initialization','deferred gather payload'],sourceAndDeploymentHashes=hashes)
    t.d.write(t.OUT/'manifest.json',m)
    print(result)

if __name__=='__main__':main()
