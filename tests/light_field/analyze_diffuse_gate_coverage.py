"""Read-only analysis of the six-arm diffuse gate/coverage diagnostic captures.

Never launches a renderer or changes its sources. Writes JSON/Markdown summaries.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'build/lf-diffuse-gate-coverage/20261028-t1-r3-k6'
ARMS = [f'{method}-{gate}' for method in ('cells', 'epi', 'disk') for gate in ('off', 'on')]
INVALID = np.uint32(0xffffffff)


def read(path):
    return json.loads(Path(path).read_text())


def stats(values):
    a = np.asarray(values, dtype='f8')
    a = a[np.isfinite(a)]
    if not a.size:
        return dict(count=0, mean=None, median=None, p95=None, p99=None, maximum=None)
    return dict(count=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), p99=float(np.quantile(a, .99)), maximum=float(a.max()))


def fraction(mask, denominator):
    n = int(np.sum(denominator))
    return float(np.sum(mask & denominator) / n) if n else None


def calibrated_view(ids, profile, stripes=4320):
    """Same rounded FP32/f64 calibration sequence as diagnose_lf_baseline_ablation.view."""
    ids = np.asarray(ids, dtype=np.uint64)
    s = (ids % stripes).astype('f4'); y = (ids // stripes).astype('f4')
    opt = profile['optics']
    tilt = (3*y.astype('f8')*np.float32(opt['tanTilt'])).astype('f4')
    total = (s.astype('f8')+tilt.astype('f8')).astype('f4')
    numerator = (total.astype('f8')-float(np.float32(opt['offset']))).astype('f4')
    raw = (numerator.astype('f8')/float(np.float32(opt['lineCount']))).astype('f4')
    phase = (raw-np.floor(raw)).astype('f4')
    scaled = (float(opt['viewCount'])*phase.astype('f8')).astype('f4')
    v = (scaled.astype('f8')-opt['viewCount']/2).astype('f4')
    return -v if opt['reverseViews'] else v


def distinct_count(selected):
    s = np.sort(selected, axis=-1)
    first = np.concatenate([np.ones_like(s[..., :1], dtype=bool), s[..., 1:] != s[..., :-1]], axis=-1)
    return np.sum(first & (s != INVALID), axis=-1)


def shared_distinct(a, b):
    ordered = np.sort(a, axis=-1)
    first = np.concatenate([np.ones_like(ordered[..., :1], dtype=bool), ordered[..., 1:] != ordered[..., :-1]], axis=-1)
    present = np.any(ordered[..., :, None] == b[..., None, :], axis=-1)
    return np.sum(first & present & (ordered != INVALID), axis=-1)


def geometry_gate(selected, target, source, camera):
    valid = selected != INVALID
    target_hit = np.sum(target[:, 3:]**2, axis=-1) > 0
    source_hit = np.sum(source[..., 3:]**2, axis=-1) > 0
    both = valid & target_hit[None, :, None] & source_hit
    td = np.linalg.norm(target[:, :3]-camera, axis=-1)
    sd = np.linalg.norm(source[..., :3]-camera, axis=-1)
    dot = np.sum(target[None, :, None, 3:]*source[..., 3:], axis=-1)
    difference = abs(sd-td[None, :, None])
    limit = .1*td[None, :, None]
    normal_ok = dot >= .5
    depth_ok = difference < limit
    accepted = both & normal_ok & depth_ok
    # CPU norm/reduction may not share GPU FMA contraction. Tolerances flag
    # genuinely threshold-adjacent cases only; they never silently relabel IDs.
    eps = np.finfo(np.float32).eps
    normal_near = abs(dot-.5) <= 32*eps*np.maximum(1., abs(dot))
    depth_near = abs(difference-limit) <= 32*eps*np.maximum(1., np.maximum(sd, td[None, :, None]))
    boundary = both & ((normal_near & depth_ok) | (depth_near & normal_ok) | (normal_near & depth_near))
    return dict(valid=valid, targetHit=target_hit, sourceHit=source_hit, both=both, dot=dot,
                normalOK=normal_ok, depthOK=depth_ok, accepted=accepted, boundary=boundary)


def load(out, arm, profile, camera):
    folder = out/'diagnostics'/arm
    rows = read(folder/'samples.json')
    assert len(rows) == 1, (arm, 'Expected one paired diagnostic seed')
    row = rows[0]; meta = row['neighbors']
    ids = np.arange(meta['sampleCount'], dtype='u4')*meta['sampleStride']
    assert meta['rounds'] == 3 and meta['slots'] == 6, (arm, meta)
    p = folder/Path(meta['path']).name
    selected = np.fromfile(p, '<u4').reshape(3, len(ids), 6)
    target = np.fromfile(str(p)+'.compat-target.f32', '<f4').reshape(len(ids), 6)
    source = np.fromfile(str(p)+'.compat-source.f32', '<f4').reshape(3, len(ids), 6, 6)
    assert np.isfinite(target).all() and np.isfinite(source).all()
    cfg = read(out/'configs.json')['69p696mm/'+arm]
    width, height = cfg['dimensions']; stripes = 3*width
    valid = selected != INVALID
    safe = np.where(valid, selected, 0).astype('u4')
    tv = calibrated_view(ids, profile, stripes)
    sv = calibrated_view(safe, profile, stripes)
    dv = sv.astype('f8')-tv[None, :, None].astype('f8')
    dx = (safe % stripes).astype('f8')/3-(ids % stripes)[None, :, None].astype('f8')/3
    dy = (safe // stripes).astype('f8')-(ids // stripes)[None, :, None].astype('f8')
    guide_file = Path(str(p)+'.epi-guide.f32')
    if guide_file.exists():
        guide = np.fromfile(guide_file, '<f4').reshape(len(ids), 4)
        assert np.array_equal(guide[:, 2].view('u4'), tv.view('u4')), (arm, 'CPU calibrated views differ from exact guide')
        shear = guide[:, 3].astype('f8')
        shear_source = 'Exact saved GPU primary-hit EPI guide'
    else:
        origin = np.array(camera['position'], dtype='f8')
        direction = np.array(camera['target'], dtype='f8')-origin
        direction /= np.linalg.norm(direction)
        depth = (target[:, :3].astype('f8')-origin) @ direction
        hit = np.sum(target[:, 3:]**2, axis=-1)>0
        inverse = np.where(hit, 1/np.maximum(depth, 1e-12), 0)
        focal_pixels = height*camera['focalLength']/camera['frameHeight']
        shear = focal_pixels*profile['camera']['viewSpacing']*(1/profile['camera']['convergenceDistance']-inverse)
        shear_source = 'CPU geometric fallback from primary position; only used because no GPU guide was exported'
    gate = geometry_gate(selected, target, source, np.asarray(camera['position'], dtype='f4'))
    distance = np.linalg.norm(source[..., :3].astype('f8')-target[None, :, None, :3].astype('f8'), axis=-1)
    residual = dx-shear[None, :, None]*dv
    return dict(arm=arm, seed=row['seed'], ids=ids, selected=selected, target=target, source=source,
                gate=gate, dx=dx, dy=dy, dv=dv, residual=residual, distance=distance,
                shear=shear, shearSource=shear_source, hasGPUguide=guide_file.exists(),
                statistics=row.get('statistics', {}))


def summarize(cap):
    g=cap['gate']; hit=g['targetHit']; selected=cap['selected']; rounds=[]
    for ri in range(3):
        vv=g['valid'][ri];hh=g['both'][ri]; vt=vv & hit[:, None]
        accepted=g['accepted'][ri]
        groups={}
        for name,mask in [('allSelected', vv), ('bothSurfaceHits', hh), ('wouldPassGate', accepted)]:
            groups[name]={key:stats(abs(cap[value][ri][mask])) for key,value in
                          [('absDxPixels','dx'),('absDyPixels','dy'),('absViewDelta','dv'),('absEPIResidualPixels','residual')]}
            groups[name]['panelRadiusPixels']=stats(np.hypot(cap['dx'][ri],cap['dy'][ri])[mask])
            groups[name]['worldDistanceMm']=stats(1000*cap['distance'][ri][mask & hh])
        distinct=distinct_count(selected[ri]); fill=vv.sum(-1)
        rounds.append(dict(round=ri+1, filledPerTarget=stats(fill),filledPerSurfaceTarget=stats(fill[hit]),
            distinctPerTarget=stats(distinct), duplicateSlots=int(np.sum(fill-distinct)),
            wouldRetainPerSurfaceTarget=stats(accepted.sum(-1)[hit]),
            gateRejectFractionOfSurfaceTargetSlots=fraction(~accepted,vt),
            sourceMissFractionOfSurfaceTargetSlots=fraction(~g['sourceHit'][ri],vt),
            normalMismatchFractionAmongBothHits=fraction(~g['normalOK'][ri],hh),
            depthMismatchFractionAmongBothHits=fraction(~g['depthOK'][ri],hh),
            eitherGeometryMismatchFractionAmongBothHits=fraction(~accepted,hh),
            normalAndDepthMismatchFractionAmongBothHits=fraction(~g['normalOK'][ri] & ~g['depthOK'][ri],hh),
            sameRowFraction=fraction(cap['dy'][ri]==0,vv),
            sameChannelFraction=fraction(selected[ri]%3 == cap['ids'][:,None]%3,vv),
            worldDistanceMm=stats(1000*cap['distance'][ri][hh]),
            normalDot=stats(g['dot'][ri][hh]), coverage=groups))
    repeat={}
    for earlier,later in [(0,1),(0,2),(1,2)]:
        common=shared_distinct(selected[later],selected[earlier])
        repeated=np.any(selected[later][...,None] == selected[earlier][:,None,:],axis=-1) & g['valid'][later]
        repeat[f'{earlier+1}_to_{later+1}']=dict(sharedDistinctIDsPerTarget=stats(common),
            sharedDistinctIDsPerSurfaceTarget=stats(common[hit]),
            repeatedSelectedSlotFraction=fraction(repeated,g['valid'][later]),
            repeatedSelectedSlotFractionForSurfaceTargets=fraction(repeated,g['valid'][later] & hit[:,None]))
    all_ids=selected.transpose(1,0,2).reshape(len(hit),-1)
    counters={k:v for k,v in cap['statistics'].items() if k in (
        'neighborProposalSlots','neighborAcceptedSlots','neighborGeometryRejected','neighborOutOfBounds',
        'reuseForwardShifts','reuseReverseShifts','reuseForwardPositive','reuseReversePositive','reuseSuccessMeasured')}
    return dict(seed=cap['seed'],targets=len(hit),targetHitFraction=float(hit.mean()),shearSource=cap['shearSource'],
                fallbackShearValidation=cap.get('fallbackShearValidation'),
                shearPixelsPerView=stats(cap['shear'][hit]),rounds=rounds,roundRepeats=repeat,
                uniqueIDsAcrossThreeRoundsPerTarget=stats(distinct_count(all_ids)),
                uniqueIDsAcrossThreeRoundsPerSurfaceTarget=stats(distinct_count(all_ids)[hit]),globalCounters=counters)


def main(out):
    profile=read(out/'calibration.json');manifest=read(out/'manifest.json');camera=manifest['camera']
    caps={a:load(out,a,profile,camera) for a in ARMS}
    first=caps[ARMS[0]]
    for a,c in caps.items():
        assert c['seed']==first['seed'] and np.array_equal(c['ids'],first['ids']), a
        assert np.array_equal(c['target'].view('u4'),first['target'].view('u4')), (a,'Target geometry changed')
    exact_guides=[c for c in caps.values() if c['hasGPUguide']]
    assert exact_guides, 'At least one EPI/EPIDirect GPU guide is required for exact cross-selector residuals'
    shared=exact_guides[0]
    for c in exact_guides[1:]:
        assert np.array_equal(c['shear'].view('u8'),shared['shear'].view('u8')), (c['arm'],'GPU guide shear changed')
    for c in caps.values():
        if not c['hasGPUguide']:
            # Point-mode primary target geometry and the target-ID grid were
            # checked bitwise above. Borrow the exact GPU disparity to keep
            # cross-selector EPI-residual statistics on one numerical model.
            c['fallbackShearValidation']=dict(
                usedForReportedResidual=False,
                differenceFromSharedGPU=stats(abs(c['shear']-shared['shear'])))
            c['shear']=shared['shear'].copy()
            c['residual']=c['dx']-c['shear'][None,:,None]*c['dv']
            c['shearSource']='Exact saved GPU primary-hit guide shared from '+shared['arm']+' after bitwise target-geometry and ID-grid verification'
    checks={}
    for method in ('cells','epi','disk'):
        off=caps[method+'-off'];on=caps[method+'-on'];valid=on['selected']!=INVALID
        assert np.all(~valid | (on['selected']==off['selected'])),(method,'Gate added/reordered/refilled IDs')
        assert np.array_equal(on['source'][valid].view('u4'),off['source'][valid].view('u4')),(method,'Source geometry changed')
        expected=np.where(off['gate']['accepted'],off['selected'],INVALID)
        mismatch=expected!=on['selected']
        away=mismatch & ~off['gate']['boundary']
        assert not away.any(),(method,'Gate mismatch away from floating-point thresholds',int(away.sum()))
        locations=np.argwhere(mismatch)
        checks[method]=dict(exactRejectionOnlyIDs=not bool(mismatch.any()),noAddedReorderedRefilledIDs=True,
            totalSlots=int(expected.size),mismatchingSlots=int(mismatch.sum()),mismatchesAwayFromBoundary=int(away.sum()),
            thresholdAdjacentSlots=int(off['gate']['boundary'].sum()),
            mismatchExamples=[dict(round=int(r+1),targetID=int(off['ids'][i]),slot=int(s),
                expected=int(expected[r,i,s]),actual=int(on['selected'][r,i,s])) for r,i,s in locations[:8]])
    overlap={}
    for gate in ('off','on'):
        for a,z in [('cells','epi'),('cells','disk'),('epi','disk')]:
            aa=caps[a+'-'+gate]['selected'];zz=caps[z+'-'+gate]['selected']
            overlap[a+'_vs_'+z+'_'+gate]=[dict(round=i+1,commonDistinctIDs=stats(shared_distinct(aa[i],zz[i]))) for i in range(3)]
    result=dict(arms={a:summarize(c) for a,c in caps.items()},gateValidation=checks,crossMethodOverlap=overlap,
        sharedTargetGeometryBitwise=True,pairedSeed=first['seed'],
        caveats=['One diagnostic seed and a deterministic spatial target subset; descriptive coverage statistics, not image-quality confidence intervals.',
                 'Both-surface-hit means both primary rays hit; normal/depth agreement does not prove the same primitive or visibility of a shifted path.',
                 'Global counters aggregate all three rounds. No temporal counter is interpreted as visibility; no extra visibility instrumentation is assumed.',
                 'Strict CPU gate uses FP32 operands. Potential GPU FMA/norm differences are flagged only within 32 float32 eps-scaled threshold bounds; any mismatch is reported, never silently accepted as exact.',
                 'EPI residual is horizontal panel pixels; view differences are continuous calibrated values without wrap. Row offset is panel pixels.',
                 'Methods without their own GPU guide share the exact saved EPI/EPIDirect shear after bitwise target-geometry/grid checks. CPU geometric fallback is retained only as a diagnostic difference, not used in reported residuals.',
                 'Coverage is reported on all selected IDs and separately on both-hit/gate-passing cohorts. Invalid IDs are masked before coordinate lookup.'])
    (out/'diagnostics-analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    lines=['# Diffuse Cornell: gate and neighbor coverage diagnostics','',
           f'Native 1440×2560, Continuous Point, baseline 69.696 mm; one tree, three rounds, six slots. Paired diagnostic seed {first["seed"]}; {len(first["ids"]):,} sampled targets. All arms have bitwise-identical sampled primary target geometry.','',
           '| Method | Round | Selected / surface target | Would pass gate / surface target | Gate reject % | Mean abs Δview | Mean abs Δrow px | Median / p95 world distance mm |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        for r in result['arms'][a]['rounds']:
            c=r['coverage']['bothSurfaceHits'];w=r['worldDistanceMm'];reject=r['gateRejectFractionOfSurfaceTargetSlots']
            lines.append(f"| {a} | {r['round']} | {r['filledPerSurfaceTarget']['mean']:.4f} | {r['wouldRetainPerSurfaceTarget']['mean']:.4f} | {100*reject:.3f} | {c['absViewDelta']['mean']:.4f} | {c['absDyPixels']['mean']:.4f} | {w['median']:.4f} / {w['p95']:.4f} |")
    lines+=['','Cross-round diversity below conditions on targets whose primary rays hit a surface. This avoids counting gate-rejected sky targets as a loss of surface-neighbor diversity.','',
            '| Method | Mean unique IDs across 3 rounds / surface target | Round 2 slots repeated from round 1 | Round 3 slots repeated from round 2 |',
            '|---|---:|---:|---:|']
    for a in ARMS:
        arm=result['arms'][a];rep=arm['roundRepeats']
        lines.append(f"| {a} | {arm['uniqueIDsAcrossThreeRoundsPerSurfaceTarget']['mean']:.4f} | {100*rep['1_to_2']['repeatedSelectedSlotFractionForSurfaceTargets']:.3f}% | {100*rep['2_to_3']['repeatedSelectedSlotFractionForSurfaceTargets']:.3f}% |")
    lines+=['','The gate is identical in all methods: both primary hits exist, shading-normal dot ≥0.5, and central-camera radial-depth difference <10% of target depth. No refill. CPU gate validation:']
    for method,c in checks.items():
        lines.append(f"- {method}: exact per-slot rejection oracle = {c['exactRejectionOnlyIDs']}; mismatches {c['mismatchingSlots']}/{c['totalSlots']}; mismatches away from FP thresholds {c['mismatchesAwayFromBoundary']}.")
    lines+=['','Full JSON includes per-round dx/dy/view/residual distributions, world-distance median/p95/p99, separate normal/depth mismatch rates, repeat/unique counts across three rounds, cross-method overlap, and unmodified diagnostic counters.','']+result['caveats']
    (out/'DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'gateValidation':checks,'output':str(out/'diagnostics-analysis.json')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    main(parser.parse_args().out)
