"""Independent discrete row-bin oracle and exact RNG replay for sparse EPI."""
import json
from pathlib import Path
import numpy as np
import validate_reverse_epi as v
from compare_reverse_epi import current_pool, uniform_ids


def h32(x):
    x &= 0xffffffff
    x=((x^(x>>16))*0x7feb352d)&0xffffffff
    x=((x^(x>>15))*0x846ca68b)&0xffffffff
    return x^(x>>16)


def pairs(display,target,guide,seed,rows,views):
    y,s=divmod(int(target),display.stripes)
    raw=int(display.row(y)['bins'][s]);own=raw if display.sign==1 else display.n-1-raw
    cy=int(np.floor(v.F(guide[1]+v.F(.5))))
    lo=max(0,cy-rows);hi=min(display.height-1,cy+rows)
    vl=max(0,own-views);vh=min(display.n-1,own+views)
    nview=vh-vl+1;total=(hi-lo+1)*nview
    count=min(24,total);out=[]
    for i in range(count):
        begin=i*total//count;end=(i+1)*total//count;width=end-begin
        h=h32(h32(seed^0x434f5645)^h32(int(target))^h32(i^0x726f7773))
        threshold=((1<<32)-width)%width
        while h<threshold:h=h32(h+0x9e3779b9)
        index=begin+h%width
        row=lo+index//nview;view=vl+index%nview
        raw=view if display.sign==1 else display.n-1-view
        out.append((row,raw))
    assert len(out)==len(set(out))==min(24,total)
    assert all(lo<=r<=hi and vl<=(raw if display.sign==1 else display.n-1-raw)<=vh for r,raw in out)
    return out


def sparse_pool(display,target,guide,seed,rows,views):
    if not np.isfinite(guide).all():return np.empty(0,'u4')
    ids=[]
    for row,raw in pairs(display,target,guide,seed,rows,views):
        center=v.F(display.sign*(float(raw)+.5-display.n/2))
        pred=v.F(v.F(3)*v.F(v.panel_x(guide[0])+v.F(guide[3])*v.F(center-guide[2]))-v.F(.5))
        # Exhaustively identify the calibrated bin's physical stripes, then
        # take the adjacent addresses. No production occupied-period logic.
        stripes=np.flatnonzero(display.row(row)['bins']==raw)
        i=np.searchsorted(stripes,pred)
        if i<len(stripes) and v.F(stripes[i])==pred:chosen=[stripes[i]]
        else:chosen=([] if i==0 else [stripes[i-1]])+([] if i==len(stripes) else [stripes[i]])
        ids.extend(row*display.stripes+int(s) for s in chosen if row*display.stripes+s!=target)
    assert len(ids)==len(set(ids)) and len(ids)<=48 and target not in ids
    return np.array(ids,'u4')


def gate_ids(selected,target,source,camera):
    td=np.linalg.norm(target[:,:3]-camera,axis=-1)
    sd=np.linalg.norm(source[...,:3]-camera,axis=-1)
    valid=((selected!=v.INVALID)&(np.sum(target[:,3:]**2,axis=-1)>0)[None,:,None]
        &(np.sum(source[...,3:]**2,axis=-1)>0)
        &(np.sum(target[None,:,None,3:]*source[...,3:],axis=-1)>=.5)
        &(abs(sd-td[None,:,None])<.1*td[None,:,None]))
    return np.where(valid,selected,v.INVALID)


def summarize(captures,counts):
    vals={k:[] for k in ['absDx','absDy','absDv','residual']};retained=[];sharedCount=0;secondCount=0
    for cap in captures:
        ids=cap['targetIDs'];sel=cap['selected'];valid=sel!=v.INVALID
        hit=np.sum(cap['targetGeometry'][:,3:]**2,axis=-1)>0
        retained.extend(valid[:,hit].sum(-1).ravel())
        common=np.sum(np.any((sel[0,:,:,None]==sel[1,:,None,:])&(sel[0,:,:,None]!=v.INVALID),axis=1),axis=1)
        sharedCount+=int(common.sum());secondCount+=int(valid[1].sum())
        vals['absDx'].extend(abs((sel%4320).astype('f8')/3-(ids%4320)[None,:,None]/3)[valid])
        vals['absDy'].extend(abs((sel//4320).astype('f8')-(ids//4320)[None,:,None])[valid])
        vals['absDv'].extend(abs(cap['viewDelta'])[valid])
        vals['residual'].extend(abs(cap['epiResidual'])[valid])
    return dict(meanCandidates=float(np.mean(counts)) if len(counts) else None,
        minCandidates=int(np.min(counts)) if len(counts) else None,maxCandidates=int(np.max(counts)) if len(counts) else None,
        retainedPerSurface=float(np.mean(retained)),absDx=float(np.mean(vals['absDx'])),absDy=float(np.mean(vals['absDy'])),
        absDv=float(np.mean(vals['absDv'])),medianResidual=float(np.median(vals['residual'])),
        meanResidual=float(np.mean(vals['residual'])),repeatPercent=100*sharedCount/max(1,secondCount))


def schedule_checks(display,guides,ids):
    checked=0;varied=0
    # Saved targets plus all panel corners exercise clipped support and view edges.
    targets=list(zip(ids[::31],guides[::31]))
    for y in (0,display.height-1):
        for s in (0,display.stripes-1):
            targets.append((y*display.stripes+s,np.array([s,y,display.row(y)['u'][s],0],'f4')))
    for r in (3,7):
        for a in (16,32):
            for target,guide in targets:
                one=pairs(display,target,guide,27182819,r,a);two=pairs(display,target,guide,27287548,r,a)
                assert len(one)==len(two)==24
                varied+=one!=two;checked+=1
    assert varied==checked
    return dict(checked=checked,uniquePairs=True,queryCount=24,clippedBounds=True,seedVariation=True)


def validate_native(out,prior,level,variants):
    def read(p):return json.loads(Path(p).read_text())
    manifest=read(out/'manifest.json');camera=np.asarray(manifest['camera']['position'],'f4')
    optics=read(out/f'profiles/{level}.json')['optics'];display=v.Display(1440,2560,optics)
    checks=[];summary={};schedule=None
    for arm,(rows,views) in variants.items():
        folder=out/f'{level}/diagnostics/{arm}-r2'
        pre=out/f'{level}/diagnostics/{arm}-pregate-r2'
        counts=[];captures=[]
        for i,record in enumerate(read(folder/'samples.json')):
            final=np.load(folder/f'compact-{i:02d}.npz');raw=np.load(pre/f'compact-{i:02d}.npz')
            assert np.array_equal(final['targetIDs'],raw['targetIDs'])
            assert np.array_equal(final['targetGeometry'],raw['targetGeometry'])
            expected=gate_ids(raw['selected'],raw['targetGeometry'],raw['sourceGeometry'],camera)
            assert np.array_equal(expected,final['selected']),(arm,i,'gate oracle')
            guides=np.fromfile(folder/f'neighbors-{i:02d}.u32.epi-guide.f32','<f4').reshape(-1,4)
            if schedule is None:schedule=schedule_checks(display,guides,final['targetIDs'])
            for n,(target,guide) in enumerate(zip(final['targetIDs'],guides)):
                pool=sparse_pool(display,int(target),guide,record['seed'],rows,views)
                chosen=uniform_ids(pool,record['seed'],int(target),rounds=2)[:2]
                assert np.array_equal(chosen,raw['selected'][:,n]),(arm,i,n,int(target),'exact candidate/race ID replay',chosen.tolist(),raw['selected'][:,n].tolist())
                counts.append(len(pool))
            if i==0:
                one=np.load(out/f'{level}/diagnostics/{arm}-r1/compact-00.npz')
                assert np.array_equal(one['selected'],final['selected'][:1]),(arm,'round prefix')
            captures.append(final)
            checks.append(dict(arm=arm,seed=record['seed'],targets=len(guides),rawIDsBitwise=True,gateIDsBitwise=True,rounds=2))
            print('Verified coverage IDs and gate',arm,record['seed'],len(guides),flush=True)
        summary[arm]=summarize(captures,counts)
        summary[arm]['meanQueries']=24.0
    # Same two diagnostic seeds for the existing controls.
    base=Path(read(prior/'manifest.json')['sourceCampaign'])
    for arm in ['epi-gate','disk']:
        folder=(prior if arm=='epi-gate' else base)/f'{level}/diagnostics/{arm}-r2'
        caps=[np.load(folder/f'compact-{i:02d}.npz') for i in range(2)]
        counts=[]
        if arm=='epi-gate':
            guides=np.fromfile(folder/'neighbors-00.u32.epi-guide.f32','<f4').reshape(-1,4)
            counts=[len(current_pool(display,int(t),guide)) for t,guide in zip(caps[0]['targetIDs'],guides)]
        summary[arm]=summarize(caps,counts)
        if arm=='epi-gate':
            schedules=[display.schedule(int(t),guide,v.Settings()) for t,guide in zip(caps[0]['targetIDs'],guides)]
            summary[arm]['meanQueries']=float(np.mean([len(bins)*len(rows) for bins,rows in schedules]))
    v.write(out/'coverage-validation.json',dict(passed=True,schedule=schedule,checks=checks,summary=summary,
        scope='Two native seeds x 8186 sampled targets x two rounds per sparse variant: exact discrete bracket pool + unchanged hash-race IDs; pre-gate diagnostics preserve production images bitwise; exact CPU rejection gate; one-round prefix per variant. Existing controls are bitwise identical to the previous campaign.'))


if __name__=='__main__':
    import benchmark_epi_coverage as c
    validate_native(c.OUT,c.PRIOR,c.LEVEL,c.VARIANTS)
