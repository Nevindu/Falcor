"""Geometry-only diagnostic for quantization-bounded Profile refinement."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import explain_profile_lookup as e
import numpy as np

counts=[]; matches=0; oldmatches=0; rows=[]; periods=[]
for q,c in e.queries:
    n0=np.array([(q[0]-c)/3,q[1]])
    lo=np.maximum(np.ceil(n0-[max(4,2*e.P/3),8]).astype(int),0)
    hi=np.minimum(np.floor(n0+[max(4,2*e.P/3),8]).astype(int),[1439,2559])
    xy=np.array([(x,y) for y in range(lo[1],hi[1]+1) for x in range(lo[0],hi[0]+1)])
    full=e.score(q,xy,c,True); oracle=tuple(xy[np.argmin(full)])
    phase=q[0]+e.B*q[1]-e.O
    m0=int(np.round(phase/e.P-np.clip(q[2]/e.N+.5,0,1)))
    seeds=set()
    for m in range(m0-1,m0+2):
        n=n0+e.K*(q[2]-(e.N/e.P*phase-e.N*(m+.5)))
        ph=3*n[0]+c+e.B*n[1]-e.O
        n+=e.g*(np.clip(ph,m*e.P,(m+1)*e.P)-ph)
        n=np.clip(n,lo,hi); base=np.floor(e.inverse@n).astype(int)
        for d in [(0,0),(1,0),(0,1),(1,1)]:
            p=e.U@(base+d)
            if np.all(p>=lo) and np.all(p<=hi): seeds.add(tuple(p))
    seeds=np.array(sorted(seeds,key=lambda p:(p[1],p[0])))
    scores=e.score(q,seeds,c,True); idx=int(np.argmin(scores))
    winner=tuple(seeds[idx]); best=float(scores[idx]); checks=len(seeds); nr=0; nm=0
    oldmatches+=winner==oracle
    a=e.N/e.P; b=a*e.B
    # Conservative roundoff allowance for the native phase arithmetic.
    phase_error=8*np.finfo(np.float32).eps*(3*1440+abs(e.B)*2560+abs(e.O)+e.P)
    quant=.5+a*phase_error+2*np.finfo(np.float32).eps*e.N
    slope=np.array([a,b,0])
    cx=(a-e.L[2,0]/e.L[0,0])/e.L[2,2]
    cy=(b-e.L[2,1]/e.L[1,1])/e.L[2,2]
    maxdelta=np.maximum(abs(np.array([3*lo[0]+c,lo[1]])-q[:2]),abs(np.array([3*hi[0]+c,hi[1]])-q[:2]))
    angular_error=quant/e.L[2,2]+np.dot(np.abs([cx,cy]),maxdelta)
    pmin=3*lo[0]+c+min(e.B*lo[1],e.B*hi[1])-e.O
    pmax=3*hi[0]+c+max(e.B*lo[1],e.B*hi[1])-e.O
    mlo=int(np.floor((pmin-phase_error)/e.P)); mhi=int(np.floor((pmax+phase_error)/e.P))
    for m in sorted(range(mlo,mhi+1),key=lambda m:abs(m-m0)):
        residual=(a*phase-e.N*(m+.5)-q[2])/e.L[2,2]
        angular_min=max(0,abs(residual)-angular_error)**2
        budget=best+max(.001,2e-5*best)-angular_min
        if budget<0: continue
        nm+=1
        radius_y=np.sqrt(budget)*e.L[1,1]
        ylo=max(lo[1],int(np.ceil(q[1]-radius_y-.001)))
        yhi=min(hi[1],int(np.floor(q[1]+radius_y+.001)))
        for y in range(ylo,yhi+1):
            remain=best+max(.001,2e-5*best)-angular_min-((y-q[1])/e.L[1,1])**2
            if remain<0: continue
            nr+=1
            radius_x=np.sqrt(remain)*e.L[0,0]
            xlo=max(lo[0],int(np.ceil((q[0]-radius_x-c)/3-.001)),int(np.ceil((m*e.P+e.O-e.B*y-c-phase_error)/3-.001)))
            xhi=min(hi[0],int(np.floor((q[0]+radius_x-c)/3+.001)),int(np.floor(((m+1)*e.P+e.O-e.B*y-c+phase_error)/3+.001)))
            if xlo>xhi: continue
            points=np.array([(x,y) for x in range(xlo,xhi+1)])
            s=e.score(q,points,c,True); checks+=len(s)
            k=int(np.argmin(s)); v=float(s[k]); p=tuple(points[k])
            if v<best or (v==best and (p[1],p[0])<(winner[1],winner[0])): best=v; winner=p
    matches+=winner==oracle
    counts.append(checks); rows.append(nr); periods.append(nm)
print('agreements seed/refined:',oldmatches,matches,'/',len(e.queries))
for name,v in [('score checks',counts),('rows',rows),('periods',periods)]:
    print(name,'mean/p95/max',np.mean(v),np.percentile(v,95),max(v))
