"""CPU diagnostic of the metric approximation, not a renderer or benchmark."""
import numpy as np

f = np.float32
P, B, O, N = float(f(18.449)), 3*float(f(.150359)), float(f(5.4876)), 66
L = np.array([[.288675134595,0,0],[0,.288675134595,0],[1.03271499178,.465833980345,.288675134595]],dtype=np.float32).astype(float)
T = np.linalg.inv(L)
A = np.array([[3,0],[0,1],[3*N/P,N/P*B]])
H = A.T@T.T@T@A
K = np.linalg.solve(H,A.T@T.T@T@np.array([0,0,1]))
g = np.linalg.solve(H,np.array([3,B])); g /= np.dot([3,B],g)
U = np.eye(2,dtype=int)
for _ in range(64):
    if U[:,1]@H@U[:,1] < U[:,0]@H@U[:,0]: U = U[:,::-1].copy()
    mu = (U[:,0]@H@U[:,1])/(U[:,0]@H@U[:,0])
    if abs(mu) <= .5: break
    U[:,1] -= int(np.round(mu))*U[:,0]
inverse = np.linalg.inv(U)

def view(xy,c,discrete):
    # Preserve the production phase's explicit float32 rounding stages.
    x = 3*xy[:,0]+c
    tilted = f((3*xy[:,1]).astype(float)*float(f(.150359)))
    raw = f(f(f(x.astype(float)+tilted)-f(O)).astype(float)/P)
    phase = f(raw-np.floor(raw))
    scaled = f(N*phase.astype(float))
    return np.floor(scaled)-32.5 if discrete else scaled-33

def score(q,xy,c,discrete):
    delta = np.column_stack((3*xy[:,0]+c,xy[:,1],view(xy,c,discrete)))-q
    return np.sum((delta@T.T)**2,axis=1)

rng = np.random.RandomState(1977)
queries = []
for i in range(2048):
    u = f(rng.randint(0,2**32,size=3,dtype=np.uint32).astype(float)/2**32)
    x,y,v = f(u[0]*f(4319)),f(u[1]*f(2559)),f((u[2]-f(.5))*f(65))
    if i%4 == 0: x = f(.01 if i%8 == 0 else 4318.99)
    if i%4 == 1: y = f(.01 if i%8 == 1 else 2558.99)
    if i%4 == 2:
        phi = f(f(i%67)/f(66)); period = np.floor(f(f(f(x+f(f(3)*f(.150359)*y))-f(O))/f(P)))
        x = f(f(f(P)*f(period+phi))-f(f(3)*f(.150359)*y)+f(O))
        x = np.nextafter(x,f(0 if i%8 == 2 else 10000))
    queries.append((np.array([x,y,v],float),i%3))

counts = [0,0]; sample = None; mismatches = [0,0,0,0]
for i,(q,c) in enumerate(queries):
    n0 = np.array([(q[0]-c)/3,q[1]])
    lo = np.maximum(np.ceil(n0-[max(4,2*P/3),8]).astype(int),0)
    hi = np.minimum(np.floor(n0+[max(4,2*P/3),8]).astype(int),[1439,2559])
    xy = np.array([(x,y) for y in range(lo[1],hi[1]+1) for x in range(lo[0],hi[0]+1)])
    phase = q[0]+B*q[1]-O
    m0 = int(np.round(phase/P-np.clip(q[2]/N+.5,0,1)))
    candidates = set()
    for m in range(m0-1,m0+2):
        n = n0+K*(q[2]-(N/P*phase-N*(m+.5)))
        ph = 3*n[0]+c+B*n[1]-O
        n += g*(np.clip(ph,m*P,(m+1)*P)-ph)
        n = np.clip(n,lo,hi)
        base = np.floor(inverse@n).astype(int)
        for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
            point = U@(base+[dx,dy])
            if np.all(point>=lo) and np.all(point<=hi): candidates.add(tuple(point))
    candidates = np.array(sorted(candidates,key=lambda p:(p[1],p[0])))
    for d in [False,True]:
        full_score = score(q,xy,c,d); candidate_score = score(q,candidates,c,d)
        best = xy[np.argmin(full_score)]; short = candidates[np.argmin(candidate_score)]
        match = np.array_equal(best,short)
        counts[int(d)] += int(match)
        if d and not match:
            mismatches[i%4] += 1
            if sample is None and i%4 == 3:
                sample = dict(query=q.tolist(),channel=c,shortlist=short.tolist(),exhaustive=best.tolist(),
                    shortlist_score=float(np.min(candidate_score)),exhaustive_score=float(np.min(full_score)),
                    shortlist_view=float(view(short[None,:],c,True)[0]),exhaustive_view=float(view(best[None,:],c,True)[0]),
                    candidates=candidates.tolist())
print('H=',H.tolist(),'basis=',U.tolist(),'K=',K.tolist())
print('CPU diagnostic agreement continuous/discrete:',counts,'/',len(queries))
print('Discrete mismatches by x-edge/y-edge/phase/interior:',mismatches)
print('Interior example:',sample)
