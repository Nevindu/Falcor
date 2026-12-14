"""Offline all-channel SA30 versus exhaustive physical-stripe lookup.

Reads saved Cornell moving-camera and boundary queries; never renders.
"""
import argparse,json
from pathlib import Path
import numpy as np
from validate_temporal_direct_lookup import Display,INVALID

class AllChannels(Display):
    def bounds_all(self,q):
        e=np.array([np.float32(3)*np.float32(max(4.,self.extent)),8.],'f4')
        lo=np.maximum(np.ceil(q[:,:2]-e).astype('i8'),[0,0])
        hi=np.minimum(np.floor(q[:,:2]+e).astype('i8'),[self.stripes-1,self.height-1])
        return lo,hi
    def choose_all(self,q,k,y):
        k,y=np.broadcast_arrays(k,y);lo,hi=self.bounds_all(q)
        good=(k>=lo[:,None,0])&(k<=hi[:,None,0])&(y>=lo[:,None,1])&(y<=hi[:,None,1])
        ids=y*self.stripes+k
        center=np.stack([k,y,self.view(k,y)],-1).astype('f4')
        z=(center-q[:,None])/np.array([9.,3.,.5],'f4')
        scores=np.where(good,np.sum(z*z,axis=-1,dtype='f4'),np.inf)
        score=np.min(scores,axis=1)
        chosen=np.min(np.where(good&(scores==score[:,None]),ids,INVALID),axis=1)
        p=np.rint(q[:,:2]).astype('i8');cid=p[:,1]*self.stripes+p[:,0]
        cardinal=np.all(q==self.centers(cid),axis=1)&(p[:,0]>=0)&(p[:,0]<self.stripes)&(p[:,1]>=0)&(p[:,1]<self.height)
        return dict(ids=np.where(cardinal,cid,chosen),score=np.where(cardinal,0,score),checks=np.where(cardinal,1,good.sum(axis=1)))
    def arithmetic_all(self,q):
        lo,hi=self.bounds_all(q);qq=q.astype('f8')
        y=np.clip(np.rint(q[:,1]).astype('i8')[:,None]+np.arange(-2,3),lo[:,None,1],hi[:,None,1])
        phi=np.clip(self.sign*qq[:,2]/self.N+.5,0,np.nextafter(1.,0.))
        ty=(3*y.astype('f8')*float(self.tilt)).astype('f4').astype('f8')
        first=np.floor((lo[:,None,0]+ty-float(self.O))/float(self.P))
        last=np.floor((hi[:,None,0]+ty-float(self.O))/float(self.P))
        m=np.clip(np.rint((qq[:,None,0]+ty-float(self.O))/float(self.P)-phi[:,None]),first,last)[...,None]+np.arange(-1,2)
        ideal=float(self.P)*(m+phi[:,None,None])-ty[...,None]+float(self.O)
        k=np.floor(ideal).astype('i8')[...,None]+np.arange(2)
        k=np.clip(k,lo[:,None,None,None,0],hi[:,None,None,None,0])
        yy=np.broadcast_to(y[...,None,None],k.shape)
        return self.choose_all(q,k.reshape(len(q),-1),yy.reshape(len(q),-1))
    def exhaustive_all(self,q):
        lo,_=self.bounds_all(q);xx,yy=np.meshgrid(np.arange(76),np.arange(17))
        return self.choose_all(q,lo[:,None,0]+xx.ravel(),lo[:,None,1]+yy.ravel())

def run(out,root):
    from validate_temporal_lookup_metrics import Display as SameChannel
    data=np.load(root/'output/temporal-direct-lookup-validation/lookup-records.npz')
    profile=json.loads((root/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing/calibration.json').read_text())
    q=data['query'];c=data['channel'];d=AllChannels(profile)
    rng=np.random.default_rng(4187);ids=rng.integers(0,d.stripes*d.height,2048)
    q=np.concatenate([q,d.centers(ids)]);c=np.concatenate([c,ids%3])
    results={};packets={}
    for reverse in [True,False]:
        profile['optics']['reverseViews']=reverse;d=AllChannels(profile);s=SameChannel(profile);s.diagonal=True
        qq=q.copy()
        if not reverse:qq[:,2]*=-1
        rr={}
        for name,fn in [('same',lambda a,b:s.inverse(a,b,2)),('all',lambda a,b:d.arithmetic_all(a)),('exhaustive',lambda a,b:d.exhaustive_all(a))]:
            parts=[fn(qq[i:i+256],c[i:i+256]) for i in range(0,len(qq),256)]
            rr[name]={k:np.concatenate([p[k] for p in parts]) for k in ['ids','checks']}
            rr[name]['score']=np.concatenate([p.get('score',p.get('distance')) for p in parts])
        a,b,e=rr['all'],rr['same'],rr['exhaustive'];valid=a['ids']!=INVALID;before=b['ids']!=INVALID
        assert np.all(valid|~before),'All-channel lookup lost an address'
        assert a['checks'].max()<=30
        assert np.all(a['ids'][-2048:]==ids),'Cardinal lookup failed'
        metrics=dict(queries=len(qq),maxChecks=int(a['checks'].max()),lostAddresses=int(np.sum(before&~valid)),
            crossChannelFraction=float(np.mean(a['ids'][valid]%3!=c[valid])),
            changedIDFraction=float(np.mean(a['ids']!=b['ids'])),exhaustiveIDAgreement=float(np.mean(a['ids']==e['ids'])),
            sameExhaustiveIDAgreement=float(np.mean(b['ids']==e['ids'])),
            scoreBetterFraction=float(np.mean(a['score'][valid]<b['score'][valid])),scoreWorseFraction=float(np.mean(a['score'][valid]>b['score'][valid])),
            meanScoreSame=float(b['score'][before].mean()),meanScoreAll=float(a['score'][valid].mean()),meanScoreExhaustive=float(e['score'][valid].mean()),
            meanAbsoluteViewErrorSame=float(np.mean(abs(s.centers(b['ids'][before])[:,2]-qq[before,2]))),
            meanAbsoluteViewErrorAll=float(np.mean(abs(d.centers(a['ids'][valid])[:,2]-qq[valid,2]))))
        results[str(reverse)]=metrics
        tag='reversed' if reverse else 'forward';p=np.empty((len(qq),4),'u4');p[:,:3]=qq.view('u4');p[:,3]=c
        np.savez(out/f'offline-{tag}.npz',queries=p,**{f'{name}_{k}':v for name,z in rr.items() for k,v in z.items()})
        print(tag,json.dumps(metrics),flush=True)
    (out/'offline-results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert a.out.drive.upper()=='D:';run(a.out,Path(__file__).resolve().parents[3])
