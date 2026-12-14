"""Follow-up offline fixed-budget temporal inverse lookup/metric controls."""
import json
from pathlib import Path
import numpy as np
import validate_temporal_direct_lookup as base

OUT=base.ROOT/'output/temporal-direct-integration/offline'

class Display(base.Display):
    diagonal=False
    def metric(self,d,fused=False):
        if not self.diagonal:return super().metric(d,fused)
        z=np.asarray(d,'f4')/np.array([9.,3.,.5],'f4')
        return np.sum(z*z,axis=-1,dtype='f4')
    def inverse(self,q,c,rows=1):
        lo,hi=self.bounds(q,c);qq=q.astype('f8')
        y=np.clip(np.rint(q[:,1]).astype('i8')[:,None]+np.arange(-rows,rows+1),lo[:,None,1],hi[:,None,1])
        phi=np.clip(self.sign*qq[:,2]/self.N+.5,0,np.nextafter(1.,0.))
        ty=(3*y.astype('f8')*float(self.tilt)).astype('f4').astype('f8')
        m=np.rint((qq[:,None,0]+ty-float(self.O))/float(self.P)-phi[:,None])
        first=np.floor((3*lo[:,None,0]+c[:,None]+ty-float(self.O))/float(self.P))
        last=np.floor((3*hi[:,None,0]+c[:,None]+ty-float(self.O))/float(self.P))
        m=np.clip(m,first,last)[...,None]+np.arange(-1,2)
        ideal=float(self.P)*(m+phi[:,None,None])-ty[...,None]+float(self.O)
        xx=np.floor((ideal-c[:,None,None])/3).astype('i8')[...,None]+np.arange(2)
        xx=np.clip(xx,lo[:,None,None,None,0],hi[:,None,None,None,0])
        yy=np.broadcast_to(y[...,None,None],xx.shape)
        return self.choose(q,c,xx.reshape(len(q),-1),yy.reshape(len(q),-1))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=np.load(base.OUT/'lookup-records.npz');q=data['query'];c=data['channel']
    profile=base.read(base.SAVED/'calibration.json');cam=base.read(base.SAVED/'manifest.json')['camera']
    d=Display(profile);raw=np.load(base.SAVED/'records.npz');nt=33975
    tp=np.tile(np.stack([raw['target_'+k][0,0] for k in ['px','py','pz']],-1),(15,1))
    tn=np.tile(np.stack([raw['target_'+k][0,0] for k in ['nx','ny','nz']],-1),(15,1))
    old=dict(ids=data['exhaustive_ids'],distance=data['exhaustive_distance'])
    output={};save={}
    for name,diagonal,rows in [('inverse-profile18',False,1),('diagonal-exhaustive',True,None),('diagonal18',True,1),('diagonal30',True,2)]:
        d.diagonal=diagonal;parts=[]
        for a in range(0,len(q),512):
            parts.append(d.exhaustive(q[a:a+512],c[a:a+512]) if rows is None else d.inverse(q[a:a+512],c[a:a+512],rows))
        result={k:parts[0][k] if k=='theoreticalMax' else np.concatenate([p[k] for p in parts]) for k in parts[0]}
        target=result if rows is None else (output.get('diagonal-exhaustive-result',old) if diagonal else old)
        s=base.summarize(d,q,result,target)
        geo=base.proxy_geometry(d,cam,result['ids'][:nt],data['motion_meters'],tp,tn);hit=geo['targetHit']
        s['geometry']=dict(rejection=float((~geo['gate'][hit]).mean()),samePlane=float(geo['samePlane'][hit].mean()),distanceMM=base.stats(geo['distance'][hit]*1000))
        output[name]=s;save[name]=result['ids']
        if rows is None:output['diagonal-exhaustive-result']=result
        print(name,json.dumps(s),flush=True)
        assert s['lostAddressCount']==0,name
    output.pop('diagonal-exhaustive-result')
    base.write(OUT/'results.json',output);np.savez_compressed(OUT/'selected.npz',**save)
    # Replay packets: float3 query, uint channel. Exact GPU calibration/selection
    # validated independently; use all saved and stress queries.
    packets=np.empty((len(q),4),'u4');packets[:,:3]=q.view('u4');packets[:,3]=c
    with (OUT/'queries.bin').open('wb') as f:
        np.array([len(q),1440,2560,1],'<u4').tofile(f);packets.tofile(f)

if __name__=='__main__':main()
