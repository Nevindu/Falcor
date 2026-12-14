import argparse
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write
W=np.array([.2126,.7152,.0722]);H=np.array([.299,.587,.114])
def main(out):
    stage=max(out.glob('ancestry*/records.npz'));a=np.load(stage);ids=a['targets'];records=[]
    def color(prefix,r,i):return np.array([a[prefix+k][r,i] for k in ['R','G','B']]).T.astype('f8')
    for target in read(out/'plan.json')['topTargets']:
        i=np.searchsorted(ids,target);r=2;c=color('h_central',r,i);f=color('n_shifted',r,i);s=color('n_source',r,i)
        scales=a['n_jacobian'][r,i]*a['n_sourceWeight'][r,i]*a['n_correction'][r,i]*a['n_forwardMIS'][r,i]/7
        pieces=f*scales[:,None];own=c*a['h_centralWeight'][r,i]*a['h_centralMIS'][r,i]/7
        rec=dict(target=int(target),own=dict(rgb=own.tolist(),Y=float(own@W),weight=float(a['h_centralWeight'][r,i]),seed=int(a['h_centralSeed'][r,i]),flags=int(a['h_centralFlags'][r,i]),integrand=c.tolist(),MIS=float(a['h_centralMIS'][r,i])),neighbors=[])
        for k in range(6):
            flags=int(a['n_sourceFlags'][r,i,k]);rec['neighbors'].append(dict(slot=k,source=int(a['n_sourceID'][r,i,k]),seed=int(a['n_sourceSeed'][r,i,k]),rc=(flags>>8)&255,length=flags&255,NEE=bool(flags&(1<<16)),J=float(a['n_jacobian'][r,i,k]),weight=float(a['n_sourceWeight'][r,i,k]),sourceRGB=s[k].tolist(),shiftedRGB=f[k].tolist(),MIS=float(a['n_forwardMIS'][r,i,k]),reverseHat=float(a['n_reverseHat'][r,i,k]),Y=float(pieces[k]@W)))
        rec['rounds']=[]
        for rr in range(3):
            rec['rounds'].append({k:a['h_'+k][rr,i].item() for k in ['centralWeight','centralR','centralG','centralB','centralSeed','centralFlags','centralMIS','resultWeight','resultR','resultG','resultB','reserved']})
        records.append(rec)
    write(out/'top-contributions.json',records)
    checks=[]
    for r in range(3):
        c=color('h_central',r,slice(None));s=color('n_source',r,slice(None));f=color('n_shifted',r,slice(None));result=color('h_result',r,slice(None))
        # color() transposes dimensions; scalar target checks use direct stack.
        c=np.stack([a['h_central'+k][r] for k in 'RGB'],-1).astype('f8')
        s=np.stack([a['n_source'+k][r] for k in 'RGB'],-1).astype('f8');f=np.stack([a['n_shifted'+k][r] for k in 'RGB'],-1).astype('f8')
        result=np.stack([a['h_result'+k][r] for k in 'RGB'],-1).astype('f8')
        ch=c@H;sh=s@H;fh=f@H;j=a['n_jacobian'][r];rev=a['n_reverseHat'][r];valid=a['n_sourceID'][r]<4092**2
        den=sh+fh*j/6;mis=np.divide(sh,den,out=np.zeros_like(sh),where=den>0)
        denr=ch[:,None]/6+rev;rc=np.divide(ch[:,None]/6,denr,out=np.ones_like(rev,dtype='f8'),where=denr>0)
        cm=1+np.where(valid,rc,1).sum(1)
        total=(ch*a['h_centralWeight'][r]*cm+np.where(valid,fh*j*a['n_sourceWeight'][r]*mis,0).sum(1))/7
        rh=result@H;weight=np.divide(total,rh,out=np.zeros_like(total),where=rh>0)
        relative=np.abs(weight-a['h_resultWeight'][r])/np.maximum(np.abs(weight),1e-6)
        checks.append(dict(round=r,targets=len(ids),maxWeightRelativeError=float(relative.max()),maxCentralMISError=float(np.max(np.abs(cm-a['h_centralMIS'][r]))),maxForwardMISError=float(np.max(np.abs(mis[valid]-a['n_forwardMIS'][r][valid])))))
    write(out/'weight-checks.json',checks)
    for r in records[:3]:print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
