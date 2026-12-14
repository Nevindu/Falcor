"""Physical-subpixel error attribution using a bitwise-validated full GPU primary-material map."""
import numpy as np
import benchmark_coffee_ssa_rgb as c

b=c.b;OUT=c.ROOT.parent/'output/coffeemaker-ssa-investigation'
assert b.read(OUT/'transport/validation.json')['passed']
mat=np.load(OUT/'transport/primary-material-plus-one.npy')
mats=b.read(OUT/'transport/rich/material-audit.json')
z=np.load(OUT/'error-maps.npz');ref=z['reference'].astype('f8');den=ref+.01*ref.mean()
arrays={n:{k:z[n+'_'+k].astype('f8') for k in ('mse','variance','abs','mean')} for n in ('ssa','pt15','pt16')}
total=arrays['ssa']['mse'].sum();gap=(arrays['ssa']['mse']-arrays['pt15']['mse']).sum()
relative_gap=((arrays['ssa']['mse']-arrays['pt15']['mse'])/den**2).sum()
out={'note':'Exact first visible material for each physical subpixel, not all path vertices. MSE pools squared errors over eight seeds; RMSE below is sqrt(pooledMSE), distinct from mean per-seed RMSE. No luminance scoring.', 'materials':[]}
for mid,name in [(0,'Miss')]+[(x['index']+1,x['name']) for x in mats]:
    mask=mat==mid;count=int(mask.sum())
    if not count:continue
    row=dict(materialIDPlusOne=mid,name=name,targetCount=count,targetFraction=float(mask.mean()),
        SSA_MSEshare=float(arrays['ssa']['mse'][mask].sum()/total),
        contributionToNetExcessMSE=float((arrays['ssa']['mse'][mask]-arrays['pt15']['mse'][mask]).sum()/gap),arms={})
    row['contributionToNetExcessRelativeMSE']=float(((arrays['ssa']['mse'][mask]-arrays['pt15']['mse'][mask])/den[mask]**2).sum()/relative_gap)
    for n,a in arrays.items():
        e=a['mse'][mask];rm=e/den[mask]**2
        row['arms'][n]=dict(MSE=float(e.mean()),RMSE=float(np.sqrt(e.mean())),relRMSE=float(np.sqrt(rm.mean())),
            MAPE=float((a['abs'][mask]/den[mask]).mean()),variance=float(a['variance'][mask].mean()),
            meanSignedError=float((a['mean'][mask]-ref[mask]).mean()),referenceMean=float(ref[mask].mean()))
    row['SSA_vs_PT15_percent']={k:100*(row['arms']['ssa'][k]/row['arms']['pt15'][k]-1) for k in ('MSE','RMSE','relRMSE','MAPE') if row['arms']['pt15'][k]>0}
    out['materials'].append(row)
    print(name,'fraction',row['targetFraction'],'MSEshare',row['SSA_MSEshare'],'excess share',row['contributionToNetExcessMSE'],row['SSA_vs_PT15_percent'],flush=True)
b.write(OUT/'material-error-analysis.json',out)
