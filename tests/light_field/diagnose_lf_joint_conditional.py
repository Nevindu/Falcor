"""Partition the final scalar conditional sum, avoiding path-label selection noise."""
import shutil
import numpy as np
import diagnose_lf_joint_gap as c

def shader(direct):
    s=(c.OUT/'original-LFReuse.slang').read_text()
    def rep(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    test='shifted.pathFlags.pathLength() == 0' if direct else 'true'
    ct='central.pathFlags.pathLength() == 0' if direct else 'true'
    rep('    if (count == 0) { gOutput[id] = central; return; }',f'    if (count == 0) {{ if (gRound == 2u && !({ct})) central.integrand = 0.f; gOutput[id] = central; return; }}')
    rep('    float centralMIS = 1.f, confidence = central.M;','    float diagnosticSum = 0.f;\n    float centralMIS = 1.f, confidence = central.M;')
    old='        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);'
    rep(old,f'''        float diagnosticBefore = result.weight;
{old}
        if (gRound == 2u && {test}) diagnosticSum += result.weight - diagnosticBefore;''')
    old='    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);'
    rep(old,f'''    float diagnosticBeforeCentral = result.weight;
{old}
    if (gRound == 2u && {ct}) diagnosticSum += result.weight - diagnosticBeforeCentral;''')
    if not direct:rep('    result.weight /= float(count + 1);','    diagnosticSum = result.weight;\n    result.weight /= float(count + 1);')
    rep('    gOutput[id] = result;', '''    if (gRound == 2u) { result.integrand = float3(diagnosticSum / float(count + 1)); result.weight = 1.f; }
    gOutput[id] = result;''')
    return s

def main():
    result={}
    for arm in c.ARMS:
        cf=c.cfg(arm,3,'quality');cf['options']['lightFieldOptions'].update(neighborDiagnosticSamples=0,measureReuseSuccess=False)
        for direct in [False,True]:
            label='direct' if direct else 'full'
            s=shader(direct);(c.OUT/f'conditional-{label}.slang').write_text(s,encoding='utf-8')
            c.launch(f'conditional-v2/{arm}-{label}',cf,shader=s)
        folders=[c.OUT/f'conditional-v2/{arm}-{x}' for x in ['full','direct']]
        original=c.OUT/f'quality/{arm}-r3';ds=[];ins=[];errors=[]
        for frow,drow,orow in zip(c.read(folders[0]/'samples.json'),c.read(folders[1]/'samples.json'),c.read(original/'samples.json')):
            full=c.rgb(folders[0]/frow['image']).reshape(-1).astype('f8');d=c.rgb(folders[1]/drow['image']).reshape(-1).astype('f8')
            baseline=c.rgb(original/orow['image']).reshape(-1)
            np.testing.assert_allclose(full,baseline,rtol=3e-6,atol=2e-5)
            ds.append(d);ins.append(full-d);errors.append(float(abs(full-baseline).max()))
        ds=np.stack(ds);ins=np.stack(ins);n=len(ds)
        vd=float(np.var(ds,axis=0,ddof=1).mean());vi=float(np.var(ins,axis=0,ddof=1).mean())
        cov=float(np.mean(np.sum((ds-ds.mean(axis=0))*(ins-ins.mean(axis=0)),axis=0)/(n-1)))
        result[arm]=dict(directVariance=vd,indirectVariance=vi,covariance=cov,fullVariance=vd+vi+2*cov,maxReconstructionError=max(errors))
        del ds,ins
    c.write(c.OUT/'conditional-components.json',result)
    shutil.copy2(c.OUT/'original-LFReuse.slang',c.OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang')
    # Validate the common initial state used for sampled ancestry in both selectors.
    cfg=c.cfg('lf-epi-uniform',0,'quality');cfg['seeds']=c.SEEDS[:1]
    f=c.launch('validation/initial-epi',cfg,initial=True)
    r=c.read(f/'samples.json')[0];old=c.read(c.OUT/'quality/initial/samples.json')[0]
    np.testing.assert_array_equal(c.rgb(f/r['image']),c.rgb(c.OUT/'quality/initial'/old['image']))
    _,x,_=c.data(f,r);_,y,_=c.data(c.OUT/'quality/initial',old)
    np.testing.assert_array_equal(x,y)
    shutil.copy2(c.OUT/'original-LFReuse.slang',c.OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang')
    c.write(c.OUT/'initial-equivalence.json',dict(bitwiseImagesAndReservoirs=True,seed=r['seed']))
    print(result,flush=True)

if __name__=='__main__':main()
