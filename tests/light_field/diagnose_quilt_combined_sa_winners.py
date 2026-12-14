"""Capture actual quilt merge return values without changing RNG or estimator."""
import shutil
from pathlib import Path
import numpy as np
import benchmark_quilt_combined_sa as m
from single_view_equal_time import read,write,rgb,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes
RT=m.OUT/'diagnostic-runtime'
def prepare():
 if (m.OUT/'diagnostic-runtime-manifest.json').exists():return read(m.OUT/'diagnostic-runtime-manifest.json')
 shutil.copytree(m.RT,RT,ignore=IGNORE)
 p=RT/'shaders/ReSTIRPathTracing/LFReuse.cs.slang'
 s=(m.ROOT/'Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang').read_text()
 marker='    uint forwardPositive = 0;';assert s.count(marker)==1
 s=s.replace(marker,marker+'\n#if LF_CAPTURE_NEIGHBORS\n    uint diagnosticWinner = kLFInvalid, diagnosticPositive = 0u;\n#endif')
 marker='        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);';assert s.count(marker)==1
 s=s.replace(marker,'''#if LF_CAPTURE_NEIGHBORS
        float diagnosticWeight = lfTarget(shifted.integrand, channel) * J * shifted.weight * (correction * mis);
        if (isfinite(diagnosticWeight) && diagnosticWeight > 0.f) diagnosticPositive |= 1u << slot;
        if (result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel)) diagnosticWinner = slot;
#else
'''+marker+'\n#endif')
 marker='    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);';assert s.count(marker)==1
 s=s.replace(marker,'''#if LF_CAPTURE_NEIGHBORS
    bool diagnosticOwn = result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);
    if (id % gNeighborDiagnosticStride == 0u)
    {
        uint sample = id / gNeighborDiagnosticStride;
        if (sample < gNeighborDiagnosticCount)
        for (uint slot = 0u; slot < kLFCandidateSlots; ++slot)
        {
            uint address = (gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + slot;
            uint sourceID = gNeighborDiagnostic[address] & 0x00ffffffu;
            uint flags = (diagnosticOwn ? 0x80000000u : 0u) | (result.weight <= 0.f ? 0x40000000u : 0u);
            if (!diagnosticOwn && diagnosticWinner == slot) flags |= 0x20000000u;
            if ((diagnosticPositive & (1u << slot)) != 0u) flags |= 0x10000000u;
            gNeighborDiagnostic[address] = sourceID | flags;
        }
    }
#else
'''+marker+'\n#endif')
 p.write_text(s)
 info=dict(runtimeHashes=runtime_hashes(RT),note='Corrected diagnostic branch: use existing PathReservoir.merge return value, no additional random draw. Initial diagnostics/ folders hold only neighbor IDs and are superseded by diagnostics-v2/. Production and quality runtime unchanged.')
 write(m.OUT/'diagnostic-runtime-manifest.json',info);return info
class Experiment(m.Experiment):
 def __init__(self):self.out=m.OUT;self.manifest=prepare()
 def check_runtime(self):assert runtime_hashes(RT)==self.manifest['runtimeHashes']
def run():
 m.bind();m.c.RUNTIME=RT;e=Experiment();checks=[]
 for arm in m.ARMS:
  cfg=e.cfg(arm,'diagnostics',m.SEEDS[:2]);cfg['captureHDR']=True
  f=e.launch('diagnostics-v2/'+arm,cfg)
  rows=read(f/'samples.json');image=rgb(f/rows[0]['image']);pilot=m.OUT/'pilot'/arm
  original=rgb(pilot/read(pilot/'samples.json')[0]['image']);delta=image.astype('f8')-original
  differenceMSE=float(np.mean(delta*delta));qualityMSE=read(m.A/f'captures/{arm}/{m.SEEDS[0]}.json')['metrics']['RGB']['mse']
  assert differenceMSE/qualityMSE < 1e-6, 'Material diagnostic perturbation'
  bitwise=bool(np.array_equal(image,original))
  z=np.fromfile(f/'neighbors-00.u32',dtype='u4').reshape(m.ARMS[arm],rows[0]['neighbors']['sampleCount'],6)
  own=(z[:,:,0]&0x80000000)!=0;empty=(z[:,:,0]&0x40000000)!=0;win=(z&0x20000000)!=0
  assert np.all(win.sum(2)+own==~empty)
  checks.append(dict(arm=arm,bitwiseImageParity=bitwise,diagnosticDifferenceMSE=differenceMSE,differenceRelativeToQualityMSE=differenceMSE/qualityMSE,maxAbsoluteDifference=float(abs(delta).max()),changedPixels=int(np.any(delta!=0,axis=2).sum()),winnerExclusivityPassed=True,seed=m.SEEDS[0]))
 write(m.OUT/'diagnostic-parity.json',dict(perturbationCheckPassed=True,bitwiseParityPassed=all(v['bitwiseImageParity'] for v in checks),note='Quality and timing use uninstrumented runs. Three-round diagnostic FP differences are reported, not treated as bitwise parity. No transport tolerance changes.',checks=checks))
 m.report()
 from analyze_quilt_combined_sa_extra import run as extra
 extra()
 for name in ['benchmark_quilt_combined_sa.py','diagnose_quilt_combined_sa_winners.py','analyze_quilt_combined_sa_extra.py']:shutil.copy2(Path(__file__).parent/name,m.OUT/name)
 for n in ['reference.npy','noise.npy']:m.c.core.safe_unlink(m.A/'cache'/n,m.A/'cache')
 write(m.OUT/'completion.json',dict(complete=True,report=str(m.A/'report.html')))
if __name__=='__main__':run()
