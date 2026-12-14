"""Untimed instrumentation in an isolated copy of a frozen campaign runtime.

No production shader is modified. The diagnostic layout adds reservoir fields
and replaces colour resolve with counters and sampled proposal addresses.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import OpenEXR
from single_view_equal_time import Campaign, IGNORE, read, write, sha


def run(root):
    c = Campaign(root)
    base = c.root / 'diagnostics'
    runtime = base / 'runtime'
    if not runtime.exists():
        shutil.copytree(c.root / 'runtime', runtime, ignore=IGNORE)
    changes = []

    def edit(rel, old, new):
        p = runtime / 'shaders' / rel
        source = p.read_text()
        assert source.count(old) == 1, (rel, old)
        p.write_text(source.replace(old,new))
        changes.append(dict(file=rel, before=old, after=new))

    edit('ReSTIRPathTracing/PathReservoir.slang','struct PathReservoir\n{', '''struct PathReservoir
{
    uint svVisits;
    uint svEmpty;
    uint svErrors;
    float svBefore;
    float svAfter;
    uint svRoundMask;
    uint3 svRng;
    uint svAccepted;
    float4 svProposals[18];''')
    edit('ReSTIRPathTracing/ReSTIRPT.slang', '''        else
        {
            pathReservoir = pathReservoirs[reservoirIdx];
            pathReservoir.add(''', '''        else
        {
            pathReservoir = pathReservoirs[reservoirIdx];
            PathReservoir svPrior = pathReservoir;
            bool svSelected = pathReservoir.add(''')
    edit('ReSTIRPathTracing/ReSTIRPT.slang', '''                path.sg );
        }

        // converting from w_sum to W''', '''                path.sg );
            PathReservoir svExpected = svSelected ? PathReservoir::createFromRisState(
                path.restirPTData.pathRis, path.restirPTData.pathRcInfo.initRandomSeed, float4(0)) : svPrior;
            bool svMatches = pathReservoir.initRandomSeed == svExpected.initRandomSeed &&
                pathReservoir.rcNextVertexBounceSeed == svExpected.rcNextVertexBounceSeed &&
                pathReservoir.pathFlags.flags == svExpected.pathFlags.flags &&
                all(pathReservoir.reconnectionHit.data == svExpected.reconnectionHit.data) &&
                all(pathReservoir.integrand == svExpected.integrand) &&
                pathReservoir.lightPdf == svExpected.lightPdf &&
                pathReservoir.reconnectionJacobian == svExpected.reconnectionJacobian &&
                all(pathReservoir.reconnectionIncidentRadiance == svExpected.reconnectionIncidentRadiance) &&
                all(pathReservoir.reconnectionWi == svExpected.reconnectionWi);
            pathReservoir.svVisits = svPrior.svVisits + 1;
            pathReservoir.svEmpty = svPrior.svEmpty + uint(path.restirPTData.pathRis.weight == 0.f);
            pathReservoir.svErrors = svPrior.svErrors + uint(!svMatches);
        }
        if (path.getSampleIdx() == totalSamples - 1)
        {
            pathReservoir.svVisits = 1;
            pathReservoir.svEmpty = uint(path.restirPTData.pathRis.weight == 0.f);
            pathReservoir.svErrors = 0;
            pathReservoir.svRoundMask = 0;
            pathReservoir.svRng = uint3(0);
            pathReservoir.svAccepted = 0;
            for (int d = 0; d < 18; ++d) pathReservoir.svProposals[d] = float4(0);
        }
        pathReservoir.svErrors += uint(pathReservoir.M != pathReservoir.svVisits);
        pathReservoir.svBefore = pathReservoir.M;

        // converting from w_sum to W''')
    edit('ReSTIRPathTracing/ReSTIRPT.slang', '''        pathReservoirs[reservoirIdx] = pathReservoir;
#endif''', '''        pathReservoir.svAfter = pathReservoir.M;
        pathReservoirs[reservoirIdx] = pathReservoir;
#endif''')
    edit('ReSTIRPathTracing/SpatialResampling.cs.slang',
         '        reservoirs[centralOffset] = dstReservoir;', '''        dstReservoir.svVisits = centralReservoir.svVisits;
        dstReservoir.svEmpty = centralReservoir.svEmpty;
        dstReservoir.svBefore = centralReservoir.svBefore;
        dstReservoir.svAfter = centralReservoir.svAfter;
        dstReservoir.svErrors = centralReservoir.svErrors + uint(centralReservoir.svRoundMask != ((1u << gSpatialRoundId) - 1));
        dstReservoir.svRoundMask = centralReservoir.svRoundMask | (1u << gSpatialRoundId);
        dstReservoir.svRng = centralReservoir.svRng;
        dstReservoir.svRng[gSpatialRoundId] = restirpt.spatialSgOffset(gSpatialRoundId);
        dstReservoir.svAccepted = centralReservoir.svAccepted;
        for (int d = 0; d < 18; ++d) dstReservoir.svProposals[d] = centralReservoir.svProposals[d];
        for (int d = 0; d < 6; ++d)
        {
            int2 n = getNextNeighborPixel(startIndex, neighborOffsets, pixel, d, spatialRadius);
            bool accepted = neighborValidMask[centralOffset].isValid(d);
            dstReservoir.svProposals[6 * gSpatialRoundId + d] = float4(n, accepted ? 1.f : 0.f, restirpt.spatialSgOffset(gSpatialRoundId));
            dstReservoir.svAccepted += uint(accepted);
        }
        reservoirs[centralOffset] = dstReservoir;''')
    edit('RenderPasses/PathTracer/ResolveReSTIRPTPass.cs.slang', '    void execute(const uint2 pixel)\n    {', '''    void execute(const uint2 pixel)
    {
        if (any(pixel >= params.frameDim)) return;
        PathReservoir sv = pathReservoirs[params.getReservoirOffset(pixel)];
        if (pixel.y == 0 && pixel.x < 18)
        {
            PathReservoir center = pathReservoirs[params.getReservoirOffset(uint2(32,16))];
            outputColor[pixel] = center.svProposals[pixel.x];
        }
        else
        {
            outputColor[pixel] = HitInfo(vbuffer[pixel]).isValid() ?
                float4(sv.svVisits, sv.svBefore, sv.svAfter,
                       sv.svErrors * 65536 + sv.svRoundMask * 4096 + sv.svAccepted * 64 + sv.svEmpty) : float4(0);
        }
        return;''')
    edit('RenderPasses/PathTracer/ResolvePass.cs.slang', '    void execute(const uint2 pixel)\n    {',
         '    void execute(const uint2 pixel)\n    {\n        return; // Preserve diagnostic counter output.')
    worker = base / 'worker.py'
    worker.write_text((c.root/'render_single_view_equal_time.py').read_text().replace(
        "graph.markOutput('PathTracer.color')", "graph.markOutput('PathTracer.color', TextureChannelFlags.RGBA)"))
    write(base/'instrumentation.json',changes)
    records=[]
    for spp in (1,16,17,32):
        cfg=c.config(True,spp,'diagnostic',small=True,seeds=[100000,204729])
        folder=base/f'trees-{spp}'
        folder.mkdir()
        write(folder/'settings.json',cfg)
        busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
        assert not busy.stdout.strip(),'Concurrent renderer'
        env=dict(os.environ,SV_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),SV_EQUAL_TIME_OUTPUT=str(folder),FALCOR_DEVMODE='0')
        with (folder/'process.log').open('w') as log:
            p=subprocess.run([str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(worker)],
                             cwd=c.root.parents[2],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        assert p.returncode==0 and (folder/'completion.json').exists(),folder
        c.audit(folder,cfg)
        for row in read(folder/'samples.json'):
            with OpenEXR.File(str(folder/row['image'])) as f:
                image=next(iter(f.channels().values())).pixels.copy()
            assert image.shape==(33,65,4)
            data=image[1:,:,:]
            hits=data[...,0]>0
            assert hits.any()
            np.testing.assert_array_equal(data[...,0][hits],spp)
            np.testing.assert_array_equal(data[...,1][hits],spp)
            np.testing.assert_array_equal(data[...,2][hits],1)
            packed=data[...,3][hits].astype(np.uint32)
            assert np.all(packed//65536==0),'Merge/replay or round sequencing errors'
            assert np.all((packed//4096)%16==7),'Missing reuse round'
            accepted=(packed//64)%64
            empty=packed%64
            assert (accepted<=18).all() and (empty<=spp).all()
            proposals=image[0,:18,:]
            offsets=proposals[:,3].reshape(3,6)[:,0]
            assert len(set(offsets))==3 and np.all(np.diff(offsets)==1)
            records.append(dict(trees=spp,seed=row['seed'],surfacePixels=int(hits.sum()),
                initialTrees=int(data[...,0][hits].sum()),emptyTrees=int(empty.sum()),
                mergedMBefore=spp,mergedMAfter=1,mergeMetadataFailures=0,roundMask=7,
                proposalCount=18*int(hits.sum()),acceptedProposalCount=int(accepted.sum()),
                rejectionRate=1-float(accepted.sum())/(18*int(hits.sum())),
                sampledTarget=[32,16],sampledProposals=proposals.tolist()))
    write(base/'results.json',dict(status='passed',records=records,
        scope='Isolated instrumented runtime; 65x33, two seeds per tree count. First image row reserved for selected-target proposals; totals exclude it.',
        frozenProductionShadersUnchanged=True,
        instrumentedShaderHashes={r['file']:sha(runtime/'shaders'/r['file']) for r in changes}))
    validation=read(c.root/'validation.json')
    validation['gpuDiagnostics']=str((base/'results.json').relative_to(c.root))
    validation['limitations']=[s for s in validation['limitations'] if not s.startswith('Per-pixel')]
    write(c.root/'validation.json',validation)
    print('ISOLATED GPU DIAGNOSTICS PASSED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
