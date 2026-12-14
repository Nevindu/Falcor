// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "ReSTIRPathTracing/LFSameViewRect.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Scene/SceneBuilder.h"
#include <array>
#include <cmath>
#include <functional>

namespace Falcor
{
namespace
{
struct Guide { float3 position, normal; float roughness; uint32_t responsive; };
static_assert(sizeof(Guide)==32);
void program(GPUUnitTestContext& ctx,const char* entry)
{
    auto sg=SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFCGNSTests.cs.slang",entry,sg->getDefines(),SlangCompilerFlags::FloatingPointModePrecise);
}
void bindGuides(GPUUnitTestContext& ctx,const std::vector<Guide>& g)
{
    ctx["guides"]=ctx.getDevice()->createStructuredBuffer(sizeof(Guide),uint32_t(g.size()),
        ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess,MemoryType::DeviceLocal,g.data());
}
}
CPU_TEST(LightFieldCGNSOptions)
{
    LightField lf; LightField::Options o;
    EXPECT_EQ(o.nominalGuiding,"None");
    o.representation="DirectInterlaced";o.interlacedViewMode="DiscreteNominal";o.repurposing=false;
    o.neighbors="JointSpatioAngular";o.jointPoolBuilder="EPIDirect";o.jointNeighborSelection="Weighted";
    o.epiDirectNominal=true;o.epiDirectNominalRankTiles=true;o.randomDiskSampling="SameViewRect";
    o.rounds=3;o.epiDirectSpatialRounds=2;
    for(const char* mode:{"None","PositionNormal","PositionNormalSSAT"})
    for(uint32_t slots:{3u,6u})
    {
        o.nominalGuiding=mode;o.epiNeighbors=slots;o.spatialNeighbors=slots;lf.setOptions(o);
        EXPECT_EQ(lf.getOptions().nominalGuiding,mode);
    }
    for(uint32_t test=0;test<8;++test)
    {
        auto bad=o;
        if(test==0)bad.nominalGuiding="Blend";
        if(test==1)bad.nominalGuidingCandidates=5;
        if(test==2)bad.nominalGuidingCandidates=33;
        if(test==3)bad.nominalGuidingSolidAngle=0.f;
        if(test==4)bad.nominalGuidingNormalPower=-1.f;
        if(test==5)bad.epiDirectNominalRankTiles=false;
        if(test==6)bad.randomDiskSampling="SameViewTableR10";
        if(test==7)bad.epiNeighbors=8;
        EXPECT_THROW(lf.setOptions(bad));
    }
}
GPU_TEST(LightFieldCGNSWeights)
{
    program(ctx,"weights");
    std::vector<Guide> g(6,Guide{{0,0,0},{0,0,1},.2f,1u});
    g[1].position={std::log(2.f),0,0};
    g[2].normal={0,std::sqrt(.75f),.5f};
    g[3].normal={0,0,-1};g[4].normal={0,0,0};
    bindGuides(ctx,g);ctx["gCount"]=6u;ctx.allocateStructuredBuffer("values",6);ctx.runProgram(6);
    auto v=ctx.readBuffer<float4>("values");
    const double sigma=.04*65/.7;
    for(uint32_t i=0;i<6;++i)
    {
        EXPECT_EQ(v[i].x,0.f);
        EXPECT_LT(std::abs(v[i].y-float(-.5*i*i/(sigma*sigma))),1e-5f);
        EXPECT_EQ(v[i].z,-.5f*float(i*i));
    }
    EXPECT_LT(std::abs(v[0].w-1.f),1e-6f);
    EXPECT_LT(std::abs(v[1].w-float(.5*std::exp(-.5/(sigma*sigma)))),1e-6f);
    EXPECT_LT(std::abs(v[2].w-float(std::pow(.5,8)*std::exp(-2./(sigma*sigma)))),1e-6f);
    EXPECT_EQ(v[3].w,-1.f);EXPECT_EQ(v[4].w,-1.f);
}
GPU_TEST(LightFieldCGNSDistribution)
{
    constexpr uint32_t count=65536;
    for(uint32_t mode=0;mode<3;++mode)
    for(uint32_t slots:{3u,6u})
    {
        program(ctx,"distribution");
        LFParams p={};p.frameDim={8,1};p.representation=1;p.viewCount=1;p.interlacedViewMode=1;
        LFCameraSnapshot c={};c.u={1,0,0};c.v={0,1,0};c.w={0,0,1};
        ctx["gLF"]["params"].setBlob(p);ctx["gLF"]["camera"].setBlob(c);
        std::vector<Guide> g(9,Guide{{0,0,2},{0,0,1},.2f,0u});
        std::array<double,8> weights;
        for(uint32_t j=0;j<8;++j)
        {
            weights[j]=mode==0?std::pow(.5,double(j)):mode==1?0.:(j<2?1.:0.);
            g[j+1].position.x=mode==0?float(j)*std::log(2.f):0.f;
            if(weights[j]==0.)g[j+1].normal={0,0,-1};
        }
        bindGuides(ctx,g);ctx["gCount"]=count;ctx["gRequested"]=slots;
        ctx.allocateStructuredBuffer("draws",count);ctx.runProgram(count);
        auto draws=ctx.readBuffer<uint4>("draws");
        std::array<uint32_t,256> hist={};uint32_t failures=0;
        for(auto d:draws){failures+=d.y;++hist[d.x];}EXPECT_EQ(failures,0u);
        // Independent exact sequential PPS-without-replacement probabilities,
        // including uniform choice among zeros after all positives are taken.
        std::array<double,256> expected={};
        std::function<void(uint32_t,uint32_t,double)> enumerate;
        enumerate=[&](uint32_t mask,uint32_t depth,double probability)
        {
            if(depth==slots){expected[mask]+=probability;return;}
            double sum=0.;for(uint32_t j=0;j<8;++j)if(!(mask&(1u<<j)))sum+=weights[j];
            for(uint32_t j=0;j<8;++j)if(!(mask&(1u<<j)))
            {
                double q=sum>0.?weights[j]/sum:1./double(8-depth);
                if(q>0.)enumerate(mask|(1u<<j),depth+1,probability*q);
            }
        };
        enumerate(0,0,1.);
        for(uint32_t mask=0;mask<256;++mask)
            EXPECT_LT(std::abs(double(hist[mask])/count-expected[mask]),.012);
    }
}
static void compileNominalProduction(GPUUnitTestContext& ctx, bool representativeCells, uint32_t projectedRadius=0)
{
    // Compile actual production entry points with an empty scene. No renderer
    // frames, rays, path samples, or benchmark images are generated here.
    auto scene=SceneBuilder(ctx.getDevice(),Settings{}).getScene();
    auto sg=SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    for(uint32_t slots:{3u,6u})
    for(uint32_t mode=0;mode<((representativeCells||projectedRadius)?1u:3u);++mode)
    for(const char* entry:{"buildJointGuidance","selectNeighbors"})
    {
        ProgramDesc desc;scene->getShaderModules(desc.shaderModules);
        TypeConformanceList conformances;scene->getTypeConformances(conformances);desc.addTypeConformances(conformances);
        desc.addShaderLibrary("ReSTIRPathTracing/LFReuse.cs.slang").csEntry(entry);
        desc.setCompilerFlags(SlangCompilerFlags::FloatingPointModePrecise);
        auto d=scene->getSceneDefines();d.add(sg->getDefines());
        for(const char* name:{"USE_VIEW_DIR","USE_RTXDI","USE_LIGHTS_IN_DIELECTRIC_VOLUMES","DISABLE_CAUSTICS",
            "PRIMARY_LOD_MODE","USE_NRD_DEMODULATION","COLOR_FORMAT","USE_LIGHT_TILE_RIS","OUTPUT_DELTA_MOTION_VECTORS",
            "USE_ENV_LIGHT","USE_ANALYTIC_LIGHTS","USE_EMISSIVE_LIGHTS","USE_CURVES","USE_SDF_GRIDS","USE_HAIR_MATERIAL",
            "USE_SER","GBUFFER_ADJUST_SHADING_NORMALS","OUTPUT_GUIDE_DATA","OUTPUT_NRD_DATA","OUTPUT_NRD_ADDITIONAL_DATA",
            "OUTPUT_DENOISER_DATA","OUTPUT_NRD_PATH_DATA","FETCH_NRD_DATA_PASS",
            "LIGHT_SAMPLE_ENV_INDEX_BITS","LIGHT_SAMPLE_ENV_POSITION_BITS","LIGHT_SAMPLE_EMISSIVE_INDEX_BITS",
            "LIGHT_SAMPLE_EMISSIVE_POSITION_BITS","LIGHT_SAMPLE_ANALYTIC_INDEX_BITS","LIGHT_SAMPLE_ANALYTIC_POSITION_BITS",
            "USE_EMISSIVE_TEXTURE_FOR_SAMPLING","USE_EMISSIVE_TEXTURE_FOR_SHADING","USE_LOCAL_EMISSIVE_TRIANGLES"})d.add(name,"0");
        for(const char* name:{"SAMPLES_PER_PIXEL","ADJUST_SHADING_NORMALS","USE_BSDF_SAMPLING","USE_NEE","USE_MIS",
            "USE_RUSSIAN_ROULETTE","USE_RESTIRPT","PAD_RANDOM_NUMBERS","LIGHT_TILE_COUNT","LIGHT_TILE_SIZE",
            "SCREEN_TILE_SIZE","INITIAL_LIGHT_SAMPLE_COUNT"})d.add(name,"1");
        for(const char* name:{"MAX_SURFACE_BOUNCES","MAX_DIFFUSE_BOUNCES","MAX_SPECULAR_BOUNCES","MAX_TRANSMISSON_BOUNCES"})d.add(name,"6");
        d.add("MIS_HEURISTIC","2");d.add("MIS_POWER_EXPONENT","2.0");d.add("INTERIOR_LIST_SLOT_COUNT","4");
        d.add("LF_NOMINAL_STREAMED","0");d.add("LF_NOMINAL_ROW_MASK_TILE","0");
        for(const char* name:{"USE_LIGHT_FIELD","LF_DIRECT_REUSE","LF_SINGLETON_GROUPS","LF_SINGLETON_INTERLACED",
            "LF_SINGLETON_BYTE_VIEWS","LF_DIRECT_EPI","LF_DIRECT_EPI_NOMINAL","LF_NOMINAL_RANK_TILES",
            "LF_SAMEVIEW_RECT","LF_SINGLEVIEW_GEOMETRY","LF_EPI_GEOMETRY_GATE","LF_COMPACT_GEOMETRY_GATE"})d.add(name,"1");
        d.add("USE_ALPHA_TEST","0");d.add("LF_NOMINAL_GUIDING",mode?"1":"0");
        d.add("LF_NOMINAL_SSAT_ANGULAR",mode==2?"1":"0");
        d.add("LF_NOMINAL_SELECTION_CAPACITY",mode?"32":"8");
        d.add("LF_REUSE_SLOTS",std::to_string(slots));d.add("LF_EPIDIRECT_SPATIAL_ROUNDS","1");
        d.add("LF_DIRECT_EPI_CAPACITY","8");
        d.add("LF_NOMINAL_REPRESENTATIVES",representativeCells?"1":"0");
        d.add("LF_NOMINAL_PROJECTED_CELLS",projectedRadius?"1":"0");
        d.add("LF_PROJECTED_VIEW_RADIUS",std::to_string(projectedRadius?projectedRadius:1u));
        if(representativeCells||projectedRadius)d.add("LF_NOMINAL_RANK_TILES","0");
        ctx.createProgram(desc,d);
        auto kernels=ctx.getProgram()->getActiveVersion()->getKernels(ctx.getDevice().get(),ctx.getVars());
        EXPECT(kernels!=nullptr);
    }
}
GPU_TEST(LightFieldCGNSProductionCompile) { compileNominalProduction(ctx,false); }
GPU_TEST(LightFieldEPIRepresentativeProductionCompile) { compileNominalProduction(ctx,true); }
GPU_TEST(LightFieldEPIProjectedProductionCompile)
{ for(uint32_t radius:{1u,2u,3u,4u})compileNominalProduction(ctx,false,radius); }
GPU_TEST(LightFieldCGNSProposals)
{
    LightField lf;LightField::Options o;o.representation="DirectInterlaced";o.interlacedViewMode="DiscreteNominal";
    o.repurposing=false;lf.setOptions(o);lf.beginFrame(uint2(64,16),*Camera::create());
    std::vector<uint32_t> offsets,addresses,views,tiles;
    lf.buildEPINominalIndex(ctx.getDevice(),offsets,addresses,views);lf.buildEPINominalRankTiles(offsets,addresses,tiles);
    const uint32_t stride=192,height=16,total=stride*height;
    auto tables=buildLFSameViewRectTables(stride,height,lf.getParams().viewCount,offsets,addresses,views,116u,37u);
    auto upload=[&](const std::vector<uint32_t>& v){return ctx.getDevice()->createStructuredBuffer(4,uint32_t(v.size()),
        ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,v.data());};
    auto cameraID=[&](uint32_t id){return (views[id/4]>>(8*(id%4)))&255u;};
    auto sg=SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    for(uint32_t streamed=0;streamed<2;++streamed)
    for(uint32_t rectangle=0;rectangle<2;++rectangle)
    {
        auto d=sg->getDefines();d.add("LF_NOMINAL_SELECTION_CAPACITY","32");d.add("LF_NOMINAL_RANK_TILES","1");
        d.add("LF_NOMINAL_STREAMED",std::to_string(streamed));d.add("LF_NOMINAL_ROW_MASK_TILE","0");
        ctx.createProgram("Tests/Rendering/LFCGNSTests.cs.slang","proposals",d,SlangCompilerFlags::FloatingPointModePrecise);
        ctx["gLF"]["params"].setBlob(lf.getParams());ctx["gLF"]["camera"].setBlob(lf.getCameraSnapshot());
        ctx["nominal"]["rowOffsets"]=upload(offsets);ctx["nominal"]["packedAddresses"]=upload(addresses);
        ctx["nominal"]["packedViews"]=upload(views);ctx["nominal"]["rankTiles"]=upload(tiles);
        ctx["rect"]["targetPatterns"]=upload(tables.targetPatterns);ctx["rect"]["patternRanges"]=upload(tables.patternRanges);
        ctx["rect"]["packedOffsets"]=upload(tables.packedOffsets);ctx["rect"]["radiusN"]=116u;ctx["rect"]["radiusY"]=37u;
        ctx["gCount"]=total;ctx["gCase"]=rectangle;
        ctx.allocateStructuredBuffer("draws",total);ctx.allocateStructuredBuffer("proposalIDs",total*32u);ctx.runProgram(total);
        auto results=ctx.readBuffer<uint4>("draws");auto selected=ctx.readBuffer<uint32_t>("proposalIDs");
        uint32_t errors=0,full=0;
        for(uint32_t target=0;target<total;++target)
        {
            std::vector<bool> eligible(total,false),seen(total,false);uint32_t population=0;
            int n0=int(target%stride),y0=int(target/stride),j0=int(cameraID(target));
            for(uint32_t other=0;other<total;++other)
            {
                if(other==target)continue;
                int n=int(other%stride),y=int(other/stride),j=int(cameraID(other));
                bool ok=rectangle?(j==j0&&std::abs(n-n0)<=116&&std::abs(y-y0)<=37):
                    (std::abs(j-j0)<=4&&std::abs(y-y0)<=1&&std::abs(float(n-n0)-.375f*float(j-j0))<=192.f);
                if(ok){eligible[other]=true;++population;}
            }
            errors+=uint32_t(results[target].x!=population);uint32_t take=std::min(32u,population);full+=take==32;
            for(uint32_t k=0;k<32;++k)
            {
                uint32_t id=selected[target*32+k];
                if(k>=take){errors+=id!=~0u;continue;}
                if(id>=total){++errors;continue;}
                errors+=!eligible[id]||seen[id];seen[id]=true;
            }
        }
        EXPECT_EQ(errors,0u);EXPECT_GT(full,0u);
    }
}
}
