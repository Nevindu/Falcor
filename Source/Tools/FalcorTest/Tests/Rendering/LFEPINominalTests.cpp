// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "ReSTIRPathTracing/LFEPICells.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Core/API/QueryHeap.h"
#include "Core/API/GFXAPI.h"
#include "Scene/SceneBuilder.h"
#include "Utils/Properties.h"
#include <algorithm>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <cmath>

namespace Falcor
{
namespace
{
const char* shader="Tests/Rendering/LFEPINominalTests.cs.slang";
LightField makeLF(uint2 dim, bool reverse=false)
{
    LightField lf; LightField::Options o;
    o.representation="DirectInterlaced"; o.interlacedViewMode="DiscreteNominal";
    o.repurposing=false;
    auto folder=getEnvironmentVariable("LF_NOMINAL_OUT");
    FALCOR_CHECK(folder.has_value(),"LF_NOMINAL_OUT required");
    o.calibrationProfile=(std::filesystem::path(*folder)/(reverse?"calibration-1.json":"calibration-0.json")).string();
    lf.setOptions(o); auto camera=Camera::create(); lf.beginFrame(dim,*camera); return lf;
}
template<typename T> ref<Buffer> upload(GPUUnitTestContext& ctx,const std::vector<T>& v)
{ return ctx.getDevice()->createStructuredBuffer(sizeof(T),uint32_t(v.size()),ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,v.data()); }
template<typename T> void save(const std::filesystem::path& path,const std::vector<T>& v)
{ std::ofstream f(path,std::ios::binary); f.write((const char*)v.data(),v.size()*sizeof(T)); FALCOR_CHECK(f.good(),"Failed saving nominal test data"); }
void program(GPUUnitTestContext& ctx,const char* entry,bool direct=true,int variant=-1,int rowMaskTile=-1)
{
    auto sg=SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM); auto d=sg->getDefines();
    auto scene=SceneBuilder(ctx.getDevice(),Settings{}).getScene();
    d.add(scene->getSceneDefines()); d.add("USE_ALPHA_TEST","0");
    d.add("LF_DIRECT_EPI",direct?"1":"0"); d.add("LF_DIRECT_EPI_NOMINAL",direct?"1":"0");
    d.add("LF_NOMINAL_REPRESENTATIVES",variant==3?"1":"0");
    d.add("LF_NOMINAL_PROJECTED_CELLS",variant>=4?"1":"0");
    d.add("LF_PROJECTED_VIEW_RADIUS",std::to_string(variant>=4 ? variant-3 : 1));
    d.add("LF_NOMINAL_RANK_TILES",(variant==2 || (variant<0 && getEnvironmentVariable("LF_NOMINAL_TILES").has_value()))?"1":"0");
    d.add("LF_NOMINAL_SHARED_SEARCH",variant==1?"1":"0");
    if(rowMaskTile<0) rowMaskTile=std::stoi(getEnvironmentVariable("LF_NOMINAL_MASK_TILE").value_or("0"));
    d.add("LF_NOMINAL_ROW_MASK_TILE",std::to_string(rowMaskTile));
    d.add("LF_NOMINAL_STREAMED",(rowMaskTile || getEnvironmentVariable("LF_NOMINAL_STREAMED").has_value())?"1":"0");
    d.add("LF_DIRECT_EPI_CAPACITY","8"); d.add("LF_ANALYTIC_EPI",direct?"0":"1");
    d.add("LF_EPI_MULTIROUND","1"); d.add("LF_EPI_ROUNDS","1"); d.add("LF_REUSE_SLOTS","6");
    d.add("LF_SINGLETON_INTERLACED","1"); d.add("LF_EPI_UNIFORM_FAST","1");
    d.add("LF_EPI_OCCUPIED_PERIODS","1");
    ctx.createProgram(shader,entry,d,SlangCompilerFlags::FloatingPointModePrecise);
}
struct Tables
{
    std::vector<uint32_t> offsets,addresses,views,tiles;
    ref<Buffer> o,a,v,t,m;
    Tables(GPUUnitTestContext& ctx,LightField& lf)
    {
        lf.buildEPINominalIndex(ctx.getDevice(),offsets,addresses,views);
        const auto p=lf.getParams(); uint32_t stride=3u*p.frameDim.x;
        for(uint32_t y=0;y<p.frameDim.y;++y)
        {
            std::vector<bool> seen(stride,false);
            FALCOR_CHECK(offsets[y*p.viewCount]==y*stride && offsets[(y+1)*p.viewCount]==(y+1)*stride,"Row coverage mismatch");
            for(uint32_t j=0;j<p.viewCount;++j)
            for(uint32_t at=offsets[y*p.viewCount+j];at<offsets[y*p.viewCount+j+1];++at)
            {
                uint32_t n=address(at),id=y*stride+n;
                FALCOR_CHECK(n<stride && !seen[n] && view(id)==j,"CSR coverage/ownership mismatch");
                if(at>offsets[y*p.viewCount+j]) FALCOR_CHECK(address(at-1)<n,"CSR list not sorted");
                seen[n]=true;
            }
        }
        o=upload(ctx,offsets);a=upload(ctx,addresses);v=upload(ctx,views);
        if(getEnvironmentVariable("LF_NOMINAL_TILES").has_value())
        {lf.buildEPINominalRankTiles(offsets,addresses,tiles);t=upload(ctx,tiles);}
        uint32_t tile=uint32_t(std::stoul(getEnvironmentVariable("LF_NOMINAL_MASK_TILE").value_or("0")));
        if(tile){std::vector<uint32_t> masks;lf.buildEPINominalRowMasks(views,tile,masks);m=upload(ctx,masks);}
    }
    uint32_t address(uint32_t i)const {return (addresses[i/2]>>(16*(i%2)))&65535u;}
    uint32_t view(uint32_t i)const {return (views[i/4]>>(8*(i%4)))&255u;}
    void bind(const ShaderVar& var,bool useTiles=true)const {var["rowOffsets"]=o;var["packedAddresses"]=a;var["packedViews"]=v;if(t && useTiles)var["rankTiles"]=t;if(m)var["rowMasks"]=m;}
};
void bindLF(GPUUnitTestContext& ctx,LightField& lf)
{
    ctx["gLF"]["params"].setBlob(lf.getParams());
    ctx["gLF"]["camera"].setBlob(lf.getCameraSnapshot());
}
}
CPU_TEST(LightFieldEPINominalOptions)
{
    LightField lf; LightField::Options o;
    o.representation="DirectInterlaced";o.repurposing=false;o.interlacedViewMode="DiscreteNominal";
    o.jointPoolBuilder="EPIDirect";o.neighbors="JointSpatioAngular";o.jointNeighborSelection="Weighted";
    EXPECT_THROW(lf.setOptions(o));o.epiDirectNominal=true;
    for(uint32_t k:{0u,1u,3u,6u,8u}) {o.epiNeighbors=k;lf.setOptions(o);}
    o.epiNeighbors=6;o.epiDirectViewRadius=0;lf.setOptions(o);
    o.epiDirectViewRadius=4;o.epiDirectSpatialRounds=2;o.rounds=3;o.randomDiskSampling="SameViewTableR10";
    o.spatialNeighbors=6;o.reuseSchedule="Direct";lf.setOptions(o);
    o.epiDirectNominalRankTiles=true;lf.setOptions(o);
    {auto three=o;three.epiNeighbors=3;three.spatialNeighbors=3;three.rounds=2;three.epiDirectSpatialRounds=1;
     three.randomDiskSampling="SameViewRect";three.temporalCameraMotion="General";three.temporalLookup="ReducedLattice";
     lf.setOptions(three);
     auto bad=three;bad.spatialNeighbors=6;EXPECT_THROW(lf.setOptions(bad));
     bad=three;bad.epiDirectNominalRankTiles=false;EXPECT_THROW(lf.setOptions(bad));}
    lf.setOptions(o);
    for(uint32_t tile:{0u,4u,8u}){o.epiDirectNominalRowMaskTile=tile;lf.setOptions(o);}
    {auto bad=o;bad.epiDirectNominalRowMaskTile=3u;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectNominalRankTiles=false;EXPECT_THROW(lf.setOptions(bad));}
    o.epiDirectNominalRowMaskTile=0u;
    {auto bad=o;bad.epiDirectNominal=false;EXPECT_THROW(lf.setOptions(bad));}
    o.epiDirectViewRadius=16.f;o.epiRowRadius=20u;o.epiDirectResidualRadius=1.f/3.f;lf.setOptions(o);
    {auto bad=o;bad.epiDirectNominalRankTiles=false;EXPECT_THROW(lf.setOptions(bad));}
    for(uint32_t mode=0;mode<6;++mode)
    {auto bad=o;if(mode==0)bad.interlacedViewMode="Continuous";if(mode==1)bad.filter="Gaussian";
     if(mode==2)bad.epiRowRadius=21;if(mode==3)bad.epiDirectViewRadius=17;
     if(mode==4)bad.epiDirectCellEnumeration=true;if(mode==5)bad.epiDirectViewRadius=1.5f;EXPECT_THROW(lf.setOptions(bad));}
}
CPU_TEST(LightFieldEPIRepresentativeOptions)
{
    LightField lf; LightField::Options o;
    o.representation="DirectInterlaced";o.repurposing=false;o.interlacedViewMode="DiscreteNominal";
    o.jointPoolBuilder="EPIDirect";o.neighbors="JointSpatioAngular";o.jointNeighborSelection="Weighted";
    o.epiDirectNominal=true;o.epiDirectNominalRankTiles=true;o.epiDirectRepresentativeCells=true;
    o.epiDirectViewRadius=16;o.epiRowRadius=20;
    for(uint32_t size:{0u,1u,5u,32u}){o.epiDirectRepresentativeCellSize=size;lf.setOptions(o);}
    {auto bad=o;bad.epiDirectRepresentativeCellSize=33;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectNominalRankTiles=false;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectNominalRowMaskTile=4;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.nominalGuiding="PositionNormal";EXPECT_THROW(lf.setOptions(bad));}
    o.epiNeighbors=o.spatialNeighbors=3;o.epiDirectSpatialRounds=1;o.rounds=2;
    o.randomDiskSampling="SameViewRect";o.reuseSchedule="Direct";lf.setOptions(o);
    lf.setNominalEPIBand(0,0,0);lf.setNominalEPIBand(16,20,256);
}

CPU_TEST(LightFieldEPIProjectedOptions)
{
    LightField lf;LightField::Options o;
    o.representation="DirectInterlaced";o.repurposing=false;o.interlacedViewMode="DiscreteNominal";
    o.jointPoolBuilder="EPIDirect";o.neighbors="JointSpatioAngular";o.jointNeighborSelection="Weighted";
    o.epiDirectNominal=true;o.epiDirectNominalRankTiles=true;o.epiDirectProjectedCells=true;
    for(uint32_t radius:{1u,2u,3u,4u}){o.epiDirectProjectedViewRadius=radius;lf.setOptions(o);}
    EXPECT_THROW(lf.setNominalEPIBand(4,1,8));
    {auto bad=o;bad.epiDirectRepresentativeCells=true;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectProjectedViewRadius=0;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectProjectedViewRadius=5;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectNominalRankTiles=false;EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.nominalGuiding="PositionNormal";EXPECT_THROW(lf.setOptions(bad));}
    {auto bad=o;bad.epiDirectNominalRowMaskTile=4;EXPECT_THROW(lf.setOptions(bad));}
    o.epiNeighbors=o.spatialNeighbors=6;o.epiDirectSpatialRounds=2;o.rounds=3;
    o.randomDiskSampling="SameViewRect";o.reuseSchedule="Direct";lf.setOptions(o);
    auto serialized=serializeToProperties(o);auto restored=deserializeFromProperties<LightField::Options>(serialized);
    EXPECT(restored.epiDirectProjectedCells);EXPECT_EQ(restored.epiDirectProjectedViewRadius,4u);
}

GPU_TEST(LightFieldEPIProjectedCells)
{
    auto folder=std::filesystem::path(*getEnvironmentVariable("LF_NOMINAL_OUT"));
    for(uint32_t reverse=0;reverse<2;++reverse)
    for(uint32_t configuration=0;configuration<4;++configuration)
    {
        uint2 dim=configuration==0?uint2(1440,2560):uint2(79,43);
        uint32_t size=configuration==0?0:configuration==1?7:configuration==2?1:32;
        auto lf=makeLF(dim,reverse!=0);Tables tables(ctx,lf);
        auto c=LFEPICells::build(dim.x,dim.y,lf.getParams().viewCount,size,tables.views,false);
        EXPECT(c.rowPrefixes.empty());uint32_t stride=3u*dim.x;
        if(configuration!=0)
        {auto withMasks=LFEPICells::build(dim.x,dim.y,lf.getParams().viewCount,size,tables.views);EXPECT(c.representatives==withMasks.representatives);}
        // Literal cell-center membership oracle. Inspect all cell coordinates in
        // each source view, rather than replaying the shader's 2x2 address loop.
        auto pool=[&](float4 g,uint32_t target,uint32_t radius){
            std::vector<uint32_t> ids;volatile float h=3.f*g.w;
            if(!std::isfinite(g.x)||!std::isfinite(g.y)||!std::isfinite(g.z)||!std::isfinite(g.w)||!std::isfinite(h))return ids;
            volatile float inv=1.f/float(c.size),iw=inv/3.f;
            volatile float yc=float(target/stride)+.5f,ys=yc*inv,qy=ys-.5f;
            for(uint32_t view=0;view<lf.getParams().viewCount;++view)
            {
                int delta=int(view)-int(tables.view(target));
                if((delta==0 && radius<=2u) || std::abs(delta)>int(radius))continue;
                volatile float shift=h*float(delta),px=g.x+shift,center=px+.5f,scaled=center*iw,qx=scaled-.5f;
                if(!std::isfinite(qx))continue;
                for(uint32_t y=0;y<c.rows;++y)
                {
                    if(!(double(y)>double(qy)-1.0 && double(y)<=double(qy)+1.0))continue;
                    for(uint32_t x=0;x<c.columns;++x)
                    {
                        if(!(double(x)>double(qx)-1.0 && double(x)<=double(qx)+1.0))continue;
                        uint32_t id=c.representatives[(view*c.rows+y)*c.columns+x];
                        if(id!=UINT32_MAX && id!=target)ids.push_back(id);
                    }
                }
            }
            return ids;
        };
        for(uint32_t radius:{1u,2u,3u,4u})
        {
            const uint32_t count=4096;
            std::vector<float4> guides(count),bands(count);std::vector<uint4> keys(count);
            const float slopes[]={0,.25f,-.25f,.5f,-.5f,1,-1,2,-2,4,-4,8,-8,16,-16,1.e20f,-1.e20f,
                std::numeric_limits<float>::max(),INFINITY,NAN};
            uint32_t state=12345;
            for(uint32_t i=0;i<count;++i)
            {
                state=1664525u*state+1013904223u;uint32_t target=state%(stride*dim.y);
                if(i%8==0)target=0;if(i%8==1)target=stride*dim.y-1;
                float x=float(target%stride);if(i%3==1)x=std::nextafter(x,INFINITY);if(i%3==2)x=std::nextafter(x,-INFINITY);
                guides[i]=float4(x,float(target/stride),0,slopes[i%20]);
                if(i%97==0)guides[i].y=NAN;
                if(i%101==0)guides[i].x=(i%2?1.e20f:-1.e20f);
                keys[i]=uint4(target,state,i%3,i%9);
                bands[i]=float4(float(i%17),float(i%21),float(i%257),0); // Deliberately ignored.
            }
            auto dispatch=[&](){
                program(ctx,"projectedValidate",true,int(radius)+3,0);bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
                auto var=ctx["gNominal"];var["cellRepresentatives"]=upload(ctx,c.representatives);
                var["cellSize"]=c.size;var["cellColumns"]=c.columns;var["cellRows"]=c.rows;var["cellInverseSide"]=1.f/float(c.size);
                var["cellInverseWidth"]=(1.f/float(c.size))/3.f;
                ctx["gCount"]=uint32_t(keys.size());ctx["guides"]=upload(ctx,guides);ctx["keys"]=upload(ctx,keys);ctx["bands"]=upload(ctx,bands);
                ctx.allocateStructuredBuffer("result",uint32_t(keys.size()));ctx.allocateStructuredBuffer("selectedIDs",uint32_t(keys.size())*8);
                ctx.runProgram(uint3(uint32_t(keys.size()),1,1));
            };
            dispatch();auto results=ctx.readBuffer<uint4>("result");auto ids=ctx.readBuffer<uint32_t>("selectedIDs");
            std::string tag="projected-"+std::to_string(reverse)+"-"+std::to_string(c.size)+"-"+std::to_string(radius);
            std::ofstream diagnostics(folder/(tag+".oracle.txt"));
            uint64_t errors=0;int frequencyCase=-1;
            bool selectedCurrentView=false,selectedOuterView=false;
            for(uint32_t i=0;i<count;++i)
            {
                uint64_t before=errors;
                auto eligible=pool(guides[i],keys[i].x,radius);uint32_t take=std::min(keys[i].w,uint32_t(eligible.size()));
                errors+=results[i].x;errors+=results[i].y!=(keys[i].w?eligible.size():0);
                if(eligible.size()>=7 && frequencyCase<0)frequencyCase=int(i);
                for(uint32_t k=0;k<8;++k)
                {
                    uint32_t id=ids[i*8+k];if(k>=take){errors+=id!=UINT32_MAX;continue;}
                    errors+=std::find(eligible.begin(),eligible.end(),id)==eligible.end();errors+=id==keys[i].x;
                    if(id<stride*dim.y)
                    {
                        const int dv=int(tables.view(id))-int(tables.view(keys[i].x));
                        selectedCurrentView |= dv==0;
                        selectedOuterView |= std::abs(dv)==int(radius);
                    }
                    if(k>0)errors+=ids[i*8+k-1]>=id;
                }
                if(errors!=before)diagnostics<<"case="<<i<<" target="<<keys[i].x<<" x="<<guides[i].x<<" disparity="<<guides[i].w
                    <<" expectedPopulation="<<eligible.size()<<" gpuPopulation="<<results[i].y<<" errors="<<errors-before<<'\n';
            }
            EXPECT_EQ(errors,0ull);
            if(configuration==0)
            {
                EXPECT_EQ(selectedCurrentView,radius>=3u);
                EXPECT(selectedOuterView);
            }
            save(folder/(tag+".results.u32"),results);save(folder/(tag+".ids.u32"),ids);
            if(configuration==0 && reverse==0)
            {
                FALCOR_CHECK(frequencyCase>=0,"No frequency-test population");
                auto g=guides[frequencyCase];auto key=keys[frequencyCase];auto eligible=pool(g,key.x,radius);
                const uint32_t draws=16384;guides.assign(draws,g);bands.assign(draws,float4(0));keys.clear();
                for(uint32_t i=0;i<draws;++i)keys.push_back(uint4(key.x,i,i%3,6));
                dispatch();ids=ctx.readBuffer<uint32_t>("selectedIDs");std::vector<uint32_t> histogram(eligible.size(),0);
                uint64_t invalid=0;
                for(uint32_t i=0;i<draws;++i)for(uint32_t k=0;k<6;++k)
                {auto it=std::find(eligible.begin(),eligible.end(),ids[i*8+k]);if(it==eligible.end())++invalid;else ++histogram[it-eligible.begin()];}
                double expected=double(draws)*6.0/eligible.size(),chiSquared=0;
                for(uint32_t n:histogram){double delta=n-expected;chiSquared+=delta*delta/expected;}
                EXPECT_EQ(invalid,0ull);EXPECT_LT(chiSquared,double(eligible.size())+8*std::sqrt(2.0*eligible.size()));
                save(folder/(tag+".frequency.u32"),histogram);
            }
        }
    }
}

GPU_TEST(LightFieldEPIRepresentativeCells)
{
    auto folder=std::filesystem::path(*getEnvironmentVariable("LF_NOMINAL_OUT"));
    for(uint32_t reverse=0;reverse<2;++reverse)
    for(uint32_t configuration=0;configuration<4;++configuration)
    {
        // Native Go plus partial edge cells and size-one (one pixel, three channels) cells.
        uint2 dim=configuration==0 ? uint2(1440,2560) : uint2(79,43);
        uint32_t requestedSize=configuration==0 ? 0u : configuration==1 ? 7u : configuration==2 ? 1u : 32u;
        auto lf=makeLF(dim,reverse!=0);Tables tables(ctx,lf);
        auto c=LFEPICells::build(dim.x,dim.y,lf.getParams().viewCount,requestedSize,tables.views);
        uint32_t stride=3u*dim.x;
        if(configuration==0) EXPECT_EQ(c.size,5u);
        // Independently gather every cell's physical candidates and minimize a
        // floating-point center distance. Also verify every prefix bit literally.
        uint64_t tableFailures=0;
        for(uint32_t view=0;view<lf.getParams().viewCount;++view)
        for(uint32_t cy=0;cy<c.rows;++cy)
        for(uint32_t cx=0;cx<c.columns;++cx)
        {
            uint32_t best=UINT32_MAX;double bestDistance=std::numeric_limits<double>::infinity();
            for(uint32_t y=cy*c.size;y<std::min(dim.y,(cy+1)*c.size);++y)
            for(uint32_t n=cx*3*c.size;n<std::min(stride,(cx+1)*3*c.size);++n)
            {
                uint32_t id=y*stride+n;if(tables.view(id)!=view)continue;
                double dx=(double(n)+.5)/3.0-(double(cx)+.5)*c.size;
                double dy=double(y)+.5-(double(cy)+.5)*c.size;
                // Exact integer tie handling avoids roundoff changing equal centers.
                double distance=std::round(36.0*(dx*dx+dy*dy));
                if(distance<bestDistance){best=id;bestDistance=distance;}
            }
            uint32_t index=(view*c.rows+cy)*c.columns+cx;
            tableFailures+=c.representatives[index]!=best;
            for(uint32_t cut=0;cut<=c.size;++cut)
            {
                bool expected=best!=UINT32_MAX && (best/stride)%c.size<cut;
                uint32_t mask=c.rowPrefixes[((view*c.rows+cy)*(c.size+1)+cut)*c.words+cx/32];
                tableFailures+=bool(mask&(1u<<(cx%32)))!=expected;
            }
        }
        EXPECT_EQ(tableFailures,0ull);
        std::vector<float4> guides,bands;std::vector<uint4> keys;
        const float slopes[]={0,.25f,-.25f,.5f,-.5f,1,-1,2,-2,4,-4,8,-8,16,-16,
            1.e20f,-1.e20f,std::numeric_limits<float>::max(),std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()};
        uint32_t state=12345;
        for(uint32_t i=0;i<2048;++i)
        {
            state=1664525u*state+1013904223u;uint32_t id=state%(stride*dim.y);
            if(i%8==0)id=0;if(i%8==1)id=stride*dim.y-1;
            float n=float(id%stride);if(i%3==1)n=std::nextafter(n,INFINITY);if(i%3==2)n=std::nextafter(n,-INFINITY);
            guides.push_back(float4(n,float(id/stride),0,slopes[i%20]));
            keys.push_back(uint4(id,state,i%3,i%9));
            const float radii[]={0,.0001f,1.f/3.f,1,7.5f,8,256};
            bands.push_back(float4(float((i/9)%17),float((i/97)%21),radii[(i/20)%7],0));
        }
        program(ctx,"representativeOracle",true,3,0);bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
        auto var=ctx["gNominal"];
        var["cellRepresentatives"]=upload(ctx,c.representatives);var["cellRowPrefixes"]=upload(ctx,c.rowPrefixes);
        var["cellSize"]=c.size;var["cellColumns"]=c.columns;var["cellRows"]=c.rows;var["cellWords"]=c.words;
        ctx["gCount"]=uint32_t(keys.size());ctx["guides"]=upload(ctx,guides);ctx["keys"]=upload(ctx,keys);ctx["bands"]=upload(ctx,bands);
        ctx.allocateStructuredBuffer("result",uint32_t(keys.size()));ctx.allocateStructuredBuffer("selectedIDs",uint32_t(keys.size())*8u);
        for(uint32_t base=0;base<keys.size();base+=32)
        {ctx["gBase"]=base;ctx.runProgram(uint3(32,1,1));ctx.getRenderContext()->submit(true);}
        auto results=ctx.readBuffer<uint4>("result");uint64_t failures=0;for(auto r:results)failures+=r.x;
        EXPECT_EQ(failures,0ull);
        std::string tag="cells-"+std::to_string(reverse)+"-"+std::to_string(c.size);
        save(folder/(tag+".results.u32"),results);save(folder/(tag+".ids.u32"),ctx.readBuffer<uint32_t>("selectedIDs"));
        if(configuration==1 && reverse==0)
        {
            // Distribution check over a known zero-disparity pool. Reuse the
            // selector-only entry so the repeated draws don't repeat the oracle.
            const uint32_t draws=8192,target=(dim.y/2)*stride+stride/2;
            std::vector<uint32_t> pool;
            for(uint32_t id:c.representatives)
                if(id!=UINT32_MAX && id!=target && std::abs(int(id/stride)-int(target/stride))<=20 &&
                    std::abs(int(tables.view(id))-int(tables.view(target)))<=16)pool.push_back(id);
            EXPECT_GT(pool.size(),size_t(8));
            guides.assign(draws,float4(float(target%stride),float(target/stride),0,0));
            bands.assign(draws,float4(16,20,256,0));keys.clear();
            for(uint32_t i=0;i<draws;++i)keys.push_back(uint4(target,i,i%3,3));
            program(ctx,"selectOnly",true,3,0);bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
            var=ctx["gNominal"];var["cellRepresentatives"]=upload(ctx,c.representatives);
            var["cellRowPrefixes"]=upload(ctx,c.rowPrefixes);var["cellSize"]=c.size;
            var["cellColumns"]=c.columns;var["cellRows"]=c.rows;var["cellWords"]=c.words;
            ctx["gCount"]=draws;ctx["guides"]=upload(ctx,guides);ctx["keys"]=upload(ctx,keys);ctx["bands"]=upload(ctx,bands);
            ctx.allocateStructuredBuffer("result",draws);ctx.allocateStructuredBuffer("selectedIDs",draws*8);
            ctx.runProgram(uint3(draws,1,1));auto ids=ctx.readBuffer<uint32_t>("selectedIDs");
            std::vector<uint32_t> histogram(stride*dim.y,0);uint64_t invalid=0;
            for(uint32_t i=0;i<draws;++i)for(uint32_t k=0;k<3;++k)
            {uint32_t id=ids[i*8+k];if(id<histogram.size())++histogram[id];else ++invalid;}
            double expected=double(draws)*3.0/double(pool.size()),chiSquared=0;uint32_t found=0;
            for(uint32_t id:pool){double delta=histogram[id]-expected;chiSquared+=delta*delta/expected;found+=histogram[id];}
            EXPECT_EQ(invalid,0ull);EXPECT_EQ(found,draws*3);
            EXPECT_LT(chiSquared,double(pool.size())+8.0*std::sqrt(2.0*pool.size()));
            save(folder/"cells-frequency-histogram.u32",histogram);
        }
    }
}
GPU_TEST(LightFieldEPINominalValidate)
{
    auto folder=getEnvironmentVariable("LF_NOMINAL_OUT");FALCOR_CHECK(folder.has_value(),"LF_NOMINAL_OUT required");
    for(uint32_t reverse=0;reverse<2;++reverse)
    {
        const bool fast=getEnvironmentVariable("LF_NOMINAL_FAST").has_value();
        auto lf=makeLF(uint2(1440,2560),reverse!=0);Tables tables(ctx,lf);
        // Invalid packing properties must fail explicitly, not truncate the support.
        {
            auto offsets=tables.offsets,addresses=tables.addresses;std::vector<uint32_t> tiles;
            offsets[1]=offsets[0]+256u;
            EXPECT_THROW(lf.buildEPINominalRankTiles(offsets,addresses,tiles));
            offsets=tables.offsets;
            for(uint32_t i=0;i<4u;++i)
            {
                uint32_t at=offsets[0]+i,shift=16u*(at%2u);
                addresses[at/2u]=(addresses[at/2u]&~(65535u<<shift))|(i<<shift);
            }
            EXPECT_THROW(lf.buildEPINominalRankTiles(offsets,addresses,tiles));
        }
        auto base=std::filesystem::path(*folder)/((fast?"fast-order":"order")+std::to_string(reverse));
        save(base.string()+".offsets.u32",tables.offsets);save(base.string()+".addresses.u32",tables.addresses);save(base.string()+".views.u32",tables.views);
        const uint32_t native=3u*1440u*2560u;
        uint64_t failures=0;
        if(!fast) {
            program(ctx,"mapOracle");bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
            ctx.allocateStructuredBuffer("result",native);ctx.runProgram(uint3(65536,div_round_up(native,65536u),1));
            for(auto r:ctx.readBuffer<uint4>("result")) failures+=r.x;
            EXPECT_EQ(failures,0ull);
        }
        // Input triples: guide(float4), key(uint4), band(float4), independent of table construction.
        std::ifstream file(std::filesystem::path(*folder)/(fast?"frequency.bin":"cases.bin"),std::ios::binary);uint32_t count=0;file.read((char*)&count,4);
        FALCOR_CHECK(count>0 && count<200000,"Invalid nominal fixture");
        std::vector<float4> guides(count),bands(count);std::vector<uint4> keys(count);
        for(uint32_t i=0;i<count;++i) {file.read((char*)&guides[i],16);file.read((char*)&keys[i],16);file.read((char*)&bands[i],16);}
        FALCOR_CHECK(file.good(),"Truncated fixture");
        program(ctx,fast?"selectOnly":"oracle");bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
        ctx["gCount"]=count;ctx["guides"]=upload(ctx,guides);ctx["keys"]=upload(ctx,keys);ctx["bands"]=upload(ctx,bands);
        ctx.allocateStructuredBuffer("result",count);ctx.allocateStructuredBuffer("selectedIDs",8u*count);
        if(fast) ctx.runProgram(uint3(65536,div_round_up(count,65536u),1));
        else for(uint32_t caseBase=0;caseBase<count;caseBase+=128u)
        {
            ctx["gBase"]=caseBase;
            ctx.runProgram(uint3(std::min(128u,count-caseBase),1,1));
            ctx.getRenderContext()->submit(true); // Bound exhaustive wide-row dispatch duration.
        }
        auto results=ctx.readBuffer<uint4>("result");failures=0;for(auto r:results)failures+=r.x;
        save(base.string()+".results.u32",results);save(base.string()+".ids.u32",ctx.readBuffer<uint32_t>("selectedIDs"));
        EXPECT_EQ(failures,0ull);
        if(tables.m && !fast)
        {
            program(ctx,"rowCullOracle");bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
            ctx["gCount"]=count;ctx["guides"]=upload(ctx,guides);ctx["keys"]=upload(ctx,keys);ctx["bands"]=upload(ctx,bands);
            ctx.allocateStructuredBuffer("result",count);ctx.runProgram(uint3(count,1,1));
            auto stats=ctx.readBuffer<uint4>("result");uint64_t missed=0;for(auto x:stats)missed+=x.x;
            EXPECT_EQ(missed,0ull);save(base.string()+".row-culling.u32",stats);
        }
    }
}
GPU_TEST(LightFieldEPINominalRankTiles)
{
    FALCOR_CHECK(getEnvironmentVariable("LF_NOMINAL_TILES").has_value(),"LF_NOMINAL_TILES required");
    auto folder=std::filesystem::path(*getEnvironmentVariable("LF_NOMINAL_OUT"));
    for(uint32_t reverse=0;reverse<2;++reverse)
    {
        auto lf=makeLF(uint2(1440,2560),reverse!=0);Tables tables(ctx,lf);
        program(ctx,"rankOracle");bindLF(ctx,lf);tables.bind(ctx["gNominal"]);
        uint32_t groups=2560u*66u;
        ctx.allocateStructuredBuffer("result",groups);ctx.runProgram(uint3(65536,div_round_up(groups,65536u),1));
        auto results=ctx.readBuffer<uint4>("result");uint64_t failures=0;
        for(auto r:results)failures+=r.x;
        save(folder/("rank-order"+std::to_string(reverse)+".u32"),results);
        EXPECT_EQ(failures,0ull);
    }
    program(ctx,"cutOracle");ctx["gCount"]=1048576u;
    ctx.allocateStructuredBuffer("result",1048576u);ctx.runProgram(uint3(65536,16,1));
    auto results=ctx.readBuffer<uint4>("result");uint64_t failures=0;
    for(auto r:results)failures+=r.x;
    save(folder/"cut-oracle.u32",results);EXPECT_EQ(failures,0ull);
}
GPU_TEST(LightFieldEPINominalRowMaskProfile)
{
    // Compute-only replay of saved guide disparities, no scene transport/render.
    const auto out=std::filesystem::path(getEnvironmentVariable("LF_NOMINAL_OUT").value());
    const uint32_t radius=uint32_t(std::stoul(getEnvironmentVariable("LF_NOMINAL_PROFILE_V").value_or("4")));
    auto lf=makeLF(uint2(1440,2560),true);Tables tables(ctx,lf);
    const uint32_t native=3u*1440u*2560u;
    std::ifstream file(getEnvironmentVariable("LF_NOMINAL_GUIDES").value(),std::ios::binary);
    std::vector<float4> guides(native);file.read((char*)guides.data(),guides.size()*sizeof(float4));
    FALCOR_CHECK(file.good(),"Missing native profile guides");auto guideBuffer=upload(ctx,guides);
    struct Kernel{uint32_t tile;ref<ComputeState> state;ref<ProgramVars> vars;ref<Buffer> output;};
    std::vector<Kernel> kernels;
    for(uint32_t tile:{0u,4u,8u})
    {
        program(ctx,"profile",true,2,int(tile));bindLF(ctx,lf);
        ctx["gWorkCount"]=native;ctx["guides"]=guideBuffer;
        auto direct=ctx["gDirect"];tables.bind(direct["nominal"]);
        if(tile){std::vector<uint32_t> masks;lf.buildEPINominalRowMasks(tables.views,tile,masks);direct["nominal"]["rowMasks"]=upload(ctx,masks);}
        direct["neighborCount"]=6u;direct["viewRadius"]=float(radius);direct["rowRadius"]=20u;direct["residualRadius"]=1.f;
        auto output=ctx.getDevice()->createStructuredBuffer(4u,8u*native,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess);
        ctx["selectedIDs"]=output;auto state=ComputeState::create(ctx.getDevice());state->setProgram(ref<Program>(ctx.getProgram()));
        kernels.push_back({tile,state,ref<ProgramVars>(ctx.getVars()),output});
    }
    auto render=ctx.getRenderContext();auto query=QueryHeap::create(ctx.getDevice(),QueryHeap::Type::Timestamp,12u);
    auto readback=ctx.getDevice()->createBuffer(96u,ResourceBindFlags::None,MemoryType::ReadBack);
    auto dispatch=[&](Kernel& k){render->dispatch(k.state.get(),k.vars.get(),uint3(1024,div_round_up(native,65536u),1));};
    auto start=std::chrono::steady_clock::now();
    do{for(auto& k:kernels)dispatch(k);render->submit(true);}while(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<2.);
    std::ofstream csv(out/"profile.csv");csv<<"tile,block,position,ms\n"<<std::setprecision(12);
    for(uint32_t block=0;block<12u;++block)
    {
        for(uint32_t pos=0;pos<6u;++pos)
        {
            uint32_t arm=((pos<3u?pos:5u-pos)+block)%3u;
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(query->getGfxQueryPool(),2u*pos);
            dispatch(kernels[arm]);dispatch(kernels[arm]);
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(query->getGfxQueryPool(),2u*pos+1u);
        }
        render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(query->getGfxQueryPool(),0,12,readback->getGfxBufferResource(),0);
        render->submit(true);uint64_t ticks[12];readback->getBlob(ticks,0,sizeof(ticks));
        for(uint32_t pos=0;pos<6u;++pos){uint32_t arm=((pos<3u?pos:5u-pos)+block)%3u;
            csv<<kernels[arm].tile<<','<<block<<','<<pos<<','<<double(ticks[2*pos+1]-ticks[2*pos])*ctx.getDevice()->getGpuTimestampFrequency()/2.<<'\n';}
    }
    std::vector<uint32_t> expected(8u*native),actual(8u*native);
    kernels[0].output->getBlob(expected.data(),0,expected.size()*4u);
    std::ofstream checks(out/"native-id-parity.txt");
    for(uint32_t arm=1u;arm<3u;++arm)
    {
        kernels[arm].output->getBlob(actual.data(),0,actual.size()*4u);
        uint64_t differences=0;for(size_t i=0;i<actual.size();++i)differences+=uint64_t(actual[i]!=expected[i]);
        EXPECT_EQ(differences,0ull);checks<<kernels[arm].tile<<' '<<differences<<' '<<actual.size()<<'\n';
    }
}

GPU_TEST(LightFieldEPINominalProfile)
{
    auto folder=getEnvironmentVariable("LF_NOMINAL_OUT");FALCOR_CHECK(folder.has_value(),"LF_NOMINAL_OUT required");
    const auto out=std::filesystem::path(*folder);
    auto lf=makeLF(uint2(1440,2560),true);auto p=lf.getParams();Tables tables(ctx,lf);
    const uint32_t native=3u*1440u*2560u;
    std::ifstream f(out/"profile-guides.f32",std::ios::binary);std::vector<float4> guides(native);
    f.read((char*)guides.data(),guides.size()*sizeof(float4));FALCOR_CHECK(f.good(),"Missing native profile guides");
    for(uint32_t i=0;i<native;++i) guides[i].z=float(tables.view(i))-32.5f;
    auto guideBuffer=upload(ctx,guides);
    const bool compare=getEnvironmentVariable("LF_NOMINAL_COMPARE").has_value();
    // Ordinary production EPI uses raw-bin indexed/arithmetic lookup and group metadata.
    std::vector<LFGroup> groups(native);std::vector<uint32_t> groupIDs(native);
    for(uint32_t i=0;i<native;++i){groups[i].members=uint3(i,~0u,~0u);groups[i].count=1;groups[i].view=tables.view(i);groupIDs[i]=i;}
    auto groupBuffer=upload(ctx,groups),groupIDBuffer=upload(ctx,groupIDs);
    std::vector<uint32_t> rawOffsets,rawStripes;lf.buildEPIRowIndex(rawOffsets,rawStripes);
    auto offsetBuffer=upload(ctx,rawOffsets),stripeBuffer=upload(ctx,rawStripes);
    auto inverse=lf.certifyEPIInverse();std::vector<uint32_t> occRows,occMasks;lf.buildEPIOccupiedPeriods(inverse.stripeGuard,occRows,occMasks);
    auto occRowBuffer=upload(ctx,occRows),occMaskBuffer=upload(ctx,occMasks);
    struct Kernel{const char* name;ref<ComputeState> state;ref<ProgramVars> vars;ref<Buffer> output;};std::vector<Kernel> kernels;
    for(uint32_t mode=0;mode<3;++mode)
    {
        program(ctx,"profile",compare || mode==0,compare?int(mode):-1);bindLF(ctx,lf);ctx["gCount"]=native;ctx["gWorkCount"]=native;ctx["guides"]=guideBuffer;
        if(compare || mode==0)
        {
            auto direct=ctx["gDirect"];tables.bind(direct["nominal"],!compare || mode==2);
            direct["neighborCount"]=6u;direct["viewRadius"]=4.f;direct["rowRadius"]=1u;direct["residualRadius"]=8.f;
        }
        else
        {
            auto n=ctx["gNeighbors"];n["lf"]["params"].setBlob(p);n["lf"]["camera"].setBlob(lf.getCameraSnapshot());
            n["targetGroups"]=groupIDBuffer;n["groups"]=groupBuffer;n["epiPrimaryGuide"]=guideBuffer;n["angularRadius"]=4u;
            auto epi=n["epi"];epi["rowOffsets"]=offsetBuffer;epi["stripes"]=stripeBuffer;
            epi["neighborCount"]=6u;epi["viewBudget"]=8u;epi["rowRadius"]=1u;epi["sigmaX"]=1.f;epi["sigmaY"]=1.f;
            epi["distanceCutoff"]=0.f;epi["uniformScore"]=true;epi["arithmeticLookup"]=mode==2;
            epi["stripeGuard"]=inverse.stripeGuard;epi["periodSteps"]=inverse.periodSteps;epi["inversePitch"].setBlob(inverse.inversePitch);
            epi["periodRowWords"]=occRowBuffer;epi["periodMasks"]=occMaskBuffer;
        }
        auto output=ctx.getDevice()->createStructuredBuffer(4u,8u*native,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess);
        ctx["selectedIDs"]=output;auto state=ComputeState::create(ctx.getDevice());state->setProgram(ref<Program>(ctx.getProgram()));
        kernels.push_back({compare ? (mode==0?"nominal-csr":mode==1?"nominal-shared":"nominal-tiles") :
            (mode==0?"nominal-csr":mode==1?"nominal-epi-indexed":"nominal-epi-arithmetic"),state,ref<ProgramVars>(ctx.getVars()),output});
    }
    auto render=ctx.getRenderContext();auto queries=QueryHeap::create(ctx.getDevice(),QueryHeap::Type::Timestamp,12u);
    auto readback=ctx.getDevice()->createBuffer(96u,ResourceBindFlags::None,MemoryType::ReadBack);
    auto dispatch=[&](Kernel& k){render->dispatch(k.state.get(),k.vars.get(),uint3(1024,div_round_up(native,65536u),1));};
    auto start=std::chrono::steady_clock::now();do{for(auto& k:kernels)dispatch(k);render->submit(true);}while(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<2.);
    std::ofstream csv(out/"profile.csv");csv<<"arm,block,position,ms\n"<<std::setprecision(12);
    for(uint32_t block=0;block<12;++block)
    {
        for(uint32_t pos=0;pos<6;++pos)
        {
            uint32_t arm=((pos<3?pos:5u-pos)+block)%3u;
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(queries->getGfxQueryPool(),2u*pos);
            dispatch(kernels[arm]);dispatch(kernels[arm]);
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(queries->getGfxQueryPool(),2u*pos+1u);
        }
        render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(queries->getGfxQueryPool(),0,12,readback->getGfxBufferResource(),0);
        render->submit(true);uint64_t ticks[12];readback->getBlob(ticks,0,sizeof(ticks));
        for(uint32_t pos=0;pos<6;++pos){uint32_t arm=((pos<3?pos:5u-pos)+block)%3u;
            csv<<kernels[arm].name<<','<<block<<','<<pos<<','<<double(ticks[2*pos+1]-ticks[2*pos])*ctx.getDevice()->getGpuTimestampFrequency()/2.<<'\n';}
    }
    for(auto& k:kernels){std::vector<uint32_t> ids(8u*native);k.output->getBlob(ids.data(),0,ids.size()*4u);save(out/(std::string(k.name)+".ids.u32"),ids);}
}
}
