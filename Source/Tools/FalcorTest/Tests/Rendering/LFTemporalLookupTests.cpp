// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <fstream>
#include <iomanip>
#include <chrono>

namespace Falcor
{
GPU_TEST(LightFieldTemporalArithmeticLookup)
{
    auto path=getEnvironmentVariable("LF_TEMPORAL_LOOKUP_REPLAY");
    if(!path) { ctx.skip("Set LF_TEMPORAL_LOOKUP_REPLAY to saved queries.bin"); return; }
    std::ifstream file(*path,std::ios::binary);uint4 header;
    file.read(reinterpret_cast<char*>(&header),sizeof(header));
    FALCOR_CHECK(file.good()&&header.x>0&&header.x<1000000,"Invalid temporal replay fixture");
    std::vector<uint4> packets(header.x);file.read(reinterpret_cast<char*>(packets.data()),packets.size()*sizeof(uint4));
    FALCOR_CHECK(file.good(),"Truncated temporal fixture");
    LFParams p;p.representation=1;p.frameDim=uint2(header.y,header.z);p.filter=0;p.reverseViews=header.w;
    p.filterRow2.x*=p.reverseViews?-1.f:1.f;p.filterRow2.y*=p.reverseViews?-1.f:1.f;
    auto dev=ctx.getDevice();auto render=ctx.getRenderContext();
    auto input=dev->createStructuredBuffer(sizeof(uint4),header.x,ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,packets.data());
    auto sg=SampleGenerator::create(dev,SAMPLE_GENERATOR_TINY_UNIFORM);
    const bool profile=getEnvironmentVariable("LF_TEMPORAL_LOOKUP_PROFILE").has_value();
    uint32_t work=profile?3u*header.y*header.z:header.x;
    struct Kernel{ref<ComputeState> state;ref<ProgramVars> vars;ref<Buffer> output;};
    std::vector<Kernel> kernels;std::vector<uint4> reference, referenceProfile, referenceSA;
    auto folder=std::filesystem::path(*path).parent_path();
    for(uint32_t mode=0;mode<6;++mode)
    {
        auto defs=sg->getDefines();defs.add("TEMPORAL_LOOKUP_MODE",std::to_string(mode));
        defs.add("LF_TEMPORAL_FAST_SCORE",mode>=4?"1":"0");
        ctx.createProgram("Tests/Rendering/LFTemporalLookupTests.cs.slang","main",defs,SlangCompilerFlags::FloatingPointModePrecise);
        ctx["gLF"]["params"].setBlob(p);ctx["queries"]=input;ctx["gCount"]=header.x;ctx["gWorkCount"]=work;
        sg->bindShaderData(ctx.vars().getRootVar());
        auto output=dev->createStructuredBuffer(sizeof(uint4),work,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess,MemoryType::DeviceLocal);
        ctx["results"]=output;
        auto state=ComputeState::create(dev);state->setProgram(ref<Program>(ctx.getProgram()));
        kernels.push_back({state,ref<ProgramVars>(ctx.getVars()),output});
        render->dispatch(state.get(),kernels.back().vars.get(),uint3(1024,div_round_up(work,65536u),1));
        auto rb=dev->createBuffer(size_t(header.x)*sizeof(uint4),ResourceBindFlags::None,MemoryType::ReadBack);
        render->copyBufferRegion(rb.get(),0,output.get(),0,size_t(header.x)*sizeof(uint4));render->submit(true);
        std::vector<uint4> values(header.x);rb->getBlob(values.data(),0,values.size()*sizeof(uint4));
        std::ofstream save(folder/("gpu-mode-"+std::to_string(mode)+(profile?"-profile":"")+".u32"),std::ios::binary);
        save.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(uint4));
        if(mode==0)reference=values;
        if(mode==1)referenceProfile=values;
        if(mode==3)referenceSA=values;
        if(mode>=4)for(size_t i=0;i<values.size();++i)
        {
            const auto expected=(mode==4?referenceProfile:referenceSA)[i];
            EXPECT_EQ(values[i].x,expected.x)<<"query="<<i;
            EXPECT_EQ(values[i].y,expected.y)<<"query="<<i;
            EXPECT_EQ(values[i].z,expected.z)<<"query="<<i;
        }
        if(mode==1)for(size_t i=0;i<values.size();++i)EXPECT_EQ(values[i].x,reference[i].x)<<"query="<<i;
        if(mode==1||mode==3)for(auto v:values)EXPECT_LE(v.y,mode==1?18u:30u);
    }
    if(!profile)return;
    auto heap=QueryHeap::create(dev,QueryHeap::Type::Timestamp,8);
    auto rb=dev->createBuffer(8*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::ReadBack);
    auto dispatch=[&](uint32_t mode){auto& k=kernels[mode];render->dispatch(k.state.get(),k.vars.get(),uint3(1024,div_round_up(work,65536u),1));};
    auto start=std::chrono::steady_clock::now();
    do{for(uint32_t a=0;a<4;++a)dispatch(a);render->submit(true);}
    while(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<1.);
    std::ofstream csv(folder/"gpu-profile.csv");csv<<"block,position,mode,targets,ms\n"<<std::setprecision(12);
    for(uint32_t block=0;block<12;++block)
    {
        for(uint32_t pos=0;pos<4;++pos)
        {
            uint32_t mode=((block%2?3-pos:pos)+block)%4;
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(heap->getGfxQueryPool(),2*pos);
            dispatch(mode);
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(heap->getGfxQueryPool(),2*pos+1);
        }
        render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(heap->getGfxQueryPool(),0,8,rb->getGfxBufferResource(),0);
        render->submit(true);uint64_t ticks[8];rb->getBlob(ticks,0,sizeof(ticks));
        for(uint32_t pos=0;pos<4;++pos)
        {
            uint32_t mode=((block%2?3-pos:pos)+block)%4;
            double ms=double(ticks[2*pos+1]-ticks[2*pos])*dev->getGpuTimestampFrequency();
            csv<<block<<','<<pos<<','<<mode<<','<<work<<','<<ms<<'\n';
        }
        csv.flush();
    }
}

GPU_TEST(LightFieldTemporalFastCalibration)
{
    LFParams p;p.representation=1;p.frameDim=uint2(1440,2560);p.filter=0;
    auto dev=ctx.getDevice();auto render=ctx.getRenderContext();
    auto sg=SampleGenerator::create(dev,SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFTemporalLookupTests.cs.slang","calibration",sg->getDefines(),SlangCompilerFlags::FloatingPointModePrecise);
    sg->bindShaderData(ctx.vars().getRootVar());
    const uint32_t count=3u*p.frameDim.x*p.frameDim.y;
    ctx["gWorkCount"]=count;
    for(uint32_t reverse=0;reverse<2;++reverse)
    {
        p.reverseViews=reverse;ctx["gLF"]["params"].setBlob(p);
        uint4 zero(0);
        auto output=dev->createStructuredBuffer(sizeof(uint4),1,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess,MemoryType::DeviceLocal,&zero);
        ctx["results"]=output;
        auto state=ComputeState::create(dev);state->setProgram(ref<Program>(ctx.getProgram()));
        render->dispatch(state.get(),ctx.getVars(),uint3(1024,div_round_up(count,65536u),1));
        auto rb=dev->createBuffer(sizeof(uint4),ResourceBindFlags::None,MemoryType::ReadBack);
        render->copyBufferRegion(rb.get(),0,output.get(),0,sizeof(uint4));render->submit(true);
        uint4 result;rb->getBlob(&result,0,sizeof(result));
        EXPECT_EQ(result.x,0u)<<"reverse="<<reverse<<" first/last mismatch="<<result.y;
    }
}
}
