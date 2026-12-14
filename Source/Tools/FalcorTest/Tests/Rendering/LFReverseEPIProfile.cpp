// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Core/API/GpuTimer.h"
#include "Core/API/QueryHeap.h"
#include "Core/API/GFXAPI.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>

namespace Falcor
{
GPU_TEST(LightFieldReverseEPISelectorComparison)
{
    auto path=getEnvironmentVariable("LF_REVERSE_EPI_COMPARE");
    if(!path) return;
    std::ifstream file(*path,std::ios::binary);
    FALCOR_CHECK(file.good(),"Cannot read selector fixture");
    uint32_t header[8]; file.read(reinterpret_cast<char*>(header),sizeof(header));
    FALCOR_CHECK(header[0]==0x52564550 && header[1]==1440 && header[2]==2560 && header[3]==8190,
        "Unsupported selector fixture");
    auto audit=getEnvironmentVariable("LF_EPI_ROUND_AUDIT");
    const uint32_t count=header[3],maximum=count*(audit?64u:16u);
    std::vector<float4> guides(count); std::vector<uint4> keys(count);
    for(uint32_t i=0;i<count;++i)
    {
        file.read(reinterpret_cast<char*>(&guides[i]),sizeof(float4));
        file.read(reinterpret_cast<char*>(&keys[i]),sizeof(uint4));
    }
    std::vector<uint32_t> rowOffsets(header[5]),runWords(header[4]*9u);
    file.read(reinterpret_cast<char*>(rowOffsets.data()),rowOffsets.size()*4);
    file.read(reinterpret_cast<char*>(runWords.data()),runWords.size()*4);
    FALCOR_CHECK(file.good(),"Truncated selector fixture");
    LightField lf; LightField::Options o;
    o.representation="DirectInterlaced"; o.repurposing=false;
    o.neighbors="JointSpatioAngular"; o.jointPoolBuilder="EPI";
    o.jointNeighborSelection="Weighted"; o.epiGuided=true; o.angularRefill=false;
    o.rounds=3; o.epiNeighbors=6; o.epiSourceViewBudget=8; o.epiRowRadius=1; o.angularRadius=4;
    lf.setOptions(o); lf.beginFrame(uint2(header[1],header[2]),*Camera::create());
    auto params=lf.getParams(); params.reverseViews=1;
    FALCOR_CHECK(params.lineCount==18.449f && params.tanTilt==.150359f && params.offset==5.4876f && params.viewCount==66,
        "Default calibration differs from audited native fixture");
    auto inverse=lf.certifyEPIInverse();
    std::vector<uint32_t> periodRows,periodMasks;
    lf.buildEPIOccupiedPeriods(inverse.stripeGuard,periodRows,periodMasks);
    auto upload=[&](const auto& values) {
        return ctx.getDevice()->createStructuredBuffer(sizeof(values[0]),uint32_t(values.size()),
            ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,values.data());
    };
    auto guideBuffer=upload(guides),keyBuffer=upload(keys),rowBuffer=upload(rowOffsets),runBuffer=upload(runWords);
    auto periodRowBuffer=upload(periodRows),periodMaskBuffer=upload(periodMasks);
    std::vector<uint32_t> dummy(1,0); auto dummyBuffer=upload(dummy);
    struct Arm { const char* name; bool reverse,uniform; float sigma; uint32_t rounds; uint32_t layout=0; };
    std::vector<Arm> arms={{"epi-g1",false,false,1.f,3},{"reverse-g1",true,false,1.f,3},
        {"epi-g4",false,false,4.f,3},{"reverse-g4",true,false,4.f,3},
        {"epi-uniform-r3",false,true,1.f,3},{"epi-uniform-r2",false,true,1.f,2}};
    auto order=getEnvironmentVariable("LF_REVERSE_EPI_PROFILE_ORDER");
    const bool timing=bool(order)||bool(audit);
    if(audit) arms={{"padded-r3",false,true,1.f,3,0},{"padded-r2",false,true,1.f,2,0},
        {"compact-r3",false,true,1.f,3,1},{"compact-r2",false,true,1.f,2,1},
        {"round-major-r3",false,true,1.f,3,2},{"round-major-r2",false,true,1.f,2,2}};
    if(order && *order=="reverse") std::reverse(arms.begin(),arms.end());
    auto folder=std::filesystem::path(*path).parent_path();
    if(audit) { folder=*audit; std::filesystem::create_directories(folder); }
    struct Kernel { Arm arm; ref<ComputeState> state; ref<ProgramVars> vars; ref<Buffer> output; };
    std::vector<Kernel> kernels;
    std::ofstream times;
    if(timing&&!audit) { times.open(folder/("timings-"+*order+".csv")); times<<"arm,queries,trial,ms,legacyMs\n"<<std::setprecision(12); }
    for(auto arm:arms)
    {
        auto defines=SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM)->getDefines();
        defines.add("LF_EPI_MULTIROUND","1"); defines.add("LF_SINGLETON_INTERLACED","1");
        defines.add("LF_EPI_UNIFORM_FAST",arm.uniform?"1":"0");
        defines.add("LF_EPI_ROUNDS",std::to_string(arm.rounds)); defines.add("LF_REUSE_SLOTS","6");
        defines.add("REVERSE_MODE",arm.reverse?"1":"0"); defines.add("REVERSE_DIAGNOSTICS",timing?"0":"1");
        if(audit) defines.add("LF_PROFILE_OUTPUT_LAYOUT",std::to_string(arm.layout));
        ctx.createProgram("Tests/Rendering/LFReverseEPIProfile.cs.slang","selectNeighbors",defines,SlangCompilerFlags::FloatingPointModePrecise);
        ctx["gLF"]["params"].setBlob(params);
        ctx["gEPI"]["sigmaX"]=arm.sigma; ctx["gEPI"]["sigmaY"]=arm.sigma;
        ctx["gEPI"]["uniformScore"]=arm.uniform; ctx["gEPI"]["distanceCutoff"]=0.f;
        ctx["gEPI"]["inversePitch"].setBlob(inverse.inversePitch);
        if(!arm.reverse)
        {
            ctx["gEPI"]["arithmeticLookup"]=true; ctx["gEPI"]["stripeGuard"]=inverse.stripeGuard;
            ctx["gEPI"]["periodSteps"]=inverse.periodSteps;
            ctx["gEPI"]["rowOffsets"]=dummyBuffer; ctx["gEPI"]["stripes"]=dummyBuffer;
            ctx["gEPI"]["periodRowWords"]=periodRowBuffer; ctx["gEPI"]["periodMasks"]=periodMaskBuffer;
        }
        else
        {
            ctx["runWords"]=runBuffer; ctx["rowRunOffsets"]=rowBuffer;
            ctx["gSlope"]=-66.f/18.449f;
            // Downward-rounded minimum from the exhaustive 2^23-value shader
            // log grid on this device/compiler; validated before this profile.
            ctx["gRaceFloor"]=-18.619081497192383f;
        }
        ctx["guides"]=guideBuffer; ctx["queryKeys"]=keyBuffer; ctx["gQueries"]=count;
        ctx.allocateStructuredBuffer("selectedIDs",maximum*18u);
        if(audit)
        {
            ctx["gWorkCount"]=count; ctx.runProgram(uint3(count,1,1));
            auto ids=ctx.readBuffer<uint32_t>("selectedIDs");
            const size_t elements=size_t(count)*(arm.layout==0?18u:arm.rounds*6u);
            std::ofstream idFile(folder/(std::string(arm.name)+".ids.u32"),std::ios::binary);
            idFile.write(reinterpret_cast<char*>(ids.data()),elements*4u);
            auto state=ComputeState::create(ctx.getDevice()); state->setProgram(ref<Program>(ctx.getProgram()));
            kernels.push_back({arm,state,ref<ProgramVars>(ctx.getVars()),ctx["selectedIDs"].getBuffer()});
            continue;
        }
        if(!timing)
        {
            ctx.allocateStructuredBuffer("diagnostics",count); ctx["gWorkCount"]=count;
            ctx.runProgram(uint3(count,1,1));
            auto ids=ctx.readBuffer<uint32_t>("selectedIDs"); auto counters=ctx.readBuffer<uint4>("diagnostics");
            std::ofstream idFile(folder/(std::string(arm.name)+".ids.u32"),std::ios::binary);
            idFile.write(reinterpret_cast<char*>(ids.data()),size_t(count)*18u*4u);
            std::ofstream counterFile(folder/(std::string(arm.name)+".counters.u32"),std::ios::binary);
            counterFile.write(reinterpret_cast<char*>(counters.data()),counters.size()*sizeof(uint4));
            FALCOR_CHECK(idFile.good() && counterFile.good(),"Cannot save selector validation results");
        }
        else
        {
            auto timer=GpuTimer::create(ctx.getDevice()); auto render=ctx.getRenderContext();
            auto timingQueries=QueryHeap::create(ctx.getDevice(),QueryHeap::Type::Timestamp,2);
            auto timingReadback=ctx.getDevice()->createBuffer(2u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::ReadBack);
            ctx["gWorkCount"]=maximum;
            // Compilation/uploads are outside timing. Precondition each arm for
            // one second, then warm and measure both dispatch sizes separately.
            auto start=std::chrono::steady_clock::now();
            do { ctx.runProgram(uint3(maximum,1,1)); render->submit(true); }
            while(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<1.);
            for(uint32_t queries:{count,maximum})
            {
                ctx["gWorkCount"]=queries;
                for(uint32_t warm=0;warm<12;++warm) { ctx.runProgram(uint3(queries,1,1)); render->submit(true); }
                for(uint32_t trial=0;trial<24;++trial)
                {
                    render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(timingQueries->getGfxQueryPool(),0);
                    timer->begin(); ctx.runProgram(uint3(queries,1,1)); timer->end();
                    render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(timingQueries->getGfxQueryPool(),1);
                    // Resolve directly to the readback buffer. Reusing GpuTimer's
                    // intermediate without its missing COPY_DEST transition can
                    // return the preceding sample; keep it only as a diagnostic.
                    render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(timingQueries->getGfxQueryPool(),0,2,
                        timingReadback->getGfxBufferResource(),0);
                    timer->resolve(); render->submit(true);
                    uint64_t ticks[2]; timingReadback->getBlob(ticks,0,sizeof(ticks));
                    const double ms=double(ticks[1]-ticks[0])*ctx.getDevice()->getGpuTimestampFrequency();
                    times<<arm.name<<','<<queries<<','<<trial<<','<<ms<<','<<timer->getElapsedTime()<<'\n';
                }
            }
            // Verify the timed, counter-free compilation too. Repeated queries
            // after the first block have independent seeds; the first block is
            // identical to the diagnostic validation input.
            auto ids=ctx.readBuffer<uint32_t>("selectedIDs");
            std::ofstream timedIDs(folder/(std::string(arm.name)+".timed-"+*order+".ids.u32"),std::ios::binary);
            timedIDs.write(reinterpret_cast<char*>(ids.data()),size_t(count)*18u*4u);
            FALCOR_CHECK(timedIDs.good(),"Cannot save timed selector IDs");
        }
    }
    if(audit)
    {
        // Both kernels are compiled and resident before paired comparisons.
        // Queue ABBA blocks before a single wait; a larger batch removes the
        // per-dispatch CPU/GPU idle gaps in the original measurement protocol.
        auto render=ctx.getRenderContext();
        const bool serial=bool(getEnvironmentVariable("LF_EPI_AUDIT_SERIAL"));
        const bool direct=bool(getEnvironmentVariable("LF_EPI_AUDIT_DIRECT"));
        auto rawQueries=QueryHeap::create(ctx.getDevice(),QueryHeap::Type::Timestamp,8);
        auto rawReadback=ctx.getDevice()->createBuffer(8u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::ReadBack);
        auto fixedResolve=ctx.getDevice()->createBuffer(8u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::DeviceLocal);
        auto fixedReadback=ctx.getDevice()->createBuffer(8u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::ReadBack);
        auto uncheckedResolve=ctx.getDevice()->createBuffer(8u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::DeviceLocal);
        auto uncheckedReadback=ctx.getDevice()->createBuffer(8u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::ReadBack);
        auto resolveAudit=[&](uint32_t first,uint32_t length) {
            auto offset=first*sizeof(uint64_t);
            render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(rawQueries->getGfxQueryPool(),first,length,
                rawReadback->getGfxBufferResource(),offset);
            // The explicit COPY_DEST transition is absent in GpuTimer::resolve.
            render->resourceBarrier(fixedResolve.get(),Resource::State::CopyDest);
            render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(rawQueries->getGfxQueryPool(),first,length,
                fixedResolve->getGfxBufferResource(),offset);
            render->copyResource(fixedReadback.get(),fixedResolve.get());
            render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(rawQueries->getGfxQueryPool(),first,length,
                uncheckedResolve->getGfxBufferResource(),offset);
            render->copyResource(uncheckedReadback.get(),uncheckedResolve.get());
        };
        const uint32_t orderOffset=order && *order=="reverse"?1u:0u;
        std::ofstream csv(folder/"paired.csv");
        csv<<"layout,rounds,queries,batch,block,position,msPerDispatch,legacyMsPerDispatch,fixedCopyMsPerDispatch,uncheckedCopyMsPerDispatch\n"<<std::setprecision(12);
        std::vector<ref<GpuTimer>> timers;
        for(uint32_t i=0;i<4;++i) timers.push_back(GpuTimer::create(ctx.getDevice()));
        auto dispatch=[&](Kernel& kernel,uint32_t n) {
            render->dispatch(kernel.state.get(),kernel.vars.get(),uint3((n+63u)/64u,1,1));
        };
        for(uint32_t layout=0;layout<3;++layout)
        {
            Kernel* pair[2]={};
            for(auto& kernel:kernels) if(kernel.arm.layout==layout) pair[kernel.arm.rounds-2]=&kernel;
            FALCOR_CHECK(pair[0] && pair[1],"Missing round-count comparison kernel");
            for(uint32_t n:{count,count*16u,maximum})
            {
                for(auto* kernel:pair) kernel->vars->getRootVar()["gWorkCount"]=n;
                auto start=std::chrono::steady_clock::now();
                do
                {
                    for(uint32_t k=0;k<16;++k) { dispatch(*pair[0],n); dispatch(*pair[1],n); }
                    render->submit(true);
                } while(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<1.);
                for(uint32_t batch:{1u,16u})
                for(uint32_t block=0;block<16;++block)
                {
                    uint32_t sequence[4]={0,1,1,0};
                    double elapsed[4]={};
                    uint64_t rawTicks[8]={};
                    uint64_t fixedTicks[8]={},uncheckedTicks[8]={};
                    for(uint32_t pos=0;pos<4;++pos)
                    {
                        auto& kernel=*pair[sequence[pos]^((block+orderOffset)&1u)];
                        if(direct) render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(rawQueries->getGfxQueryPool(),pos*2u);
                        timers[pos]->begin();
                        for(uint32_t repeat=0;repeat<batch;++repeat) dispatch(kernel,n);
                        timers[pos]->end();
                        if(direct) render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(rawQueries->getGfxQueryPool(),pos*2u+1u);
                        if(serial)
                        {
                            if(direct) resolveAudit(pos*2u,2);
                            timers[pos]->resolve(); render->submit(true); elapsed[pos]=timers[pos]->getElapsedTime();
                            if(direct)
                            {
                                rawReadback->getBlob(rawTicks+pos*2u,pos*2u*sizeof(uint64_t),2u*sizeof(uint64_t));
                                fixedReadback->getBlob(fixedTicks+pos*2u,pos*2u*sizeof(uint64_t),2u*sizeof(uint64_t));
                                uncheckedReadback->getBlob(uncheckedTicks+pos*2u,pos*2u*sizeof(uint64_t),2u*sizeof(uint64_t));
                            }
                        }
                    }
                    if(!serial)
                    {
                        if(direct) resolveAudit(0,8);
                        for(auto& timer:timers) timer->resolve();
                        render->submit(true);
                        for(uint32_t pos=0;pos<4;++pos) elapsed[pos]=timers[pos]->getElapsedTime();
                        if(direct)
                        {
                            rawReadback->getBlob(rawTicks,0,sizeof(rawTicks));
                            fixedReadback->getBlob(fixedTicks,0,sizeof(fixedTicks));
                            uncheckedReadback->getBlob(uncheckedTicks,0,sizeof(uncheckedTicks));
                        }
                    }
                    for(uint32_t pos=0;pos<4;++pos)
                    {
                        auto& kernel=*pair[sequence[pos]^((block+orderOffset)&1u)];
                        const double current=direct?double(rawTicks[pos*2u+1u]-rawTicks[pos*2u])*ctx.getDevice()->getGpuTimestampFrequency():elapsed[pos];
                        const double fixed=direct?double(fixedTicks[pos*2u+1u]-fixedTicks[pos*2u])*ctx.getDevice()->getGpuTimestampFrequency():elapsed[pos];
                        const double unchecked=direct?double(uncheckedTicks[pos*2u+1u]-uncheckedTicks[pos*2u])*ctx.getDevice()->getGpuTimestampFrequency():elapsed[pos];
                        csv<<layout<<','<<kernel.arm.rounds<<','<<n<<','<<batch<<','<<block<<','<<pos<<','
                           <<current/double(batch)<<','<<elapsed[pos]/double(batch)<<','<<fixed/double(batch)<<','<<unchecked/double(batch)<<'\n';
                    }
                }
            }
        }
        // Validate the whole largest dispatch, including independently seeded
        // repeats, across layouts and the first two rounds of both kernels.
        for(auto& kernel:kernels)
        {
            kernel.vars->getRootVar()["gWorkCount"]=maximum; dispatch(kernel,maximum); render->submit(true);
            auto ids=kernel.output->getElements<uint32_t>();
            const size_t elements=size_t(maximum)*(kernel.arm.layout==0?18u:kernel.arm.rounds*6u);
            std::ofstream largeIDs(folder/(std::string(kernel.arm.name)+".large.ids.u32"),std::ios::binary);
            largeIDs.write(reinterpret_cast<char*>(ids.data()),elements*4u);
            FALCOR_CHECK(largeIDs.good(),"Cannot save audited IDs");
        }
        FALCOR_CHECK(csv.good(),"Cannot save paired timings");
    }
    std::ofstream meta(folder/"gpu-settings.txt");
    meta<<"fixture queries "<<count<<"; repeated dispatch "<<maximum<<"\n"
        <<"run records "<<header[4]<<"; run bytes "<<runWords.size()*4<<"\n"
        <<"EPI occupancy bytes "<<(periodRows.size()+periodMasks.size())*4<<"\n"
        <<"stripe guard "<<inverse.stripeGuard<<"; period steps "<<inverse.periodSteps<<"\n"
        <<"Profile excludes index construction, uploads, compilation, paths, shifts and merging.\n";
}
}
