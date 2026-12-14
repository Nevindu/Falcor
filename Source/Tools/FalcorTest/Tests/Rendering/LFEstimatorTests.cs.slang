// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFEstimator;
import ReSTIRPathTracing.LightFieldTypes;
import ReSTIRPathTracing.PathReservoir;
import Utils.Sampling.SampleGenerator;
RWStructuredBuffer<float4> result;

// Enumerate every possible final winner using the production reservoir
// normalization, then compare its probability-weighted output with shading
// the candidates conditionally. Includes empty slots and non-finite weights.
[numthreads(64, 1, 1)]
void decoupledRGB(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x, count = test % 7;
    float3 f[7]; float w[7];
    float sum = 0.f;
    float3 color = 0.f;
    for (uint i = 0; i <= count; ++i)
    {
        f[i] = float3(1 + i * 3, 1 + (i + test) % 4, 2 + i % 3);
        if ((test >> 3) % 3 == 1 && i % 2 == 1 || test >= 112) f[i] = 0.f;
        float h = PathRISState::toScalar(f[i]);
        float weight = h * float(1 + (test + 2 * i) % 9) / 7.f;
        if (test % 4 == 1 && i == 1) weight = asfloat(0x7f800000u);
        if (test % 4 == 2 && i == 2) weight = asfloat(0x7fc00000u);
        color += lfDecoupledContribution(f[i], h, weight);
        w[i] = isfinite(weight) ? weight : 0.f;
        sum += w[i];
    }
    color /= float(count + 1);
    float3 expected = 0.f;
    for (uint i = 0; i <= count; ++i)
    {
        if (w[i] <= 0.f) continue;
        PathReservoir selected = {};
        selected.integrand = f[i];
        selected.weight = sum / float(count + 1);
        selected.finalizeReservoirWeight();
        expected += (w[i] / sum) * (selected.integrand * selected.weight);
    }
    result[test] = float4(abs(color - expected), abs(PathRISState::toScalar(color) - sum / float(count + 1)));
}

// Exact finite-domain integration of final expansion, independent of the
// distribution that produced the post-reuse RGB reservoir. Include unequal
// anchor probabilities, domain measures/Jacobians, RGB targets, failed shifts,
// and a random zero-weight realization with compensating contribution weight.
[numthreads(1, 1, 1)]
void finalAnchor(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint n = 1 + test % 3, dest = (test / 3) % n, channel = (test / 9) % 3;
    uint failed = (test / 27) % 8;
    bool unequal = test >= 144;
    float3 masses = unequal ? float3(1, 3, 7) : float3(1);
    float totalMass = 0.f;
    for (uint a = 0; a < n; ++a) totalMass += masses[a];
    float value = 0.f, integral = 0.f;
    for (uint k = 0; k < 4; ++k)
    {
        float measure[3]; float3 f[3]; float h[3];
        for (uint a = 0; a < n; ++a)
        {
            measure[a] = .5f + float((k + a * 2) % 5);
            f[a] = float3((k+a)%3, 1+(k*2+a)%4, 2+(k+a*3)%7);
            h[a] = PathRISState::toScalar(f[a]);
        }
        integral += measure[dest] * f[dest][channel];
        for (uint a = 0; a < n; ++a)
        {
            float alpha = masses[a] / totalMass;
            // Four outcomes with different, normalized source probabilities.
            float q = float(1 + (k+a)%4) / 10.f;
            float aliveProbability = .5f + .1f * float(a);
            for (uint alive = 0; alive < 2; ++alive)
            {
                float probability = alive != 0 ? aliveProbability : 1.f - aliveProbability;
                float W = alive != 0 ? measure[a] / (q * aliveProbability) : 0.f;
                bool supported = a == dest || (failed & (1u << (a + dest - 1u))) == 0;
                float J = supported ? measure[dest] / measure[a] : 0.f;
                float reverse = 0.f;
                for (uint b = 0; b < n; ++b)
                    if (b != a)
                    {
                        bool edge = (failed & (1u << (a+b-1u))) == 0;
                        reverse += lfAnchorReverseCompensation(h[a], edge ? h[b]*measure[b]/measure[a] : 0.f, n);
                    }
                float factor = lfFinalAnchorCoefficient(h[a], h[dest] * J, reverse, n, alpha, a == dest);
                value += alpha * q * probability * f[dest][channel] * J * W * factor;
            }
        }
    }
    result[test] = float4(value, integral, n, channel);
}

// Exercise all production initial-candidate insertion paths and the 1/2/16/32
// tree reducer with different source densities, zero channel support, and RGB
// contributions that cannot be replaced with grayscale transport data.
[numthreads(64, 1, 1)]
void channelInitialTrees(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint counts[4] = {1, 2, 16, 32};
    uint count = counts[(test / 256) % 4];
    uint channel = (test / 1024) % 3;
    uint mode = test / 3072;
    uint targetID = 30 + channel;
    uint selectedChannel = PathRISState::initialTargetChannel(targetID);
    PathReservoir r = {};
    SampleGenerator rng = SampleGenerator(uint2(test, 0x43485249u), 29);
    float expected = 0.f;
    float errors = selectedChannel == channel ? 0.f : 1.f;
    for (uint remaining = count; remaining > 0; --remaining)
    {
        uint i = remaining - 1;
        PathRISState state = {};
        PathReconnectionInfo rc = {};
        rc.rcNextVertexBounceSeed = 1000 + i;
        for (uint j = 0; j < 3; ++j)
        {
            float3 c = float3(1 + (i + j) % 3, 2 + (2 * i + j) % 5, 3 + (i + 3 * j) % 7);
            if (mode == 1 && (i + j) % 2 == 0 || mode == 2) c[channel] = 0.f;
            if (mode == 3) c = 0.f;
            float density = float(1 + i + j) / float(count + 2);
            float u = sampleNext1D(rng);
            bool selected;
            if (j == 0) selected = state.addNEECandidate(u, rc, false, 1, c, 0.f, c, c, density, 1.f, 0, selectedChannel);
            else if (j == 1) selected = state.addBSDFHitCandidate(u, rc, 1, c, 0.f, c, c, density, 1.f, 0, selectedChannel);
            else selected = state.addPrimaryVisibleEmitterCandidate(u, c, density, selectedChannel);
            if (selected && any(abs(state.integrand - c * density) > 1e-6f)) errors += 1.f;
            expected += c[channel] / float(count);
        }
        // Tree metadata must follow the selected tree through the reduction.
        state.rcNextVertexBounceSeed = 1000 + i;
        LFSample sample;
        sample.targetID = targetID;
        sample.filterZ = float3(i, i + 1, -float(i));
        r = PathReservoir::accumulateLFTree(r, state, 2000 + i, sample, i, count, rng);
    }
    uint selected = r.initRandomSeed - 2000;
    errors += r.M != 1.f || r.lfSample.targetID != targetID || selected >= count ||
        r.rcNextVertexBounceSeed != 1000 + selected ||
        any(r.lfSample.filterZ != float3(selected, selected + 1, -float(selected))) ? 1.f : 0.f;
    result[test] = float4(r.integrand[channel] * r.weight, expected, errors, r.weight);
}

// Test the production initial-tree reducer, including empty proposals, unequal
// mixed-measure source densities, colored targets and selected camera metadata.
[numthreads(64, 1, 1)]
void initialTrees(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint counts[4] = {1, 2, 16, 32};
    uint count = counts[(test / 4096) % 4];
    uint mode = test / 16384;
    PathReservoir r = {};
    SampleGenerator rng = SampleGenerator(uint2(test, 0x54524545u), 17);
    for (uint remaining = count; remaining > 0; --remaining)
    {
        uint i = remaining - 1;
        float3 c = mode == 2 ? float3(1 + i % 3, 1 + i % 5, 1 + i % 7) : float3(0, 2, 4);
        if (mode == 3 || (mode == 1 && i % 3 == 0)) c = 0.f;
        PathRISState state = {};
        state.weight = PathRISState::toScalar(c);
        state.integrand = c * (float(i + 1) / float(count));
        state.rcNextVertexBounceSeed = 1000 + i;
        LFSample sample;
        sample.targetID = 713;
        sample.filterZ = float3(i, i + 1, -float(i));
        r = PathReservoir::accumulateLFTree(r, state, 2000 + i, sample, i, count, rng);
    }
    uint selected = r.initRandomSeed - 2000;
    bool valid = selected < count && r.M == 1.f && r.lfSample.targetID == 713 &&
        r.rcNextVertexBounceSeed == 1000 + selected &&
        all(r.lfSample.filterZ == float3(selected, selected + 1, -float(selected)));
    result[test] = float4(r.integrand * r.weight, valid ? 0.f : 1.f);
}

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint members = 1 + test % 3;
    uint channel = (test / 3) % 3;
    uint failures = (test / 9) % 8;
    bool unequal = (test / 72) != 0;
    float3 values = float3(0.f, 2.f, 4.f);
    float shared = PathRISState::toScalar(values);
    float3 weights = unequal ? float3(1, 3, 7) : float3(1);
    float sum = 0.f;
    for (uint a = 0; a < members; ++a) sum += weights[a];
    // Integrate the categorical choice exactly, including failed shifts.
    // A failed edge removes its forward term and adds reverse compensation.
    float expected = 0.f;
    uint destination = channel % members;
    for (uint a = 0; a < members; ++a)
    {
        bool supported = a == destination || (failures & (1u << (a + destination - 1))) == 0;
        float mis = 0.f;
        if (supported)
        {
            if (a != destination) mis = lfAnchorForwardMIS(shared, shared, members);
            else
            {
                mis = 1.f;
                for (uint b = 0; b < members; ++b)
                    if (b != a)
                        mis += lfAnchorReverseCompensation(shared, (failures & (1u << (a + b - 1))) == 0 ? shared : 0.f, members);
            }
        }
        float alpha = weights[a] / sum;
        PathReservoir source = {};
        source.integrand = values;
        source.weight = 1.f;
        source.M = 13.f; // Confidence is not an additional normalization.
        source.lfSample.targetID = destination;
        PathReservoir target = {};
        SampleGenerator rng = SampleGenerator(uint2(test, a), 42);
        target.merge(values, supported ? 1.f : 0.f, source, rng, mis * lfCategoricalCorrection(members, alpha), channel);
        target.finalizeReservoirWeight(channel);
        expected += alpha * target.integrand[channel] * target.weight;
    }
    result[test] = float4(expected, values[channel], members, failures);
}

[numthreads(1, 1, 1)]
void reuse(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint count = 1 + test % 16;
    uint channel = (test / 16) % 3;
    bool failed = (test / 48) % 2 != 0;
    bool fresh = test / 96 != 0;
    float3 values = float3(0, 2, 4);
    float expected = 0.f;
    // Integrate the unequal categorical selection and a 25% empty source
    // realization independently. Reverse density never observes that outcome.
    for (uint a = 0; a < 3; ++a) for (uint alive = 0; alive < 2; ++alive)
    {
        float alpha = float3(1, 3, 7)[a] / 11.f;
        float aliveProbability = alive != 0 ? 0.75f : 0.25f;
        float correction = fresh ? lfCategoricalCorrection(3, alpha) : 1.f;
        uint owning = fresh ? PathRISState::initialTargetChannel(a) : a;
        float sourceHat = PathRISState::target(values, owning);
        PathReservoir central = {}, source = {}, accumulated = {};
        central.integrand = values; central.weight = channel != 0 ? 1.f : 0.f; central.M = 17.f;
        source.integrand = values;
        source.weight = alive != 0 && sourceHat > 0.f ? 1.f / 0.75f : 0.f;
        source.M = 20.f;
        SampleGenerator rng = SampleGenerator(uint2(test, a), alive);
        float centralMIS = 1.f;
        for (uint i = 0; i < count; ++i)
        {
            bool supported = !failed || (i & 1) == 0;
            float reverseHat = supported ? sourceHat : 0.f;
            centralMIS += correction * lfPairReverseCompensation(values[channel], reverseHat, count);
            accumulated.merge(values, supported ? 1.f : 0.f, source, rng,
                correction * lfPairForwardMIS(sourceHat, values[channel], count), channel);
        }
        accumulated.merge(values, 1.f, central, rng, centralMIS, channel);
        accumulated.weight /= float(count + 1);
        accumulated.finalizeReservoirWeight(channel);
        expected += alpha * aliveProbability * accumulated.integrand[channel] * accumulated.weight;
    }
    result[test] = float4(expected, values[channel], count, fresh ? 1 : 0);
}
