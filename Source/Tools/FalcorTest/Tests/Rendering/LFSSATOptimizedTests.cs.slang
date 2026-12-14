// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFSSAT;
import Utils.Sampling.SampleGenerator;
#if LF_SSAT_ENVELOPE
import ReSTIRPathTracing.LFSSATEnvelope;
#endif
LFNeighborhood gNeighbors;
uint gTargetCount;
RWStructuredBuffer<uint4> result;
RWByteAddressBuffer certificate;
uint gTestID;
float gShear;

[numthreads(64, 1, 1)]
void calibrationCertificate(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x + 65536u * tid.y;
    if (id >= gTargetCount) return;
    LightField lf = gNeighbors.lf;
    uint2 p = lf.pixel(id);
    float n = float(3u * p.x + lf.channel(id));
    float b = float(3u * p.y) * lf.params.tanTilt - lf.params.offset;
    float u = lf.view(p, lf.channel(id));
    float phase = .5f + (lf.params.reverseViews != 0 ? -u : u) / float(lf.params.viewCount);
    float period = round((n + b) / lf.params.lineCount - phase);
    float inverse = lf.params.lineCount * (period + phase) - b;
    float error = abs(inverse - n);
    certificate.InterlockedMax(0, asuint(error));
    if (error >= .015625f) certificate.InterlockedAdd(4, 1u);
    float angular = 12.f + float(id % 65536u) / 1024.f;
    if (exp(-angular * angular) != 0.f) certificate.InterlockedAdd(8, 1u);
}

[numthreads(16, 1, 1)]
void pruned(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint id = test < 6 ? min(test, gTargetCount - 1u) : test < 12 ? gTargetCount - 1u - min(test - 6u, gTargetCount - 1u) :
        (test * 104729u) % gTargetCount;
    LFNeighborhood n = gNeighbors;
    n.selectionSeed = 713u + 37u * test;
    float slopes[8] = {0.f, .25f, -.25f, 4.f, -4.f, 57.272953f, -17.430876f, 10.678019f};
    float2 shear = float2(slopes[test % 8], 0.f);
    LFJointPool a = n.buildJointPoolSSATPruned(id, shear);
    LFJointPool b = n.buildJointPoolSSATReference(id, shear);
    uint4 errors = 0;
    LFSSATQueries queries;
    queries.initialize(n.lf, n.coordinate(id), shear, 1u, n.ssatSpatialSigma, .5f);
    for (uint family = 0; family < 7; ++family)
    {
        if ((queries.validMask & (1u << family)) == 0) continue;
        int2 lo = max(queries.bases[family] - kLFSSATWindowRadius, 0);
        int2 hi = min(queries.bases[family] + kLFSSATWindowRadius, int2(n.lf.params.frameDim) - 1);
        for (int y = lo.y; y <= hi.y; ++y)
        {
            int4 ranges = queries.prunedRanges(n.lf, family, y);
            for (int x = 3 * lo.x; x <= 3 * hi.x + 2; ++x)
            {
                uint candidate = uint(y) * n.lf.params.frameDim.x * 3u + uint(x);
                float w = queries.familyWeight(family, n.coordinate(candidate), int2(x / 3, y));
                bool retained = (x >= ranges.x && x <= ranges.y) || (x >= ranges.z && x <= ranges.w);
#if LF_SSAT_UNIFORM
                errors.x += retained != queries.cutoffFamilyAllows(n.lf, family, int2(x / 3, y), uint(x % 3)) ? 1u : 0u;
#else
                errors.x += w > 0.f && !retained ? 1u : 0u;
#endif
                if (queries.firstVisit(family, int2(x / 3, y)))
                {
                    float3 q = n.coordinate(candidate);
                    int2 pixel = int2(x / 3, y);
                    float original = queries.weight(q, pixel);
                    float row = queries.horizontalShearRowWeight(y);
                    float angularWeights[7];
                    float upper = queries.weightUpperBound(q, pixel, row, angularWeights);
                    float optimized = queries.weightFromAngularRow(q, pixel, row, angularWeights);
                    errors.w += asuint(original) != asuint(optimized) || upper < original ? 1u : 0u;
                    if (original > 0.f)
                    {
                        float e = lfWeightedNeighborNumerator(candidate, id, n.selectionSeed);
                        float key = e / original;
                        LFNeighborPool probe = n.newPool(id);
                        probe.count = kLFPool;
                        probe.scores[0] = key * .5f;
                        errors.w += probe.rejectsWeightBound(e, upper) && !(key > probe.scores[0]) ? 1u : 0u;
                        // Rejecting equal lower keys would lose the ID tie break.
                        probe.scores[0] = e / upper;
                        errors.w += probe.rejectsWeightBound(e, upper) ? 1u : 0u;
                        probe.scores[0] = 0.f;
                        errors.w += probe.rejectsWeightBound(0.f, upper) ? 1u : 0u;
                        probe.count = kLFPool - 1u;
                        errors.w += probe.rejectsWeightBound(e, upper) ? 1u : 0u;
                    }
                }
            }
        }
    }
    for (uint r = 0; r < LF_WEIGHTED_ROUNDS; ++r)
    {
        uint idsA[kLFSlots], idsB[kLFSlots];
        for (uint s = 0; s < kLFSlots; ++s) idsA[s] = idsB[s] = kLFInvalid;
        SampleGenerator rng = SampleGenerator(uint2(id, 0x4e454947u), n.selectionSeed);
        n.drawPool(a.rounds[r], LF_REUSE_SLOTS, rng, idsA);
        n.drawPool(b.rounds[r], LF_REUSE_SLOTS, rng, idsB);
        for (uint s = 0; s < kLFSlots; ++s)
        {
            errors.y += idsA[s] != idsB[s] ? 1u : 0u;
            errors.z += idsA[s] != kLFInvalid ? 1u : 0u;
        }
    }
    result[test] = errors;
}

#if LF_SSAT_ENVELOPE
// Exercise every native panel address, including both view directions, query
// offsets and large positive/negative shear, including calibrated phase wraps.
[numthreads(64, 1, 1)]
void envelopeLayoutCertificate(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x + 65536u * tid.y;
    if (id >= gTargetCount) return;
    LFNeighborhood n = gNeighbors;
    float3 center = n.coordinate(id);
    float slopes[8] = {0.f, .25f, -.25f, 4.f, -4.f, 57.272953f, -17.430876f, 10.678019f};
    LFSSATQueries q;
    q.initialize(n.lf, center, float2(slopes[id % 8u], 0.f), 1u, 3.f, .5f);
    uint bad = 0;
    for (uint k = 0; k < 7; ++k) for (uint row = 0; row < 5; ++row)
    {
        int y = q.bases[k].y - 2 + int(row);
        if (y < 0 || y >= int(n.lf.params.frameDim.y)) continue;
        int4 r = q.prunedRanges(n.lf, k, y);
        bad += r.x <= r.y && r.z <= r.w ? 1u : 0u;
        bad += max(r.y - r.x + 1, r.w - r.z + 1) > 4 ? 1u : 0u;
    }
    if (bad != 0) certificate.InterlockedAdd(0, bad);
}

[numthreads(16, 1, 1)]
void envelopeAudit(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint id = test < 6 ? min(test, gTargetCount - 1u) : (test * 104729u) % gTargetCount;
    LFNeighborhood n = gNeighbors;
    float slopes[6] = {0.f, .25f, -17.430876f, 10.678019f, 57.272953f, -4.f};
    LFSSATQueries q;
    q.initialize(n.lf, n.coordinate(id), float2(slopes[test % 6u], 0.f), 1u, n.ssatSpatialSigma, .5f);
    LFSSATEnvelope envelope;
    envelope.initialize(n.lf, q, id, n.cachedGuidance, n.useCachedCoordinates);
    uint4 errors = 0;
    errors.w += envelope.validLayout ? 0u : 1u;
    for (uint k = 0; k < 7; ++k)
    {
        if ((q.validMask & (1u << k)) == 0) continue;
        int2 lo = max(q.bases[k] - 2, 0), hi = min(q.bases[k] + 2, int2(n.lf.params.frameDim) - 1);
        for (int y = lo.y; y <= hi.y; ++y) for (int x = lo.x; x <= hi.x; ++x) for (uint c = 0; c < 3; ++c)
        {
            uint candidate = n.lf.targetID(uint2(x, y), c);
            if (candidate == id) continue;
            float w = q.weight(n.coordinate(candidate), int2(x, y));
            float h = envelope.height(n.lf, q, candidate);
            errors.x += h < w ? 1u : 0u;
        }
    }
    // Independently sum the discrete masses, then delete labels shared by
    // overlapping families and repeat. This also exercises tiny residual tails.
    uint removed[6]; uint removedCount = 0;
    for (uint deletion = 0; deletion <= 6; ++deletion)
    {
        uint next = kLFInvalid;
        float oracleRows[35];
        for (uint row = 0; row < 35; ++row) oracleRows[row] = 0.f;
        for (uint j = 0; j < 35; ++j)
        {
            LFSSATEnvelopePiece piece = envelope.pieces[j];
            // Setup reuses angular evaluations. Check the stored main weights
            // against independent complete family-kernel evaluation, bitwise.
            if (deletion == 0)
            {
                if (piece.firstOffset() < piece.size())
                {
                    uint atom = piece.base + piece.firstOffset();
                    errors.y += asuint(piece.a) != asuint(q.familyWeight(j / 5u, n.coordinate(atom), int2(n.lf.pixel(atom)))) ? 1u : 0u;
                }
                if (piece.secondOffset() < piece.size())
                {
                    uint atom = piece.base + piece.secondOffset();
                    errors.y += asuint(piece.b) != asuint(q.familyWeight(j / 5u, n.coordinate(atom), int2(n.lf.pixel(atom)))) ? 1u : 0u;
                }
            }
            float sum = 0.f;
            for (uint candidate = piece.base; candidate <= piece.end(); ++candidate)
            {
                bool used = candidate == id;
                for (uint s = 0; s < removedCount; ++s) used = used || removed[s] == candidate;
                if (used) continue;
                sum += piece.height(candidate);
                if (next == kLFInvalid && piece.height(candidate) > 0.f) next = candidate;
            }
            errors.w += abs(sum - piece.mass()) > max(1e-37f, abs(sum) * 1e-6f) ? 1u : 0u;
            errors.w += asuint(piece.mass()) != asuint(envelope.componentMass[j]) ? 1u : 0u;
            oracleRows[j] += sum;
        }
        float oracleTotal = 0.f;
        for (uint k = 0; k < 7; ++k)
        {
            float family = 0.f;
            for (uint row = 0; row < 5; ++row)
            {
                float mass = oracleRows[k * 5u + row];
                family += mass;
            }
            errors.w += abs(family - envelope.familyMass[k]) > max(1e-37f, family * 1e-6f) ? 1u : 0u;
            oracleTotal += family;
        }
        errors.w += abs(oracleTotal - envelope.totalMass) > max(1e-37f, oracleTotal * 1e-6f) ? 1u : 0u;
        if (deletion == 6 || next == kLFInvalid) break;
        removed[removedCount++] = next;
        envelope.remove(n.lf, q, next);
    }
    envelope.reset();
    // Reset must exactly restore packed availability and hierarchy totals.
    LFSSATEnvelope fresh;
    fresh.initialize(n.lf, q, id, n.cachedGuidance, n.useCachedCoordinates);
    for (uint j = 0; j < 35; ++j) errors.w += envelope.pieces[j].packed != fresh.pieces[j].packed ? 1u : 0u;
    errors.w += asuint(envelope.totalMass) != asuint(fresh.totalMass) ? 1u : 0u;
    // Three chained draws must agree with separately initialized samplers,
    // including resetting the overlapping availability masks between rounds.
    for (uint round = 0; round < 3; ++round)
    {
        fresh.initialize(n.lf, q, id, n.cachedGuidance, n.useCachedCoordinates);
        uint selected[kLFSlots], reference[kLFSlots]; uint4 statistics, referenceStatistics;
        n.drawSSATEnvelope(envelope, q, id, round, selected, statistics);
        n.drawSSATEnvelope(fresh, q, id, round, reference, referenceStatistics);
        errors.x += statistics.z;
        errors.y += any(statistics != referenceStatistics) ? 1u : 0u;
        for (uint s = 0; s < LF_REUSE_SLOTS; ++s)
        {
            uint candidate = selected[s];
            errors.y += candidate != reference[s] ? 1u : 0u;
            if (candidate == kLFInvalid) continue;
            errors.z++;
            errors.y += candidate == id || candidate >= gTargetCount ? 1u : 0u;
            errors.y += !(q.weight(n.coordinate(candidate), int2(n.lf.pixel(candidate))) > 0.f) ? 1u : 0u;
            for (uint t = 0; t < s; ++t) errors.y += candidate == selected[t] ? 1u : 0u;
        }
    }
    result[test] = errors;
}

// Fixed geometry, independent trials. Emit the first two ordered IDs and
// fallback/attempt data. Host compares against full GPU weight probabilities.
[numthreads(32, 1, 1)]
void envelopeDraws(uint3 tid : SV_DispatchThreadID)
{
    LFNeighborhood n = gNeighbors;
    n.selectionSeed = 907u + 104729u * tid.x;
    LFSSATQueries q;
    q.initialize(n.lf, n.coordinate(gTestID), float2(gShear, 0.f), 1u, n.ssatSpatialSigma, .5f);
    LFSSATEnvelope envelope;
    envelope.initialize(n.lf, q, gTestID, n.cachedGuidance, n.useCachedCoordinates);
    uint ids[kLFSlots]; uint4 stats;
    n.drawSSATEnvelope(envelope, q, gTestID, 0u, ids, stats);
    result[tid.x] = uint4(ids[0], ids[1], stats.x, stats.y | (stats.z << 1u));
}

[numthreads(32, 1, 1)]
void envelopeRates(uint3 tid : SV_DispatchThreadID)
{
    LFNeighborhood n = gNeighbors;
    LFSSATQueries q;
    q.initialize(n.lf, n.coordinate(gTestID), float2(gShear, 0.f), 1u, n.ssatSpatialSigma, .5f);
    uint k = tid.x / 75u, local = tid.x % 75u;
    if (k >= 7) return;
    int2 pixel = q.bases[k] - 2 + int2((local / 3u) % 5u, local / 15u);
    uint candidate = kLFInvalid; float w = 0.f;
    if (q.contains(k, pixel) && q.firstVisit(k, pixel) && all(pixel >= 0) && all(pixel < int2(n.lf.params.frameDim)))
    {
        candidate = n.lf.targetID(uint2(pixel), local % 3u);
        if (candidate != gTestID) w = q.weight(n.coordinate(candidate), pixel);
    }
    result[tid.x] = uint4(candidate, asuint(w), 0, 0);
}
#endif
