// SPDX-License-Identifier: BSD-3-Clause
import LightField;

struct LFTemporalDomains
{
    uint ids[16];
    float distances[16];
    float beta[16];
    uint count;
    [mutating] void insert(uint id, float distance, uint cap)
    {
        uint pos = count;
        for (uint i = 0; i < count; ++i)
            if (distance < distances[i] || (distance == distances[i] && id < ids[i])) { pos = i; break; }
        if (pos >= cap) return;
        for (uint i = min(count, cap - 1); i > pos; --i) { ids[i] = ids[i - 1]; distances[i] = distances[i - 1]; }
        ids[pos] = id; distances[pos] = distance; count = min(count + 1, cap);
    }
};

uint lfQuiltTarget(LightField lf, uint view, uint2 local)
{
    uint2 tile = uint2(view % lf.params.quiltGrid.x, lf.params.quiltGrid.y - 1 - view / lf.params.quiltGrid.x);
    return lf.targetID(tile * lf.tileDim() + local, 0);
}

LFTemporalDomains lfFindTemporalDomains(LightField lf, uint id, inout float3 query, uint cap, uint gather)
{
    LFTemporalDomains domains = {};
    uint channel = lf.channel(id);
    bool quilt = lf.params.representation == 2, point = lf.params.filter == 0;
    uint view = quilt ? lf.quiltView(lf.pixel(id)) : 0;
    float2 panel = quilt ? query.xy : float2((query.x - float(channel)) / 3.f, query.y);
    uint2 size = quilt ? lf.tileDim() : lf.params.frameDim;
    if (quilt && (point || gather != 2))
    {
        int2 p = int2(round(panel));
        if (any(p < 0) || any(p >= int2(size))) return domains;
        domains.ids[0] = lfQuiltTarget(lf, view, uint2(p));
        domains.count = 1; domains.beta[0] = 1.f;
        query = lf.center(domains.ids[0]);
        return domains;
    }
    if (quilt)
    {
        // Existing quilt Fast policy: four same-view bilinear domains, with
        // boundary coefficients renormalized before reading any reservoirs.
        if (any(panel < -1.f) || any(panel > float2(size))) return domains;
        int2 base = int2(floor(panel));
        float2 f = frac(panel);
        float mass = 0.f;
        for (uint i = 0; i < 4; ++i)
        {
            uint2 d = uint2(i & 1, i >> 1);
            int2 p = base + int2(d);
            float beta = (d.x != 0 ? f.x : 1.f - f.x) * (d.y != 0 ? f.y : 1.f - f.y);
            if (all(p >= 0) && all(p < int2(size)) && beta > 0.f)
            {
                domains.ids[domains.count] = lfQuiltTarget(lf, view, uint2(p));
                domains.beta[domains.count++] = beta;
                mass += beta;
            }
        }
        for (uint i = 0; i < domains.count; ++i) domains.beta[i] /= mass;
        return domains;
    }
    // Exact cardinal identity, before round trips or footprint enumeration.
    int2 p = int2(round(panel));
    if (all(p >= 0) && all(p < int2(size)))
    {
        uint candidate = quilt ? lfQuiltTarget(lf, view, uint2(p)) : lf.targetID(uint2(p), channel);
        if (all(query == lf.center(candidate)))
        {
            domains.ids[0] = candidate; domains.count = 1; domains.beta[0] = 1.f;
            return domains;
        }
    }
    // Point uses a bounded profile-distance localization search, with no
    // point-filter overlap predicate and no density division.
    float2 extent = point ? float2(max(4.f, 2.f * lf.params.lineCount / 3.f), 8.f) :
        2.f * lf.halfExtent().xy / (quilt ? float2(1) : float2(3, 1)) + 1e-4f;
    int2 lo = max(int2(ceil(panel - extent)), 0);
    int2 hi = min(int2(floor(panel + extent)), int2(size) - 1);
    if (any(hi < lo) || (hi.x - lo.x + 1) * (hi.y - lo.y + 1) > 4096) return domains;
    cap = point || gather != 2 ? 1 : cap;
    for (int y = lo.y; y <= hi.y; ++y) for (int x = lo.x; x <= hi.x; ++x)
    {
        uint source = quilt ? lfQuiltTarget(lf, view, uint2(x, y)) : lf.targetID(uint2(x, y), channel);
        float3 z = lf.standardOffset(lf.center(source) - query);
        bool pixel2D = quilt && lf.params.quiltFilter == 0;
        bool overlap = lf.params.filter == 1 ? all(abs(z) <= 1.f + 1e-5f) :
            (pixel2D ? all(abs(z.xy) <= 2.f * lf.params.truncation + 1e-5f) : dot(z, z) <= 4.f * lf.params.truncation * lf.params.truncation + 1e-4f);
        if (point || overlap) domains.insert(source, dot(z, z), cap);
    }
    if (point && domains.count > 0)
    {
        query = lf.center(domains.ids[0]); domains.beta[0] = 1.f; return domains;
    }
    float mass = 0.f;
    for (uint i = 0; i < domains.count; ++i) { domains.beta[i] = 1.f / max(domains.distances[i], 1e-12f); mass += domains.beta[i]; }
    for (uint i = 0; i < domains.count; ++i) domains.beta[i] /= mass;
    return domains;
}

float lfTemporalDensity(LightField lf, LFTemporalDomains domains, float3 z, float3 center)
{
    float density = 0.f;
    for (uint i = 0; i < domains.count; ++i)
        density += domains.beta[i] * lf.normalizedDensity(z + lf.standardOffset(center - lf.center(domains.ids[i])));
    return density;
}
