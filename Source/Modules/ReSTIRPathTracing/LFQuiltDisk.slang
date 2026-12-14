// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import Utils.Sampling.SampleGenerator;

static const uint kLFQuiltDiskNeighbors = 6;

// Dense-quilt lookup: one spatial disk at each discrete view on the nominal EPI.
// Source IDs are committed using geometry and independent selection RNG only.
struct LFQuiltDisk
{
    Texture1D<float2> offsets; // Falcor's precomputed unit-disk sequence.
    uint offsetCount;
    float radius;             // Per-view pixels, not atlas/panel pixels.
    uint viewCount;           // Disk mode only. Zero selects every calibrated view.
    bool pureEPI;             // Angular only: other views, with no disk offset.
    uint angularViewCount;   // Combined SA only: cap OTHER in-bounds views; zero uses all.

    uint2 viewWindow(LightField lf, uint id)
    {
        uint count = viewCount == 0 ? lf.params.viewCount : min(viewCount, lf.params.viewCount);
        uint own = lf.quiltView(lf.pixel(id));
        // Shift the centered window at the endpoints to retain exactly count views.
        uint first = own > count / 2u ? own - count / 2u : 0u;
        return uint2(min(first, lf.params.viewCount - count), count);
    }

    uint target(LightField lf, uint id, uint view, float shear, uint offsetIndex)
    {
        uint2 size = lf.tileDim();
        uint2 pixel = lf.pixel(id), local = pixel % size;
        float dv = float(int(view) - int(lf.quiltView(pixel)));
        if (lf.params.reverseViews != 0) dv = -dv;
        float2 center = float2(local) + float2(shear * dv, 0.f);
        // Snap the EPI center to the nearest lattice pixel, then use the same
        // truncated disk offsets as Falcor's getNextNeighborPixel(). Keep the
        // arithmetic floating point until bounds checking, including huge shears.
        float2 p = floor(center + .5f);
        if (!pureEPI) p += trunc(offsets[offsetIndex] * radius);
        if (!all(isfinite(p)) || any(p < 0.f) || any(p >= float2(size))) return 0xffffffffu;
        uint2 tile = uint2(view % lf.params.quiltGrid.x, lf.params.quiltGrid.y - 1u - view / lf.params.quiltGrid.x);
        return lf.targetID(tile * size + uint2(p), 0);
    }

    // Pure EPI projects a fixed point linearly along the horizontal camera array.
    // Valid views form one interval containing own. Find its endpoints with the
    // exact target() predicate, avoiding division and half-pixel FP32 disagreements
    // between an analytic bound and the actual address calculation. Each search
    // takes at most ceil(log2(viewCount)) probes; no visibility rays are involved.
    uint2 inBoundsViews(LightField lf, uint id, float shear)
    {
        if (!isfinite(shear)) return uint2(0u);
        uint own = lf.quiltView(lf.pixel(id));
        uint lo = 0u, hi = own;
        while (lo < hi)
        {
            uint mid = lo + (hi - lo) / 2u;
            if (target(lf, id, mid, shear, 0u) == 0xffffffffu) lo = mid + 1u;
            else hi = mid;
        }
        uint first = lo;
        lo = own + 1u;
        hi = lf.params.viewCount;
        while (lo < hi)
        {
            uint mid = lo + (hi - lo) / 2u;
            if (target(lf, id, mid, shear, 0u) == 0xffffffffu) hi = mid;
            else lo = mid + 1u;
        }
        return uint2(first, lo - first);
    }

    // Append pure-EPI donors to fixed slots. The angular support depends only on
    // geometry, never reservoir weights, visibility or successful path shifts.
    void selectAngular(LightField lf, uint id, float shear, inout SampleGenerator rng,
        uint firstSlot, uint requested, uint maxOtherViews, inout uint selected[16])
    {
        if (requested == 0u) return;
        LFQuiltDisk epi = this;
        epi.pureEPI = true;
        uint own = lf.quiltView(lf.pixel(id));
        uint2 window = epi.inBoundsViews(lf, id, shear);
        if (window.y == 0u) return;
        if (maxOtherViews != 0u)
        {
            uint width = min(window.y, maxOtherViews + 1u); // Include own before removing it.
            uint first = own > width / 2u ? own - width / 2u : 0u;
            window.x = clamp(first, window.x, window.x + window.y - width);
            window.y = width;
        }
        uint count = window.y - 1u;
        uint draws = min(count, requested);
        uint ranks[8]; // At most eight angular slots; sorted ranks already removed.
        for (uint i = 0; i < draws; ++i)
        {
            uint remaining = count - i;
            uint rank = min(uint(sampleNext1D(rng) * remaining), remaining - 1u);
            uint insertion = 0;
            for (uint j = 0; j < i; ++j)
                if (ranks[j] <= rank) { ++rank; ++insertion; }
            for (uint j = i; j > insertion; --j) ranks[j] = ranks[j - 1u];
            ranks[insertion] = rank;
            uint view = window.x + rank;
            if (view >= own) ++view;
            selected[firstSlot + i] = epi.target(lf, id, view, shear, 0u);
        }
        // If support is smaller than requested, retain the remaining null slots.
    }

    // A union, not a disk at every view: S slots stay in own view; A slots have
    // no disk jitter. All slots read the same input population and share one merge.
    void selectCombined(LightField lf, uint id, float shear, inout SampleGenerator rng,
        uint spatialCount, uint angularCount, out uint selected[16])
    {
        for (uint i = 0; i < 16; ++i) selected[i] = 0xffffffffu;
        if (spatialCount != 0u)
        {
            LFQuiltDisk disk = this;
            disk.pureEPI = false;
            uint own = lf.quiltView(lf.pixel(id));
            uint start = min(uint(sampleNext1D(rng) * offsetCount), offsetCount - 1u);
            for (uint i = 0; i < spatialCount; ++i)
                selected[i] = disk.target(lf, id, own, 0.f, (start + i) & (offsetCount - 1u));
        }
        selectAngular(lf, id, shear, rng, spatialCount, angularCount, angularViewCount, selected);
        // Keep duplicates/self hits and out-of-bounds spatial slots. Never refill.
    }

    void select(LightField lf, uint id, float shear, inout SampleGenerator rng, out uint selected[16])
    {
        for (uint i = 0; i < 16; ++i) selected[i] = 0xffffffffu;
        if (pureEPI)
        {
            // Preserve the existing six-donor full in-bounds angular policy.
            selectAngular(lf, id, shear, rng, 0u, kLFQuiltDiskNeighbors, 0u, selected);
            return;
        }
        uint2 window = viewWindow(lf, id);
        uint count = window.y;
        uint start = min(uint(sampleNext1D(rng) * offsetCount), offsetCount - 1u);
        // Stratify over the whole view interval, with a random cyclic assignment
        // to disk samples. Each slot has a uniform marginal view distribution.
        uint rotation = min(uint(sampleNext1D(rng) * kLFQuiltDiskNeighbors), kLFQuiltDiskNeighbors - 1u);
        for (uint i = 0; i < kLFQuiltDiskNeighbors; ++i)
        {
            uint stratum = (i + rotation) % kLFQuiltDiskNeighbors;
            float u = (float(stratum) + sampleNext1D(rng)) * (float(count) / float(kLFQuiltDiskNeighbors));
            uint view = window.x + min(uint(u), count - 1u);
            selected[i] = target(lf, id, view, shear, (start + i) & (offsetCount - 1u));
        }
        // Six fixed proposals. Preserve duplicates, self hits and invalid slots;
        // never refill based on visibility, reservoir weight or shift success.
    }
};
