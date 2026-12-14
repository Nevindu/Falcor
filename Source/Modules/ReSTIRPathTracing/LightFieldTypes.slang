// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "Utils/HostDeviceShared.slangh"
BEGIN_NAMESPACE_FALCOR

// An LF target is a measurement, not a path sample. Interlaced target IDs are
// 3*(y*width+x)+channel. Quilt target IDs are y*width+x (full RGB).
struct LFCameraSnapshot
{
    // Match D3D12 constant-buffer rows as well as Vulkan's scalar layout.
    float3 origin;
    float _padding0 = 0.f;
    float3 u;
    float _padding1 = 0.f;
    float3 v;
    float _padding2 = 0.f;
    float3 w;
    float _padding3 = 0.f;
};

struct LFParams
{
    uint2 frameDim;
    uint2 panelDim = {1440, 2560};
    uint2 quiltGrid = {11, 6};
    uint representation = 0; // Disabled, DirectInterlaced, Quilt
    uint filter = 0;         // Point, Box, Gaussian
    uint boundary = 0;       // LegacyClamp, Extend
    uint quiltFilter = 1;    // Pixel2D, DisplaySpatioAngular
    uint viewCount = 66;
    uint reverseViews = 0;
    float lineCount = 18.449f;
    float tanTilt = 0.150359f;
    float offset = 5.4876f;
    float viewSpacing = 0.005f;
    float convergenceDistance = 1.2f;
    float truncation = 3.f;
    float gaussianMass = 0.970709113465f;
    float gaussianMass2D = 0.99460769677f;
    float quiltGaussianSigma = 0.288675134595f;
    float3 filterRow0 = {0.288675134595f, 0.f, 0.f};
    float3 filterRow1 = {0.f, 0.288675134595f, 0.f};
    uint interlacedViewMode = 0; // Continuous, DiscreteNominal. Occupies existing cbuffer padding.
    float3 filterRow2 = {1.03271499178f, 0.465833980345f, 0.288675134595f};
    float _padding1 = 0.f;
    uint2 interlacedQuiltDimensions = {4092, 4092};
    uint interlacedSpatialMode = 0; // Native, QuiltNearest (Point native PT only).
    uint _padding2 = 0;
};

// Small calibration-only constants for the Point discrete temporal shortlist.
// Basis columns use logical-pixel/row coordinates for owning-channel reuse,
// or physical-stripe/row coordinates for common-RGB reuse.
struct LFTemporalLatticeData
{
    int4 basis = {1, 0, 0, 1};
    float4 inverseBasis = {1.f, 0.f, 0.f, 1.f}; // Two inverse rows.
    float4 projection = {}; // xy: angular-error correction; zw: phase-strip correction.
    uint metric = 0; // 0 Profile, 1 SpatialAngular (logical pixels), 2 SSATSpatialAngular (stripes/rows).
    uint valid = 0;
    uint refineProfile = 0;
    uint allChannels = 0; // LuminanceRGB searches the complete physical-stripe lattice.
    float4 profileAngular = {}; // xy: residual slopes; z: inverse angular scale.
    float4 profileSpatial = {}; // x: row scale; y: conditional x slope; z: conditional x scale.
};

struct LFSample
{
    uint targetID;
    // Normalized filter coordinates, independent of thin-lens film/lens data.
    // Exactly zero in Point mode. Path sample index remains in PathState::id.
    float3 filterZ;
};

struct LFGroup
{
    uint3 members;
    uint count;
    uint view;
};

END_NAMESPACE_FALCOR
