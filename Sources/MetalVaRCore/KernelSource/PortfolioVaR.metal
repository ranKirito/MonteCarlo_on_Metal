#include <metal_stdlib>
using namespace metal;

constant uint MAX_ASSETS = 256;

struct SimulationParams {
    uint nAssets;
    uint nPaths;
    uint reserved0;
    uint reserved1;
    ulong baseSeed;
};

struct HistogramParams {
    uint nPaths;
    uint totalBins;
    uint coreBins;
    uint reserved0;
    float minLoss;
    float maxLoss;
    float binWidth;
    float reserved1;
};

inline ulong mix64(ulong x) {
    x += 0x9E3779B97F4A7C15ul;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
    return x ^ (x >> 31);
}

inline float uniform01(ulong x) {
    const ulong mixed = mix64(x);
    const uint mantissa = uint((mixed >> 40) & 0xFFFFFFul);
    return ((float)mantissa + 0.5f) / 16777216.0f;
}

inline void normalPair(
    ulong baseSeed,
    uint pathId,
    uint pairId,
    thread float& z0,
    thread float& z1
) {
    const ulong k = baseSeed
        ^ (ulong(pathId) * 0xD1B54A32D192ED03ul)
        ^ (ulong(pairId) * 0x9E3779B97F4A7C15ul);

    const float u1 = clamp(uniform01(k), 1.0e-7f, 0.9999999f);
    const float u2 = uniform01(k ^ 0x94D049BB133111EBul);

    const float radius = sqrt(-2.0f * log(u1));
    const float theta = 6.2831853071795864769f * u2;
    z0 = radius * cos(theta);
    z1 = radius * sin(theta);
}

kernel void portfolioVarKernel(
    device const float* positions [[buffer(0)]],
    device const float* spotPrices [[buffer(1)]],
    device const float* meanReturns [[buffer(2)]],
    device const float* cholLower [[buffer(3)]],
    device float* pnlOut [[buffer(4)]],
    device const SimulationParams* paramsBuffer [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const SimulationParams params = paramsBuffer[0];

    if (gid >= params.nPaths) {
        return;
    }

    if (params.nAssets > MAX_ASSETS) {
        pnlOut[gid] = 0.0f;
        return;
    }

    float returns[MAX_ASSETS];
    for (uint i = 0; i < params.nAssets; ++i) {
        returns[i] = meanReturns[i];
    }

    const uint pairCount = (params.nAssets + 1u) / 2u;
    for (uint pairId = 0; pairId < pairCount; ++pairId) {
        float z0 = 0.0f;
        float z1 = 0.0f;
        normalPair(params.baseSeed, gid, pairId, z0, z1);

        const uint j0 = pairId * 2u;
        for (uint i = j0; i < params.nAssets; ++i) {
            returns[i] += cholLower[i * params.nAssets + j0] * z0;
        }

        const uint j1 = j0 + 1u;
        if (j1 < params.nAssets) {
            for (uint i = j1; i < params.nAssets; ++i) {
                returns[i] += cholLower[i * params.nAssets + j1] * z1;
            }
        }
    }

    float pnl = 0.0f;
    for (uint i = 0; i < params.nAssets; ++i) {
        const float spot = spotPrices[i];
        const float terminal = spot * exp(returns[i]);
        pnl += positions[i] * (terminal - spot);
    }

    pnlOut[gid] = pnl;
}

kernel void histogramLossKernel(
    device const float* pnlIn [[buffer(0)]],
    device atomic_uint* histogram [[buffer(1)]],
    device const HistogramParams* paramsBuffer [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const HistogramParams params = paramsBuffer[0];
    if (gid >= params.nPaths) {
        return;
    }

    const float loss = -pnlIn[gid];
    uint binIndex = 0;

    if (!isfinite(loss)) {
        binIndex = params.totalBins - 1u;
    } else if (loss < params.minLoss) {
        binIndex = 0;
    } else if (loss >= params.maxLoss) {
        binIndex = params.totalBins - 1u;
    } else {
        const float offset = (loss - params.minLoss) / params.binWidth;
        const uint coreIndex = min(params.coreBins - 1u, uint(offset));
        binIndex = coreIndex + 1u;
    }

    atomic_fetch_add_explicit(&(histogram[binIndex]), 1u, memory_order_relaxed);
}
