import Foundation

public final class CPUMonteCarloEngine: MonteCarloEngine {
    public init() {}

    public func run(config: VaRConfig) throws -> VaRResult {
        let start = DispatchTime.now()

        let prepared = try validateAndPrepare(config: config)

        let meanHorizon = scaleMean(prepared.meanDaily, horizonDays: prepared.horizonDays).map(Float.init)
        let covarianceHorizon = scaleCovariance(prepared.covarianceDaily, horizonDays: prepared.horizonDays)
        let lower = flattenLowerTriangularToFloat(try choleskyLower(covarianceHorizon))

        let nAssets = prepared.assetCount
        let nPaths = prepared.paths
        let positions = prepared.positions
        let spotPrices = prepared.spotPrices

        var pnlValues = Array(repeating: Float(0), count: nPaths)
        var returns = Array(repeating: Float(0), count: nAssets)

        for path in 0..<nPaths {
            for i in 0..<nAssets {
                returns[i] = meanHorizon[i]
            }

            for j in 0..<nAssets {
                let z = normalSample(baseSeed: prepared.seed, pathId: UInt64(path), sampleId: UInt64(j))
                for i in j..<nAssets {
                    returns[i] += lower[i * nAssets + j] * z
                }
            }

            var pnl = Float(0)
            for i in 0..<nAssets {
                let spot = spotPrices[i]
                let terminal = spot * exp(returns[i])
                pnl += positions[i] * (terminal - spot)
            }
            pnlValues[path] = pnl
        }

        let requestedPaths = prepared.paths
        let effectivePaths = prepared.paths
        let checksum = checksumForExactPnl(
            pnlValues: pnlValues,
            requestedPaths: requestedPaths,
            seed: prepared.seed
        )
        let instrumentation = ResultInstrumentation(
            requestedPaths: requestedPaths,
            effectivePaths: effectivePaths,
            kernelThreadsLaunched: requestedPaths,
            gpuSubmitToCompleteMs: nil,
            outputChecksum: checksum
        )

        return assembleResult(
            prepared: prepared,
            pnlValues: pnlValues,
            start: start,
            engine: "cpu",
            riskMethod: MetalRiskMethod.exact.rawValue,
            histogramBins: nil,
            instrumentation: instrumentation
        )
    }

    @inline(__always)
    private func mix64(_ value: UInt64) -> UInt64 {
        var x = value &+ 0x9E37_79B9_7F4A_7C15
        x = (x ^ (x >> 30)) &* 0xBF58_476D_1CE4_E5B9
        x = (x ^ (x >> 27)) &* 0x94D0_49BB_1331_11EB
        return x ^ (x >> 31)
    }

    @inline(__always)
    private func uniform01(_ value: UInt64) -> Float {
        let mixed = mix64(value)
        let mantissa = UInt32((mixed >> 40) & 0xFF_FFFF)
        return (Float(mantissa) + 0.5) / 16_777_216.0
    }

    @inline(__always)
    private func normalSample(baseSeed: UInt64, pathId: UInt64, sampleId: UInt64) -> Float {
        let k = baseSeed
            ^ (pathId &* 0xD1B5_4A32_D192_ED03)
            ^ (sampleId &* 0x9E37_79B9_7F4A_7C15)

        let u1 = min(max(uniform01(k), 1.0e-7), 0.9999999)
        let u2 = uniform01(k ^ 0x94D0_49BB_1331_11EB)

        let radius = sqrt(-2.0 * log(u1))
        let theta = 6.283185307179586 * u2
        return radius * cos(theta)
    }
}
