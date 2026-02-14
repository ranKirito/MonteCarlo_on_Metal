import XCTest
import Metal
@testable import MetalVaRCore

final class EngineTests: XCTestCase {
    private func makeEngineOrSkip() throws -> MetalMonteCarloEngine {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test environment")
        }
        return try MetalMonteCarloEngine(riskMethod: .exact)
    }

    func testDeterministicResultsForSameSeed() throws {
        let engine = try makeEngineOrSkip()
        let config = makeValidConfig(paths: 120_000, seed: 123_456)

        let first = try engine.run(config: config)
        let second = try engine.run(config: config)
        let requestedPaths = try XCTUnwrap(config.simulation.paths)

        XCTAssertEqual(first.metadata.engine, "metal")
        XCTAssertEqual(first.metadata.risk_method, MetalRiskMethod.exact.rawValue)
        XCTAssertNil(first.metadata.histogram_bins)
        XCTAssertEqual(first.metadata.requested_paths, requestedPaths)
        XCTAssertEqual(first.metadata.effective_paths, requestedPaths)
        XCTAssertEqual(first.metadata.kernel_threads_launched, requestedPaths)
        XCTAssertGreaterThan(first.metadata.runtime_ns_raw, 0)
        XCTAssertNotNil(first.metadata.gpu_submit_to_complete_ms)
        XCTAssertFalse(first.metadata.output_checksum.isEmpty)
        XCTAssertEqual(first.results.count, second.results.count)

        for idx in first.results.indices {
            XCTAssertEqual(first.results[idx].confidence_level, second.results[idx].confidence_level, accuracy: 1e-12)
            XCTAssertEqual(first.results[idx].var_abs, second.results[idx].var_abs, accuracy: 1e-8)
            XCTAssertEqual(first.results[idx].cvar_abs, second.results[idx].cvar_abs, accuracy: 1e-8)
            XCTAssertEqual(first.results[idx].var_pct, second.results[idx].var_pct, accuracy: 1e-10)
            XCTAssertEqual(first.results[idx].cvar_pct, second.results[idx].cvar_pct, accuracy: 1e-10)
        }
    }

    func testSingleAssetVaRSanity() throws {
        let engine = try makeEngineOrSkip()

        let sigma = 0.02
        let spot = 100.0
        let position = 1.0
        let confidence = 0.95

        let config = VaRConfig(
            portfolio: .init(
                positions: [position],
                spot_prices: [spot]
            ),
            market: .init(
                daily_mean_log_returns: [0.0],
                daily_covariance: [[sigma * sigma]]
            ),
            simulation: .init(
                horizon_days: 1,
                paths: 300_000,
                seed: 17
            ),
            risk: .init(confidence_levels: [confidence])
        )

        let result = try engine.run(config: config)
        let varAbs = try XCTUnwrap(result.results.first?.var_abs)

        let z = inverseStandardNormalCDF(1.0 - confidence)
        let expectedVaR = -(spot * position * (exp(sigma * z) - 1.0))

        XCTAssertEqual(varAbs, expectedVaR, accuracy: 0.35)
    }

    func testPerformanceSmoke500kPaths() throws {
        let engine = try makeEngineOrSkip()
        let config = makeValidConfig(paths: 500_000, seed: 99)

        let result = try engine.run(config: config)

        XCTAssertGreaterThan(result.metadata.runtime_ms, 0)
        XCTAssertLessThan(result.metadata.runtime_ms, 12_000)
        XCTAssertGreaterThan(result.metadata.paths_per_second, 20_000)
    }

    private func inverseStandardNormalCDF(_ p: Double) -> Double {
        precondition(p > 0.0 && p < 1.0)

        let a: [Double] = [
            -39.69683028665376,
            220.9460984245205,
            -275.9285104469687,
            138.3577518672690,
            -30.66479806614716,
            2.506628277459239
        ]
        let b: [Double] = [
            -54.47609879822406,
            161.5858368580409,
            -155.6989798598866,
            66.80131188771972,
            -13.28068155288572
        ]
        let c: [Double] = [
            -0.007784894002430293,
            -0.3223964580411365,
            -2.400758277161838,
            -2.549732539343734,
            4.374664141464968,
            2.938163982698783
        ]
        let d: [Double] = [
            0.007784695709041462,
            0.3224671290700398,
            2.445134137142996,
            3.754408661907416
        ]

        let pLow = 0.02425
        let pHigh = 1.0 - pLow

        if p < pLow {
            let q = sqrt(-2.0 * log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        }

        if p <= pHigh {
            let q = p - 0.5
            let r = q * q
            return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
                / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        }

        let q = sqrt(-2.0 * log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    }
}
