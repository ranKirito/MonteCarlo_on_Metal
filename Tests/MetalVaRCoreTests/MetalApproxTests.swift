import XCTest
import Metal
@testable import MetalVaRCore

final class MetalApproxTests: XCTestCase {
    private func makeApproxEngineOrSkip() throws -> MetalMonteCarloEngine {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable in test environment")
        }
        return try MetalMonteCarloEngine(riskMethod: .approx)
    }

    func testApproxMetadataFieldsArePresent() throws {
        let engine = try makeApproxEngineOrSkip()
        let config = makeValidConfig(paths: 80_000, seed: 77)

        let result = try engine.run(config: config)

        XCTAssertEqual(result.metadata.engine, "metal")
        XCTAssertEqual(result.metadata.risk_method, MetalRiskMethod.approx.rawValue)
        XCTAssertEqual(result.metadata.histogram_bins, 2048)
        XCTAssertEqual(result.metadata.requested_paths, 80_000)
        XCTAssertEqual(result.metadata.effective_paths, 80_000)
        XCTAssertEqual(result.metadata.kernel_threads_launched, 80_000)
        XCTAssertGreaterThan(result.metadata.runtime_ns_raw, 0)
        XCTAssertNotNil(result.metadata.gpu_submit_to_complete_ms)
        XCTAssertFalse(result.metadata.output_checksum.isEmpty)
    }

    func testApproxDeterministicForSameSeed() throws {
        let engine = try makeApproxEngineOrSkip()
        let config = makeValidConfig(paths: 120_000, seed: 2026)

        let first = try engine.run(config: config)
        let second = try engine.run(config: config)
        let third = try engine.run(config: config)

        for idx in first.results.indices {
            XCTAssertEqual(first.results[idx].var_abs, second.results[idx].var_abs, accuracy: 0.0)
            XCTAssertEqual(first.results[idx].var_abs, third.results[idx].var_abs, accuracy: 0.0)
            XCTAssertEqual(first.results[idx].cvar_abs, second.results[idx].cvar_abs, accuracy: 0.0)
            XCTAssertEqual(first.results[idx].cvar_abs, third.results[idx].cvar_abs, accuracy: 0.0)
        }
        XCTAssertEqual(first.metadata.output_checksum, second.metadata.output_checksum)
        XCTAssertEqual(first.metadata.output_checksum, third.metadata.output_checksum)
    }

    func testApproxMatchesCPUWithinErrorBudget() throws {
        let engine = try makeApproxEngineOrSkip()
        let cpu = CPUMonteCarloEngine()
        let config = makeValidConfig(paths: 200_000, seed: 42)

        let approx = try engine.run(config: config)
        let exact = try cpu.run(config: config)

        let portfolioValue = zip(config.portfolio.positions, config.portfolio.spot_prices)
            .reduce(0.0) { partial, pair in partial + (pair.0 * pair.1) }
        let budget = 0.001 * max(abs(portfolioValue), 1.0)

        for idx in approx.results.indices {
            XCTAssertEqual(approx.results[idx].confidence_level, exact.results[idx].confidence_level, accuracy: 1e-12)

            let varDelta = abs(approx.results[idx].var_abs - exact.results[idx].var_abs)
            let cvarDelta = abs(approx.results[idx].cvar_abs - exact.results[idx].cvar_abs)

            XCTAssertLessThanOrEqual(varDelta, budget)
            XCTAssertLessThanOrEqual(cvarDelta, budget)
        }
    }

    func testApproxChecksumChangesWithSeed() throws {
        let engine = try makeApproxEngineOrSkip()
        var config = makeValidConfig(paths: 100_000, seed: 42)
        let first = try engine.run(config: config)

        config.simulation.seed = 43
        let second = try engine.run(config: config)

        XCTAssertNotEqual(first.metadata.output_checksum, second.metadata.output_checksum)
    }
}
