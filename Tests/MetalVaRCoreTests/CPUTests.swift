import XCTest
import Metal
@testable import MetalVaRCore

final class CPUTests: XCTestCase {
    func testDeterministicResultsForSameSeed() throws {
        let engine = CPUMonteCarloEngine()
        let config = makeValidConfig(paths: 40_000, seed: 9876)

        let first = try engine.run(config: config)
        let second = try engine.run(config: config)
        let requestedPaths = try XCTUnwrap(config.simulation.paths)

        XCTAssertEqual(first.metadata.engine, "cpu")
        XCTAssertEqual(first.metadata.risk_method, MetalRiskMethod.exact.rawValue)
        XCTAssertNil(first.metadata.histogram_bins)
        XCTAssertEqual(first.metadata.requested_paths, requestedPaths)
        XCTAssertEqual(first.metadata.effective_paths, requestedPaths)
        XCTAssertEqual(first.metadata.kernel_threads_launched, requestedPaths)
        XCTAssertNil(first.metadata.gpu_submit_to_complete_ms)
        XCTAssertGreaterThan(first.metadata.cpu_postprocess_ms, 0)
        XCTAssertFalse(first.metadata.output_checksum.isEmpty)
        XCTAssertEqual(first.results.count, second.results.count)

        for idx in first.results.indices {
            XCTAssertEqual(first.results[idx].confidence_level, second.results[idx].confidence_level, accuracy: 1e-12)
            XCTAssertEqual(first.results[idx].var_abs, second.results[idx].var_abs, accuracy: 1e-8)
            XCTAssertEqual(first.results[idx].cvar_abs, second.results[idx].cvar_abs, accuracy: 1e-8)
        }
    }

    func testCpuAndMetalAgreeWithinToleranceWhenMetalAvailable() throws {
        let cpu = CPUMonteCarloEngine()
        let config = makeValidConfig(paths: 120_000, seed: 1234)

        let cpuResult = try cpu.run(config: config)

        guard let _ = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable; skipping CPU-vs-Metal consistency test")
        }

        let metalResult = try MetalMonteCarloEngine(riskMethod: .exact).run(config: config)
        let portfolioValue = zip(config.portfolio.positions, config.portfolio.spot_prices)
            .reduce(0.0) { partial, pair in partial + (pair.0 * pair.1) }
        let budget = 0.001 * max(abs(portfolioValue), 1.0)

        for idx in cpuResult.results.indices {
            XCTAssertEqual(cpuResult.results[idx].confidence_level, metalResult.results[idx].confidence_level, accuracy: 1e-12)
            XCTAssertLessThanOrEqual(abs(cpuResult.results[idx].var_abs - metalResult.results[idx].var_abs), budget)
            XCTAssertLessThanOrEqual(abs(cpuResult.results[idx].cvar_abs - metalResult.results[idx].cvar_abs), budget)
        }
    }
}
