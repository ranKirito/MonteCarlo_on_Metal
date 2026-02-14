import XCTest
@testable import MetalVaRCore

final class OutputSchemaTests: XCTestCase {
    func testResultJSONContainsRequiredTopLevelKeys() throws {
        let result = VaRResult(
            metadata: .init(
                timestamp: "2026-02-14T00:00:00Z",
                engine: "metal",
                risk_method: "exact",
                histogram_bins: nil,
                requested_paths: 500_000,
                effective_paths: 500_000,
                kernel_threads_launched: 500_000,
                paths: 500_000,
                seed: 42,
                horizon_days: 1,
                asset_count: 3,
                runtime_ns_raw: 15_000_000,
                runtime_ms: 15.0,
                gpu_submit_to_complete_ms: 12.0,
                cpu_postprocess_ms: 3.0,
                paths_per_second: 33333.0,
                output_checksum: "deadbeefdeadbeef"
            ),
            results: [
                .init(confidence_level: 0.95, var_abs: 100.0, cvar_abs: 120.0, var_pct: 0.02, cvar_pct: 0.024)
            ],
            diagnostics: .init(mean_pnl: 1.0, stddev_pnl: 10.0, min_pnl: -90.0, max_pnl: 80.0)
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(result)

        let jsonObject = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])

        XCTAssertNotNil(jsonObject["metadata"])
        XCTAssertNotNil(jsonObject["results"])
        XCTAssertNotNil(jsonObject["diagnostics"])
    }
}
