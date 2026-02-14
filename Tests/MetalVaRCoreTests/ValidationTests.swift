import XCTest
@testable import MetalVaRCore

final class ValidationTests: XCTestCase {
    func testConfigDecodingSucceeds() throws {
        let json = """
        {
          "portfolio": {
            "positions": [1.0, 2.0],
            "spot_prices": [100.0, 50.0]
          },
          "market": {
            "daily_mean_log_returns": [0.0, 0.0],
            "daily_covariance": [
              [0.0004, 0.0],
              [0.0, 0.0009]
            ]
          },
          "simulation": {
            "horizon_days": 1,
            "paths": 10000,
            "seed": 123
          },
          "risk": {
            "confidence_levels": [0.95, 0.99]
          }
        }
        """

        let data = try XCTUnwrap(json.data(using: .utf8))
        let config = try JSONDecoder().decode(VaRConfig.self, from: data)
        XCTAssertEqual(config.portfolio.positions.count, 2)
        XCTAssertEqual(config.simulation.seed, 123)
    }

    func testDimensionMismatchIsRejected() {
        var config = makeValidConfig()
        config.market.daily_mean_log_returns = [0.0, 0.0]

        XCTAssertThrowsError(try validateAndPrepare(config: config)) { error in
            let description = String(describing: error)
            XCTAssertTrue(description.contains("daily_mean_log_returns"))
        }
    }

    func testNonSPDMatrixIsRejected() {
        var config = makeValidConfig()
        config.market.daily_covariance = [
            [1.0, 2.0],
            [2.0, 1.0]
        ]
        config.market.daily_mean_log_returns = [0.0, 0.0]
        config.portfolio.positions = [1.0, 1.0]
        config.portfolio.spot_prices = [100.0, 100.0]

        XCTAssertThrowsError(try validateAndPrepare(config: config)) { error in
            let description = String(describing: error)
            XCTAssertTrue(description.contains("symmetric positive definite"))
        }
    }

    func testConfidenceLevelValidation() {
        var config = makeValidConfig()
        config.risk.confidence_levels = [0.95, 1.0]

        XCTAssertThrowsError(try validateAndPrepare(config: config)) { error in
            let description = String(describing: error)
            XCTAssertTrue(description.contains("confidence_levels"))
        }
    }

    func testMetalAssetLimitValidation() {
        let n = 257
        let positions = Array(repeating: 1.0, count: n)
        let spots = Array(repeating: 100.0, count: n)
        let means = Array(repeating: 0.0, count: n)
        let covariance = (0..<n).map { i in
            (0..<n).map { j in i == j ? 0.0004 : 0.0 }
        }

        let config = VaRConfig(
            portfolio: .init(positions: positions, spot_prices: spots),
            market: .init(daily_mean_log_returns: means, daily_covariance: covariance),
            simulation: .init(horizon_days: 1, paths: 2000, seed: 9),
            risk: .init(confidence_levels: [0.95])
        )

        XCTAssertThrowsError(try validateAndPrepare(config: config, maxAssets: 256)) { error in
            let description = String(describing: error)
            XCTAssertTrue(description.contains("engine limit"))
        }
    }
}
