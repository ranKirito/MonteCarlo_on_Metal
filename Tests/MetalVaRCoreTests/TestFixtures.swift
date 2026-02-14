import Foundation
@testable import MetalVaRCore

func makeValidConfig(paths: Int = 100_000, seed: UInt64 = 7) -> VaRConfig {
    VaRConfig(
        portfolio: .init(
            positions: [120.0, 80.0, 45.0],
            spot_prices: [105.0, 220.0, 310.0]
        ),
        market: .init(
            daily_mean_log_returns: [0.0004, 0.0003, 0.0005],
            daily_covariance: [
                [0.0004, 0.00008, 0.00005],
                [0.00008, 0.0005, 0.00007],
                [0.00005, 0.00007, 0.0006]
            ]
        ),
        simulation: .init(
            horizon_days: 1,
            paths: paths,
            seed: seed
        ),
        risk: .init(confidence_levels: [0.95, 0.99])
    )
}
