import Foundation

public enum VaRError: Error, CustomStringConvertible {
    case invalidConfig(String)
    case metalUnavailable
    case metalCompilationFailed(String)
    case commandQueueUnavailable
    case bufferAllocationFailed(String)
    case commandEncodingFailed
    case commandExecutionFailed(String)
    case kernelSourceNotFound

    public var description: String {
        switch self {
        case .invalidConfig(let message):
            return "Invalid config: \(message)"
        case .metalUnavailable:
            return "Metal device unavailable on this machine."
        case .metalCompilationFailed(let message):
            return "Metal kernel compilation failed: \(message)"
        case .commandQueueUnavailable:
            return "Failed to create Metal command queue."
        case .bufferAllocationFailed(let label):
            return "Failed to allocate Metal buffer: \(label)."
        case .commandEncodingFailed:
            return "Failed to encode Metal compute command."
        case .commandExecutionFailed(let message):
            return "Metal command execution failed: \(message)"
        case .kernelSourceNotFound:
            return "Could not locate PortfolioVaR.metal kernel source."
        }
    }
}

struct PreparedInputs {
    let assetCount: Int
    let positions: [Float]
    let spotPrices: [Float]
    let meanDaily: [Double]
    let covarianceDaily: [[Double]]
    let horizonDays: Int
    let paths: Int
    let seed: UInt64
    let confidenceLevels: [Double]
    let portfolioMarketValue: Double
}

func validateAndPrepare(config: VaRConfig, maxAssets: Int? = nil) throws -> PreparedInputs {
    let positions = config.portfolio.positions
    let spots = config.portfolio.spot_prices
    let means = config.market.daily_mean_log_returns
    let covariance = config.market.daily_covariance

    guard !positions.isEmpty else {
        throw VaRError.invalidConfig("portfolio.positions must not be empty")
    }

    let nAssets = positions.count
    if let maxAssets, nAssets > maxAssets {
        throw VaRError.invalidConfig("asset count \(nAssets) exceeds engine limit of \(maxAssets)")
    }

    guard spots.count == nAssets else {
        throw VaRError.invalidConfig("portfolio.spot_prices length must match portfolio.positions length")
    }

    guard means.count == nAssets else {
        throw VaRError.invalidConfig("market.daily_mean_log_returns length must equal asset count")
    }

    guard covariance.count == nAssets else {
        throw VaRError.invalidConfig("market.daily_covariance must have \(nAssets) rows")
    }

    for (rowIndex, row) in covariance.enumerated() {
        guard row.count == nAssets else {
            throw VaRError.invalidConfig("market.daily_covariance row \(rowIndex) must have \(nAssets) columns")
        }
    }

    let symmetryTolerance = 1e-10
    for i in 0..<nAssets {
        for j in (i + 1)..<nAssets {
            let a = covariance[i][j]
            let b = covariance[j][i]
            if abs(a - b) > symmetryTolerance {
                throw VaRError.invalidConfig("market.daily_covariance must be symmetric (mismatch at [\(i),\(j)] vs [\(j),\(i)])")
            }
        }
    }

    _ = try choleskyLower(covariance)

    guard config.simulation.horizon_days > 0 else {
        throw VaRError.invalidConfig("simulation.horizon_days must be greater than 0")
    }

    let resolvedPaths = config.simulation.paths ?? ConfigDefaults.paths
    guard resolvedPaths >= 1_000 else {
        throw VaRError.invalidConfig("simulation.paths must be at least 1000")
    }

    let resolvedSeed = config.simulation.seed ?? ConfigDefaults.seed

    let confidenceLevels = (config.risk.confidence_levels?.isEmpty == false)
        ? (config.risk.confidence_levels ?? ConfigDefaults.confidenceLevels)
        : ConfigDefaults.confidenceLevels

    for c in confidenceLevels {
        guard c > 0.0 && c < 1.0 else {
            throw VaRError.invalidConfig("risk.confidence_levels must contain values in (0, 1)")
        }
    }

    let sortedConfidenceLevels = Array(Set(confidenceLevels)).sorted()

    let portfolioMarketValue = zip(positions, spots).reduce(0.0) { partial, pair in
        partial + (pair.0 * pair.1)
    }

    let positionsF32 = positions.map(Float.init)
    let spotsF32 = spots.map(Float.init)

    return PreparedInputs(
        assetCount: nAssets,
        positions: positionsF32,
        spotPrices: spotsF32,
        meanDaily: means,
        covarianceDaily: covariance,
        horizonDays: config.simulation.horizon_days,
        paths: resolvedPaths,
        seed: resolvedSeed,
        confidenceLevels: sortedConfidenceLevels,
        portfolioMarketValue: portfolioMarketValue
    )
}
