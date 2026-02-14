import Foundation

public enum ConfigDefaults {
    public static let paths = 500_000
    public static let seed: UInt64 = 42
    public static let confidenceLevels: [Double] = [0.95, 0.99]
}

public struct VaRConfig: Decodable {
    public struct PortfolioConfig: Decodable {
        public var positions: [Double]
        public var spot_prices: [Double]

        public init(positions: [Double], spot_prices: [Double]) {
            self.positions = positions
            self.spot_prices = spot_prices
        }
    }

    public struct MarketConfig: Decodable {
        public var daily_mean_log_returns: [Double]
        public var daily_covariance: [[Double]]

        public init(daily_mean_log_returns: [Double], daily_covariance: [[Double]]) {
            self.daily_mean_log_returns = daily_mean_log_returns
            self.daily_covariance = daily_covariance
        }
    }

    public struct SimulationConfig: Decodable {
        public var horizon_days: Int
        public var paths: Int?
        public var seed: UInt64?

        public init(horizon_days: Int, paths: Int? = nil, seed: UInt64? = nil) {
            self.horizon_days = horizon_days
            self.paths = paths
            self.seed = seed
        }
    }

    public struct RiskConfig: Decodable {
        public var confidence_levels: [Double]?

        public init(confidence_levels: [Double]? = nil) {
            self.confidence_levels = confidence_levels
        }
    }

    public var portfolio: PortfolioConfig
    public var market: MarketConfig
    public var simulation: SimulationConfig
    public var risk: RiskConfig

    public init(
        portfolio: PortfolioConfig,
        market: MarketConfig,
        simulation: SimulationConfig,
        risk: RiskConfig = RiskConfig()
    ) {
        self.portfolio = portfolio
        self.market = market
        self.simulation = simulation
        self.risk = risk
    }
}

public struct VaRResult: Encodable {
    public struct Metadata: Encodable {
        public var timestamp: String
        public var engine: String
        public var risk_method: String
        public var histogram_bins: Int?
        public var requested_paths: Int
        public var effective_paths: Int
        public var kernel_threads_launched: Int
        public var paths: Int
        public var seed: UInt64
        public var horizon_days: Int
        public var asset_count: Int
        public var runtime_ns_raw: UInt64
        public var runtime_ms: Double
        public var gpu_submit_to_complete_ms: Double?
        public var cpu_postprocess_ms: Double
        public var paths_per_second: Double
        public var output_checksum: String
    }

    public struct RiskMetric: Encodable {
        public var confidence_level: Double
        public var var_abs: Double
        public var cvar_abs: Double
        public var var_pct: Double
        public var cvar_pct: Double
    }

    public struct Diagnostics: Encodable {
        public var mean_pnl: Double
        public var stddev_pnl: Double
        public var min_pnl: Double
        public var max_pnl: Double
    }

    public var metadata: Metadata
    public var results: [RiskMetric]
    public var diagnostics: Diagnostics

    public init(metadata: Metadata, results: [RiskMetric], diagnostics: Diagnostics) {
        self.metadata = metadata
        self.results = results
        self.diagnostics = diagnostics
    }
}

public protocol MonteCarloEngine {
    func run(config: VaRConfig) throws -> VaRResult
}
