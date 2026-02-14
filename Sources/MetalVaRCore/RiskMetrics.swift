import Foundation

func computeRiskMetrics(
    pnlValues: [Float],
    confidenceLevels: [Double],
    portfolioMarketValue: Double
) -> (results: [VaRResult.RiskMetric], diagnostics: VaRResult.Diagnostics) {
    let pnl = pnlValues.map(Double.init)
    let sorted = pnl.sorted()
    let count = sorted.count

    let mean = pnl.reduce(0.0, +) / Double(count)
    let variance = pnl.reduce(0.0) { partial, value in
        let delta = value - mean
        return partial + (delta * delta)
    } / Double(count)

    let minPnl = sorted.first ?? 0.0
    let maxPnl = sorted.last ?? 0.0

    let denominator: Double
    if abs(portfolioMarketValue) > 1e-12 {
        denominator = abs(portfolioMarketValue)
    } else {
        denominator = 1.0
    }

    let metrics = confidenceLevels.map { confidence -> VaRResult.RiskMetric in
        let alpha = 1.0 - confidence
        let index = max(0, min(count - 1, Int(floor(alpha * Double(count - 1)))))

        let quantilePnl = sorted[index]
        let varAbs = max(0.0, -quantilePnl)

        let tailSlice = sorted[0...index]
        let tailMean = tailSlice.reduce(0.0, +) / Double(tailSlice.count)
        let cvarAbs = max(0.0, -tailMean)

        return VaRResult.RiskMetric(
            confidence_level: confidence,
            var_abs: varAbs,
            cvar_abs: cvarAbs,
            var_pct: varAbs / denominator,
            cvar_pct: cvarAbs / denominator
        )
    }

    let diagnostics = VaRResult.Diagnostics(
        mean_pnl: mean,
        stddev_pnl: sqrt(variance),
        min_pnl: minPnl,
        max_pnl: maxPnl
    )

    return (metrics, diagnostics)
}
