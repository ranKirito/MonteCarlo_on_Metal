import Foundation

struct HistogramSpec {
    let coreBins: Int
    let totalBins: Int
    let minLoss: Double
    let maxLoss: Double
    let binWidth: Double
}

func makeHistogramSpec(
    prepared: PreparedInputs,
    covarianceHorizon: [[Double]],
    coreBins: Int = 2048,
    sigmaMultiplier: Double = 8.0
) -> HistogramSpec {
    let exposures: [Double] = zip(prepared.positions, prepared.spotPrices).map { pair in
        Double(pair.0) * Double(pair.1)
    }

    var variance = 0.0
    for i in 0..<prepared.assetCount {
        for j in 0..<prepared.assetCount {
            variance += exposures[i] * covarianceHorizon[i][j] * exposures[j]
        }
    }

    let rangeMax: Double
    if variance.isFinite, variance > 1e-16 {
        rangeMax = max(1e-6, sqrt(variance) * sigmaMultiplier)
    } else {
        rangeMax = max(1.0, abs(prepared.portfolioMarketValue) * 0.02)
    }

    let minLoss = -rangeMax
    let maxLoss = rangeMax
    let binWidth = (maxLoss - minLoss) / Double(coreBins)

    return HistogramSpec(
        coreBins: coreBins,
        totalBins: coreBins + 2,
        minLoss: minLoss,
        maxLoss: maxLoss,
        binWidth: binWidth
    )
}

func computeRiskMetricsFromHistogram(
    counts: [UInt32],
    spec: HistogramSpec,
    confidenceLevels: [Double],
    portfolioMarketValue: Double
) -> (results: [VaRResult.RiskMetric], diagnostics: VaRResult.Diagnostics) {
    guard counts.count == spec.totalBins else {
        return (
            [],
            .init(mean_pnl: 0.0, stddev_pnl: 0.0, min_pnl: 0.0, max_pnl: 0.0)
        )
    }

    let totalCount = counts.reduce(0) { $0 + Int($1) }
    guard totalCount > 0 else {
        return (
            confidenceLevels.map {
                .init(confidence_level: $0, var_abs: 0.0, cvar_abs: 0.0, var_pct: 0.0, cvar_pct: 0.0)
            },
            .init(mean_pnl: 0.0, stddev_pnl: 0.0, min_pnl: 0.0, max_pnl: 0.0)
        )
    }

    let denominator = abs(portfolioMarketValue) > 1e-12 ? abs(portfolioMarketValue) : 1.0

    let results = confidenceLevels.map { confidence -> VaRResult.RiskMetric in
        let targetRank = Int(floor(confidence * Double(totalCount - 1)))
        let quantileLoss = estimateQuantileLoss(counts: counts, spec: spec, targetRank: targetRank)
        let (tailCount, tailSumLoss) = estimateTailLossStats(counts: counts, spec: spec, thresholdLoss: quantileLoss)

        let varAbs = max(0.0, quantileLoss)
        let cvarLoss = tailCount > 0.0 ? (tailSumLoss / tailCount) : quantileLoss
        let cvarAbs = max(0.0, cvarLoss)

        return .init(
            confidence_level: confidence,
            var_abs: varAbs,
            cvar_abs: cvarAbs,
            var_pct: varAbs / denominator,
            cvar_pct: cvarAbs / denominator
        )
    }

    let diagnostics = estimateDiagnosticsFromHistogram(counts: counts, spec: spec)
    return (results, diagnostics)
}

private func estimateQuantileLoss(counts: [UInt32], spec: HistogramSpec, targetRank: Int) -> Double {
    var cumulative = 0

    for idx in counts.indices {
        let count = Int(counts[idx])
        let next = cumulative + count

        if targetRank < next {
            if idx == 0 {
                return spec.minLoss - 0.5 * spec.binWidth
            }
            if idx == spec.totalBins - 1 {
                return spec.maxLoss + 0.5 * spec.binWidth
            }

            let lower = spec.minLoss + Double(idx - 1) * spec.binWidth
            let within = Double(targetRank - cumulative) + 0.5
            let fraction = count > 0 ? (within / Double(count)) : 0.5
            return lower + min(max(fraction, 0.0), 1.0) * spec.binWidth
        }

        cumulative = next
    }

    return spec.maxLoss + 0.5 * spec.binWidth
}

private func estimateTailLossStats(
    counts: [UInt32],
    spec: HistogramSpec,
    thresholdLoss: Double
) -> (count: Double, sumLoss: Double) {
    var tailCount = 0.0
    var tailSum = 0.0

    for idx in counts.indices {
        let count = Double(counts[idx])
        if count <= 0.0 {
            continue
        }

        let bounds = histogramBinBounds(spec: spec, index: idx)
        let representative = histogramRepresentativeLoss(spec: spec, index: idx)

        if thresholdLoss <= bounds.lower {
            tailCount += count
            tailSum += count * representative
            continue
        }

        if thresholdLoss >= bounds.upper {
            continue
        }

        if idx == spec.totalBins - 1 {
            // Overflow bin has no finite upper bound; use half-bin occupancy when threshold enters overflow.
            let partialCount = count * 0.5
            tailCount += partialCount
            tailSum += partialCount * representative
            continue
        }

        let overlap = bounds.upper - thresholdLoss
        let fraction = min(max(overlap / (bounds.upper - bounds.lower), 0.0), 1.0)
        let partialCount = count * fraction
        let partialMean = (thresholdLoss + bounds.upper) * 0.5

        tailCount += partialCount
        tailSum += partialCount * partialMean
    }

    return (tailCount, tailSum)
}

private func estimateDiagnosticsFromHistogram(counts: [UInt32], spec: HistogramSpec) -> VaRResult.Diagnostics {
    let totalCount = counts.reduce(0) { $0 + Int($1) }
    guard totalCount > 0 else {
        return .init(mean_pnl: 0.0, stddev_pnl: 0.0, min_pnl: 0.0, max_pnl: 0.0)
    }

    var sumLoss = 0.0
    var sumLossSq = 0.0
    var minLossObserved = Double.infinity
    var maxLossObserved = -Double.infinity

    for idx in counts.indices {
        let count = Double(counts[idx])
        if count <= 0.0 {
            continue
        }

        let representative = histogramRepresentativeLoss(spec: spec, index: idx)
        sumLoss += representative * count
        sumLossSq += representative * representative * count

        minLossObserved = min(minLossObserved, representative)
        maxLossObserved = max(maxLossObserved, representative)
    }

    let n = Double(totalCount)
    let meanLoss = sumLoss / n
    let varianceLoss = max(0.0, (sumLossSq / n) - (meanLoss * meanLoss))

    return .init(
        mean_pnl: -meanLoss,
        stddev_pnl: sqrt(varianceLoss),
        min_pnl: -maxLossObserved,
        max_pnl: -minLossObserved
    )
}

private func histogramBinBounds(spec: HistogramSpec, index: Int) -> (lower: Double, upper: Double) {
    if index == 0 {
        return (-Double.greatestFiniteMagnitude, spec.minLoss)
    }

    if index == spec.totalBins - 1 {
        return (spec.maxLoss, Double.greatestFiniteMagnitude)
    }

    let lower = spec.minLoss + Double(index - 1) * spec.binWidth
    return (lower, lower + spec.binWidth)
}

private func histogramRepresentativeLoss(spec: HistogramSpec, index: Int) -> Double {
    if index == 0 {
        return spec.minLoss - 0.5 * spec.binWidth
    }

    if index == spec.totalBins - 1 {
        return spec.maxLoss + 0.5 * spec.binWidth
    }

    let lower = spec.minLoss + Double(index - 1) * spec.binWidth
    return lower + 0.5 * spec.binWidth
}
