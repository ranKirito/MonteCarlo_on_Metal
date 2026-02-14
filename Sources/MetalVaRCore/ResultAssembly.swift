import Foundation

struct ResultInstrumentation {
    let requestedPaths: Int
    let effectivePaths: Int
    let kernelThreadsLaunched: Int
    let gpuSubmitToCompleteMs: Double?
    let outputChecksum: String
}

func assembleResult(
    prepared: PreparedInputs,
    pnlValues: [Float],
    start: DispatchTime,
    engine: String,
    riskMethod: String,
    histogramBins: Int?,
    instrumentation: ResultInstrumentation
) -> VaRResult {
    let (metrics, diagnostics) = computeRiskMetrics(
        pnlValues: pnlValues,
        confidenceLevels: prepared.confidenceLevels,
        portfolioMarketValue: prepared.portfolioMarketValue
    )

    return assembleResult(
        prepared: prepared,
        results: metrics,
        diagnostics: diagnostics,
        start: start,
        engine: engine,
        riskMethod: riskMethod,
        histogramBins: histogramBins,
        instrumentation: instrumentation
    )
}

func assembleResult(
    prepared: PreparedInputs,
    results: [VaRResult.RiskMetric],
    diagnostics: VaRResult.Diagnostics,
    start: DispatchTime,
    engine: String,
    riskMethod: String,
    histogramBins: Int?,
    instrumentation: ResultInstrumentation
) -> VaRResult {
    let end = DispatchTime.now()
    let runtimeNs = end.uptimeNanoseconds - start.uptimeNanoseconds
    let runtimeMs = Double(runtimeNs) / 1_000_000.0
    let cpuPostprocessMs: Double

    if let gpuSubmitToCompleteMs = instrumentation.gpuSubmitToCompleteMs {
        cpuPostprocessMs = max(0.0, runtimeMs - gpuSubmitToCompleteMs)
    } else {
        cpuPostprocessMs = runtimeMs
    }

    let effectivePathsForRate = max(instrumentation.effectivePaths, 1)
    let pathsPerSecond = runtimeMs > 0.0 ? Double(effectivePathsForRate) / (runtimeMs / 1_000.0) : 0.0

    let metadata = VaRResult.Metadata(
        timestamp: ISO8601DateFormatter.string(
            from: Date(),
            timeZone: TimeZone(secondsFromGMT: 0) ?? .current,
            formatOptions: [.withInternetDateTime, .withFractionalSeconds]
        ),
        engine: engine,
        risk_method: riskMethod,
        histogram_bins: histogramBins,
        requested_paths: instrumentation.requestedPaths,
        effective_paths: instrumentation.effectivePaths,
        kernel_threads_launched: instrumentation.kernelThreadsLaunched,
        paths: instrumentation.requestedPaths,
        seed: prepared.seed,
        horizon_days: prepared.horizonDays,
        asset_count: prepared.assetCount,
        runtime_ns_raw: runtimeNs,
        runtime_ms: runtimeMs,
        gpu_submit_to_complete_ms: instrumentation.gpuSubmitToCompleteMs,
        cpu_postprocess_ms: cpuPostprocessMs,
        paths_per_second: pathsPerSecond,
        output_checksum: instrumentation.outputChecksum
    )

    return VaRResult(metadata: metadata, results: results, diagnostics: diagnostics)
}

func checksumForApproxHistogram(counts: [UInt32], requestedPaths: Int, seed: UInt64) -> String {
    var hasher = FNV1a64()
    hasher.update(value: UInt64(requestedPaths))
    hasher.update(value: seed)
    hasher.update(bytesOfArray: counts)
    return hasher.hexDigest
}

func checksumForExactPnl(
    pnlValues: [Float],
    requestedPaths: Int,
    seed: UInt64,
    sampleSize: Int = 256
) -> String {
    var hasher = FNV1a64()
    hasher.update(value: UInt64(requestedPaths))
    hasher.update(value: seed)

    let count = pnlValues.count
    hasher.update(value: UInt64(count))

    let prefixCount = min(sampleSize, count)
    let suffixCount = min(sampleSize, max(0, count - prefixCount))

    if prefixCount > 0 {
        hasher.update(bytesOfArray: Array(pnlValues[0..<prefixCount]))
    }

    if suffixCount > 0 {
        hasher.update(bytesOfArray: Array(pnlValues[(count - suffixCount)..<count]))
    }

    return hasher.hexDigest
}

private struct FNV1a64 {
    private var state: UInt64 = 0xcbf29ce484222325
    private static let prime: UInt64 = 0x100000001b3

    mutating func update(value: UInt64) {
        withUnsafeBytes(of: value.littleEndian) { rawBytes in
            update(rawBytes: rawBytes)
        }
    }

    mutating func update<T>(bytesOfArray values: [T]) {
        values.withUnsafeBytes { rawBytes in
            update(rawBytes: rawBytes)
        }
    }

    private mutating func update(rawBytes: UnsafeRawBufferPointer) {
        for byte in rawBytes {
            state ^= UInt64(byte)
            state = state &* Self.prime
        }
    }

    var hexDigest: String {
        String(format: "%016llx", state)
    }
}
