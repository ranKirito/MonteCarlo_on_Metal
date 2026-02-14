import Foundation
import Metal

private struct SimulationParams {
    var nAssets: UInt32
    var nPaths: UInt32
    var reserved0: UInt32
    var reserved1: UInt32
    var baseSeed: UInt64
}

private struct HistogramParams {
    var nPaths: UInt32
    var totalBins: UInt32
    var coreBins: UInt32
    var reserved0: UInt32
    var minLoss: Float
    var maxLoss: Float
    var binWidth: Float
    var reserved1: Float
}

public enum MetalRiskMethod: String {
    case exact
    case approx
}

public final class MetalMonteCarloEngine: MonteCarloEngine {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let simulationPipelineState: MTLComputePipelineState
    private let histogramPipelineState: MTLComputePipelineState
    private let riskMethod: MetalRiskMethod

    private let tunedThreadgroupWidth: Int

    private var pnlBuffer: MTLBuffer?
    private var pnlBufferCapacity = 0

    private var histogramBuffer: MTLBuffer?
    private var histogramBufferCapacity = 0

    private static let histogramCoreBins = 2048
    private static let sigmaMultiplier = 8.0

    private static let absoluteKernelPath = "/Users/urban/Documents/code/MonteCarlo_on_Metal/Sources/MetalVaRCore/KernelSource/PortfolioVaR.metal"

    public init(riskMethod: MetalRiskMethod = .approx, kernelPath: String? = nil) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw VaRError.metalUnavailable
        }
        self.device = device

        guard let commandQueue = device.makeCommandQueue() else {
            throw VaRError.commandQueueUnavailable
        }
        self.commandQueue = commandQueue
        self.riskMethod = riskMethod

        let source = try Self.loadKernelSource(pathOverride: kernelPath)

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: source, options: nil)
        } catch {
            throw VaRError.metalCompilationFailed(error.localizedDescription)
        }

        guard let simulationFunction = library.makeFunction(name: "portfolioVarKernel") else {
            throw VaRError.metalCompilationFailed("Function portfolioVarKernel not found")
        }

        guard let histogramFunction = library.makeFunction(name: "histogramLossKernel") else {
            throw VaRError.metalCompilationFailed("Function histogramLossKernel not found")
        }

        do {
            self.simulationPipelineState = try device.makeComputePipelineState(function: simulationFunction)
            self.histogramPipelineState = try device.makeComputePipelineState(function: histogramFunction)
        } catch {
            throw VaRError.metalCompilationFailed("Failed to create compute pipeline: \(error.localizedDescription)")
        }

        self.tunedThreadgroupWidth = Self.pickThreadgroupWidth(
            device: device,
            queue: commandQueue,
            pipelineState: simulationPipelineState
        )
    }

    public func run(config: VaRConfig) throws -> VaRResult {
        switch riskMethod {
        case .exact:
            return try runExact(config: config)
        case .approx:
            return try runApprox(config: config)
        }
    }

    private func runExact(config: VaRConfig) throws -> VaRResult {
        let start = DispatchTime.now()

        let prepared = try validateAndPrepare(config: config, maxAssets: 256)
        let meanHorizon = scaleMean(prepared.meanDaily, horizonDays: prepared.horizonDays)
        let covarianceHorizon = scaleCovariance(prepared.covarianceDaily, horizonDays: prepared.horizonDays)
        let lower = try choleskyLower(covarianceHorizon)

        let positionsBuffer = try makeSharedBuffer(from: prepared.positions, label: "positions")
        let spotsBuffer = try makeSharedBuffer(from: prepared.spotPrices, label: "spotPrices")
        let meanBuffer = try makeSharedBuffer(from: meanHorizon.map(Float.init), label: "mean")
        let lowerBuffer = try makeSharedBuffer(from: flattenLowerTriangularToFloat(lower), label: "cholLower")

        let pnlBuffer = try ensurePnlBufferCapacity(paths: prepared.paths)

        let simulationParams = SimulationParams(
            nAssets: UInt32(prepared.assetCount),
            nPaths: UInt32(prepared.paths),
            reserved0: 0,
            reserved1: 0,
            baseSeed: prepared.seed
        )

        let paramsBuffer = try makeParamsBuffer(simulationParams, label: "simulationParams")

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw VaRError.commandEncodingFailed
        }

        encodeSimulation(
            encoder: encoder,
            positionsBuffer: positionsBuffer,
            spotsBuffer: spotsBuffer,
            meanBuffer: meanBuffer,
            lowerBuffer: lowerBuffer,
            pnlBuffer: pnlBuffer,
            paramsBuffer: paramsBuffer,
            pathCount: prepared.paths
        )

        let submitStart = DispatchTime.now()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let submitEnd = DispatchTime.now()
        try validateCommandBuffer(commandBuffer)

        let pointer = pnlBuffer.contents().bindMemory(to: Float.self, capacity: prepared.paths)
        let pnlValues = Array(UnsafeBufferPointer(start: pointer, count: prepared.paths))

        if pnlValues.contains(where: { !$0.isFinite }) {
            throw VaRError.commandExecutionFailed("kernel produced non-finite P&L values")
        }

        let requestedPaths = prepared.paths
        let effectivePaths = prepared.paths
        let kernelThreadsLaunched = prepared.paths
        let checksum = checksumForExactPnl(
            pnlValues: pnlValues,
            requestedPaths: requestedPaths,
            seed: prepared.seed
        )
        let instrumentation = ResultInstrumentation(
            requestedPaths: requestedPaths,
            effectivePaths: effectivePaths,
            kernelThreadsLaunched: kernelThreadsLaunched,
            gpuSubmitToCompleteMs: gpuSubmitToCompleteMs(
                commandBuffer: commandBuffer,
                fallbackSubmitToCompleteNs: submitEnd.uptimeNanoseconds - submitStart.uptimeNanoseconds
            ),
            outputChecksum: checksum
        )

        return assembleResult(
            prepared: prepared,
            pnlValues: pnlValues,
            start: start,
            engine: "metal",
            riskMethod: MetalRiskMethod.exact.rawValue,
            histogramBins: nil,
            instrumentation: instrumentation
        )
    }

    private func runApprox(config: VaRConfig) throws -> VaRResult {
        let start = DispatchTime.now()

        let prepared = try validateAndPrepare(config: config, maxAssets: 256)
        let meanHorizon = scaleMean(prepared.meanDaily, horizonDays: prepared.horizonDays)
        let covarianceHorizon = scaleCovariance(prepared.covarianceDaily, horizonDays: prepared.horizonDays)
        let lower = try choleskyLower(covarianceHorizon)
        let histogramSpec = makeHistogramSpec(
            prepared: prepared,
            covarianceHorizon: covarianceHorizon,
            coreBins: Self.histogramCoreBins,
            sigmaMultiplier: Self.sigmaMultiplier
        )

        let positionsBuffer = try makeSharedBuffer(from: prepared.positions, label: "positions")
        let spotsBuffer = try makeSharedBuffer(from: prepared.spotPrices, label: "spotPrices")
        let meanBuffer = try makeSharedBuffer(from: meanHorizon.map(Float.init), label: "mean")
        let lowerBuffer = try makeSharedBuffer(from: flattenLowerTriangularToFloat(lower), label: "cholLower")

        let pnlBuffer = try ensurePnlBufferCapacity(paths: prepared.paths)
        let histogramBuffer = try ensureHistogramBufferCapacity(bins: histogramSpec.totalBins)
        clearHistogramBuffer(histogramBuffer, binCount: histogramSpec.totalBins)

        let simulationParams = SimulationParams(
            nAssets: UInt32(prepared.assetCount),
            nPaths: UInt32(prepared.paths),
            reserved0: 0,
            reserved1: 0,
            baseSeed: prepared.seed
        )

        let histogramParams = HistogramParams(
            nPaths: UInt32(prepared.paths),
            totalBins: UInt32(histogramSpec.totalBins),
            coreBins: UInt32(histogramSpec.coreBins),
            reserved0: 0,
            minLoss: Float(histogramSpec.minLoss),
            maxLoss: Float(histogramSpec.maxLoss),
            binWidth: Float(histogramSpec.binWidth),
            reserved1: 0
        )

        let simulationParamsBuffer = try makeParamsBuffer(simulationParams, label: "simulationParams")
        let histogramParamsBuffer = try makeParamsBuffer(histogramParams, label: "histogramParams")

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let simulationEncoder = commandBuffer.makeComputeCommandEncoder() else {
            throw VaRError.commandEncodingFailed
        }

        encodeSimulation(
            encoder: simulationEncoder,
            positionsBuffer: positionsBuffer,
            spotsBuffer: spotsBuffer,
            meanBuffer: meanBuffer,
            lowerBuffer: lowerBuffer,
            pnlBuffer: pnlBuffer,
            paramsBuffer: simulationParamsBuffer,
            pathCount: prepared.paths
        )

        guard let histogramEncoder = commandBuffer.makeComputeCommandEncoder() else {
            throw VaRError.commandEncodingFailed
        }

        encodeHistogram(
            encoder: histogramEncoder,
            pnlBuffer: pnlBuffer,
            histogramBuffer: histogramBuffer,
            paramsBuffer: histogramParamsBuffer,
            pathCount: prepared.paths
        )

        let submitStart = DispatchTime.now()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let submitEnd = DispatchTime.now()
        try validateCommandBuffer(commandBuffer)

        let countsPointer = histogramBuffer.contents().bindMemory(to: UInt32.self, capacity: histogramSpec.totalBins)
        let counts = Array(UnsafeBufferPointer(start: countsPointer, count: histogramSpec.totalBins))
        let effectivePaths = counts.reduce(0) { partial, count in
            partial + Int(count)
        }
        let requestedPaths = prepared.paths
        if effectivePaths != requestedPaths {
            throw VaRError.commandExecutionFailed(
                "effective_paths mismatch: expected \(requestedPaths), observed \(effectivePaths)"
            )
        }
        let kernelThreadsLaunched = prepared.paths
        let checksum = checksumForApproxHistogram(
            counts: counts,
            requestedPaths: requestedPaths,
            seed: prepared.seed
        )

        let (results, diagnostics) = computeRiskMetricsFromHistogram(
            counts: counts,
            spec: histogramSpec,
            confidenceLevels: prepared.confidenceLevels,
            portfolioMarketValue: prepared.portfolioMarketValue
        )
        let instrumentation = ResultInstrumentation(
            requestedPaths: requestedPaths,
            effectivePaths: effectivePaths,
            kernelThreadsLaunched: kernelThreadsLaunched,
            gpuSubmitToCompleteMs: gpuSubmitToCompleteMs(
                commandBuffer: commandBuffer,
                fallbackSubmitToCompleteNs: submitEnd.uptimeNanoseconds - submitStart.uptimeNanoseconds
            ),
            outputChecksum: checksum
        )

        return assembleResult(
            prepared: prepared,
            results: results,
            diagnostics: diagnostics,
            start: start,
            engine: "metal",
            riskMethod: MetalRiskMethod.approx.rawValue,
            histogramBins: histogramSpec.coreBins,
            instrumentation: instrumentation
        )
    }

    private func encodeSimulation(
        encoder: MTLComputeCommandEncoder,
        positionsBuffer: MTLBuffer,
        spotsBuffer: MTLBuffer,
        meanBuffer: MTLBuffer,
        lowerBuffer: MTLBuffer,
        pnlBuffer: MTLBuffer,
        paramsBuffer: MTLBuffer,
        pathCount: Int
    ) {
        encoder.setComputePipelineState(simulationPipelineState)
        encoder.setBuffer(positionsBuffer, offset: 0, index: 0)
        encoder.setBuffer(spotsBuffer, offset: 0, index: 1)
        encoder.setBuffer(meanBuffer, offset: 0, index: 2)
        encoder.setBuffer(lowerBuffer, offset: 0, index: 3)
        encoder.setBuffer(pnlBuffer, offset: 0, index: 4)
        encoder.setBuffer(paramsBuffer, offset: 0, index: 5)

        let groupWidth = bestGroupWidth(for: simulationPipelineState)
        let threadsPerGroup = MTLSize(width: groupWidth, height: 1, depth: 1)
        let threadsPerGrid = MTLSize(width: pathCount, height: 1, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
    }

    private func encodeHistogram(
        encoder: MTLComputeCommandEncoder,
        pnlBuffer: MTLBuffer,
        histogramBuffer: MTLBuffer,
        paramsBuffer: MTLBuffer,
        pathCount: Int
    ) {
        encoder.setComputePipelineState(histogramPipelineState)
        encoder.setBuffer(pnlBuffer, offset: 0, index: 0)
        encoder.setBuffer(histogramBuffer, offset: 0, index: 1)
        encoder.setBuffer(paramsBuffer, offset: 0, index: 2)

        let groupWidth = bestGroupWidth(for: histogramPipelineState)
        let threadsPerGroup = MTLSize(width: groupWidth, height: 1, depth: 1)
        let threadsPerGrid = MTLSize(width: pathCount, height: 1, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
        encoder.endEncoding()
    }

    private func bestGroupWidth(for pipeline: MTLComputePipelineState) -> Int {
        let maxWidth = pipeline.maxTotalThreadsPerThreadgroup
        return max(1, min(tunedThreadgroupWidth, maxWidth))
    }

    private func makeSharedBuffer<T>(from array: [T], label: String) throws -> MTLBuffer {
        let length = array.count * MemoryLayout<T>.stride
        guard length > 0 else {
            throw VaRError.bufferAllocationFailed("\(label): empty")
        }

        let buffer: MTLBuffer? = array.withUnsafeBytes { rawBytes in
            guard let baseAddress = rawBytes.baseAddress else {
                return nil
            }
            return device.makeBuffer(bytes: baseAddress, length: rawBytes.count, options: .storageModeShared)
        }

        guard let buffer else {
            throw VaRError.bufferAllocationFailed(label)
        }

        buffer.label = label
        return buffer
    }

    private func makeParamsBuffer<T>(_ value: T, label: String) throws -> MTLBuffer {
        var copy = value
        guard let buffer = withUnsafeBytes(of: &copy, { rawBytes -> MTLBuffer? in
            guard let baseAddress = rawBytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: rawBytes.count, options: .storageModeShared)
        }) else {
            throw VaRError.bufferAllocationFailed(label)
        }

        buffer.label = label
        return buffer
    }

    private func ensurePnlBufferCapacity(paths: Int) throws -> MTLBuffer {
        if let existing = pnlBuffer, paths <= pnlBufferCapacity {
            return existing
        }

        let length = paths * MemoryLayout<Float>.stride
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw VaRError.bufferAllocationFailed("pnlOut")
        }

        buffer.label = "pnlOut"
        pnlBuffer = buffer
        pnlBufferCapacity = paths
        return buffer
    }

    private func ensureHistogramBufferCapacity(bins: Int) throws -> MTLBuffer {
        if let existing = histogramBuffer, bins <= histogramBufferCapacity {
            return existing
        }

        let length = bins * MemoryLayout<UInt32>.stride
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw VaRError.bufferAllocationFailed("histogram")
        }

        buffer.label = "histogram"
        histogramBuffer = buffer
        histogramBufferCapacity = bins
        return buffer
    }

    private func clearHistogramBuffer(_ buffer: MTLBuffer, binCount: Int) {
        buffer.contents().initializeMemory(as: UInt8.self, repeating: 0, count: binCount * MemoryLayout<UInt32>.stride)
    }

    private func validateCommandBuffer(_ commandBuffer: MTLCommandBuffer) throws {
        if commandBuffer.status == .error {
            let message = commandBuffer.error?.localizedDescription ?? "unknown command buffer error"
            throw VaRError.commandExecutionFailed(message)
        }
    }

    private func gpuSubmitToCompleteMs(
        commandBuffer: MTLCommandBuffer,
        fallbackSubmitToCompleteNs: UInt64
    ) -> Double {
        let gpuStart = commandBuffer.gpuStartTime
        let gpuEnd = commandBuffer.gpuEndTime

        if gpuStart > 0.0, gpuEnd > gpuStart {
            return (gpuEnd - gpuStart) * 1_000.0
        }

        return Double(fallbackSubmitToCompleteNs) / 1_000_000.0
    }

    private static func pickThreadgroupWidth(
        device: MTLDevice,
        queue: MTLCommandQueue,
        pipelineState: MTLComputePipelineState
    ) -> Int {
        let fallback = max(1, min(256, pipelineState.maxTotalThreadsPerThreadgroup))

        let candidates = [64, 128, 256, 512]
            .filter { $0 <= pipelineState.maxTotalThreadsPerThreadgroup }
            .filter { $0 % max(1, pipelineState.threadExecutionWidth) == 0 }

        guard !candidates.isEmpty else {
            return fallback
        }

        let warmupPaths = 50_000

        let positions: [Float] = [1.0]
        let spots: [Float] = [100.0]
        let means: [Float] = [0.0]
        let lower: [Float] = [0.02]

        func makeBuffer(from values: [Float]) -> MTLBuffer? {
            values.withUnsafeBytes { rawBytes in
                guard let baseAddress = rawBytes.baseAddress else { return nil }
                return device.makeBuffer(bytes: baseAddress, length: rawBytes.count, options: .storageModeShared)
            }
        }

        guard let positionsBuffer = makeBuffer(from: positions),
              let spotsBuffer = makeBuffer(from: spots),
              let meansBuffer = makeBuffer(from: means),
              let lowerBuffer = makeBuffer(from: lower),
              let pnlBuffer = device.makeBuffer(length: warmupPaths * MemoryLayout<Float>.stride, options: .storageModeShared)
        else {
            return fallback
        }

        var simulationParams = SimulationParams(
            nAssets: 1,
            nPaths: UInt32(warmupPaths),
            reserved0: 0,
            reserved1: 0,
            baseSeed: ConfigDefaults.seed
        )

        guard let paramsBuffer = withUnsafeBytes(of: &simulationParams, { rawBytes -> MTLBuffer? in
            guard let baseAddress = rawBytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: rawBytes.count, options: .storageModeShared)
        }) else {
            return fallback
        }

        var bestWidth = fallback
        var bestTime = Double.greatestFiniteMagnitude

        for width in candidates {
            guard let commandBuffer = queue.makeCommandBuffer(),
                  let encoder = commandBuffer.makeComputeCommandEncoder() else {
                continue
            }

            let start = DispatchTime.now()

            encoder.setComputePipelineState(pipelineState)
            encoder.setBuffer(positionsBuffer, offset: 0, index: 0)
            encoder.setBuffer(spotsBuffer, offset: 0, index: 1)
            encoder.setBuffer(meansBuffer, offset: 0, index: 2)
            encoder.setBuffer(lowerBuffer, offset: 0, index: 3)
            encoder.setBuffer(pnlBuffer, offset: 0, index: 4)
            encoder.setBuffer(paramsBuffer, offset: 0, index: 5)
            encoder.dispatchThreads(
                MTLSize(width: warmupPaths, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
            )
            encoder.endEncoding()

            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()

            if commandBuffer.status == .error {
                continue
            }

            let elapsedNs = DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds
            let elapsedMs = Double(elapsedNs) / 1_000_000.0
            if elapsedMs < bestTime {
                bestTime = elapsedMs
                bestWidth = width
            }
        }

        return bestWidth
    }

    private static func loadKernelSource(pathOverride: String?) throws -> String {
        let fileManager = FileManager.default
        var candidates: [String] = []

        if let override = pathOverride, !override.isEmpty {
            candidates.append(override)
        }

        if let envPath = ProcessInfo.processInfo.environment["METAL_VAR_KERNEL_PATH"], !envPath.isEmpty {
            candidates.append(envPath)
        }

        let sourceRelativeToThisFile = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("KernelSource/PortfolioVaR.metal")
            .path
        candidates.append(sourceRelativeToThisFile)

        let cwdRelative = URL(fileURLWithPath: fileManager.currentDirectoryPath)
            .appendingPathComponent("Sources/MetalVaRCore/KernelSource/PortfolioVaR.metal")
            .path
        candidates.append(cwdRelative)

        candidates.append(absoluteKernelPath)

        for candidate in candidates {
            if fileManager.fileExists(atPath: candidate) {
                return try String(contentsOfFile: candidate, encoding: .utf8)
            }
        }

        throw VaRError.kernelSourceNotFound
    }
}
