import Foundation
import MetalVaRCore

enum EngineKind: String {
    case metal
    case cpu
}

struct CLIOptions {
    let configPath: String
    let pathsOverride: Int?
    let seedOverride: UInt64?
    let jsonOnly: Bool
    let engine: EngineKind
    let metalRiskMethod: MetalRiskMethod
}

enum CLIError: Error, CustomStringConvertible {
    case usage(String)

    var description: String {
        switch self {
        case .usage(let message):
            return message
        }
    }
}

func stderr(_ message: String) {
    if let data = (message + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

func usageText() -> String {
    return """
    Usage:
      swift run metal-var-mc run --config <path> [--engine metal|cpu] [--metal-risk-method exact|approx] [--paths N] [--seed S] [--json-only]

    Commands:
      run            Execute Monte Carlo VaR/CVaR simulation
      --help         Show this help

    Flags for run:
      --config PATH                    JSON config file path (required)
      --engine metal|cpu               Select execution engine (default: metal)
      --metal-risk-method exact|approx Metal risk reduction method (default: approx)
      --paths N                        Override simulation.paths
      --seed S                         Override simulation.seed
      --json-only                      Emit only JSON output
    """
}

func parseCLI(arguments: [String]) throws -> CLIOptions {
    guard !arguments.isEmpty else {
        throw CLIError.usage(usageText())
    }

    if arguments.contains("--help") || arguments.contains("-h") {
        throw CLIError.usage(usageText())
    }

    guard arguments[0] == "run" else {
        throw CLIError.usage("Unknown command: \(arguments[0])\n\n\(usageText())")
    }

    var index = 1
    var configPath: String?
    var pathsOverride: Int?
    var seedOverride: UInt64?
    var jsonOnly = false
    var engine: EngineKind = .metal
    var metalRiskMethod: MetalRiskMethod = .approx

    while index < arguments.count {
        let token = arguments[index]

        switch token {
        case "--config":
            index += 1
            guard index < arguments.count else {
                throw CLIError.usage("Missing value for --config")
            }
            configPath = arguments[index]

        case "--engine":
            index += 1
            guard index < arguments.count, let parsed = EngineKind(rawValue: arguments[index].lowercased()) else {
                throw CLIError.usage("--engine expects one of: metal, cpu")
            }
            engine = parsed

        case "--metal-risk-method":
            index += 1
            guard index < arguments.count, let parsed = MetalRiskMethod(rawValue: arguments[index].lowercased()) else {
                throw CLIError.usage("--metal-risk-method expects one of: exact, approx")
            }
            metalRiskMethod = parsed

        case "--paths":
            index += 1
            guard index < arguments.count, let parsed = Int(arguments[index]) else {
                throw CLIError.usage("--paths expects an integer value")
            }
            pathsOverride = parsed

        case "--seed":
            index += 1
            guard index < arguments.count, let parsed = UInt64(arguments[index]) else {
                throw CLIError.usage("--seed expects an unsigned integer value")
            }
            seedOverride = parsed

        case "--json-only":
            jsonOnly = true

        default:
            throw CLIError.usage("Unknown argument: \(token)")
        }

        index += 1
    }

    guard let configPath else {
        throw CLIError.usage("--config is required")
    }

    return CLIOptions(
        configPath: configPath,
        pathsOverride: pathsOverride,
        seedOverride: seedOverride,
        jsonOnly: jsonOnly,
        engine: engine,
        metalRiskMethod: metalRiskMethod
    )
}

func loadConfig(at path: String) throws -> VaRConfig {
    let url = URL(fileURLWithPath: path)
    let data = try Data(contentsOf: url)
    let decoder = JSONDecoder()
    return try decoder.decode(VaRConfig.self, from: data)
}

func padRight(_ text: String, width: Int) -> String {
    if text.count >= width {
        return text
    }
    return text + String(repeating: " ", count: width - text.count)
}

func printField(_ name: String, _ value: String, width: Int = 28) {
    print("\(padRight(name, width: width)) \(value)")
}

func printSummary(_ result: VaRResult) {
    print("=== Monte Carlo VaR Summary ===")
    printField("Engine", "\(result.metadata.engine)")
    printField("Risk method", "\(result.metadata.risk_method)")
    printField("Seed", "\(result.metadata.seed)")
    printField("Horizon", "\(result.metadata.horizon_days)d")
    printField("Assets", "\(result.metadata.asset_count)")
    printField("Requested paths", "\(result.metadata.requested_paths)")
    printField("Effective paths", "\(result.metadata.effective_paths)")
    printField("Kernel threads launched", "\(result.metadata.kernel_threads_launched)")
    if let bins = result.metadata.histogram_bins {
        printField("Histogram bins", "\(bins)")
    }
    if let gpuMs = result.metadata.gpu_submit_to_complete_ms {
        printField("Runtime", String(format: "%.3f ms", result.metadata.runtime_ms))
        printField("Runtime raw", "\(result.metadata.runtime_ns_raw) ns")
        printField("GPU submit->complete", String(format: "%.3f ms", gpuMs))
        printField("CPU postprocess", String(format: "%.3f ms", result.metadata.cpu_postprocess_ms))
    } else {
        printField("Runtime", String(format: "%.3f ms", result.metadata.runtime_ms))
        printField("Runtime raw", "\(result.metadata.runtime_ns_raw) ns")
        printField("CPU postprocess", String(format: "%.3f ms", result.metadata.cpu_postprocess_ms))
    }
    printField("Throughput", String(format: "%.0f paths/s", result.metadata.paths_per_second))
    printField("Output checksum", result.metadata.output_checksum)
    print("")
    print("Risk metrics")
    print("+------------+-------------+-------------+-----------+-----------+")
    print("| confidence | var_abs     | cvar_abs    | var_pct   | cvar_pct  |")
    print("+------------+-------------+-------------+-----------+-----------+")

    for row in result.results {
        print(String(
            format: "| %9.2f%% | %11.4f | %11.4f | %9.4f | %9.4f |",
            row.confidence_level * 100.0,
            row.var_abs,
            row.cvar_abs,
            row.var_pct,
            row.cvar_pct
        ))
    }
    print("+------------+-------------+-------------+-----------+-----------+")
    print("")
}

func emitJSON(_ result: VaRResult) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let payload = try encoder.encode(result)
    guard let text = String(data: payload, encoding: .utf8) else {
        throw CLIError.usage("Failed to encode JSON output")
    }
    print(text)
}

func main() -> Int32 {
    do {
        let options = try parseCLI(arguments: Array(CommandLine.arguments.dropFirst()))

        var config = try loadConfig(at: options.configPath)
        if let pathsOverride = options.pathsOverride {
            config.simulation.paths = pathsOverride
        }
        if let seedOverride = options.seedOverride {
            config.simulation.seed = seedOverride
        }

        let result: VaRResult
        switch options.engine {
        case .metal:
            result = try MetalMonteCarloEngine(riskMethod: options.metalRiskMethod).run(config: config)
        case .cpu:
            result = try CPUMonteCarloEngine().run(config: config)
        }

        if !options.jsonOnly {
            printSummary(result)
        }

        try emitJSON(result)
        return 0
    } catch let error as CLIError {
        stderr(error.description)
        return 2
    } catch let error as VaRError {
        stderr(error.description)
        return 3
    } catch {
        stderr("Unexpected failure: \(error.localizedDescription)")
        return 4
    }
}

exit(main())
