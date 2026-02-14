# Monte Carlo VaR/CVaR on Metal

GPU-accelerated Monte Carlo Value-at-Risk (VaR) and Conditional VaR (CVaR) for portfolios, with a CPU reference engine for validation.

## What this repo provides

- `MetalVaRCore` (library target): reusable Swift API
- `metal-var-mc` (executable target): CLI for running VaR/CVaR from JSON configs
- Metal and CPU engines:
  - Metal `exact`: full-path simulation with exact risk reduction
  - Metal `approx`: histogram-based risk reduction for speed
  - CPU `exact`: deterministic reference implementation

## Requirements

- macOS 13+
- Swift 6.0+
- Apple GPU with Metal support for `--engine metal`
- CPU mode works without Metal (`--engine cpu`)

## Quick Start

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd MonteCarlo_on_Metal
swift test
swift run metal-var-mc run --config configs/example.var.json --engine metal --metal-risk-method approx
```

JSON only:

```bash
swift run metal-var-mc run --config configs/example.var.json --engine metal --metal-risk-method approx --json-only
```

## CLI Usage

```bash
swift run metal-var-mc run --config <path> [--engine metal|cpu] [--metal-risk-method exact|approx] [--paths N] [--seed S] [--json-only]
```

Flags:
- `--config PATH`: required JSON config file
- `--engine metal|cpu`: execution backend (default `metal`)
- `--metal-risk-method exact|approx`: Metal-only reduction mode (default `approx`)
- `--paths N`: override `simulation.paths` from config
- `--seed S`: override `simulation.seed` from config
- `--json-only`: suppress table output and emit JSON only

## Config Schema

```json
{
  "portfolio": {
    "positions": [120.0, 80.0, 45.0],
    "spot_prices": [105.0, 220.0, 310.0]
  },
  "market": {
    "daily_mean_log_returns": [0.0004, 0.0003, 0.0005],
    "daily_covariance": [
      [0.0004, 0.00008, 0.00005],
      [0.00008, 0.0005, 0.00007],
      [0.00005, 0.00007, 0.0006]
    ]
  },
  "simulation": {
    "horizon_days": 1,
    "paths": 500000,
    "seed": 42
  },
  "risk": {
    "confidence_levels": [0.95, 0.99]
  }
}
```

Validation rules:
- covariance must be symmetric positive-definite
- dimensions must match asset count
- `simulation.horizon_days > 0`
- `simulation.paths >= 1000`
- confidence levels must be in `(0, 1)`

## Calling from other projects

### Option 1: Call CLI from any repo/language

```bash
swift run --package-path /absolute/path/to/MonteCarlo_on_Metal metal-var-mc run \
  --config /absolute/path/to/config.json \
  --engine metal \
  --metal-risk-method approx \
  --json-only
```

This is the easiest integration approach for Python/Node/Go/etc.

### Option 2: Use as a Swift dependency

In your `Package.swift`:

```swift
.package(url: "https://github.com/<your-org>/MonteCarlo_on_Metal.git", from: "1.0.0")
```

Add the product dependency:

```swift
.product(name: "MetalVaRCore", package: "MonteCarlo_on_Metal")
```

Example usage:

```swift
import Foundation
import MetalVaRCore

let data = try Data(contentsOf: URL(fileURLWithPath: "/path/to/config.json"))
let config = try JSONDecoder().decode(VaRConfig.self, from: data)

let engine = try MetalMonteCarloEngine(riskMethod: .approx)
let result = try engine.run(config: config)

print(result.results)
```

CPU reference path:

```swift
let engine = CPUMonteCarloEngine()
```

## Helper scripts

Run from the repo root:

```bash
./scripts/run_var_analysis.sh configs/example.var.json --engine metal --metal-risk-method approx
./scripts/compare_engines.sh configs/example.var.json --metal-risk-method approx --paths 500000 --seed 42
./scripts/benchmark_engines.sh configs/example.var.json --runs 5 --metal-risk-method approx --paths 500000 --seed 42
```

Notes:
- scripts accept absolute config paths
- scripts also resolve config paths relative to caller CWD or repo root
- `compare_engines.sh` exits non-zero on accounting or risk-budget failure

## Output JSON

Top-level keys:
- `metadata`
- `results`
- `diagnostics`

`results[]` fields:
- `confidence_level`
- `var_abs`
- `cvar_abs`
- `var_pct`
- `cvar_pct`

Interpretation:
- `var_abs` / `cvar_abs`: absolute loss in portfolio currency
- `var_pct` / `cvar_pct`: normalized by absolute portfolio market value

## Validation and correctness status

Current test coverage includes:
- deterministic output checks (CPU + Metal)
- CPU vs Metal exact consistency (error budget)
- Metal approx vs CPU consistency (error budget)
- schema and input validation

Run all tests:

```bash
swift test
```
