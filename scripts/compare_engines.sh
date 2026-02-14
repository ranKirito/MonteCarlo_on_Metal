#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config-path> [--metal-risk-method exact|approx] [--paths N] [--seed S]" >&2
  exit 2
fi

CONFIG_INPUT="$1"
shift

METAL_RISK_METHOD="approx"
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --metal-risk-method)
      shift
      if [[ $# -eq 0 ]]; then
        echo "Missing value for --metal-risk-method" >&2
        exit 2
      fi
      METAL_RISK_METHOD="$1"
      ;;
    *)
      PASSTHROUGH+=("$1")
      ;;
  esac
  shift
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "$CONFIG_INPUT" = /* ]]; then
  CONFIG_PATH="$CONFIG_INPUT"
elif [[ -f "$CONFIG_INPUT" ]]; then
  CONFIG_PATH="$(pwd)/$CONFIG_INPUT"
elif [[ -f "$REPO_ROOT/$CONFIG_INPUT" ]]; then
  CONFIG_PATH="$REPO_ROOT/$CONFIG_INPUT"
else
  echo "Config file not found: $CONFIG_INPUT" >&2
  exit 2
fi

cd "$REPO_ROOT"

BASE=(swift run metal-var-mc run --config "$CONFIG_PATH" --json-only)
if [[ ${#PASSTHROUGH[@]} -gt 0 ]]; then
  BASE+=("${PASSTHROUGH[@]}")
fi

METAL_JSON="$(${BASE[@]} --engine metal --metal-risk-method "$METAL_RISK_METHOD")"
CPU_JSON="$(${BASE[@]} --engine cpu)"

python3 - <<'PY' "$METAL_JSON" "$CPU_JSON" "$CONFIG_PATH"
import json
import sys

RATIO_TARGET = 3.0
ERROR_BUDGET_RATIO = 0.001


def parse_payload(text: str):
    start = text.find("{")
    if start < 0:
        raise ValueError("Could not locate JSON payload in engine output.")
    return json.loads(text[start:])


def kv(name: str, value: str):
    print(f"{name:<34} {value}")


metal = parse_payload(sys.argv[1])
cpu = parse_payload(sys.argv[2])
config_path = sys.argv[3]

with open(config_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

positions = cfg["portfolio"]["positions"]
spots = cfg["portfolio"]["spot_prices"]
portfolio_value = sum(p * s for p, s in zip(positions, spots))
abs_pv = abs(portfolio_value) if abs(portfolio_value) > 1e-12 else 1.0
error_budget_abs = ERROR_BUDGET_RATIO * abs_pv

m_meta = metal["metadata"]
c_meta = cpu["metadata"]

m_rt = m_meta["runtime_ms"]
c_rt = c_meta["runtime_ms"]
ratio = (c_rt / m_rt) if m_rt > 0 else float("inf")

print("=== Engine Comparison ===")
kv("Metal engine", f"{m_meta.get('engine')} ({m_meta.get('risk_method')})")
kv("CPU engine", f"{c_meta.get('engine')} ({c_meta.get('risk_method')})")
kv(
    "Metal paths (req/eff/threads)",
    f"{m_meta.get('requested_paths')}/{m_meta.get('effective_paths')}/{m_meta.get('kernel_threads_launched')}"
)
kv(
    "CPU paths (req/eff/threads)",
    f"{c_meta.get('requested_paths')}/{c_meta.get('effective_paths')}/{c_meta.get('kernel_threads_launched')}"
)
kv(
    "Metal timing",
    f"{m_meta.get('runtime_ns_raw')} ns | {m_rt:.3f} ms | gpu={m_meta.get('gpu_submit_to_complete_ms')} ms | cpu_post={m_meta.get('cpu_postprocess_ms')} ms"
)
kv(
    "CPU timing",
    f"{c_meta.get('runtime_ns_raw')} ns | {c_rt:.3f} ms | gpu={c_meta.get('gpu_submit_to_complete_ms')} | cpu_post={c_meta.get('cpu_postprocess_ms')} ms"
)
kv("Metal checksum", str(m_meta.get("output_checksum")))
kv("CPU checksum", str(c_meta.get("output_checksum")))
kv("Speed ratio (cpu/metal)", f"{ratio:.2f}x (target >= {RATIO_TARGET:.2f}x)")
kv("Speed target", "PASS" if ratio >= RATIO_TARGET else "FAIL")

failures = []
for name, meta in (("metal", m_meta), ("cpu", c_meta)):
    requested = meta.get("requested_paths")
    effective = meta.get("effective_paths")
    launched = meta.get("kernel_threads_launched")

    if requested != effective:
        failures.append(f"{name}: effective_paths ({effective}) != requested_paths ({requested})")
    if requested != launched:
        failures.append(f"{name}: kernel_threads_launched ({launched}) != requested_paths ({requested})")

m_by_level = {r["confidence_level"]: r for r in metal["results"]}
c_by_level = {r["confidence_level"]: r for r in cpu["results"]}

print("\n=== Risk Deltas (metal - cpu) ===")
print(f"Error budget: {error_budget_abs:.6f} ({ERROR_BUDGET_RATIO:.4%} of portfolio value)")
print("+------------+---------------+---------------+")
print("| confidence | var_delta     | cvar_delta    |")
print("+------------+---------------+---------------+")
for level in sorted(m_by_level):
    mr = m_by_level[level]
    cr = c_by_level[level]
    var_delta = mr["var_abs"] - cr["var_abs"]
    cvar_delta = mr["cvar_abs"] - cr["cvar_abs"]

    var_ok = abs(var_delta) <= error_budget_abs
    cvar_ok = abs(cvar_delta) <= error_budget_abs

    print(
        f"| {level:>9.2%} | {var_delta:>11.6f} ({'P' if var_ok else 'F'}) | {cvar_delta:>11.6f} ({'P' if cvar_ok else 'F'}) |"
    )

    if not var_ok:
        failures.append(
            f"risk delta: VaR at {level:.2%} exceeds budget ({var_delta:+.6f} vs budget {error_budget_abs:.6f})"
        )
    if not cvar_ok:
        failures.append(
            f"risk delta: CVaR at {level:.2%} exceeds budget ({cvar_delta:+.6f} vs budget {error_budget_abs:.6f})"
        )
print("+------------+---------------+---------------+")

if failures:
    print("\nACCOUNTING CHECK: FAIL")
    for failure in failures:
        print(f"- {failure}")
    sys.exit(1)

print("\nACCOUNTING CHECK: PASS")
PY
