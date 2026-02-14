#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config-path> [--runs N] [--metal-risk-method exact|approx] [--paths N] [--seed S]" >&2
  exit 2
fi

CONFIG_INPUT="$1"
shift

RUNS=5
METAL_RISK_METHOD="approx"
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs)
      shift
      if [[ $# -eq 0 ]]; then
        echo "Missing value for --runs" >&2
        exit 2
      fi
      RUNS="$1"
      ;;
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

BASE=(swift run metal-var-mc run --json-only)
if [[ ${#PASSTHROUGH[@]} -gt 0 ]]; then
  BASE+=("${PASSTHROUGH[@]}")
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

METAL_TIMES=()
CPU_TIMES=()

extract_fields() {
  python3 - <<'PY' "$1"
import json
import sys
text = sys.argv[1]
start = text.find("{")
if start < 0:
    raise ValueError("JSON payload not found")
obj = json.loads(text[start:])
m = obj["metadata"]
print(
    m["runtime_ms"],
    m["runtime_ns_raw"],
    m["requested_paths"],
    m["effective_paths"],
    m["kernel_threads_launched"],
    m["seed"],
    m["output_checksum"],
)
PY
}

jittered_config() {
  python3 - <<'PY' "$1" "$2" "$3"
import json
import sys
base_path = sys.argv[1]
out_path = sys.argv[2]
run_idx = int(sys.argv[3])
factor = 1.0 + run_idx * 1.0e-6

with open(base_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

cfg["portfolio"]["spot_prices"] = [float(x) * factor for x in cfg["portfolio"]["spot_prices"]]

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f)
PY
}

printf "=== Benchmark Runs ===\n"
printf "%-4s %-10s %-14s %-14s %-14s %-26s %-6s %-16s\n" "run" "jitter" "engine" "runtime_ns" "runtime_ms" "req/eff/threads" "seed" "checksum"
printf '%0.s-' {1..120}; printf "\n"

for ((i = 1; i <= RUNS; i++)); do
  RUN_CONFIG="${TMP_DIR}/run_${i}.json"
  jittered_config "$CONFIG_PATH" "$RUN_CONFIG" "$i"
  JITTER_FACTOR="$(python3 - <<'PY' "$i"
import sys
i = int(sys.argv[1])
print(f"{1.0 + i * 1.0e-6:.7f}")
PY
)"

  METAL_JSON="$(${BASE[@]} --config "$RUN_CONFIG" --engine metal --metal-risk-method "$METAL_RISK_METHOD")"
  CPU_JSON="$(${BASE[@]} --config "$RUN_CONFIG" --engine cpu)"

  read -r m_rt_ms m_rt_ns m_req m_eff m_thr m_seed m_checksum <<< "$(extract_fields "$METAL_JSON")"
  read -r c_rt_ms c_rt_ns c_req c_eff c_thr c_seed c_checksum <<< "$(extract_fields "$CPU_JSON")"

  METAL_TIMES+=("$m_rt_ms")
  CPU_TIMES+=("$c_rt_ms")

  printf "%-4s %-10s %-14s %-14s %-14s %-26s %-6s %-16s\n" "$i" "$JITTER_FACTOR" "metal:$METAL_RISK_METHOD" "$m_rt_ns" "$m_rt_ms" "$m_req/$m_eff/$m_thr" "$m_seed" "${m_checksum:0:16}"
  printf "%-4s %-10s %-14s %-14s %-14s %-26s %-6s %-16s\n" "$i" "$JITTER_FACTOR" "cpu:exact" "$c_rt_ns" "$c_rt_ms" "$c_req/$c_eff/$c_thr" "$c_seed" "${c_checksum:0:16}"
done

python3 - <<'PY' "${METAL_TIMES[*]}" "${CPU_TIMES[*]}" "$METAL_RISK_METHOD"
import statistics
import sys

metal_times = [float(x) for x in sys.argv[1].split() if x.strip()]
cpu_times = [float(x) for x in sys.argv[2].split() if x.strip()]
metal_method = sys.argv[3]

m_med = statistics.median(metal_times)
c_med = statistics.median(cpu_times)
ratio = (c_med / m_med) if m_med > 0 else float("inf")

print("\n=== Benchmark Summary ===")
print(f"metal risk method     {metal_method}")
print(f"metal median runtime  {m_med:.3f} ms")
print(f"cpu median runtime    {c_med:.3f} ms")
print(f"cpu/metal ratio       {ratio:.2f}x")
PY
