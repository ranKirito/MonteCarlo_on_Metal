#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config-path> [--engine metal|cpu] [--metal-risk-method exact|approx] [--paths N] [--seed S] [--json-only]" >&2
  exit 2
fi

CONFIG_INPUT="$1"
shift

if [[ "$CONFIG_INPUT" = /* ]]; then
  CONFIG_PATH="$CONFIG_INPUT"
else
  CONFIG_PATH="$(pwd)/$CONFIG_INPUT"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "$REPO_ROOT"
swift run metal-var-mc run --config "$CONFIG_PATH" "$@"
