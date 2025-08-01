#!/bin/sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

MLIR_OPT="${SCRIPT_DIR}/../llvm-project/ispras-test-task-llvm-build-debug/bin/mlir-opt"
PLUGIN_PATH="${SCRIPT_DIR}/build/lib/BufferLivenessPlugin.so"

if [ -z "$1" ]; then
  echo "Usage: $0 <mlir-input-file>"
  exit 1
fi

INPUT_FILE="$1"

if [ ! -f "$INPUT_FILE" ]; then
  echo "Error: input file '$INPUT_FILE' does not exist."
  exit 1
fi

"$MLIR_OPT" \
  --load-pass-plugin="$PLUGIN_PATH" \
  --pass-pipeline="builtin.module(buffer-liveness-analysis)" \
  "$INPUT_FILE"
