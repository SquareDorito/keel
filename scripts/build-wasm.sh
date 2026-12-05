#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/pkg"

if ! command -v wasm-pack >/dev/null 2>&1; then
  echo "error: wasm-pack is not installed. Install with: cargo install wasm-pack" >&2
  exit 1
fi

echo "Building keel-wasm (release + WASM SIMD128) into ${OUT_DIR}..."
wasm-pack build "${ROOT_DIR}/crates/keel-wasm" \
  --target web \
  --release \
  --out-dir "${OUT_DIR}"

cp "${ROOT_DIR}/crates/keel-wasm/ts/types.ts" "${OUT_DIR}/types.ts"
cp "${ROOT_DIR}/crates/keel-wasm/ts/worker.ts" "${OUT_DIR}/worker.ts"
cp "${ROOT_DIR}/crates/keel-wasm/ts/client.ts" "${OUT_DIR}/client.ts"

echo "Done! Bundle + TypeScript worker client written to ${OUT_DIR}/"
