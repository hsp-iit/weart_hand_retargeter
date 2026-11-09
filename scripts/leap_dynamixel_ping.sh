#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${CONDA_PREFIX:-}"

if [ -z "$PREFIX" ]; then
  echo "CONDA_PREFIX is not set. Run this with: pixi run leap-ping" >&2
  exit 1
fi

CPP_DIR="${LEAP_HAND_API_DIR:-$ROOT_DIR/external/LEAP_Hand_API}/cpp"
SDK_DIR="$CPP_DIR/dynamixel_sdk"
BUILD_DIR="$ROOT_DIR/.pixi/leap_dynamixel_ping"
BIN="$BUILD_DIR/leap_dynamixel_ping"

if [ ! -d "$SDK_DIR" ]; then
  echo "Dynamixel SDK sources not found at: $SDK_DIR" >&2
  echo "Run: pixi run build-leap-cpp" >&2
  exit 1
fi

mkdir -p "$BUILD_DIR"

"${CXX:-c++}" -std=c++17 -O2 \
  "$ROOT_DIR/scripts/leap_dynamixel_ping.cpp" \
  -I"$SDK_DIR/include/dynamixel_sdk" \
  -L"$PREFIX/lib" \
  -ldxl_x64_cpp \
  -Wl,-rpath,"$PREFIX/lib" \
  -o "$BIN"

exec "$BIN" "$@"
