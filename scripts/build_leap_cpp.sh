#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${CONDA_PREFIX:-}"

if [ -z "$PREFIX" ]; then
  echo "CONDA_PREFIX is not set. Run this with: pixi run build-leap-cpp" >&2
  exit 1
fi

SRC_DIR="${LEAP_HAND_API_DIR:-$ROOT_DIR/external/LEAP_Hand_API}"
REPO_URL="${LEAP_HAND_API_REPO_URL:-https://github.com/PasMarra/LEAP_Hand_API.git}"

if [ ! -d "$SRC_DIR/.git" ] && [ ! -d "$SRC_DIR/cpp" ]; then
  mkdir -p "$(dirname "$SRC_DIR")"
  echo "Cloning $REPO_URL into $SRC_DIR"
  if ! git clone --recursive "$REPO_URL" "$SRC_DIR"; then
    cat >&2 <<EOF
Could not clone $REPO_URL.

If the repository is private, clone it manually and rerun:

  LEAP_HAND_API_DIR=/path/to/LEAP_Hand_API pixi run build-leap-cpp

EOF
    exit 1
  fi
fi

CPP_DIR="$SRC_DIR/cpp"
if [ ! -d "$CPP_DIR" ]; then
  echo "Expected LEAP C++ sources at: $CPP_DIR" >&2
  exit 1
fi

python - "$CPP_DIR/CMakeLists.txt" "$ROOT_DIR/scripts/leap_cpp_pybind.cpp" <<'PY'
from pathlib import Path
import sys

cmake_path = Path(sys.argv[1])
binding_path = Path(sys.argv[2]).resolve()
text = cmake_path.read_text()

text = text.replace(
    "COMMAND make && sudo make install",
    "COMMAND make INSTALL_ROOT=${CMAKE_INSTALL_PREFIX} LD_CONFIG=true install",
)
text = text.replace(
    "COMMAND make INSTALL_ROOT=${CMAKE_INSTALL_PREFIX} install",
    "COMMAND make INSTALL_ROOT=${CMAKE_INSTALL_PREFIX} LD_CONFIG=true install",
)

old_include = """target_include_directories(dynamixel_client PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)"""
new_include = """target_include_directories(dynamixel_client PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/dynamixel_sdk/include>
  $<INSTALL_INTERFACE:include>
)
target_link_directories(dynamixel_client PUBLIC
  ${PROJECT_SOURCE_DIR}/dynamixel_sdk/build/${PLATEFORM}
  ${CMAKE_INSTALL_PREFIX}/lib
)"""
if old_include in text and "target_link_directories(dynamixel_client PUBLIC" not in text:
    text = text.replace(old_include, new_include)

pybind_block = f"""

find_package(pybind11 REQUIRED)
pybind11_add_module(leap_cpp {binding_path})
target_link_libraries(leap_cpp PRIVATE dynamixel_client Eigen3::Eigen)
target_include_directories(leap_cpp PRIVATE
  ${{PROJECT_SOURCE_DIR}}/include
  ${{PROJECT_SOURCE_DIR}}/dynamixel_sdk/include
)
set_target_properties(leap_cpp PROPERTIES
  BUILD_RPATH "${{CMAKE_INSTALL_PREFIX}}/lib;$ORIGIN"
  INSTALL_RPATH "$ORIGIN;${{CMAKE_INSTALL_PREFIX}}/lib"
)
install(TARGETS dynamixel_client leap_cpp
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
"""
if "pybind11_add_module(leap_cpp" not in text:
    text += pybind_block

cmake_path.write_text(text)
PY

python - "$CPP_DIR/include/leap_hand_utils/dynamixel_client.h" "$CPP_DIR/src/dynamixel_client.cpp" <<'PY'
from pathlib import Path
import sys

header_path = Path(sys.argv[1])
source_path = Path(sys.argv[2])

header = header_path.read_text()
if "#include <string>" not in header:
    header = header.replace("#include <set>\n", "#include <set>\n#include <string>\n")
header = header.replace("    const char *port_name;", "    std::string port_name;")
header_path.write_text(header)

source = source_path.read_text()
source = source.replace("    , port_name {port.c_str()}", "    , port_name {port}")
source = source.replace(
    "    , port_handler {dynamixel::PortHandler::getPortHandler(port_name)}",
    "    , port_handler {dynamixel::PortHandler::getPortHandler(port_name.c_str())}",
)
source_path.write_text(source)
PY

python - "$CPP_DIR/include/leap_hand_utils/leap_controller.h" "$CPP_DIR/src/leap_controller.cpp" <<'PY'
from pathlib import Path
import sys

header_path = Path(sys.argv[1])
source_path = Path(sys.argv[2])

header = header_path.read_text()
header = header.replace(
    '    LeapController(const std::string &usb_port = "/dev/ttyUSB0");',
    '    LeapController(const std::string &usb_port = "/dev/ttyUSB0",\n'
    '                   int baudrate = 4000000);',
)
header_path.write_text(header)

source = source_path.read_text()
source = source.replace(
    'LeapController::LeapController(const std::string &usb_port) :',
    'LeapController::LeapController(const std::string &usb_port, int baudrate) :',
)
source = source.replace(
    'dxl_client{motors, usb_port, 1000000, false}',
    'dxl_client{motors, usb_port, baudrate, false}',
)
source_path.write_text(source)
PY

rm -f \
  "$PREFIX/lib/libdxl_x64_cpp.so.2" \
  "$PREFIX/lib/libdxl_x64_cpp.so.2.0" \
  "$PREFIX/lib/libdxl_x64_cpp.so.2.0.0"

BUILD_DIR="$CPP_DIR/build"
mkdir -p "$BUILD_DIR"

PYBIND11_DIR="$(python - <<'PY'
import pybind11
print(pybind11.get_cmake_dir())
PY
)"

cmake -S "$CPP_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -Dpybind11_DIR="$PYBIND11_DIR"
cmake --build "$BUILD_DIR" --parallel "$(nproc)"

if cmake --build "$BUILD_DIR" --target install --parallel "$(nproc)"; then
  echo "CMake install target completed."
else
  echo "No working install target; copying built artifacts manually."
fi

PY_LEAP_DIR="$PREFIX/lib/python/leap_cpp"
SITE_PACKAGES="$(python - <<'PY'
import sysconfig
print(sysconfig.get_paths()["platlib"])
PY
)"
mkdir -p "$PY_LEAP_DIR" "$PREFIX/lib" "$SITE_PACKAGES"

mapfile -t LEAP_MODULES < <(
  find "$BUILD_DIR" "$CPP_DIR" \
    -type f \( -name 'leap_cpp*.so' -o -name 'leap_cpp*.pyd' \) \
    2>/dev/null | sort -u
)
mapfile -t LEAP_LIBS < <(
  find "$BUILD_DIR" "$CPP_DIR" \
    -type f \( -name 'libdxl_x64_cpp.so' -o -name 'libdynamixel_client.so' \) \
    2>/dev/null | sort -u
)

if [ "${#LEAP_MODULES[@]}" -eq 0 ]; then
  echo "Could not find built leap_cpp extension under $BUILD_DIR." >&2
  exit 1
fi

for module in "${LEAP_MODULES[@]}"; do
  cp -f "$module" "$PY_LEAP_DIR/"
  cp -f "$module" "$SITE_PACKAGES/"
done

for lib in "${LEAP_LIBS[@]}"; do
  cp -f "$lib" "$PREFIX/lib/"
done

python - <<'PY'
import leap_cpp
print(f"leap_cpp import OK: {leap_cpp}")
PY

echo "Installed leap_cpp into:"
echo "  $PY_LEAP_DIR"
echo "  $SITE_PACKAGES"
echo "Installed shared libraries into:"
echo "  $PREFIX/lib"
