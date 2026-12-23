#!/usr/bin/env bash
set -euo pipefail

# Exercise the same pre-project check with two GCC versions, independently of the host packages.
module="$(cd "$(dirname "$0")" && pwd)/RaisimLinuxClang.cmake"
root="$(mktemp -d "${TMPDIR:-/tmp}/raisim-clang-test.XXXXXX")"
trap 'rm -rf "$root"' EXIT
cd "$root"
mkdir 14 15 16
touch 16/libgcc.a 15/libstdc++.so 14/libstdc++.so
cat > clang++-20 <<'DRIVER'
#!/usr/bin/env bash
case "$1" in
    -print-file-name=libstdc++.so) echo 'libstdc++.so' ;;
    -print-libgcc-file-name) echo "$PWD/16/libgcc.a" ;;
    *) [[ "$*" == *"--gcc-install-dir=$PWD/14"* && "$*" == *"-include array"* && "$*" == *"-shared"* ]] ;;
esac
DRIVER
chmod +x clang++-20

cat > check.cmake <<'CHECK'
cmake_minimum_required(VERSION 3.18)
set(CMAKE_CXX_COMPILER "${CMAKE_CURRENT_SOURCE_DIR}/clang++-20")
set(CMAKE_CXX_FLAGS "-g" CACHE STRING "")
include("${module}")
if(NOT CMAKE_CXX_FLAGS STREQUAL "-g --gcc-install-dir=${CMAKE_CURRENT_SOURCE_DIR}/14"
        OR NOT "$CACHE{CMAKE_CXX_FLAGS}" STREQUAL "-g")
    message(FATAL_ERROR "Expected the working GCC directory without changing cached flags: ${CMAKE_CXX_FLAGS}")
endif()
set(CMAKE_CXX_FLAGS "--gcc-install-dir=/custom")
_raisim_check_linux_clang()
if(NOT CMAKE_CXX_FLAGS STREQUAL "--gcc-install-dir=/custom")
    message(FATAL_ERROR "Overrode explicit GCC selection")
endif()
set(CMAKE_CXX_FLAGS "")
set(CMAKE_CXX_COMPILER_ARG1 "--target=aarch64-linux-gnu")
_raisim_check_linux_clang()
if(NOT CMAKE_CXX_FLAGS STREQUAL "")
    message(FATAL_ERROR "Overrode cached compiler target")
endif()
unset(CMAKE_CXX_COMPILER_ARG1)
set(CMAKE_TOOLCHAIN_FILE "cross.cmake")
_raisim_check_linux_clang()
if(NOT CMAKE_CXX_FLAGS STREQUAL "")
    message(FATAL_ERROR "Host flags leaked into a cross build")
endif()
CHECK
unset CMAKE_TOOLCHAIN_FILE
cmake -Dmodule="$module" -P check.cmake
