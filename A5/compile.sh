#!/bin/bash
set -e # Exit immediately if a command fails

# 1. Get the absolute path to the libtorch directory
LIBTORCH_PATH="$(pwd)/libtorch"

# 2. Get the absolute path to the pybind11 CMake files (NEW)
# This asks your Python's pybind11 installation where its CMake files are
PYBIND11_PATH=$(python3 -m pybind11 --cmakedir)

# 3. Create build directory if it doesn't exist
mkdir -p build
cd build

# 4. Run CMake and pass BOTH paths
#    CMake uses a semicolon (;) to separate multiple paths
cmake -DCMAKE_PREFIX_PATH="${LIBTORCH_PATH};${PYBIND11_PATH}" ..

# 5. Compile the code
cmake --build .

echo "✅ Compilation successful!"