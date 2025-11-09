#!/bin/bash
set -e # Exit immediately if a command fails

# Get the absolute path to the libtorch directory
LIBTORCH_PATH="$(pwd)/libtorch"

# 1. Create build directory if it doesn't exist
mkdir -p build
cd build

# 2. Run CMake and pass the LibTorch path
#    This version is more explicit, using -DTorch_DIR
cmake -DCMAKE_PREFIX_PATH=${LIBTORCH_PATH} -DTorch_DIR=${LIBTORCH_PATH}/share/cmake/Torch ..

# 3. Compile the code
cmake --build .

echo "✅ Compilation successful!"