cmake_minimum_required(VERSION 3.12)
project(student_agent_module)

set(CMAKE_CXX_STANDARD 17)

# --- Find Pybind11 ---
find_package(pybind11 REQUIRED)

# --- Find LibTorch ---
# No path set here! CMake will use the path from the command line.
find_package(Torch REQUIRED)

# --- Build Your Module ---
pybind11_add_module(student_agent_module student_agent.cpp)

# --- Link Your Module to LibTorch ---
target_link_libraries(student_agent_module PRIVATE ${TORCH_LIBRARIES})