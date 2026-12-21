cmake_minimum_required(VERSION 3.15...3.28)
project(swarmtrack_cpp LANGUAGES CXX)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_gate NB_STATIC src/gate.cpp)
target_compile_features(_gate PRIVATE cxx_std_17)
install(TARGETS _gate LIBRARY DESTINATION swarmtrack_cpp)
