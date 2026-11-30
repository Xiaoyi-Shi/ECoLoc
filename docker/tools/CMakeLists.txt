cmake_minimum_required(VERSION 3.16)
project(ECoLocRVX LANGUAGES C CXX)

set(BUILD_TESTING OFF CACHE BOOL "")
find_package(SlicerExecutionModel REQUIRED)
include(${SlicerExecutionModel_USE_FILE})

foreach(filter Frangi Jerman Meijering OOF Sato Zhang)
  add_subdirectory("/src/rvx/${filter}Vesselness" "${filter}")
endforeach()
