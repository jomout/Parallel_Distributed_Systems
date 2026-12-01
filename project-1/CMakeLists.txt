cmake_minimum_required(VERSION 3.20)
project(GraphMinor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(GRAPH_MINOR_OPENMP "Build the OpenMP backend" ON)
option(GRAPH_MINOR_OPENCILK "Build the OpenCilk backend" OFF)
option(GRAPH_MINOR_CLANG_TIDY "Run clang-tidy while building" OFF)

add_library(graph_minor_core STATIC src/matrix.cpp src/graph_minor.cpp)
target_compile_features(graph_minor_core PUBLIC cxx_std_23)
target_include_directories(graph_minor_core PUBLIC include)

add_library(graph_minor_cli STATIC src/cli.cpp)

function(add_backend backend)
  add_executable(graph-minor-${backend} src/main.cpp src/backends/${backend}.cpp)
  target_link_libraries(graph-minor-${backend} PRIVATE graph_minor_core graph_minor_cli)
  target_include_directories(graph-minor-${backend} PRIVATE src)
endfunction()

add_backend(sequential)
set(backend_targets graph-minor-sequential)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
add_backend(pthreads)
target_link_libraries(graph-minor-pthreads PRIVATE Threads::Threads)
list(APPEND backend_targets graph-minor-pthreads)

if(GRAPH_MINOR_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  add_backend(openmp)
  target_link_libraries(graph-minor-openmp PRIVATE OpenMP::OpenMP_CXX)
  list(APPEND backend_targets graph-minor-openmp)
endif()

if(GRAPH_MINOR_OPENCILK)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-fopencilk")
  check_cxx_source_compiles("
    #include <cilk/cilk.h>
    int main() { cilk_for (int i = 0; i < 2; ++i) {} }
  " GRAPH_MINOR_HAS_OPENCILK)
  unset(CMAKE_REQUIRED_FLAGS)
  if(NOT GRAPH_MINOR_HAS_OPENCILK)
    message(FATAL_ERROR "Set CMAKE_CXX_COMPILER to the OpenCilk clang++ executable.")
  endif()

  add_backend(opencilk)
  target_compile_options(graph-minor-opencilk PRIVATE -fopencilk)
  target_link_options(graph-minor-opencilk PRIVATE -fopencilk)
  list(APPEND backend_targets graph-minor-opencilk)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(target IN ITEMS graph_minor_core graph_minor_cli ${backend_targets})
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endforeach()
endif()

if(GRAPH_MINOR_CLANG_TIDY)
  find_program(CLANG_TIDY_EXECUTABLE NAMES clang-tidy REQUIRED)
  foreach(target IN ITEMS graph_minor_core graph_minor_cli ${backend_targets})
    if(NOT target STREQUAL "graph-minor-opencilk")
      set_property(TARGET ${target} PROPERTY CXX_CLANG_TIDY "${CLANG_TIDY_EXECUTABLE}")
    endif()
  endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
  foreach(target IN LISTS backend_targets)
    add_test(NAME ${target}
      COMMAND ${CMAKE_COMMAND}
        -D PROGRAM=$<TARGET_FILE:${target}>
        -D BACKEND=${target}
        -D WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/tests/${target}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration.cmake)
  endforeach()
  add_executable(graph-minor-matrix-test tests/matrix.cpp)
  target_link_libraries(graph-minor-matrix-test PRIVATE graph_minor_core)
  add_test(NAME graph-minor-matrix-test COMMAND graph-minor-matrix-test)
endif()
