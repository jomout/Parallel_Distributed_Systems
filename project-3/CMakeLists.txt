cmake_minimum_required(VERSION 3.20)
project(IsingModel LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(ISING_CUDA "Build the CUDA variants" OFF)
option(ISING_CLANG_TIDY "Run clang-tidy on the C targets while building" OFF)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options("$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Wpedantic>")
endif()

if(ISING_CLANG_TIDY)
  find_program(CLANG_TIDY_EXECUTABLE NAMES clang-tidy REQUIRED)
  set(CMAKE_C_CLANG_TIDY "${CLANG_TIDY_EXECUTABLE}")
endif()

add_library(ising_core STATIC src/lattice.c src/lattice_io.c)
target_include_directories(ising_core PUBLIC include)

add_library(ising_cli STATIC src/cli.c)

function(add_backend backend source)
  add_executable(ising-${backend} src/main.c src/backends/${source})
  target_include_directories(ising-${backend} PRIVATE src)
  target_link_libraries(ising-${backend} PRIVATE ising_core ising_cli)
endfunction()

add_backend(sequential sequential.c)
add_executable(ising-compare src/compare.c)

if(ISING_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  # Resolve the CUDA headers from the working directory in compile_commands.json.
  if(CUDAToolkit_ROOT)
    file(CREATE_LINK "${CUDAToolkit_ROOT}" "${CMAKE_BINARY_DIR}/cuda-toolkit" SYMBOLIC)
  endif()

  add_library(ising_cuda_runner STATIC src/backends/cuda/runner.cu)
  target_include_directories(ising_cuda_runner PUBLIC src)
  target_link_libraries(ising_cuda_runner PRIVATE ising_core ising_cli)

  foreach(variant IN ITEMS v1 v2 v3_1 v3_2)
    add_backend(${variant} cuda/${variant}.cu)
    target_link_libraries(ising-${variant} PRIVATE ising_cuda_runner)
  endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(ising-lattice-test tests/lattice.c)
  target_link_libraries(ising-lattice-test PRIVATE ising_core)
  add_test(NAME ising-lattice COMMAND ising-lattice-test)
  add_test(NAME ising-cli
    COMMAND ${CMAKE_COMMAND}
      -D "SEQUENTIAL=$<TARGET_FILE:ising-sequential>"
      -D "COMPARE=$<TARGET_FILE:ising-compare>"
      -D "WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/tests/cli"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration.cmake")

  if(ISING_CUDA)
    add_executable(ising-stencil-test tests/stencil.cu)
    target_include_directories(ising-stencil-test PRIVATE src)
    target_link_libraries(ising-stencil-test PRIVATE ising_core)
    add_test(NAME ising-stencil COMMAND ising-stencil-test)

    add_test(NAME ising-cuda-parity
      COMMAND ${CMAKE_COMMAND}
        -D "SEQUENTIAL=$<TARGET_FILE:ising-sequential>"
        -D "V1=$<TARGET_FILE:ising-v1>"
        -D "V2=$<TARGET_FILE:ising-v2>"
        -D "V3_1=$<TARGET_FILE:ising-v3_1>"
        -D "V3_2=$<TARGET_FILE:ising-v3_2>"
        -D "WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/tests/cuda"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda.cmake")
    set_tests_properties(ising-cuda-parity PROPERTIES LABELS gpu TIMEOUT 120)
  endif()
endif()
