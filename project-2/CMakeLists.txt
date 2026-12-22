cmake_minimum_required(VERSION 3.20)
project(KSelect LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KSELECT_CLANG_TIDY "Run clang-tidy while building" OFF)

find_package(MPI REQUIRED COMPONENTS CXX)

add_library(kselect_core STATIC src/selection.cpp)
target_compile_features(kselect_core PUBLIC cxx_std_23)
target_include_directories(kselect_core PUBLIC include)

add_library(kselect_cli STATIC src/cli.cpp)

function(add_backend backend)
  add_executable(kselect-${backend} src/main.cpp src/backends/${backend}.cpp)
  target_link_libraries(kselect-${backend} PRIVATE kselect_core kselect_cli)
  target_include_directories(kselect-${backend} PRIVATE src)
endfunction()

add_backend(sequential)
add_backend(mpi)
target_link_libraries(kselect-mpi PRIVATE MPI::MPI_CXX)

if(KSELECT_CLANG_TIDY)
  find_program(CLANG_TIDY_EXECUTABLE NAMES clang-tidy REQUIRED)
endif()

foreach(target IN ITEMS kselect_core kselect_cli kselect-sequential kselect-mpi)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(KSELECT_CLANG_TIDY)
    set_property(TARGET ${target} PROPERTY CXX_CLANG_TIDY "${CLANG_TIDY_EXECUTABLE}")
  endif()
endforeach()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(integration_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration.py")
  add_test(NAME kselect-sequential
    COMMAND ${Python3_EXECUTABLE} "${integration_test}" $<TARGET_FILE:kselect-sequential>)
  add_test(NAME kselect-mpi
    COMMAND ${Python3_EXECUTABLE} "${integration_test}"
      ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
      $<TARGET_FILE:kselect-mpi> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(kselect-mpi PROPERTIES PROCESSORS 3
    ENVIRONMENT "OMPI_MCA_rmaps_default_mapping_policy=:oversubscribe")
  set_tests_properties(kselect-sequential kselect-mpi PROPERTIES TIMEOUT 90)
endif()
