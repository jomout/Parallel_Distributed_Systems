file(MAKE_DIRECTORY "${WORK_DIR}")
set(input "${WORK_DIR}/input.txt")

file(WRITE "${input}" "4 2\n")
execute_process(COMMAND "${SEQUENTIAL}" WORKING_DIRECTORY "${WORK_DIR}" INPUT_FILE "${input}"
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "0" OR NOT output MATCHES "Iteration 1:")
  message(FATAL_ERROR "Sequential simulation failed: ${error}")
endif()

set(lattice "${WORK_DIR}/array_data.bin")
file(SIZE "${lattice}" bytes)
if(NOT bytes EQUAL 64)
  message(FATAL_ERROR "Expected 16 native int values, got ${bytes} bytes")
endif()

file(WRITE "${input}" "-1\n")
execute_process(COMMAND "${SEQUENTIAL}" WORKING_DIRECTORY "${WORK_DIR}" INPUT_FILE "${input}"
  RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
if(NOT status STREQUAL "2" OR NOT error MATCHES "Expected an integer")
  message(FATAL_ERROR "Expected an invalid width to be rejected: ${error}")
endif()

set(first_seeded "${WORK_DIR}/seeded-1.bin")
set(second_seeded "${WORK_DIR}/seeded-2.bin")
foreach(destination IN ITEMS "${first_seeded}" "${second_seeded}")
  execute_process(COMMAND "${SEQUENTIAL}" 7 3 --seed 42 --output "${destination}"
    RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "Seeded simulation failed: ${error}")
  endif()
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${first_seeded}" "${second_seeded}"
  RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "The same seed produced different output")
endif()

execute_process(COMMAND "${SEQUENTIAL}" 7 3 --seed 4294967296 --output "${first_seeded}"
  RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
if(NOT status STREQUAL "2" OR NOT error MATCHES "Invalid option or value: --seed")
  message(FATAL_ERROR "Expected an out-of-range seed to be rejected: ${error}")
endif()

file(SHA256 "${first_seeded}" original_hash)
execute_process(
  COMMAND sh -c [=[trap '' XFSZ && ulimit -f 1 && exec "$@"]=] sh
    "${SEQUENTIAL}" 64 1 --output "${first_seeded}"
  RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
file(SHA256 "${first_seeded}" current_hash)
file(GLOB temporary_files "${first_seeded}.tmp.*")
if(NOT status STREQUAL "1" OR NOT error MATCHES "Cannot write output file" OR
   NOT current_hash STREQUAL original_hash OR temporary_files)
  message(FATAL_ERROR "A failed write did not preserve the previous lattice: ${error}")
endif()

set(first "${WORK_DIR}/first.bin")
set(second "${WORK_DIR}/second.bin")
file(WRITE "${first}" "abc")
file(WRITE "${second}" "abc")
execute_process(COMMAND "${COMPARE}" "${first}" "${second}"
  RESULT_VARIABLE status OUTPUT_VARIABLE output)
if(NOT status STREQUAL "0" OR NOT output MATCHES "Arrays are equal")
  message(FATAL_ERROR "Expected equal files to compare successfully")
endif()

file(APPEND "${second}" "d")
execute_process(COMMAND "${COMPARE}" "${first}" "${second}"
  RESULT_VARIABLE status OUTPUT_VARIABLE output)
if(NOT status STREQUAL "1" OR NOT output MATCHES "Arrays are not equal")
  message(FATAL_ERROR "Expected files with different lengths to compare unequal")
endif()
