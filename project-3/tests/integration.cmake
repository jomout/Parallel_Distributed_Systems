file(MAKE_DIRECTORY "${WORK_DIR}")

function(check_simulation name output)
  file(REMOVE "${output}")
  execute_process(
    COMMAND "${SEQUENTIAL}" ${ARGN} --output "${output}"
    RESULT_VARIABLE status
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "${name}: simulation failed (exit ${status}): ${error}")
  endif()
  if(NOT EXISTS "${output}")
    message(FATAL_ERROR "${name}: no output file was created")
  endif()
endfunction()

function(test_interactive_simulation)
  set(directory "${WORK_DIR}/interactive")
  file(MAKE_DIRECTORY "${directory}")
  set(input "${directory}/input.txt")
  set(lattice "${directory}/array_data.bin")
  file(WRITE "${input}" "4 2\n")
  file(REMOVE "${lattice}")

  execute_process(
    COMMAND "${SEQUENTIAL}"
    WORKING_DIRECTORY "${directory}"
    INPUT_FILE "${input}"
    RESULT_VARIABLE status
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
  )
  if(NOT status STREQUAL "0" OR NOT output MATCHES "Iteration 1:")
    message(FATAL_ERROR "interactive: expected two iterations, got exit ${status}: ${error}\n"
      "${output}")
  endif()
  if(NOT EXISTS "${lattice}")
    message(FATAL_ERROR "interactive: no output file was created")
  endif()

  file(SIZE "${lattice}" bytes)
  if(NOT bytes EQUAL 64)
    message(FATAL_ERROR "interactive: expected 16 native int values, got ${bytes} bytes")
  endif()
endfunction()

function(test_input_validation)
  set(input "${WORK_DIR}/invalid_width.txt")
  file(WRITE "${input}" "-1\n")

  execute_process(
    COMMAND "${SEQUENTIAL}"
    WORKING_DIRECTORY "${WORK_DIR}"
    INPUT_FILE "${input}"
    RESULT_VARIABLE status
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT status STREQUAL "2" OR NOT error MATCHES "Expected an integer")
    message(FATAL_ERROR "invalid_width: expected an invalid width to be rejected, "
      "got exit ${status}: ${error}")
  endif()

  execute_process(
    COMMAND "${SEQUENTIAL}" 7 3 --seed 4294967296 --output "${WORK_DIR}/invalid_seed.bin"
    RESULT_VARIABLE status
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT status STREQUAL "2" OR NOT error MATCHES "Invalid option or value: --seed")
    message(FATAL_ERROR "invalid_seed: expected an out-of-range seed to be rejected, "
      "got exit ${status}: ${error}")
  endif()
endfunction()

function(test_reproducible_initialization)
  set(first "${WORK_DIR}/seeded-1.bin")
  set(second "${WORK_DIR}/seeded-2.bin")
  check_simulation(first_seeded "${first}" 7 3 --seed 42)
  check_simulation(second_seeded "${second}" 7 3 --seed 42)

  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E compare_files "${first}" "${second}"
    RESULT_VARIABLE status
  )
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "reproducible_initialization: the same seed produced different output")
  endif()
endfunction()

function(test_output_preservation)
  set(output "${WORK_DIR}/write_failure.bin")
  check_simulation(write_failure_setup "${output}" 7 3 --seed 42)
  file(SHA256 "${output}" original_hash)

  # Limit file size to force a write failure after creating the temporary output.
  execute_process(
    COMMAND sh -c [=[trap '' XFSZ && ulimit -f 1 && exec "$@"]=] sh
      "${SEQUENTIAL}" 64 1 --output "${output}"
    RESULT_VARIABLE status
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT status STREQUAL "1" OR NOT error MATCHES "Cannot write output file")
    message(FATAL_ERROR "write_failure: expected a write failure, got exit ${status}: ${error}")
  endif()
  if(NOT EXISTS "${output}")
    message(FATAL_ERROR "write_failure: previous output was removed")
  endif()

  file(SHA256 "${output}" current_hash)
  if(NOT current_hash STREQUAL original_hash)
    message(FATAL_ERROR "write_failure: previous output was damaged")
  endif()

  file(GLOB temporary_files "${output}.tmp.*")
  if(temporary_files)
    message(FATAL_ERROR "write_failure: temporary output was left behind: ${temporary_files}")
  endif()
endfunction()

function(check_comparison name first second expected_status diagnostic)
  execute_process(
    COMMAND "${COMPARE}" "${first}" "${second}"
    RESULT_VARIABLE status
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
  )
  if(NOT status STREQUAL expected_status OR NOT output MATCHES "${diagnostic}")
    message(FATAL_ERROR "${name}: expected exit ${expected_status} and '${diagnostic}', "
      "got exit ${status}: ${output}${error}")
  endif()
endfunction()

function(test_file_comparison)
  set(first "${WORK_DIR}/first.bin")
  set(second "${WORK_DIR}/second.bin")
  file(WRITE "${first}" "abc")
  file(WRITE "${second}" "abc")
  check_comparison(equal_files "${first}" "${second}" 0 "Arrays are equal")

  file(APPEND "${second}" "d")
  check_comparison(different_file_lengths "${first}" "${second}" 1 "Arrays are not equal")
endfunction()

test_interactive_simulation()
test_input_validation()
test_reproducible_initialization()
test_output_preservation()
test_file_comparison()
