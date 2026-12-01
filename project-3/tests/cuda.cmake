file(MAKE_DIRECTORY "${WORK_DIR}")
set(expected "${WORK_DIR}/expected.bin")
set(actual "${WORK_DIR}/actual.bin")

function(check_case width iterations block tile)
  execute_process(COMMAND "${SEQUENTIAL}" "${width}" "${iterations}"
      --seed 42 --output "${expected}"
    RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "Sequential reference failed: ${error}")
  endif()

  foreach(variant IN ITEMS V1 V2 V3_1 V3_2)
    set(args "${width}" "${iterations}" --seed 42 --output "${actual}" --block "${block}")
    if(variant STREQUAL "V2" OR variant STREQUAL "V3_2")
      list(APPEND args --tile "${tile}")
    endif()
    execute_process(COMMAND "${${variant}}" ${args}
      RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
    if(NOT status STREQUAL "0")
      message(FATAL_ERROR "${variant} failed for width ${width}: ${error}")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${expected}" "${actual}"
      RESULT_VARIABLE status)
    if(NOT status STREQUAL "0")
      message(FATAL_ERROR "${variant} disagrees with the CPU for width ${width}, ${iterations} steps")
    endif()
  endforeach()
endfunction()

check_case(32 3 8 2)
check_case(19 5 8 3)
check_case(1 1 8 2)
check_case(19 0 8 3)
