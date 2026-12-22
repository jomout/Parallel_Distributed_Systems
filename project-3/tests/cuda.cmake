file(MAKE_DIRECTORY "${WORK_DIR}")

function(check_cuda_parity name width iterations block tile)
  set(directory "${WORK_DIR}/${name}")
  file(MAKE_DIRECTORY "${directory}")
  set(expected "${directory}/sequential.bin")
  file(REMOVE "${expected}")

  execute_process(
    COMMAND "${SEQUENTIAL}" "${width}" "${iterations}"
      --seed 42 --output "${expected}"
    RESULT_VARIABLE status
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "${name}: sequential reference failed (exit ${status}): ${error}")
  endif()

  foreach(variant IN ITEMS V1 V2 V3_1 V3_2)
    set(actual "${directory}/${variant}.bin")
    file(REMOVE "${actual}")
    set(args "${width}" "${iterations}" --seed 42 --output "${actual}" --block "${block}")
    if(variant STREQUAL "V2" OR variant STREQUAL "V3_2")
      list(APPEND args --tile "${tile}")
    endif()

    execute_process(
      COMMAND "${${variant}}" ${args}
      RESULT_VARIABLE status
      ERROR_VARIABLE error
      OUTPUT_QUIET
    )
    if(NOT status STREQUAL "0")
      message(FATAL_ERROR "${name}: ${variant} failed (exit ${status}): ${error}")
    endif()

    execute_process(
      COMMAND "${CMAKE_COMMAND}" -E compare_files "${expected}" "${actual}"
      RESULT_VARIABLE status
    )
    if(NOT status STREQUAL "0")
      message(FATAL_ERROR "${name}: ${variant} disagrees with the sequential reference "
        "for width ${width}, ${iterations} iterations, block ${block}, tile ${tile}")
    endif()
  endforeach()
endfunction()

check_cuda_parity(complete_blocks_and_tiles 32 3 8 2)
check_cuda_parity(partial_blocks_and_tiles 19 5 8 3)
check_cuda_parity(single_cell 1 1 8 2)
check_cuda_parity(zero_iterations 19 0 8 3)
