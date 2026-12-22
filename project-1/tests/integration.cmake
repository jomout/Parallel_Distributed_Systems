file(MAKE_DIRECTORY "${WORK_DIR}")

function(check_contraction name clusters matrix expected)
  set(input "${WORK_DIR}/${name}.mtx")
  set(output "${WORK_DIR}/${name}.txt")
  file(WRITE "${input}" "${matrix}")
  file(REMOVE "${output}")

  execute_process(
    COMMAND "${PROGRAM}" "${input}" --clusters "${clusters}" --output "${output}" ${ARGN}
    RESULT_VARIABLE result
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "${name}: contraction failed (exit ${result}): ${error}")
  endif()
  if(NOT EXISTS "${output}")
    message(FATAL_ERROR "${name}: no output file was created")
  endif()

  file(READ "${output}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "${name}:\nExpected:\n${expected}\nActual:\n${actual}")
  endif()
endfunction()

function(check_rejected name matrix diagnostic)
  set(input "${WORK_DIR}/${name}.mtx")
  set(output "${WORK_DIR}/${name}.txt")
  file(WRITE "${input}" "${matrix}")

  execute_process(
    COMMAND "${PROGRAM}" "${input}" --output "${output}"
    RESULT_VARIABLE result
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT result STREQUAL "1" OR NOT error MATCHES "${diagnostic}")
    message(FATAL_ERROR "${name}: expected '${diagnostic}', got exit ${result}: ${error}")
  endif()
endfunction()

# Matrix Market parsing and graph contraction.

check_contraction(unsorted_coordinates_and_cancellation 2
  [=[
%%MatrixMarket matrix coordinate real general
4 4 7
4 1 5
1 4 3
3 2 -3
1 4 2
2 2 7
3 3 1
2 4 -7
]=]
  [=[
0 0 1
0 1 2
1 0 5
]=]
)

check_contraction(symmetric_pattern_expansion 2
  [=[
%%MatrixMarket matrix coordinate pattern symmetric
% One edge is stored in the lower triangle.
3 3 2
2 1
3 3
]=]
  [=[
0 0 1
0 1 1
1 0 1
]=]
)

check_contraction(skew_symmetric_expansion 2
  [=[
%%MatrixMarket matrix coordinate integer skew-symmetric
2 2 1
2 1 9
]=]
  [=[
0 1 -9
1 0 9
]=]
)

check_contraction(empty_matrix 2
  [=[
%%MatrixMarket matrix coordinate real general
2 2 0
]=]
  ""
)

# Numerical precision.

check_contraction(fractional_weight 2
  [=[
%%MatrixMarket matrix coordinate real general
2 2 1
1 2 1.0009765625
]=]
  "0 1 1.0009765625\n"
)

check_contraction(integer_weight_above_2_to_53 2
  [=[
%%MatrixMarket matrix coordinate real general
2 2 1
1 2 9007199254740993
]=]
  "0 1 9007199254740993\n"
)

check_contraction(cancellation_with_large_weights 1
  [=[
%%MatrixMarket matrix coordinate real general
1 1 3
1 1 10000000000000000
1 1 1
1 1 -10000000000000000
]=]
  "0 0 1\n"
)

# Invalid input and arithmetic overflow.

check_rejected(out_of_bounds_coordinate
  [=[
%%MatrixMarket matrix coordinate real general
2 2 1
3 1 4
]=]
  "invalid matrix entry"
)

check_rejected(upper_triangular_symmetric_entry
  [=[
%%MatrixMarket matrix coordinate real symmetric
2 2 2
2 1 5
1 2 5
]=]
  "requires lower-triangular entries"
)

check_rejected(cluster_sum_overflow
  [=[
%%MatrixMarket matrix coordinate real general
1 1 2
1 1 1e4932
1 1 1e4932
]=]
  "cluster sum exceeds the supported numeric range"
)

# CLI options and thread scheduling.

execute_process(
  COMMAND "${PROGRAM}" --help
  RESULT_VARIABLE result
  OUTPUT_VARIABLE help
  ERROR_VARIABLE error
)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "help: expected success, got exit ${result}: ${error}")
endif()

if(BACKEND MATCHES "^graph-minor-(pthreads|openmp)$")
  if(NOT help MATCHES "--threads")
    message(FATAL_ERROR "help: expected backend to advertise --threads")
  endif()

  set(thread_matrix [=[
%%MatrixMarket matrix coordinate integer general
5 5 5
1 2 1
2 3 2
3 4 3
4 5 4
5 1 5
]=])
  set(thread_expected [=[
0 1 1
1 2 2
2 3 3
3 4 4
4 0 5
]=])

  check_contraction(uneven_thread_partition 5 "${thread_matrix}" "${thread_expected}" --threads 2)
  check_contraction(more_threads_than_active_clusters 8 "${thread_matrix}" "${thread_expected}" --threads 12)
elseif(help MATCHES "--threads")
  message(FATAL_ERROR "help: unexpected --threads option for this backend")
endif()

# Atomic output replacement.

if(BACKEND STREQUAL "graph-minor-sequential")
  set(input "${WORK_DIR}/write_failure.mtx")
  set(output "${WORK_DIR}/write_failure.txt")
  set(matrix "%%MatrixMarket matrix coordinate integer general\n300 300 300\n")
  foreach(index RANGE 1 300)
    string(APPEND matrix "${index} ${index} 123456789\n")
  endforeach()
  file(WRITE "${input}" "${matrix}")
  file(WRITE "${output}" "previous result\n")

  # Limit file size to force a write failure after creating the temporary output.
  execute_process(
    COMMAND sh -c [=[trap '' XFSZ && ulimit -f 1 && exec "$@"]=] sh
      "${PROGRAM}" "${input}" --output "${output}"
    RESULT_VARIABLE result
    ERROR_VARIABLE error
    OUTPUT_QUIET
  )
  if(NOT result STREQUAL "1" OR NOT error MATCHES "failed to write output file")
    message(FATAL_ERROR "write_failure: expected a write failure, got exit ${result}: ${error}")
  endif()

  file(READ "${output}" preserved)
  if(NOT preserved STREQUAL "previous result\n")
    message(FATAL_ERROR "write_failure: previous output was damaged")
  endif()

  file(GLOB temporary_dirs "${WORK_DIR}/.graph-minor-*")
  if(temporary_dirs)
    message(FATAL_ERROR "write_failure: temporary output was left behind: ${temporary_dirs}")
  endif()
endif()
