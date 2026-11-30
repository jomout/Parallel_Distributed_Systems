file(MAKE_DIRECTORY "${WORK_DIR}")
set(input "${WORK_DIR}/input.mtx")
set(output "${WORK_DIR}/output.txt")

function(check_result expected clusters)
  execute_process(COMMAND "${PROGRAM}" "${input}" --clusters "${clusters}" --output "${output}" ${ARGN}
    RESULT_VARIABLE result ERROR_VARIABLE error OUTPUT_QUIET)
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Contraction failed: ${error}")
  endif()
  file(READ "${output}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Expected [${expected}], got [${actual}]")
  endif()
endfunction()

# Unsorted rows, asymmetric coordinates, duplicate entries and cancellation.
file(WRITE "${input}" [=[%%MatrixMarket matrix coordinate real general
4 4 7
4 1 5
1 4 3
3 2 -3
1 4 2
2 2 7
3 3 1
2 4 -7
]=])
check_result("0 0 1\n0 1 2\n1 0 5\n" 2)

file(WRITE "${input}" [=[%%MatrixMarket matrix coordinate pattern symmetric
% One edge is stored in the lower triangle.
3 3 2
2 1
3 3
]=])
check_result("0 0 1\n0 1 1\n1 0 1\n" 2)

file(WRITE "${input}" "%%MatrixMarket matrix coordinate integer skew-symmetric\n2 2 1\n2 1 9\n")
check_result("0 1 -9\n1 0 9\n" 2)

file(WRITE "${input}" "%%MatrixMarket matrix coordinate real general\n2 2 0\n")
check_result("" 2)

file(WRITE "${input}" "%%MatrixMarket matrix coordinate real general\n2 2 1\n1 2 1.0000000000000002\n")
check_result("0 1 1.0000000000000002\n" 2)

function(check_rejected diagnostic)
  execute_process(COMMAND "${PROGRAM}" "${input}" --output "${output}"
    RESULT_VARIABLE result ERROR_VARIABLE error OUTPUT_QUIET)
  if(NOT result STREQUAL "1" OR NOT error MATCHES "${diagnostic}")
    message(FATAL_ERROR "Expected '${diagnostic}', got exit ${result}: ${error}")
  endif()
endfunction()

file(WRITE "${input}" "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 4\n")
check_rejected("invalid matrix entry")

file(WRITE "${input}" "%%MatrixMarket matrix coordinate real symmetric\n2 2 2\n2 1 5\n1 2 5\n")
check_rejected("requires lower-triangular entries")

file(WRITE "${input}" "%%MatrixMarket matrix coordinate real general\n1 1 2\n1 1 1e308\n1 1 1e308\n")
check_rejected("cluster sum exceeds the supported numeric range")

execute_process(COMMAND "${PROGRAM}" --help RESULT_VARIABLE result OUTPUT_VARIABLE help)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "Expected --help to succeed")
endif()
if(BACKEND MATCHES "^graph-minor-(pthreads|openmp)$")
  if(NOT help MATCHES "--threads")
    message(FATAL_ERROR "Expected backend to advertise --threads")
  endif()
  file(WRITE "${input}" [=[%%MatrixMarket matrix coordinate integer general
5 5 5
1 2 1
2 3 2
3 4 3
4 5 4
5 1 5
]=])
  set(expected "0 1 1\n1 2 2\n2 3 3\n3 4 4\n4 0 5\n")
  check_result("${expected}" 5 --threads 2)
  check_result("${expected}" 8 --threads 12)
elseif(help MATCHES "--threads")
  message(FATAL_ERROR "Unexpected --threads option for this backend")
endif()

if(BACKEND STREQUAL "graph-minor-sequential")
  # Force an actual write failure after creating the temporary output.
  file(WRITE "${input}" "%%MatrixMarket matrix coordinate integer general\n300 300 300\n")
  foreach(index RANGE 1 300)
    file(APPEND "${input}" "${index} ${index} 123456789\n")
  endforeach()
  file(WRITE "${output}" "previous result\n")
  execute_process(
    COMMAND sh -c [=[trap '' XFSZ && ulimit -f 1 && exec "$@"]=] sh
      "${PROGRAM}" "${input}" --output "${output}"
    RESULT_VARIABLE result ERROR_VARIABLE error OUTPUT_QUIET)
  if(NOT result STREQUAL "1" OR NOT error MATCHES "failed to write output file")
    message(FATAL_ERROR "Expected a write failure, got exit ${result}: ${error}")
  endif()
  file(READ "${output}" preserved)
  file(GLOB temporary_dirs "${WORK_DIR}/.graph-minor-*")
  if(NOT preserved STREQUAL "previous result\n" OR temporary_dirs)
    message(FATAL_ERROR "Write failure damaged the previous result or left temporary files")
  endif()
endif()
