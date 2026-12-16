# Run separate OS processes; no resident object or in-memory cache can
# carry state across the test boundary. Default cache path only.
set(ENV{ROOTS_RAX_PERSIST} "1")
set(ENV{ROOTS_RAX_PERSIST_DIR} "")
set(ENV{ROOTS_RAX_CPU_FP32} "0")
set(ENV{ROOTS_RAX_PROMPT_MEMO_MIB} "4")
set(ENV{ROOTS_RAX_OPERATION_MEMO_MIB} "4")
foreach(action seed restore cleanup)
  execute_process(COMMAND "${EXECUTABLE}" persist-fixture "${MODEL}" "${action}" cpu
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "RAX persistent process ${action}: ${status}")
  endif()
endforeach()
