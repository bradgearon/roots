# Run via CTest. The executable must work from an empty directory and
# produce the same resident-register results as the source runner.
file(MAKE_DIRECTORY "${WORK}/isolated")
execute_process(COMMAND "${PROGRAM}" WORKING_DIRECTORY "${WORK}/isolated"
  RESULT_VARIABLE packaged_rc OUTPUT_VARIABLE packaged ERROR_VARIABLE packaged_err)
if(NOT packaged_rc STREQUAL "0")
  message(FATAL_ERROR "Packaged executable failed: ${packaged_rc} ${packaged_err}")
endif()
execute_process(COMMAND "${RUNNER}" --ram "${SOURCE}" "${BUDGET}"
  RESULT_VARIABLE source_rc OUTPUT_VARIABLE interpreted ERROR_VARIABLE interpreted_err)
if(NOT source_rc STREQUAL "0")
  message(FATAL_ERROR "Source execution failed: ${source_rc} ${interpreted_err}")
endif()
foreach(output packaged interpreted)
  if(NOT "${${output}}" MATCHES "validated=yes allocated_bytes=0 retained_bytes=0")
    message(FATAL_ERROR "Missing final success/reclamation: ${output}")
  endif()
endforeach()
# Ignore timing, compare all returned/check register values and order.
string(REGEX MATCHALL "register=[A-Za-z0-9_]+ result=[0-9]+" packaged_results "${packaged}")
string(REGEX MATCHALL "register=[A-Za-z0-9_]+ result=[0-9]+" source_results "${interpreted}")
if(NOT packaged_results STREQUAL source_results)
  message(FATAL_ERROR "Register results differ: ${packaged_results} vs ${source_results}")
endif()
file(WRITE "${WORK}/invalid.rfa" "alloc x 1\nexec x add:1\nfree x\n")
file(REMOVE "${WORK}/invalid-plan.h")
execute_process(COMMAND "${COMPILER}" "${WORK}/invalid.rfa" "${WORK}/invalid-plan.h" 4 ram
  RESULT_VARIABLE invalid_rc OUTPUT_VARIABLE ignored ERROR_VARIABLE invalid_err)
if(invalid_rc STREQUAL "0" OR EXISTS "${WORK}/invalid-plan.h")
  message(FATAL_ERROR "Invalid input produced a compiled plan")
endif()
message(STATUS "Standalone execution, source parity and invalid-source rejection passed")
