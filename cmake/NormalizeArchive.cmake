# CPack supplies the staged paths before publishing them in the output directory.
foreach(package IN LISTS CPACK_PACKAGE_FILES)
    if(package MATCHES "\\.tar\\.gz$")
        find_program(DOCKING_PACKAGE_PYTHON NAMES python3 python REQUIRED)
        execute_process(
            COMMAND "${DOCKING_PACKAGE_PYTHON}" -I "${CMAKE_CURRENT_LIST_DIR}/normalize_archive.py" "${package}"
            RESULT_VARIABLE archive_status)
        if(NOT archive_status STREQUAL "0")
            message(FATAL_ERROR "Could not normalize the Docking archive metadata")
        endif()
    endif()
endforeach()
