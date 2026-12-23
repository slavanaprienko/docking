cmake_minimum_required(VERSION 3.20)
project(docking_tanimoto LANGUAGES CXX)

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)

add_library(docking_tanimoto SHARED tanimoto.cpp)
target_compile_features(docking_tanimoto PRIVATE cxx_std_20)
set_target_properties(docking_tanimoto PROPERTIES CXX_EXTENSIONS OFF WINDOWS_EXPORT_ALL_SYMBOLS ON)

option(DOCKING_NATIVE "Tune release builds for this CPU" ON)
if(DOCKING_NATIVE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(native_flag -mcpu=native)
    else()
        set(native_flag -march=native)
    endif()
    check_cxx_compiler_flag(${native_flag} has_native_flag)
    if(has_native_flag)
        target_compile_options(docking_tanimoto PRIVATE $<$<CONFIG:Release>:${native_flag}>)
    endif()
endif()

install(TARGETS docking_tanimoto LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
