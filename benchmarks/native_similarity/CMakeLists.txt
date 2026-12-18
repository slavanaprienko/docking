cmake_minimum_required(VERSION 3.20)
project(fixed_dock_tanimoto LANGUAGES CXX)

include(GNUInstallDirs)
include(CheckCXXCompilerFlag)

add_library(fixed_dock_tanimoto SHARED tanimoto.cpp)
target_compile_features(fixed_dock_tanimoto PRIVATE cxx_std_20)
set_target_properties(fixed_dock_tanimoto PROPERTIES CXX_EXTENSIONS OFF WINDOWS_EXPORT_ALL_SYMBOLS ON)

option(FIXED_DOCK_NATIVE "Tune release builds for this CPU" ON)
if(FIXED_DOCK_NATIVE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(native_flag -mcpu=native)
    else()
        set(native_flag -march=native)
    endif()
    check_cxx_compiler_flag(${native_flag} has_native_flag)
    if(has_native_flag)
        target_compile_options(fixed_dock_tanimoto PRIVATE $<$<CONFIG:Release>:${native_flag}>)
    endif()
endif()

install(TARGETS fixed_dock_tanimoto LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
