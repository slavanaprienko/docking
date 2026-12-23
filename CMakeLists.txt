cmake_minimum_required(VERSION 3.20)
project(fixed_dock VERSION 0.12.0 LANGUAGES CXX)

find_package(Threads REQUIRED)
find_path(GEMMI_INCLUDE_DIR gemmi/cif.hpp REQUIRED)
include(GNUInstallDirs)
include(CheckCXXCompilerFlag)
include(CheckIPOSupported)

option(FIXED_DOCK_NATIVE "Tune release builds for this CPU" ON)
option(FIXED_DOCK_BUILD_PARALLEL_REFINE "Also build fixed-dock-parallel-refine" OFF)
option(FIXED_DOCK_BUILD_POSE_ARCHIVE "Build and install the archive exporter for history workflows" OFF)
option(FIXED_DOCK_BUILD_POSE_REFINER "Build atom-specific ranking, interaction geometry and rigid adjustment" OFF)
option(FIXED_DOCK_BUILD_TESTS "Build native regression tests for CTest" OFF)

set(dock_interaction_sources
    src/structure.cpp
    src/chemistry.cpp
    src/ring.cpp
    src/grid.cpp
    src/hydrogen.cpp
    src/score_model.cpp)
set(dock_search_sources
    src/pose_ranker.cpp
    src/pose_contacts.cpp
    src/search.cpp
    src/template_packing.cpp
    ${dock_interaction_sources})
# Host tuning is unsuitable for a universal binary or a different target CPU.
set(tune_for_host "${FIXED_DOCK_NATIVE}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES
   AND NOT "${CMAKE_OSX_ARCHITECTURES}" STREQUAL "${CMAKE_SYSTEM_PROCESSOR}")
    set(tune_for_host OFF)
endif()
if(tune_for_host)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(native_flag -mcpu=native)
    else()
        set(native_flag -march=native)
    endif()
    check_cxx_compiler_flag(${native_flag} FIXED_DOCK_HAS_NATIVE_FLAG)
endif()
check_ipo_supported(RESULT fixed_dock_has_ipo LANGUAGES CXX)

set(grid_cache_sources
    CMakeLists.txt
    src/structure.cpp
    src/grid.cpp
    src/grid_cache.hpp
    src/dock.hpp
    src/chemistry.cpp
    src/score_model.hpp
    src/score_model.cpp
    src/parallel_refine.hpp
    src/interleaved_grid.inc)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${grid_cache_sources})
foreach(source IN LISTS grid_cache_sources)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${source}" source_hash)
    string(APPEND grid_cache_inputs "${source_hash}")
endforeach()
string(APPEND grid_cache_inputs
    "|${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_SYSTEM_NAME}|${CMAKE_SYSTEM_PROCESSOR}"
    "|${CMAKE_OSX_ARCHITECTURES}|${FIXED_DOCK_NATIVE}|${CMAKE_CXX_FLAGS}"
    "|${CMAKE_CXX_FLAGS_RELEASE}|${CMAKE_CXX_FLAGS_DEBUG}|${CMAKE_CXX_FLAGS_RELWITHDEBINFO}|${CMAKE_CXX_FLAGS_MINSIZEREL}")
string(SHA256 grid_cache_abi "${grid_cache_inputs}")

function(add_dock_command target abi)
    add_executable(${target} ${ARGN} ${dock_search_sources})
    target_include_directories(${target} SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_compile_definitions(${target} PRIVATE FIXED_DOCK_VERSION="${PROJECT_VERSION}"
                               FIXED_DOCK_GRID_ABI="${abi}-$<CONFIG>")
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(${target} PRIVATE Threads::Threads)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(tune_for_host AND FIXED_DOCK_HAS_NATIVE_FLAG)
        target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:${native_flag}>)
    endif()
    if(fixed_dock_has_ipo)
        set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    endif()
endfunction()

add_dock_command(fixed-dock "${grid_cache_abi}" src/main.cpp)
install(TARGETS fixed-dock RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_dock_command(fixed-dock-pose-archive "${grid_cache_abi}" EXCLUDE_FROM_ALL
                 benchmarks/pose_ranking/archive.cpp)
target_include_directories(fixed-dock-pose-archive PRIVATE src)
# Restrict four-lane search to the archive build tested for numerical parity.
# The portable archive and the ordinary fixed-dock command use the scalar solver.
if(APPLE AND NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$"
   AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.0.0.21000101"
   AND tune_for_host AND FIXED_DOCK_HAS_NATIVE_FLAG AND fixed_dock_has_ipo
   AND CMAKE_CXX_FLAGS STREQUAL "" AND CMAKE_CXX_FLAGS_RELEASE STREQUAL "-O3 -DNDEBUG")
    target_compile_definitions(fixed-dock-pose-archive PRIVATE
                               $<$<CONFIG:Release>:FIXED_DOCK_ARCHIVE_VECTOR>)
endif()
if(FIXED_DOCK_BUILD_POSE_ARCHIVE OR FIXED_DOCK_BUILD_POSE_REFINER)
    set_target_properties(fixed-dock-pose-archive PROPERTIES EXCLUDE_FROM_ALL FALSE)
    install(TARGETS fixed-dock-pose-archive RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

add_executable(fixed-dock-pose-terms EXCLUDE_FROM_ALL benchmarks/pose_terms.cpp ${dock_interaction_sources})
target_include_directories(fixed-dock-pose-terms PRIVATE src)
target_include_directories(fixed-dock-pose-terms SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
target_compile_features(fixed-dock-pose-terms PRIVATE cxx_std_20)
set_target_properties(fixed-dock-pose-terms PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(fixed-dock-pose-terms PRIVATE Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(fixed-dock-pose-terms PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(tune_for_host AND FIXED_DOCK_HAS_NATIVE_FLAG)
    target_compile_options(fixed-dock-pose-terms PRIVATE $<$<CONFIG:Release>:${native_flag}>)
endif()

if(FIXED_DOCK_BUILD_PARALLEL_REFINE)
    # Keep the accelerated map writer in a separate cache namespace. Only the
    # tested floating-point configuration opts in. Other builds use the same
    # implementation and cache key as fixed-dock.
    set(parallel_abi "${grid_cache_abi}")
    set(enable_parallel_refine OFF)
    if(APPLE AND NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$"
       AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"
       AND CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.0.0.21000101"
       AND tune_for_host AND FIXED_DOCK_HAS_NATIVE_FLAG AND fixed_dock_has_ipo
       AND CMAKE_CXX_FLAGS STREQUAL "" AND CMAKE_CXX_FLAGS_RELEASE STREQUAL "-O3 -DNDEBUG")
        string(SHA256 packed_abi "${grid_cache_inputs}|interleaved")
        set(parallel_abi "$<IF:$<CONFIG:Release>,${packed_abi},${grid_cache_abi}>")
        set(enable_parallel_refine ON)
        message(STATUS "fixed-dock-parallel-refine: ARM64 acceleration in Release")
    else()
        message(STATUS "fixed-dock-parallel-refine: standard implementation on this configuration")
    endif()
    add_dock_command(fixed-dock-parallel-refine "${parallel_abi}" src/main.cpp)
    if(enable_parallel_refine)
        target_compile_definitions(fixed-dock-parallel-refine PRIVATE
                                   $<$<CONFIG:Release>:FIXED_DOCK_PARALLEL_REFINE>)
    endif()
    install(TARGETS fixed-dock-parallel-refine RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT ParallelRefine EXCLUDE_FROM_ALL)
endif()

add_library(fixed-dock-template-matcher SHARED src/template_match.cpp)
target_compile_features(fixed-dock-template-matcher PRIVATE cxx_std_20)
set_target_properties(fixed-dock-template-matcher PROPERTIES CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(fixed-dock-template-matcher PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(tune_for_host AND FIXED_DOCK_HAS_NATIVE_FLAG)
    target_compile_options(fixed-dock-template-matcher PRIVATE $<$<CONFIG:Release>:${native_flag}>)
endif()
install(TARGETS fixed-dock-template-matcher LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(FIXED_DOCK_BUILD_POSE_REFINER)
    add_library(fixed-dock-rigid SHARED
                src/refinement/coverage.cpp src/refinement/directions.cpp src/refinement/typing.cpp
                src/refinement/atom_contacts.cpp src/refinement/choice_forest.cpp
                src/refinement/contest_contacts.cpp src/refinement/contest_relief.cpp
                src/refinement/physics/basis.cpp
                src/structure.cpp src/chemistry.cpp src/ring.cpp src/hydrogen.cpp)
    target_link_libraries(fixed-dock-rigid PRIVATE Threads::Threads)
    target_include_directories(fixed-dock-rigid PRIVATE src)
    target_include_directories(fixed-dock-rigid SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
    target_compile_features(fixed-dock-rigid PRIVATE cxx_std_20)
    set_target_properties(fixed-dock-rigid PROPERTIES CXX_EXTENSIONS OFF
                          CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN TRUE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(fixed-dock-rigid PRIVATE -Wall -Wextra -Wpedantic)
        set_property(SOURCE src/refinement/atom_contacts.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    endif()
    if(tune_for_host AND FIXED_DOCK_HAS_NATIVE_FLAG)
        target_compile_options(fixed-dock-rigid PRIVATE $<$<CONFIG:Release>:${native_flag}>)
    endif()
    install(TARGETS fixed-dock-rigid LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                                    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(FIXED_DOCK_BUILD_TESTS)
    enable_testing()
    add_dock_command(fixed-dock-pose-tests "${grid_cache_abi}" tests/pose_contacts.cpp)
    target_include_directories(fixed-dock-pose-tests PRIVATE src)
    add_test(NAME pose-contacts-and-ranking COMMAND fixed-dock-pose-tests
             "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/weights/pose-pool.fdpose")
endif()

include(cmake/Packaging.cmake)
