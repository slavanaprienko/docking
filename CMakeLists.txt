cmake_minimum_required(VERSION 3.20)
project(docking VERSION 0.18.0 LANGUAGES CXX)

find_package(Threads REQUIRED)
find_path(GEMMI_INCLUDE_DIR gemmi/cif.hpp REQUIRED)
include(GNUInstallDirs)
include(CheckCXXCompilerFlag)
include(CheckIPOSupported)

option(DOCKING_NATIVE "Tune release builds for this CPU" ON)
option(DOCKING_BUILD_PARALLEL_REFINE "Also build docking-parallel-refine" OFF)
option(DOCKING_BUILD_POSE_ARCHIVE "Build and install the archive exporter for history workflows" OFF)
option(DOCKING_BUILD_POSE_REFINER "Build atom-specific ranking, interaction geometry and rigid adjustment" OFF)
option(DOCKING_BUILD_TESTS "Build native regression tests for CTest" OFF)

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
set(tune_for_host "${DOCKING_NATIVE}")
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
    check_cxx_compiler_flag(${native_flag} DOCKING_HAS_NATIVE_FLAG)
endif()
check_ipo_supported(RESULT docking_has_ipo LANGUAGES CXX)

set(grid_cache_sources
    CMakeLists.txt
    src/structure.cpp
    src/grid.cpp
    src/native_interaction.hpp
    src/grid_cache.hpp
    src/pair_field.hpp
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
    "|${CMAKE_OSX_ARCHITECTURES}|${DOCKING_NATIVE}|${CMAKE_CXX_FLAGS}"
    "|${CMAKE_CXX_FLAGS_RELEASE}|${CMAKE_CXX_FLAGS_DEBUG}|${CMAKE_CXX_FLAGS_RELWITHDEBINFO}|${CMAKE_CXX_FLAGS_MINSIZEREL}")
string(SHA256 grid_cache_abi "${grid_cache_inputs}")

function(add_dock_command target abi)
    add_executable(${target} ${ARGN} ${dock_search_sources})
    target_include_directories(${target} SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_compile_definitions(${target} PRIVATE DOCKING_VERSION="${PROJECT_VERSION}"
                               DOCKING_GRID_ABI="${abi}-$<CONFIG>")
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(${target} PRIVATE Threads::Threads)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(tune_for_host AND DOCKING_HAS_NATIVE_FLAG)
        target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:${native_flag}>)
    endif()
    if(docking_has_ipo)
        set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    endif()
endfunction()

add_dock_command(docking "${grid_cache_abi}" src/main.cpp)
install(TARGETS docking RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_dock_command(docking-pose-archive "${grid_cache_abi}" EXCLUDE_FROM_ALL
                 benchmarks/pose_ranking/archive.cpp)
target_include_directories(docking-pose-archive PRIVATE src)
# Restrict four-lane search to the archive build tested for numerical parity.
# The portable archive and the ordinary docking command use the scalar solver.
if(APPLE AND NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$"
   AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.0.0.21000101"
   AND tune_for_host AND DOCKING_HAS_NATIVE_FLAG AND docking_has_ipo
   AND CMAKE_CXX_FLAGS STREQUAL "" AND CMAKE_CXX_FLAGS_RELEASE STREQUAL "-O3 -DNDEBUG")
    target_compile_definitions(docking-pose-archive PRIVATE
                               $<$<CONFIG:Release>:DOCKING_ARCHIVE_VECTOR>)
endif()
if(DOCKING_BUILD_POSE_ARCHIVE OR DOCKING_BUILD_POSE_REFINER)
    set_target_properties(docking-pose-archive PROPERTIES EXCLUDE_FROM_ALL FALSE)
    install(TARGETS docking-pose-archive RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

add_executable(docking-pose-terms EXCLUDE_FROM_ALL benchmarks/pose_terms.cpp ${dock_interaction_sources})
target_include_directories(docking-pose-terms PRIVATE src)
target_include_directories(docking-pose-terms SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
target_compile_features(docking-pose-terms PRIVATE cxx_std_20)
set_target_properties(docking-pose-terms PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(docking-pose-terms PRIVATE Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(docking-pose-terms PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(tune_for_host AND DOCKING_HAS_NATIVE_FLAG)
    target_compile_options(docking-pose-terms PRIVATE $<$<CONFIG:Release>:${native_flag}>)
endif()

add_executable(docking-pair-features EXCLUDE_FROM_ALL benchmarks/pair_features.cpp
               src/structure.cpp src/chemistry.cpp src/ring.cpp src/hydrogen.cpp)
target_include_directories(docking-pair-features PRIVATE src)
target_include_directories(docking-pair-features SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
target_compile_features(docking-pair-features PRIVATE cxx_std_20)
set_target_properties(docking-pair-features PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(docking-pair-features PRIVATE Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(docking-pair-features PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(tune_for_host AND DOCKING_HAS_NATIVE_FLAG)
    target_compile_options(docking-pair-features PRIVATE $<$<CONFIG:Release>:${native_flag}>)
endif()

if(DOCKING_BUILD_PARALLEL_REFINE)
    # Keep the accelerated map writer in a separate cache namespace. Only the
    # tested floating-point configuration opts in. Other builds use the same
    # implementation and cache key as docking.
    set(parallel_abi "${grid_cache_abi}")
    set(enable_parallel_refine OFF)
    if(APPLE AND NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$"
       AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"
       AND CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "21.0.0.21000101"
       AND tune_for_host AND DOCKING_HAS_NATIVE_FLAG AND docking_has_ipo
       AND CMAKE_CXX_FLAGS STREQUAL "" AND CMAKE_CXX_FLAGS_RELEASE STREQUAL "-O3 -DNDEBUG")
        string(SHA256 packed_abi "${grid_cache_inputs}|interleaved")
        set(parallel_abi "$<IF:$<CONFIG:Release>,${packed_abi},${grid_cache_abi}>")
        set(enable_parallel_refine ON)
        message(STATUS "docking-parallel-refine: ARM64 acceleration in Release")
    else()
        message(STATUS "docking-parallel-refine: standard implementation on this configuration")
    endif()
    add_dock_command(docking-parallel-refine "${parallel_abi}" src/main.cpp)
    if(enable_parallel_refine)
        target_compile_definitions(docking-parallel-refine PRIVATE
                                   $<$<CONFIG:Release>:DOCKING_PARALLEL_REFINE>)
    endif()
    install(TARGETS docking-parallel-refine RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT ParallelRefine EXCLUDE_FROM_ALL)
endif()

add_library(docking-template-matcher SHARED src/template_match.cpp)
target_compile_features(docking-template-matcher PRIVATE cxx_std_20)
set_target_properties(docking-template-matcher PROPERTIES CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(docking-template-matcher PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(tune_for_host AND DOCKING_HAS_NATIVE_FLAG)
    target_compile_options(docking-template-matcher PRIVATE $<$<CONFIG:Release>:${native_flag}>)
endif()
install(TARGETS docking-template-matcher LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(DOCKING_BUILD_POSE_REFINER)
    add_library(docking-rigid SHARED
                src/refinement/coverage.cpp src/refinement/directions.cpp src/refinement/typing.cpp
                src/refinement/atom_contacts.cpp src/refinement/choice_forest.cpp
                src/refinement/contest_contacts.cpp src/refinement/contest_relief.cpp
                src/refinement/physics/basis.cpp src/refinement/physics/nacre.cpp
                src/refinement/physics/littoral.cpp
                src/structure.cpp src/chemistry.cpp src/ring.cpp src/hydrogen.cpp)
    target_link_libraries(docking-rigid PRIVATE Threads::Threads)
    target_include_directories(docking-rigid PRIVATE src)
    target_include_directories(docking-rigid SYSTEM PRIVATE ${GEMMI_INCLUDE_DIR})
    target_compile_features(docking-rigid PRIVATE cxx_std_20)
    set_target_properties(docking-rigid PROPERTIES CXX_EXTENSIONS OFF
                          CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN TRUE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(docking-rigid PRIVATE -Wall -Wextra -Wpedantic)
        set_property(SOURCE src/refinement/atom_contacts.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    endif()
    if(tune_for_host AND DOCKING_HAS_NATIVE_FLAG)
        target_compile_options(docking-rigid PRIVATE $<$<CONFIG:Release>:${native_flag}>)
    endif()
    install(TARGETS docking-rigid LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                                    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(DOCKING_BUILD_TESTS)
    enable_testing()
    add_dock_command(docking-pose-tests "${grid_cache_abi}" tests/pose_contacts.cpp)
    target_include_directories(docking-pose-tests PRIVATE src)
    add_test(NAME pose-contacts-and-ranking COMMAND docking-pose-tests
             "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/weights/pose-pool.fdpose")
endif()

include(cmake/Packaging.cmake)
