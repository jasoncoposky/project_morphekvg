cmake_minimum_required(VERSION 3.20)
project(project_morphekvg VERSION 1.0.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MORPHEKVG_BUILD_TESTS "Build MorpheKVG unit, parity, and benchmark targets" ON)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
include(FetchContent)

# 1. Project MorpheKV (transitively includes project_morphe, xxHash, libzstd, libzmq)
set(_default_morphekv_dir "${CMAKE_CURRENT_SOURCE_DIR}/../project_morphekv")
set(MORPHEKV_DIR "${_default_morphekv_dir}" CACHE PATH "Path to project_morphekv repository")
if(NOT TARGET morphekv_engine)
    if(EXISTS "${MORPHEKV_DIR}/CMakeLists.txt")
        set(MORPHEKV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        add_subdirectory("${MORPHEKV_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/project_morphekv")
    else()
        message(FATAL_ERROR "project_morphekv not found at '${MORPHEKV_DIR}'. Set -DMORPHEKV_DIR=<path>.")
    endif()
endif()

# 2. Telos 1.0.0 Verified Graph Core Workspace (morphekvg_telos)
if(DEFINED ENV{TELOS_ROOT} AND NOT "$ENV{TELOS_ROOT}" STREQUAL "")
    set(_default_telos_root "$ENV{TELOS_ROOT}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../project_telos/cmake/TelosMacros.cmake")
    set(_default_telos_root "${CMAKE_CURRENT_SOURCE_DIR}/../project_telos")
else()
    set(_default_telos_root "")
endif()
set(TELOS_ROOT "${_default_telos_root}" CACHE PATH "Optional path to project_telos repository")

if(NOT "${TELOS_ROOT}" STREQUAL "" AND EXISTS "${TELOS_ROOT}/cmake/TelosMacros.cmake")
    include("${TELOS_ROOT}/cmake/TelosMacros.cmake")
    telos_add_library(morphekvg_telos
        WORKSPACE "${CMAKE_CURRENT_SOURCE_DIR}/telos"
        OPT O3
        LTO
    )
else()
    find_package(Telos REQUIRED HINTS "$ENV{HOME}/.local/lib/cmake/Telos" "/usr/local/lib/cmake/Telos")
    telos_add_workspace_library(morphekvg_telos
        WORKSPACE "${CMAKE_CURRENT_SOURCE_DIR}/telos"
        OPT_LEVEL 3
    )
endif()

# 3. MorpheKVG Graph Engine Library
add_library(morphekvg_engine INTERFACE)
add_library(morphekvg::engine ALIAS morphekvg_engine)

target_include_directories(morphekvg_engine INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(morphekvg_engine INTERFACE
    morphekvg_telos
    morphekv::engine
    morphe::morphe
    Threads::Threads
)

set(_default_dendron_dir "${CMAKE_CURRENT_SOURCE_DIR}/../project_dendron")
set(DENDRON_DIR "${_default_dendron_dir}" CACHE PATH "Path to project_dendron repository")
set(_default_enable_dendron_query OFF)
if(EXISTS "${DENDRON_DIR}/CMakeLists.txt")
    set(_default_enable_dendron_query ON)
endif()
option(MORPHEKVG_ENABLE_DENDRON_QUERY "Enable domain-agnostic Dendron query executor (morphekvg.row@1 + CompiledLens)" ${_default_enable_dendron_query})
if(MORPHEKVG_ENABLE_DENDRON_QUERY)
    if(NOT TARGET dendron_lens_lite3)
        if(EXISTS "${DENDRON_DIR}/CMakeLists.txt")
            set(DENDRON_BUILD_CLI OFF CACHE BOOL "" FORCE)
            set(DENDRON_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            set(DENDRON_ENABLE_Z3 OFF CACHE BOOL "" FORCE)
            if(EXISTS "${MORPHEKV_DIR}/../project_morphe/CMakeLists.txt")
                set(LITE3CPP_DIR "${MORPHEKV_DIR}/../project_morphe" CACHE PATH "" FORCE)
            endif()
            add_subdirectory("${DENDRON_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/project_dendron")
        else()
            message(FATAL_ERROR "project_dendron not found at '${DENDRON_DIR}'. Set -DDENDRON_DIR=<path> or -DMORPHEKVG_ENABLE_DENDRON_QUERY=OFF.")
        endif()
    endif()
    target_link_libraries(morphekvg_engine INTERFACE dendron_lens_lite3)
    target_compile_definitions(morphekvg_engine INTERFACE MORPHEKVG_HAS_DENDRON_QUERY=1)
endif()

option(MORPHEKVG_ENABLE_DENDRON_ACTIVE "Enable optional dendron::ActiveType governance hooks on morphekvg::Engine" OFF)
if(MORPHEKVG_ENABLE_DENDRON_ACTIVE)
    target_compile_definitions(morphekvg_engine INTERFACE MORPHEKVG_HAS_DENDRON_ACTIVE=1)
    if(TARGET dendron_active_lite3)
        target_link_libraries(morphekvg_engine INTERFACE dendron_active_lite3 dendron_synth)
    endif()
endif()

# 4. Standalone CDC Relay Tool (morphe_cdc_relay) & Standalone RPC Server (morphekvg_server)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/server/cdc_relay.cpp")
    add_executable(morphe_cdc_relay
        src/server/cdc_relay.cpp
    )
    target_include_directories(morphe_cdc_relay PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
    )
    target_link_libraries(morphe_cdc_relay PRIVATE morphekvg::engine Threads::Threads)
    if(NOT MSVC)
        target_compile_options(morphe_cdc_relay PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-O3>)
    endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/server/morphekvg_server_main.cpp")
    add_executable(morphekvg_server
        src/server/morphekvg_server_main.cpp
    )
    target_link_libraries(morphekvg_server PRIVATE morphekvg::engine Threads::Threads)
    if(NOT MSVC)
        target_compile_options(morphekvg_server PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-O3> -Wall -Wextra)
    endif()
endif()

# 5. Tests & Head-to-Head Parity Benchmarks against legacy C++ l3kvg
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND MORPHEKVG_BUILD_TESTS)
    enable_testing()

    if(NOT TARGET gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_Declare(
            gtest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG        v1.17.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(gtest)
    endif()

    add_executable(test_morphekvg_wave1
        tests/test_wave1_graph_primitives.cpp
    )
    target_link_libraries(test_morphekvg_wave1 PRIVATE morphekvg::engine gtest_main)
    if(NOT MSVC)
        target_compile_options(test_morphekvg_wave1 PRIVATE -O3 -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_wave1 COMMAND test_morphekvg_wave1)

    add_executable(test_morphekvg_wave2
        tests/test_wave2_bifurcated_substrate.cpp
    )
    target_link_libraries(test_morphekvg_wave2 PRIVATE morphekvg::engine gtest_main)
    if(NOT MSVC)
        target_compile_options(test_morphekvg_wave2 PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_wave2 COMMAND test_morphekvg_wave2)

    add_executable(bench_morphekvg_wave2_parity
        benchmarks/bench_wave2_parity.cpp
    )
    target_link_libraries(bench_morphekvg_wave2_parity PRIVATE morphekvg::engine)
    if(NOT MSVC)
        target_compile_options(bench_morphekvg_wave2_parity PRIVATE -O3 -march=native -Wall -Wextra)
    endif()

    add_executable(test_morphekvg_wave3
        tests/test_wave3_graph_engine.cpp
    )
    target_link_libraries(test_morphekvg_wave3 PRIVATE morphekvg::engine gtest_main)
    if(NOT MSVC)
        target_compile_options(test_morphekvg_wave3 PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_wave3 COMMAND test_morphekvg_wave3)

    add_executable(bench_morphekvg_wave3_parity
        benchmarks/bench_wave3_parity.cpp
    )
    target_link_libraries(bench_morphekvg_wave3_parity PRIVATE morphekvg::engine)
    if(NOT MSVC)
        target_compile_options(bench_morphekvg_wave3_parity PRIVATE -O3 -march=native -Wall -Wextra)
    endif()

    add_executable(test_morphekvg_wave4
        tests/test_wave4_query_cypher_federation.cpp
    )
    target_link_libraries(test_morphekvg_wave4 PRIVATE morphekvg::engine gtest_main)
    if(NOT MSVC)
        target_compile_options(test_morphekvg_wave4 PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_wave4 COMMAND test_morphekvg_wave4)

    add_executable(test_morphekvg_rpc
        tests/test_rpc_protocol.cpp
    )
    target_link_libraries(test_morphekvg_rpc PRIVATE morphekvg::engine gtest_main)
    if(NOT MSVC)
        target_compile_options(test_morphekvg_rpc PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_rpc COMMAND test_morphekvg_rpc)

    add_executable(test_morphekvg_engine_query_ext
        tests/test_engine_query_ext.cpp
    )
    target_link_libraries(test_morphekvg_engine_query_ext PRIVATE morphekvg::engine gtest_main)
    if(NOT MSVC)
        target_compile_options(test_morphekvg_engine_query_ext PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_engine_query_ext COMMAND test_morphekvg_engine_query_ext)

    if(MORPHEKVG_ENABLE_DENDRON_QUERY)
        add_executable(test_morphekvg_dendron_query
            tests/test_dendron_query.cpp
        )
        target_link_libraries(test_morphekvg_dendron_query PRIVATE morphekvg::engine gtest_main)
        if(NOT MSVC)
            target_compile_options(test_morphekvg_dendron_query PRIVATE -O3 -march=native -Wall -Wextra)
        endif()
        add_test(NAME test_morphekvg_dendron_query COMMAND test_morphekvg_dendron_query)
    endif()

    add_executable(test_morphekvg_server_client
        tests/test_server_client.cpp
    )
    target_link_libraries(test_morphekvg_server_client PRIVATE morphekvg::engine gtest_main)
    if(TARGET morphekvg_server)
        add_dependencies(test_morphekvg_server_client morphekvg_server)
        target_compile_definitions(test_morphekvg_server_client PRIVATE
            MORPHEKVG_SERVER_BIN="$<TARGET_FILE:morphekvg_server>"
        )
    endif()
    if(NOT MSVC)
        target_compile_options(test_morphekvg_server_client PRIVATE -O3 -march=native -Wall -Wextra)
    endif()
    add_test(NAME test_morphekvg_server_client COMMAND test_morphekvg_server_client)

    if(TARGET morphe_cdc_relay)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(
                NAME test_morphekvg_cdc_relay
                COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cdc_relay.py" $<TARGET_FILE:morphe_cdc_relay>
            )
        endif()
    endif()

    add_executable(bench_morphekvg_wave4_parity
        benchmarks/bench_wave4_parity.cpp
    )
    target_link_libraries(bench_morphekvg_wave4_parity PRIVATE morphekvg::engine)
    if(NOT MSVC)
        target_compile_options(bench_morphekvg_wave4_parity PRIVATE -O3 -march=native -Wall -Wextra)
    endif()

    add_executable(bench_morphe_stack_telos
        benchmarks/bench_stack_composite.cpp
    )
    target_link_libraries(bench_morphe_stack_telos PRIVATE morphekvg::engine)
    if(NOT MSVC)
        target_compile_options(bench_morphe_stack_telos PRIVATE -O3 -march=native -Wall -Wextra)
    endif()

    set(_legacy_l3kvg_dir "${CMAKE_CURRENT_SOURCE_DIR}/../l3kvg")
    if(EXISTS "${_legacy_l3kvg_dir}/include/L3KVG/KeyBuilder.hpp")
        add_executable(bench_morphekvg_wave1_parity
            benchmarks/bench_wave1_parity.cpp
        )
        target_include_directories(bench_morphekvg_wave1_parity BEFORE PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
        )
        target_include_directories(bench_morphekvg_wave1_parity PRIVATE
            "${_legacy_l3kvg_dir}/include"
        )
        target_link_libraries(bench_morphekvg_wave1_parity PRIVATE morphekvg::engine)
        if(NOT MSVC)
            target_compile_options(bench_morphekvg_wave1_parity PRIVATE -O3 -march=native -Wall -Wextra)
        endif()
    endif()
endif()
