cmake_minimum_required(VERSION 3.24)
project(sts_engine VERSION 0.1 LANGUAGES CXX)

# Slay the Spire simulator vendored from Daniel Ziegler's fork of sts_lightspeed (see NOTICE.md).
# On Windows it is built with clang-cl: Clang that speaks the MSVC ABI, so the Python extension
# loads in the standard python.org CPython. Elsewhere plain clang/gcc work.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(STS_NATIVE "Tune for the build machine's CPU (-march=native); binaries only run there" ON)

if(MSVC)
    add_compile_options(/EHsc /utf-8 /bigobj)
    add_compile_definitions(_USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # The engine uses GNU statement expressions and some intentional shifts.
        add_compile_options(-Wno-shift-count-overflow -Wno-gnu-statement-expression
                            -Wno-unused-command-line-argument)
        set(CMAKE_CXX_FLAGS_RELEASE "/O2 /clang:-O3 /DNDEBUG")
        if(STS_NATIVE)
            add_compile_options(/clang:-march=native)
        endif()
    endif()
else()
    # -fno-plt and -fno-semantic-interposition (with -Bsymbolic-functions on the module, below): calls between the
    # engine's own functions and to libc go direct, not through the PLT (stubs were about 3% of a search's time).
    add_compile_options(-Wno-shift-count-overflow -fno-plt -fno-semantic-interposition)
    # TLS descriptors: a thread_local of the module (BattleContext's g_debug_bc, set by every executeActions, and the
    # rollouts' card table) is read without a __tls_get_addr call each time (about 0.6% of a search). Only in the plain
    # build: with ThinLTO the code is made at the link, which does not get this flag, and giving it there was slower
    # (the module's 3 kB of TLS goes through _dl_tlsdesc_dynamic; research/2026-12-09-szybkosc-tm/wyniki.md, part two).
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-mtls-dialect=gnu2 STS_HAS_TLSDESC)
    if(STS_HAS_TLSDESC)
        add_compile_options(-mtls-dialect=gnu2)
    endif()
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
    if(STS_NATIVE)
        add_compile_options(-march=native)
    endif()
    # No stack protector (2026-12-09, research/2026-12-09-szybkosc-tm/wyniki.md, part two): Arch Linux's clang puts a canary in every function with an array on its stack by default, Debian's and Ubuntu's do not.
    # About 0.6% on one test machine, the same games (ascension_check.py and planner_bench.py --check, 44 of 44 tm fights).
    option(STS_NO_STACK_PROTECTOR "build without stack protector canaries" ON)
    if(STS_NO_STACK_PROTECTOR)
        add_compile_options(-fno-stack-protector)
        add_link_options(-fno-stack-protector)
    endif()
endif()

# The same engine, built faster (PLAN.md 14.2, "Szybkość bota walki", P7; off by default; clang on Linux and clang-cl
# on Windows): STS_LTO is ThinLTO over the whole engine, so its small functions inline across files (pybind11 alone gives
# LTO to the three binding files). STS_PROFILE_GENERATE=<dir> builds an instrumented engine whose runs write a PGO
# (profile-guided optimization) profile to <dir> (scripts/pgo_profile.py plays our jobs' kinds of work), and
# STS_PROFILE_USE=<file.profdata> (llvm-profdata merge -output=<file> <dir>/*.profraw) builds with that profile.
# A build with them must play bit for bit as the plain one: scripts/ascension_check.py --check, planner_bench.py --check.
option(STS_LTO "ThinLTO over the whole engine" OFF)
set(STS_PROFILE_GENERATE "" CACHE PATH "build an instrumented engine whose runs write a PGO profile to this directory")
set(STS_PROFILE_USE "" CACHE FILEPATH "build with this PGO profile (a .profdata file)")
if(STS_LTO)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()
if(MSVC)
    # clang-cl (scripts/build-engine.ps1 -Lto, -ProfileGenerate, -ProfileUse; scripts/build-engine-pgo.ps1): the clang
    # options go behind /clang:, and lld-link does not add the profile runtime, so the instrumented build links
    # clang_rt.profile-x86_64.lib from the compiler's own LLVM (STS_PROFILE_RT overrides it)
    if(STS_PROFILE_GENERATE)
        if(NOT STS_PROFILE_RT)
            get_filename_component(_llvm_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
            file(GLOB _rt "${_llvm_bin}/../lib/clang/*/lib/windows/clang_rt.profile-x86_64.lib")
            list(GET _rt 0 STS_PROFILE_RT)
        endif()
        if(NOT EXISTS "${STS_PROFILE_RT}")
            message(FATAL_ERROR "no clang_rt.profile-x86_64.lib next to ${CMAKE_CXX_COMPILER}: set STS_PROFILE_RT")
        endif()
        add_compile_options(/clang:-fprofile-generate=${STS_PROFILE_GENERATE})
        link_libraries("${STS_PROFILE_RT}")
        add_link_options(/INCLUDE:__llvm_profile_runtime)
    endif()
    if(STS_PROFILE_USE)
        add_compile_options(/clang:-fprofile-use=${STS_PROFILE_USE} /clang:-Wno-profile-instr-unprofiled
                            /clang:-Wno-profile-instr-out-of-date)
    endif()
else()
    if(STS_PROFILE_GENERATE)
        add_compile_options(-fprofile-generate=${STS_PROFILE_GENERATE})
        add_link_options(-fprofile-generate=${STS_PROFILE_GENERATE})
    endif()
    if(STS_PROFILE_USE)
        add_compile_options(-fprofile-use=${STS_PROFILE_USE} -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
        add_link_options(-fprofile-use=${STS_PROFILE_USE})
        # The cold blocks of each function (by the profile) apart from the hot ones, so the hot code takes fewer cache
        # lines; at the link too, where ThinLTO makes the code. Only with the lld link (STS_LLD, below), as measured:
        # lld + this + STS_NO_STACK_PROTECTOR 0.990 +- 0.005 of the time on a test machine, 88 of 88 tm fights the same.
        option(STS_LLD "link the PGO engine with lld when ld.lld is there (Linux)" ON)  # used again below
        option(STS_SPLIT_FUNCTIONS "split hot and cold code of functions (-fsplit-machine-functions; with lld)" ON)
        if(STS_SPLIT_FUNCTIONS AND STS_LLD AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            find_program(STS_LD_LLD ld.lld)
            if(STS_LD_LLD)
                add_compile_options(-fsplit-machine-functions)
                add_link_options(-fsplit-machine-functions)
            endif()
        endif()
    endif()
endif()

file(GLOB_RECURSE STS_SOURCES CONFIGURE_DEPENDS src/*.cpp)
add_library(sts_core STATIC ${STS_SOURCES})
target_include_directories(sts_core PUBLIC include third_party)
set_target_properties(sts_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(slaythespire bindings/slaythespire.cpp bindings/bindings-util.cpp bindings/bot.cpp)
target_link_libraries(slaythespire PRIVATE sts_core)
if(NOT MSVC)
    target_link_options(slaythespire PRIVATE -Wl,-Bsymbolic-functions)
endif()
# lld for the PGO engine on Linux (2026-12-09, research/2026-12-09-szybkosc-tm/wyniki.md): GNU ld ignores the call-graph
# profile PGO writes, lld orders the functions by it. 1-2% faster with the same moves (104 of 104 fights on two test
# machines). Only with clang, STS_PROFILE_USE and ld.lld on the PATH (without it: GNU ld as before); Windows
# already links with lld-link.
option(STS_LLD "link the PGO engine with lld when ld.lld is there (Linux)" ON)
if(NOT MSVC AND STS_LLD AND STS_PROFILE_USE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    find_program(STS_LD_LLD ld.lld)
    if(STS_LD_LLD)
        target_link_options(slaythespire PRIVATE -fuse-ld=lld -Wl,-z,keep-text-section-prefix)
        message(STATUS "PGO engine linked with lld (${STS_LD_LLD})")
    endif()
endif()
target_include_directories(slaythespire PRIVATE bindings)
set_target_properties(slaythespire PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python)

add_executable(sts_main apps/main.cpp)
target_link_libraries(sts_main PRIVATE sts_core)

add_executable(sts_test apps/test.cpp)
target_link_libraries(sts_test PRIVATE sts_core)
