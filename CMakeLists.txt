cmake_minimum_required(VERSION 3.14)
project(loopfinder VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_FOR_ANDROID   "Build for Android NDK (cross-compile)" OFF)
option(BUILD_TEST           "Build test executable" OFF)
option(BUILD_BENCHMARK      "Build repeatable performance benchmark" OFF)
option(LOOPFINDER_DEBUG_LOG "Enable internal debug logs" OFF)

# ============ dr_libs (header-only) ============
add_library(dr_libs INTERFACE)
target_include_directories(dr_libs INTERFACE ${CMAKE_SOURCE_DIR}/third_party)

# ============ stb_vorbis ============
add_library(stb_vorbis STATIC ${CMAKE_SOURCE_DIR}/third_party/stb_vorbis_impl.c)
target_include_directories(stb_vorbis PUBLIC ${CMAKE_SOURCE_DIR}/third_party)

# ============ PFFFT (SIMD SSE/NEON) ============
add_library(pffft STATIC ${CMAKE_SOURCE_DIR}/third_party/pffft.c)
target_include_directories(pffft PUBLIC ${CMAKE_SOURCE_DIR}/third_party)
target_compile_definitions(pffft PRIVATE _USE_MATH_DEFINES)
if(MSVC)
    target_compile_options(pffft PRIVATE /W0)
else()
    target_compile_options(pffft PRIVATE -w -O3)
endif()

# ============ loopfinder ============
set(LOOPFINDER_SRC
    src/audio_decoder.cpp
    src/stft.cpp
    src/hpss.cpp
    src/chroma.cpp
    src/beat_detector.cpp
    src/loop_finder.cpp
    src/loopfinder_api.cpp
)

if(BUILD_FOR_ANDROID)
    list(APPEND LOOPFINDER_SRC jni/jni_main.cpp)
endif()

add_library(loopfinder SHARED ${LOOPFINDER_SRC})

set_target_properties(loopfinder PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

target_include_directories(loopfinder PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/third_party
)

target_compile_definitions(loopfinder PRIVATE LOOPFINDER_EXPORTS)

target_link_libraries(loopfinder PRIVATE
    dr_libs
    stb_vorbis
    pffft
)

if(BUILD_FOR_ANDROID)
    # Link libomp statically on Android so apps don't need to bundle libomp.so
    target_compile_options(loopfinder PRIVATE -fopenmp)
    target_link_options(loopfinder PRIVATE -fopenmp -static-openmp)
else()
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(loopfinder PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

if(BUILD_FOR_ANDROID)
    find_library(log-lib log)
    target_link_libraries(loopfinder PRIVATE ${log-lib})
endif()

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_compile_options(loopfinder PRIVATE
        /W3
        $<$<CONFIG:Debug>:/Od /Zi>
        $<$<CONFIG:Release>:/O2>
    )
    target_compile_definitions(loopfinder PRIVATE
        $<$<CONFIG:Debug>:_DEBUG>
        $<$<CONFIG:Release>:NDEBUG>
    )
else()
    target_compile_options(loopfinder PRIVATE -Wall -Wextra -O3 -fno-math-errno)
endif()

if(LOOPFINDER_DEBUG_LOG)
    target_compile_definitions(loopfinder PRIVATE LOOPFINDER_DEBUG)
endif()

if(BUILD_TEST)
    add_executable(loopfinder_test test/test_main.cpp)
    target_include_directories(loopfinder_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(loopfinder_test PRIVATE loopfinder)
endif()

if(BUILD_BENCHMARK)
    add_executable(loopfinder_bench bench/benchmark_main.cpp)
    target_include_directories(loopfinder_bench PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(loopfinder_bench PRIVATE loopfinder)
endif()
