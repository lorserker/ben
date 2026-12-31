cmake_minimum_required(VERSION 3.16)
project(cardbot_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Static MSVC CRT (/MT) so cardbot.dll has no VC++ Redistributable version dependency
if(MSVC)
    cmake_policy(SET CMP0091 NEW)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

option(CARDBOT_PORTABLE_X64 "Build portable x86-64-v3 (AVX2+FMA) binary on x86_64" ON)
option(CARDBOT_STATIC_RUNTIME "Statically link libstdc++ and libgcc on Linux for distro portability" ON)
set(CARDBOT_ARCH "" CACHE STRING "Optional explicit -march=<arch> (GCC/Clang)")

find_package(Threads REQUIRED)

add_library(cardbot SHARED
    cardbot_c_api.cpp
    bridge/encoder.cpp
)

target_include_directories(cardbot PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(cardbot PRIVATE CARDBOT_C_BUILD=1)

# Detect target x86_64 architecture (handles macOS cross-compilation via CMAKE_OSX_ARCHITECTURES)
set(_IS_X64 FALSE)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
        set(_IS_X64 TRUE)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|x64")
    set(_IS_X64 TRUE)
endif()

if(MSVC)
    target_compile_options(cardbot PRIVATE /O2 /W3)
    if(_IS_X64 AND CARDBOT_PORTABLE_X64)
        # AVX2 implies FMA3 on MSVC; define __FMA__ so nn.h / nn_batch.h enable AVX2+FMA kernels
        target_compile_options(cardbot PRIVATE /arch:AVX2 /D__FMA__)
    endif()
    set_target_properties(cardbot PROPERTIES
        PREFIX ""
        OUTPUT_NAME "cardbot"
    )
else()
    target_compile_options(cardbot PRIVATE -O3 -Wall -Wextra -fvisibility=hidden)
    if(CARDBOT_ARCH)
        target_compile_options(cardbot PRIVATE "-march=${CARDBOT_ARCH}")
    elseif(CARDBOT_PORTABLE_X64 AND _IS_X64)
        target_compile_options(cardbot PRIVATE -march=x86-64-v3)
    endif()
    if(UNIX AND NOT APPLE AND CARDBOT_STATIC_RUNTIME)
        target_link_options(cardbot PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
    endif()
    set_target_properties(cardbot PROPERTIES
        OUTPUT_NAME "cardbot"
    )
endif()

target_link_libraries(cardbot PRIVATE Threads::Threads)
