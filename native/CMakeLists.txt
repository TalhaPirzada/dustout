cmake_minimum_required(VERSION 3.20)
project(dustout_native VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

option(GF_BUILD_TESTS "Build native C++ tests if present" OFF)

# Flatten build outputs into ${CMAKE_BINARY_DIR} across single- and multi-config generators.
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(CONFIG_TYPE IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
endforeach()

set(GF_ENGINE_SOURCES
    engine/src/engine_api.cpp
)

# Forward-compatible hooks for M4 backends when added.
if(APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/metal_backend.mm")
    list(APPEND GF_ENGINE_SOURCES engine/src/metal_backend.mm)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/gl_backend.cpp")
    list(APPEND GF_ENGINE_SOURCES engine/src/gl_backend.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/cpu_backend.cpp")
    list(APPEND GF_ENGINE_SOURCES engine/src/cpu_backend.cpp)
endif()

add_library(gf_engine SHARED ${GF_ENGINE_SOURCES})

target_include_directories(gf_engine
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/include"
)

target_compile_definitions(gf_engine
    PRIVATE
        GF_ENGINE_EXPORTS
)

set_target_properties(gf_engine PROPERTIES
    OUTPUT_NAME "gf_engine"
    MACOSX_RPATH ON
    INSTALL_NAME_DIR "@rpath"
)

if(APPLE)
    set_target_properties(gf_engine PROPERTIES
        PREFIX "lib"
        SUFFIX ".dylib"
    )
endif()

if(MSVC)
    target_compile_options(gf_engine PRIVATE /W4 /WX)
else()
    target_compile_options(gf_engine PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
