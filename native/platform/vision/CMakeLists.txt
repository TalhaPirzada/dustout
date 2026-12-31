cmake_minimum_required(VERSION 3.20)
project(dustout_vision VERSION 0.1.0 LANGUAGES OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT APPLE)
    message(FATAL_ERROR "dustout_vision is only supported on Apple macOS.")
endif()

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(CONFIG_TYPE IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
endforeach()

add_library(gf_vision SHARED
    gf_vision.mm
)

target_include_directories(gf_vision
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_options(gf_vision PRIVATE
    -fobjc-arc
    -Wall
    -Wextra
    -Werror
)

target_link_libraries(gf_vision PRIVATE
    "-framework Foundation"
    "-framework Vision"
    "-framework CoreVideo"
    "-framework CoreGraphics"
)

set_target_properties(gf_vision PROPERTIES
    OUTPUT_NAME "gf_vision"
    PREFIX "lib"
    SUFFIX ".dylib"
    MACOSX_RPATH ON
    INSTALL_NAME_DIR "@rpath"
)
