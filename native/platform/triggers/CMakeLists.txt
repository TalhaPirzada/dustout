cmake_minimum_required(VERSION 3.20)
project(dustout_triggers VERSION 0.1.0 LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_OBJCXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Flatten build outputs into ${CMAKE_BINARY_DIR} across single- and multi-config generators.
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(CONFIG_TYPE IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_TYPE} "${CMAKE_BINARY_DIR}")
endforeach()

set(GF_TRIGGERS_SOURCES
    src/triggers_common.cpp
)

if(APPLE)
    list(APPEND GF_TRIGGERS_SOURCES
        src/mac/mac_audio_tap.cpp
        src/mac/mac_hotkeys.cpp
        src/mac/mac_permissions.mm
    )
elseif(WIN32)
    list(APPEND GF_TRIGGERS_SOURCES
        src/win/win_triggers.cpp
    )
endif()

add_library(gf_triggers SHARED ${GF_TRIGGERS_SOURCES})

target_include_directories(gf_triggers
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_definitions(gf_triggers
    PRIVATE
        GF_TRIGGERS_EXPORTS
)

set_target_properties(gf_triggers PROPERTIES
    OUTPUT_NAME "gf_triggers"
    MACOSX_RPATH ON
    INSTALL_NAME_DIR "@rpath"
)

if(APPLE)
    set_target_properties(gf_triggers PROPERTIES
        PREFIX "lib"
        SUFFIX ".dylib"
    )
    target_link_libraries(gf_triggers
        PRIVATE
            "-framework AudioToolbox"
            "-framework CoreAudio"
            "-framework Carbon"
            "-framework AVFoundation"
            "-framework CoreGraphics"
            "-framework ApplicationServices"
            "-framework Foundation"
            "-framework CoreFoundation"
    )
elseif(WIN32)
    target_link_libraries(gf_triggers
        PRIVATE
            user32
            ole32
            avrt
            ksuser
            advapi32
    )
endif()

if(MSVC)
    target_compile_options(gf_triggers PRIVATE /W4 /WX)
else()
    target_compile_options(gf_triggers PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Werror>
        $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall -Wextra -Werror>
    )
endif()
