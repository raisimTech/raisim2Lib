# Run before project() so that CMake's first compiler link test sees the same
# standard library as the examples, even when a newer GCC lacks its C++ package.
function(_raisim_check_linux_clang)
    if(NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR
            OR CMAKE_CROSSCOMPILING OR CMAKE_SYSTEM_NAME OR CMAKE_CXX_COMPILER_ARG1
            OR CMAKE_TOOLCHAIN_FILE OR DEFINED ENV{CMAKE_TOOLCHAIN_FILE} OR CMAKE_SYSROOT
            OR CMAKE_CXX_COMPILER_TARGET OR CMAKE_CXX_COMPILER_EXTERNAL_TOOLCHAIN)
        return()
    endif()
    set(compiler "${CMAKE_CXX_COMPILER}")
    if(NOT compiler)
        set(compiler "$ENV{CXX}")
    endif()
    if(NOT compiler MATCHES "(^|/)clang[+][+](-[0-9.]+)?$")
        return()
    endif()
    if(DEFINED CMAKE_CXX_FLAGS)
        set(flags "${CMAKE_CXX_FLAGS}")
    else()
        string(STRIP "$ENV{CXXFLAGS} ${CMAKE_CXX_FLAGS_INIT}" flags)
    endif()
    if(flags MATCHES "(--gcc-|--?target|--?sysroot|-isysroot|-stdlib=|-nostd|-m32)")
        return()
    endif()

    execute_process(COMMAND "${compiler}" -print-file-name=libstdc++.so
            OUTPUT_VARIABLE library OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT library STREQUAL "libstdc++.so")
        return()
    endif()
    execute_process(COMMAND "${compiler}" -print-libgcc-file-name
            OUTPUT_VARIABLE libgcc OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT IS_ABSOLUTE "${libgcc}" OR NOT EXISTS "${libgcc}")
        return()
    endif()
    get_filename_component(selected "${libgcc}" DIRECTORY)
    get_filename_component(target "${selected}" DIRECTORY)
    file(GLOB libraries "${target}/[0-9]*/libstdc++.so")
    list(SORT libraries COMPARE NATURAL ORDER DESCENDING)
    separate_arguments(options UNIX_COMMAND "${flags}")
    foreach(library IN LISTS libraries)
        get_filename_component(directory "${library}" DIRECTORY)
        execute_process(COMMAND "${compiler}" ${options} "--gcc-install-dir=${directory}"
                -std=c++20 -x c++ -include array -fPIC -shared /dev/null -o /dev/null
                RESULT_VARIABLE status OUTPUT_QUIET ERROR_QUIET)
        if(status EQUAL 0)
            message(STATUS "Clang cannot find libstdc++ in ${selected}. Using ${directory}")
            # Keep the user's flags in the cache. Recheck the system default on each configure.
            set(CMAKE_CXX_FLAGS "${flags}" CACHE STRING "Flags used by the CXX compiler during all build types.")
            string(STRIP "${flags} --gcc-install-dir=${directory}" flags)
            set(CMAKE_CXX_FLAGS "${flags}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

_raisim_check_linux_clang()
