# p100e-ink-server: llama-server (b12600) compatible HTTP server for Inkling 2 Mini (server/ink_server.cpp).
#
# Same build idea as cmake/server.cmake (p100e-server), but on llama.cpp b12600 (upstream tag b12600): the
# bundled llama.cpp fork p100e-server uses has no Inkling arch, tokenizer or chat format. b12600 is compiled from source INTO
# this build with add_subdirectory(... EXCLUDE_FROM_ALL), static and CPU-only (libllama is only loaded vocab-only;
# ggml never touches the GPUs). Its ggml_abort is renamed (p100e_ink defines its own, src/types.cu). The b12600 server
# sources without llama_context logic are compiled in unchanged; server/ink_server.cpp replaces server-context.cpp.
# The engine (ink_model + ink_vision, CUDA) sits behind server/ink_engine.h in its own library, so the p100e
# third_party/ggml headers never meet b12600's.
#
# Configure with -DP100E_INK_SERVER=ON -DP100E_SERVER=OFF -DP100E_LLAMA_B12600_DIR=<b12600 source tree> (both servers
# add llama.cpp targets of the same names, so only one of them per build tree).

option(P100E_INK_SERVER "build p100e-ink-server (needs llama.cpp b12600 sources, P100E_LLAMA_B12600_DIR)" OFF)
set(P100E_LLAMA_B12600_DIR "${CMAKE_SOURCE_DIR}/third_party/llama.cpp-b12600" CACHE PATH "llama.cpp source tree at tag b12600")

if(P100E_INK_SERVER AND P100E_SERVER)
    message(FATAL_ERROR "P100E_INK_SERVER and P100E_SERVER both add llama.cpp targets; configure one per build tree")
endif()
if(P100E_INK_SERVER AND NOT EXISTS "${P100E_LLAMA_B12600_DIR}/common/parsers/inkling.cpp")
    message(FATAL_ERROR "p100e-ink-server: no llama.cpp b12600 tree (with the Inkling parser) at P100E_LLAMA_B12600_DIR=${P100E_LLAMA_B12600_DIR}")
endif()

if(P100E_INK_SERVER)
    set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA             OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE           OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
    set(GGML_RPC              OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_UI        OFF CACHE BOOL "" FORCE)
    set(LLAMA_CONNECT         OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_MTMD      ON  CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
    set(LLAMA_LLGUIDANCE      OFF CACHE BOOL "" FORCE)
    set(LLAMA_TOOLS_INSTALL   OFF CACHE BOOL "" FORCE)
    set(LLAMA_TESTS_INSTALL   OFF CACHE BOOL "" FORCE)
    set(MTMD_VIDEO            OFF CACHE BOOL "" FORCE)
    add_subdirectory(server/ink_llama "${CMAKE_BINARY_DIR}/ink_llama_wrap")   # b12600 with ggml_abort renamed

    # the engine behind server/ink_engine.h (CUDA; p100e include paths stay private)
    add_library(p100e_ink_engine STATIC server/engine_ink.cpp)
    target_include_directories(p100e_ink_engine PUBLIC server)
    target_link_libraries(p100e_ink_engine PRIVATE p100e_ink p100e_ink_vision CUDA::cudart)

    set(INK_SRV "${P100E_LLAMA_B12600_DIR}/tools/server")
    add_executable(p100e-ink-server
        server/ink_server.cpp
        server/ink_sampling.cpp
        server/stub/ui.cpp
        ${INK_SRV}/server-common.cpp
        ${INK_SRV}/server-chat.cpp
        ${INK_SRV}/server-task.cpp
        ${INK_SRV}/server-schema.cpp
        ${INK_SRV}/server-http.cpp
    )
    # server/stub first: its ui.h (no web UI assets) replaces the generated ui.h
    target_include_directories(p100e-ink-server PRIVATE server/stub server "${INK_SRV}"
                               "${P100E_LLAMA_B12600_DIR}/tools/mtmd" "${P100E_LLAMA_B12600_DIR}/common"
                               "${P100E_LLAMA_B12600_DIR}")
    target_compile_definitions(p100e-ink-server PRIVATE ggml_abort=llamacpp_ggml_abort)
    target_compile_features(p100e-ink-server PRIVATE cxx_std_17)
    if(MSVC)
        target_compile_options(p100e-ink-server PRIVATE /bigobj /utf-8 /wd4244 /wd4267 /wd4996)
    endif()
    target_link_libraries(p100e-ink-server PRIVATE p100e_ink_engine llama-common mtmd cpp-httplib vendor::hash)
endif()
