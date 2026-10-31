# llama.cpp b12600 as a subdirectory of p100e for p100e-ink-server (cmake/ink_server.cmake). This wrapper scopes one
# compile definition to b12600's targets: ggml's ggml_abort is renamed to llamacpp_ggml_abort, because p100e_ink
# defines its own ggml_abort (src/types.cu) and both end up in p100e-ink-server. p100e-ink-server's own sources that
# include b12600's ggml.h get the same definition (ink_server.cmake).
add_compile_definitions(ggml_abort=llamacpp_ggml_abort)
add_subdirectory("${P100E_LLAMA_B12600_DIR}" "${CMAKE_BINARY_DIR}/ink_llama" EXCLUDE_FROM_ALL)
