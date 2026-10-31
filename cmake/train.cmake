# LoRA training on the served weights:
add_executable(p100e-train-tmv-bench tests/train_tmv_bench.cu)
target_link_libraries(p100e-train-tmv-bench p100e_fast_gemm p100e_fast_unpack)
add_executable(p100e-train tools/p100e_train.cpp)
target_link_libraries(p100e-train p100e_core)
add_executable(p100e-train-deep tools/p100e_train_deep.cpp)
target_link_libraries(p100e-train-deep p100e_core)
# Gemma 4 E4B: its own family, g4_model + g4_train, next to tp_model / tp_deep
add_executable(p100e-train-g4 tools/p100e_train_g4.cpp src/g4_model.cu src/g4_train.cu src/g4_attn.cu src/g4_gemm.cu)
target_link_libraries(p100e-train-g4 p100e_core)
# speed S7: the trainer's GEMM options at real shapes (fold vs widen + SGEMM vs cuBLAS f16)
add_executable(p100e-g4-gemm-bench tools/g4_gemm_bench.cu src/g4_gemm.cu)
target_link_libraries(p100e-g4-gemm-bench p100e_fast_gemm)
