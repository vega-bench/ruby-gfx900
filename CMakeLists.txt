cmake_minimum_required(VERSION 3.21)
# the GPU target: gfx906 (MI50 / MI60, the default) or gfx900 (MI25 / Vega 10: no v_dot*, see src/kernels/g9_dot.h).
# -DGPU_TARGETS=gfx900, -DAMDGPU_TARGETS=gfx900, or -DCMAKE_HIP_ARCHITECTURES=gfx900 picks it.
# Must be chosen BEFORE project(... HIP) so CMake respects CMAKE_HIP_ARCHITECTURES.
if (DEFINED GPU_TARGETS AND NOT GPU_TARGETS STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
elseif (DEFINED AMDGPU_TARGETS AND NOT AMDGPU_TARGETS STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES ${AMDGPU_TARGETS})
elseif (NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES gfx906)
endif()
project(g9 LANGUAGES C CXX HIP)

# g9: a gfx906 (MI50) / gfx900 (MI25) inference engine. Our own GPU code; vendored llama.cpp provides the GGUF reader,
# the reference dequantisers (the correctness oracle), the tokenizer, chat templates and the sampler.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
message(STATUS "g9: HIP target ${CMAKE_HIP_ARCHITECTURES}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- vendored llama.cpp (optional HIP vision encoder) ----
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD      ON  CACHE BOOL "" FORCE)   # image input: the mmproj encoder
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS    OFF CACHE BOOL "" FORCE)
set(GGML_CUDA             OFF CACHE BOOL "" FORCE)
# RUBY_PORTABLE=ON (the published Docker image): the CPU parts (tokenizer, sampler, image encoder) for any x86-64
# CPU with AVX (Sandy Bridge / Bulldozer and newer). OFF (default): tuned for the CPU that builds it.
option(RUBY_PORTABLE "CPU parts for any x86-64 CPU with AVX instead of -march=native" OFF)
if (RUBY_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(f SSE42 AVX)
        set(GGML_${f} ON CACHE BOOL "" FORCE)
    endforeach()
    foreach(f AVX2 AVX_VNNI BMI2 FMA F16C AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16)
        set(GGML_${f} OFF CACHE BOOL "" FORCE)
    endforeach()
else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()
set(GGML_OPENMP           ON  CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

set(LCPP ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)

# ---- our library ----
set(G9_SOURCES src/core/gguf_file.cpp src/core/config.cpp src/core/repack.cpp src/core/fit.cpp src/core/mtp_head.cpp)
foreach(f src/core/planner.cpp src/core/ckpt.cpp src/core/base_cache.cpp src/core/device.hip src/core/dgraph.hip src/core/exp_cache.hip src/core/exp_offload_cpu.cpp src/core/comm_n.hip src/kernels/kv_rotor.hip src/core/model.cpp
          src/models/qwen3.8-27b/qwen35.hip src/models/qwen4-35b-a3b/dflash2.hip src/models/inkling-2-mini/inkling.hip src/models/flint/flint.hip
          src/models/nemochonk/nemochonk.hip
          src/models/nemotron-cascade3/cascade.hip
          src/models/gemma4/gemma4_config.cpp src/models/gemma4/gemma4.hip
          src/models/qwen3-embed/embed.hip src/models/muse-glimmer/glimmer.hip src/models/muse-glimmer/dflash2.hip
          src/models/muse-glimmer/gl_w4.hip)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
        list(APPEND G9_SOURCES ${f})
    endif()
endforeach()
# prefill GEMMs: gemm.hip (dispatch + FP16 dequant + attention) and parallel kernel units (gemm_common.cuh)
set(G9_GEMM_UNITS
    src/kernels/gemm.hip
    src/kernels/gemm_f16_fused.hip
    src/kernels/gemm_skinny.hip
    src/kernels/gemm_skinny_iq3_xxs.hip
    src/kernels/gemm_skinny_iq2_xxs.hip
    src/kernels/gemm_skinny_iq2_xs.hip
    src/kernels/gemm_skinny_iq2_s.hip
    src/kernels/gemm_skinny_iq4_xs.hip
    src/kernels/gemm_skinny_q4_k.hip
    src/kernels/gemm_skinny_q6_k.hip
    src/kernels/gemm_skinny_q8_0.hip
    src/kernels/gemm_mmqk_pk.hip
    src/kernels/gemm_i8.hip)
list(APPEND G9_SOURCES ${G9_GEMM_UNITS})
# the matvecs: mv.hip (dispatch) and one unit a kernel family and quant type (or a few cheap ones), so that they compile in
# parallel. A kernel is instantiated in exactly one of them (mv_common.cuh).
set(G9_MV_UNITS src/kernels/mv.hip src/kernels/mv_wide.hip)
foreach(u generic_small generic_k245 generic_iq1 generic_iq2_x generic_iq2_s generic_iq3_s generic_iq3_xxs
          generic_q3_k generic_q3_k_moe generic_q6_k generic_q6_k_moe
          fast_iq3_xxs fast_iq3_xxs_moe fast_iq3_s fast_iq3_s_moe fast_iq2_s fast_iq2_s_moe fast_iq2_xxs
          fast_iq2_xxs_moe fast_iq2_xs fast_iq2_xs_moe fast_wide fast_iq4_xs fast_small
          mmq_small mmq_iq3 mmq_q4_k mmq_q5_k mmq_q6_k mmq_q6_k_r11
          row_iq4_nl row_iq4_xs row_r4x row_r4s row_4bit_n row_r42 row_r42h row_q2_k row_q3_k row_q4_k row_q5_k
          row_q6_k row_iq1_s row_iq2_s row_iq2_xxs row_iq2_xs row_iq3_xxs row_iq3_s row_q1_0_q2_0)
    list(APPEND G9_MV_UNITS src/kernels/mv/mv_${u}.hip)
endforeach()
list(APPEND G9_SOURCES ${G9_MV_UNITS})
# gfx900 only: matvecs without v_dot4 (mv_gfx900.hip), called where G9_GFX900 is defined
if (CMAKE_HIP_ARCHITECTURES STREQUAL "gfx900" OR CMAKE_HIP_ARCHITECTURES STREQUAL "gfx900;gfx900")
    set(G9_GFX900 ON)
    list(APPEND G9_SOURCES src/kernels/mv_gfx900.hip src/kernels/mv_iq_lds.hip)
    set_source_files_properties(src/kernels/mv_iq_lds.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
find_package(OpenMP REQUIRED)
add_library(g9core STATIC ${G9_SOURCES})
target_include_directories(g9core PUBLIC src/core src/kernels src/models/qwen3.8-27b src/models/qwen4-35b-a3b src/models/inkling-2-mini src/models/flint src/models/nemochonk src/models/nemotron-cascade3 src/models/gemma4 src/models/qwen3-embed src/models/muse-glimmer src/text ${LCPP}/ggml/include ${LCPP}/include ${LCPP}/common)
target_include_directories(g9core PRIVATE ${LCPP}/ggml/src ${LCPP}/ggml/src/ggml-cuda)
list(GET CMAKE_HIP_ARCHITECTURES 0 G9_HIP_TARGET)
target_compile_definitions(g9core PUBLIC G9_KERNEL_TARGET="${G9_HIP_TARGET}")
target_compile_definitions(g9core PRIVATE $<$<COMPILE_LANGUAGE:HIP>:GGML_USE_HIP>)
target_compile_options(g9core PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-function -Wno-pass-failed>)
# no fma contraction in the matvecs: fast and generic kernels must give bit-identical results
set_source_files_properties(${G9_MV_UNITS} PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# gfx900: the backend fuses a*b+c differently per kernel there, so decode and forward_n stopped matching bit for bit
# (g9-gen --check-n: 49 of 51 columns differed); no contraction in the model kernels either
if (CMAKE_HIP_ARCHITECTURES MATCHES "gfx900")
    set_source_files_properties(src/models/qwen3.8-27b/qwen35.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
# Glimmer: decode() and forward_n() columns must match bit for bit on every target (g9-gen --check-n)
set_source_files_properties(src/models/muse-glimmer/glimmer.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# k_gl_w4 (Glimmer's verify / decode with G9_GL_W4=1 and the DFlash-2 drafter): the same bits whichever caller, any launch width
set_source_files_properties(src/models/muse-glimmer/gl_w4.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# CommN: bit-identical butterfly / canonical all-reduce sums across all ranks
set_source_files_properties(src/core/comm_n.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
if (G9_GFX900)
    target_compile_definitions(g9core PUBLIC G9_GFX900)   # PUBLIC: g9-server and g9-info pick defaults by it (G9_VISION_GPU)
    set_source_files_properties(src/kernels/mv_gfx900.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fopenmp")   # -fopenmp: lm9_pack
    set_source_files_properties(src/models/nemochonk/nemochonk.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fopenmp")
endif()
find_package(hip REQUIRED)
find_package(rocblas REQUIRED)   # prefill GEMM (gemm.hip)
target_link_libraries(g9core PUBLIC ggml-base ggml llama hip::host roc::rocblas OpenMP::OpenMP_CXX)

# text side (tokenizer, templates, sampler) needs llama-common
add_library(g9text STATIC src/text/text.cpp src/text/vision.cpp src/text/video.cpp src/text/glimmer_chat.cpp src/text/glimmer_vision.cpp)
target_link_libraries(g9text PUBLIC g9core llama-common mtmd)
target_link_libraries(g9text PRIVATE vendor::hash)   # video ids: SHA-256 of the file
if (MTMD_VIDEO)   # mtmd's ffmpeg decoder is built: video input (src/text/video.cpp)
    target_compile_definitions(g9text PRIVATE G9_VIDEO)
endif()
target_include_directories(g9text PUBLIC ${LCPP}/tools/mtmd ${LCPP}/vendor)   # vendor: nlohmann/json.hpp (glimmer_chat.h)
# the Glimmer ViT-G/14 encoder's CPU side (all of it without G9_VISION_GPU): -O3, and its AVX-512 kernels where the building CPU has them (the
# 0.9997-cosine parity against mtmd was measured so); RUBY_PORTABLE keeps the generic loops
set(G9_GLV_OPTS -O3)
if (NOT RUBY_PORTABLE)
    list(APPEND G9_GLV_OPTS -march=native)
endif()
set_source_files_properties(src/text/glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "${G9_GLV_OPTS}")

function(g9_tool name)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/${name}.cpp)
        add_executable(${name} tools/${name}.cpp)
        target_link_libraries(${name} PRIVATE g9core ${ARGN})
        set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    endif()
endfunction()

g9_tool(g9-info)
g9_tool(g9-device)
g9_tool(g9-device-test)
g9_tool(g9-ggufscan llama-common vendor::hash)   # CPU only: structural GGUF byte-by-byte validator (#113)
g9_tool(g9-clef-test)
target_include_directories(g9-clef-test PRIVATE ${LCPP}/vendor)
g9_tool(g9-loader-test)   # CPU only: crafted / truncated / corrupted GGUF headers, split parts, load checks (tests/lib.sh UNIT)
g9_tool(g9-checkpoint-test)
g9_tool(g9-base-test)
g9_tool(g9-gemma4-test g9text)
g9_tool(g9-repack-test)
g9_tool(g9-mvtest)
g9_tool(g9-dqtest)
g9_tool(g9-iq-skinny-test)   # reads of 1 .. 16 tokens: fused skinny kernels vs CPU & baseline timing
g9_tool(g9-q2route)
g9_tool(g9-cascade3-test g9text)
g9_tool(g9-kv-rotor-test)
g9_tool(g9-comm-n-test)
g9_tool(g9-exp-offload-test)
g9_tool(g9-nemo-spec-test g9text)   # NemoChonk speculative decoding against plain decode(), by bits
g9_tool(g9-kld llama-common)
g9_tool(g9-gen g9text)
g9_tool(g9-vbench g9text)   # check passes of 1 .. 8 columns: ms a pass, logits against decode()
g9_tool(g9-inkbatch-test g9text)   # Inkling slots: decode_batch vs solo decode, batch speed
g9_tool(g9-lab g9text)   # live kernel-swap bench (interposes hipLaunchKernel in this binary only; scripts/lab.sh)
if (TARGET g9-lab)
    target_link_libraries(g9-lab PRIVATE ${CMAKE_DL_LIBS})
endif()
g9_tool(g9-vkld g9text)   # image input quality gate vs llama.cpp (CPU reference)
g9_tool(g9-video-test g9text)   # video layout + encoder rows vs llama.cpp mtmd (CPU)
target_sources(g9core PRIVATE src/models/clef/clef.hip)
g9_tool(g9-server g9text cpp-httplib)
target_sources(g9-server PRIVATE tools/clef-server.cpp)
if (TARGET g9-server)
    target_include_directories(g9-server PRIVATE ${LCPP}/vendor ${LCPP}/vendor/cpp-httplib)
    target_link_libraries(g9-server PRIVATE vendor::hash)   # Muse Glimmer images: SHA-256 ids (stb_image comes with mtmd)
endif()
# Image identity regression on the device and host checkpoint stores.
add_executable(g9-ckpt-image-test EXCLUDE_FROM_ALL tools/g9-ckpt-image-test.cpp)
target_link_libraries(g9-ckpt-image-test PRIVATE g9core)
set_target_properties(g9-ckpt-image-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# CPU only (no GPU, no weights): Text::inkling_parse tool calls + the Inkling template's tool rendering
add_executable(g9-inktools-test EXCLUDE_FROM_ALL tools/g9-inktools-test.cpp src/text/text.cpp)
target_link_libraries(g9-inktools-test PRIVATE llama-common)
target_include_directories(g9-inktools-test PRIVATE src/text)
set_target_properties(g9-inktools-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-stream-test EXCLUDE_FROM_ALL tools/g9-stream-test.cpp)
target_link_libraries(g9-stream-test PRIVATE llama-common)
set_target_properties(g9-stream-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-inkstream-test EXCLUDE_FROM_ALL tools/g9-inkstream-test.cpp src/text/text.cpp)
target_link_libraries(g9-inkstream-test PRIVATE llama-common)
target_include_directories(g9-inkstream-test PRIVATE src/text)
set_target_properties(g9-inkstream-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-q4tools-test EXCLUDE_FROM_ALL tools/g9-q4tools-test.cpp src/text/text.cpp)
target_link_libraries(g9-q4tools-test PRIVATE llama-common)
target_include_directories(g9-q4tools-test PRIVATE src/text)
set_target_properties(g9-q4tools-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-q4fuzz EXCLUDE_FROM_ALL tools/g9-q4fuzz.cpp)
target_link_libraries(g9-q4fuzz PRIVATE llama-common)
set_target_properties(g9-q4fuzz PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-q4bool-test EXCLUDE_FROM_ALL tools/g9-q4bool-test.cpp src/text/text.cpp)
target_link_libraries(g9-q4bool-test PRIVATE llama-common)
target_include_directories(g9-q4bool-test PRIVATE src/text)
set_target_properties(g9-q4bool-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# CPU only: the Ollama / Anthropic request conversions and stream events of g9-server (tools/g9-api.h)
add_executable(g9-api-test EXCLUDE_FROM_ALL tools/g9-api-test.cpp)
target_link_libraries(g9-api-test PRIVATE llama-common)
target_include_directories(g9-api-test PRIVATE ${LCPP}/vendor)
set_target_properties(g9-api-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# CPU only (a model file's vocabulary and template, no weights read): successive /v1/messages bodies of a chat that
# loads tools with ToolSearch (defer_loading) keep each earlier prompt as their start. Run: g9-defer-test model.gguf req1.json req2.json ...
add_executable(g9-defer-test EXCLUDE_FROM_ALL tools/g9-defer-test.cpp src/text/text.cpp)
target_link_libraries(g9-defer-test PRIVATE llama-common)
target_include_directories(g9-defer-test PRIVATE src/text ${LCPP}/vendor)
set_target_properties(g9-defer-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-grammar-test EXCLUDE_FROM_ALL tools/g9-grammar-test.cpp src/text/text.cpp)
target_link_libraries(g9-grammar-test PRIVATE llama-common)
target_include_directories(g9-grammar-test PRIVATE src/text)
set_target_properties(g9-grammar-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_executable(g9-flint-tools-test EXCLUDE_FROM_ALL tools/g9-flint-tools-test.cpp src/text/text.cpp)
target_link_libraries(g9-flint-tools-test PRIVATE llama-common)
target_include_directories(g9-flint-tools-test PRIVATE src/text)
set_target_properties(g9-flint-tools-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# CPU only, no model file (it writes a small vocabulary): NemoChonk's prompts, thinking tags, required tool calls, stream
add_executable(g9-nemochonk-chat-test EXCLUDE_FROM_ALL tools/g9-nemochonk-chat-test.cpp src/text/text.cpp)
target_link_libraries(g9-nemochonk-chat-test PRIVATE llama-common)
target_include_directories(g9-nemochonk-chat-test PRIVATE src/text)
set_target_properties(g9-nemochonk-chat-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# Muse Glimmer 1.5 unit tests (optional: G9_GLIMMER_TESTS, default ON; built with the default target)
#   test_glimmer_chat                  CPU only, no model file: the chat template, defer_loading cache, the reply parser
#   test_dflash2 DRAFTER.gguf          CPU only (no HIP calls): the DFlash-2 drafter's manifest, TQ1 repack, shared kernel math
#   test_glimmer_vision MMPROJ.gguf    CPU only: the ViT-G/14 encoder binds and encodes (--ref: parity against an mtmd dump)
#   test_glimmer_vision_gpu MMPROJ.gguf --gpu 0 [--cache DIR]   a card: the same test, and the tower on the card against the CPU encoder
#   test_glimmer_state MODEL.gguf [DFLASH.gguf]   a card (G9_TSPLIT=0,1: two): the KV ring, graphs, checkpoints and drafts by bits
#   test_glimmer_api                   CPU only: /v1/messages bodies -> Glimmer prompts (defer_loading prefix stability, effort)
option(G9_GLIMMER_TESTS "build the Muse Glimmer unit tests" ON)
if (G9_GLIMMER_TESTS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_executable(test_glimmer_chat tests/test_glimmer_chat.cpp src/text/glimmer_chat.cpp)
    target_include_directories(test_glimmer_chat PRIVATE src/text ${LCPP}/vendor)
    set_target_properties(test_glimmer_chat PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_executable(test_dflash2 tests/test_dflash2.cpp)
    # it includes ../src/models/muse-glimmer/dflash2.h by path: a bare "dflash2.h" would find Qwen4's (g9core's include order)
    target_link_libraries(test_dflash2 PRIVATE g9core)
    set_target_properties(test_dflash2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_executable(test_glimmer_vision tests/test_glimmer_vision.cpp src/text/glimmer_vision.cpp)
    target_include_directories(test_glimmer_vision PRIVATE src/text)
    target_link_libraries(test_glimmer_vision PRIVATE OpenMP::OpenMP_CXX)
    set_target_properties(test_glimmer_vision PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # the same test with g9core. The test calls glimmer_vision_gpu_need_bytes (G9_VISION_GPU_TEST), a strong reference that takes
    # glimmer.hip's object out of libg9core.a: the encoder's own reference, glimmer_vision_gpu_make, is weak and would stay null
    add_executable(test_glimmer_vision_gpu tests/test_glimmer_vision.cpp)
    target_compile_definitions(test_glimmer_vision_gpu PRIVATE G9_VISION_GPU_TEST)
    target_link_libraries(test_glimmer_vision_gpu PRIVATE g9text)
    set_target_properties(test_glimmer_vision_gpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_executable(test_glimmer_state tests/test_glimmer_state.cpp)
    target_link_libraries(test_glimmer_state PRIVATE g9core)
    set_target_properties(test_glimmer_state PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # CPU only: Claude Code bodies through g9api::anthropic_to_oai + glimmer::render (g9-server's Glimmer prepare)
    add_executable(test_glimmer_api tests/test_glimmer_api.cpp src/text/glimmer_chat.cpp)
    target_link_libraries(test_glimmer_api PRIVATE llama-common)
    target_include_directories(test_glimmer_api PRIVATE src/text tools ${LCPP}/vendor)
    set_target_properties(test_glimmer_api PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # CPU only: cross-slot prefix sharing rules (tools/g9-share.h, G9_GL_PREFIX_SHARE)
    add_executable(test_share tests/test_share.cpp)
    target_include_directories(test_share PRIVATE tools)
    set_target_properties(test_share PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # CPU only: DFlash-2 adaptive draft length and pause rules (src/core/dfl_ctl.h)
    add_executable(test_draftlen tests/test_draftlen.cpp)
    target_include_directories(test_draftlen PRIVATE src/core)
    set_target_properties(test_draftlen PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    # CPU only: IQ3 expert MMQ compatibility with the items matvec.
    add_executable(g9-iq3-items-test EXCLUDE_FROM_ALL tests/iq3-items.cpp)
    target_include_directories(g9-iq3-items-test PRIVATE src/kernels)
    target_compile_options(g9-iq3-items-test PRIVATE -ffp-contract=off)
    set_target_properties(g9-iq3-items-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # CPU only: which prompt is read first beside a long one (src/core/read_order.h)
    add_executable(g9-read-order-test EXCLUDE_FROM_ALL tests/read-order.cpp)
    target_include_directories(g9-read-order-test PRIVATE src/core)
    set_target_properties(g9-read-order-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # CPU only: wait_limit.h deadline and report checks
    add_executable(g9-wait-limit-test EXCLUDE_FROM_ALL tests/wait_limit.cpp)
    target_include_directories(g9-wait-limit-test PRIVATE src/core)
    set_target_properties(g9-wait-limit-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # CPU only: coop_grid.h cooperative grid-barrier sizing and mixer plan checks
    add_executable(g9-coop-grid-test EXCLUDE_FROM_ALL tests/coop_grid.cpp)
    target_include_directories(g9-coop-grid-test PRIVATE src/core)
    set_target_properties(g9-coop-grid-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Host-RAM stacked n-gram lookup drafter & load-aware DFlash-2 verify scaling (CPU only, no HIP)
    find_package(Threads REQUIRED)
    add_executable(test_ngram_stack EXCLUDE_FROM_ALL tests/test_ngram_stack.cpp)
    target_include_directories(test_ngram_stack PRIVATE src/core)
    target_link_libraries(test_ngram_stack PRIVATE Threads::Threads)
    set_target_properties(test_ngram_stack PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Elastic ExpCache: profiles, weighted HBM2 allocation, elastic chunks on CPU + GPU smoke test on device 0
    add_executable(test_exp_cache_elastic EXCLUDE_FROM_ALL tests/test_exp_cache_elastic.cpp)
    target_compile_definitions(test_exp_cache_elastic PRIVATE G9_EXP_CACHE_GPU_TEST)
    target_link_libraries(test_exp_cache_elastic PRIVATE g9core)
    set_target_properties(test_exp_cache_elastic PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # N-card card-list / pipeline / replica parsers, N-way weight slicing, and KV-head replication (CPU only)
    add_executable(test_ncard_slice EXCLUDE_FROM_ALL tests/test_ncard_slice.cpp)
    target_include_directories(test_ncard_slice PRIVATE src/core ${LCPP}/ggml/include)
    set_target_properties(test_ncard_slice PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Wave 21 CPU-only unit tests: token-tree spec core, whole-repo n-gram index, Glimmer tree parity
    add_executable(test_tree_spec EXCLUDE_FROM_ALL tests/test_tree_spec.cpp)
    target_include_directories(test_tree_spec PRIVATE src/core)
    set_target_properties(test_tree_spec PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_repo_index EXCLUDE_FROM_ALL tests/test_repo_index.cpp)
    target_include_directories(test_repo_index PRIVATE src/core)
    target_link_libraries(test_repo_index PRIVATE Threads::Threads)
    set_target_properties(test_repo_index PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_glimmer_tree EXCLUDE_FROM_ALL tests/test_glimmer_tree.cpp)
    target_include_directories(test_glimmer_tree PRIVATE src/core src/models/muse-glimmer)
    set_target_properties(test_glimmer_tree PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Wave 23 CPU-only unit tests: VRAM model/context capacity (NemoChonk, Glimmer, Qwen4 ROTOR4, CoW KV Arena)
    add_executable(test_nemo_kv_cap EXCLUDE_FROM_ALL tests/test_nemo_kv_cap.cpp)
    target_include_directories(test_nemo_kv_cap PRIVATE src/core src/models/nemochonk)
    set_target_properties(test_nemo_kv_cap PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_glimmer_vram_cap EXCLUDE_FROM_ALL tests/test_glimmer_vram_cap.cpp)
    target_include_directories(test_glimmer_vram_cap PRIVATE src/core src/models/muse-glimmer)
    set_target_properties(test_glimmer_vram_cap PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_qwen4_rotor4 EXCLUDE_FROM_ALL tests/test_qwen4_rotor4.cpp)
    target_include_directories(test_qwen4_rotor4 PRIVATE src/core src/kernels)
    set_target_properties(test_qwen4_rotor4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_kv_arena EXCLUDE_FROM_ALL tests/test_kv_arena.cpp)
    target_include_directories(test_kv_arena PRIVATE src/core)
    set_target_properties(test_kv_arena PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Wave 24 CPU-only unit tests (Tracks A-F)
    add_executable(test_qwen4_tree EXCLUDE_FROM_ALL tests/test_qwen4_tree.cpp)
    target_include_directories(test_qwen4_tree PRIVATE src/core src/models/qwen3.8-27b src/models/qwen4-35b-a3b)
    set_target_properties(test_qwen4_tree PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_grammar_spec EXCLUDE_FROM_ALL tests/test_grammar_spec.cpp)
    target_include_directories(test_grammar_spec PRIVATE src/text tools)
    set_target_properties(test_grammar_spec PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_glimmer_paged_prefetch EXCLUDE_FROM_ALL tests/test_glimmer_paged_prefetch.cpp)
    target_include_directories(test_glimmer_paged_prefetch PRIVATE src/core src/models/muse-glimmer)
    set_target_properties(test_glimmer_paged_prefetch PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_nemo_warp EXCLUDE_FROM_ALL tests/test_nemo_warp.cpp)
    target_include_directories(test_nemo_warp PRIVATE src/core src/models/nemochonk)
    set_target_properties(test_nemo_warp PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_glimmer_tile_pearl EXCLUDE_FROM_ALL tests/test_glimmer_tile_pearl.cpp)
    target_include_directories(test_glimmer_tile_pearl PRIVATE src/core src/models/muse-glimmer)
    set_target_properties(test_glimmer_tile_pearl PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_cascade3_plan EXCLUDE_FROM_ALL tests/test_cascade3_plan.cpp)
    target_include_directories(test_cascade3_plan PRIVATE src/core src/models/nemotron-cascade3)
    set_target_properties(test_cascade3_plan PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Wave 25 CPU-only unit tests (Tracks A-F: High-Quant VRAM Ceiling)
    add_executable(test_qwen4_vram_tight EXCLUDE_FROM_ALL tests/test_qwen4_vram_tight.cpp)
    target_include_directories(test_qwen4_vram_tight PRIVATE src src/core src/models/qwen4-35b-a3b)
    set_target_properties(test_qwen4_vram_tight PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_glimmer_highquant EXCLUDE_FROM_ALL tests/test_glimmer_highquant.cpp)
    target_include_directories(test_glimmer_highquant PRIVATE src/core src/models/muse-glimmer)
    set_target_properties(test_glimmer_highquant PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_ts_lm_shard EXCLUDE_FROM_ALL tests/test_ts_lm_shard.cpp)
    target_include_directories(test_ts_lm_shard PRIVATE src/core src/kernels ${LCPP}/ggml/include)
    set_target_properties(test_ts_lm_shard PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_vram_tight_fit EXCLUDE_FROM_ALL tests/test_vram_tight_fit.cpp)
    target_include_directories(test_vram_tight_fit PRIVATE src/core)
    set_target_properties(test_vram_tight_fit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_nemo_hq_tier EXCLUDE_FROM_ALL tests/test_nemo_hq_tier.cpp)
    target_include_directories(test_nemo_hq_tier PRIVATE src/core src/models/nemochonk)
    set_target_properties(test_nemo_hq_tier PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    # Wave 26 CPU-only unit tests (Dual-MI25 Unlock & Server Speculation Unification)
    add_executable(test_gemma4_rsplit EXCLUDE_FROM_ALL tests/test_gemma4_rsplit.cpp)
    target_include_directories(test_gemma4_rsplit PRIVATE src/core src/models/gemma4 ${LCPP}/ggml/include)
    set_target_properties(test_gemma4_rsplit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

    add_executable(test_server_wave26 EXCLUDE_FROM_ALL tests/test_server_wave26.cpp)
    target_include_directories(test_server_wave26 PRIVATE src/core src/text src/models/qwen3.8-27b tools)
    set_target_properties(test_server_wave26 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()
