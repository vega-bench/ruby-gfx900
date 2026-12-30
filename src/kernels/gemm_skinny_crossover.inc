// Geometry and width crossovers measured by g9-iq-skinny-test.
// Masks use bit M-1 and require at least 10% margin over the measured control.
#ifdef G9_GFX900
// Measured on MI25 (gfx900, toaster GPU 0, 250 W cap, ROCm 6.3.4) vs f16 dequant + rocBLAS.
// Tiled route (k_skinny_tile) dominates Direct on every measured gfx900 shape.
    {GGML_TYPE_IQ3_XXS, 2,  4096,  12288, 0x00ff, 0x0000},   // 2.74x @ M=1 .. 1.48x @ M=8
    {GGML_TYPE_IQ3_XXS, 2, 12288,   4096, 0x0001, 0x0000},   // 1.29x @ M=1
    {GGML_TYPE_IQ3_XXS, 2,  4096, 202048, 0x00ff, 0x0000},   // 2.55x @ M=1 .. 1.33x @ M=8
    {GGML_TYPE_Q8_0,    1,   256,   8192, 0x000f, 0x0000},   // 2.29x @ M=1 .. 1.43x @ M=4
    {GGML_TYPE_Q8_0,    1,   512,   2048, 0x0001, 0x0000},   // 1.83x @ M=1
    {GGML_TYPE_Q8_0,    1,  2048,   8192, 0x0003, 0x0000},   // 1.55x @ M=1, 1.11x @ M=2
    {GGML_TYPE_Q8_0,    1,  2048,  12288, 0x0003, 0x0000},   // 2.22x @ M=1, 1.18x @ M=2
    {GGML_TYPE_Q6_K,    0,  2048, 248320, 0x000f, 0x0000},   // 2.91x @ M=1 .. 1.77x @ M=4
    {GGML_TYPE_Q4_K,    0,  6656, 202048, 0x00ff, 0x0000},   // 6.84x @ M=1 .. 1.50x @ M=8
    {GGML_TYPE_Q4_K,    1, 19968,   6656, 0x0003, 0x0000},   // 1.82x @ M=1, 1.31x @ M=2
#else
// Measured on MI50 (gfx906) vs native int8 Gemm.
    {GGML_TYPE_IQ2_S, 1, 4096, 6656, 0x000b, 0x0000},
    {GGML_TYPE_IQ2_S, 1, 6656, 4096, 0x0001, 0x0000},
    {GGML_TYPE_IQ2_S, 1, 6656, 19968, 0x000b, 0x0000},
    {GGML_TYPE_IQ2_S, 1, 19968, 6656, 0x0003, 0x0000},
    {GGML_TYPE_IQ2_XS, 1, 4096, 6656, 0x000b, 0x0000},
    {GGML_TYPE_IQ2_XS, 1, 6656, 4096, 0x0001, 0x0000},
    {GGML_TYPE_IQ2_XS, 1, 6656, 19968, 0x000b, 0x0000},
    {GGML_TYPE_IQ2_XS, 1, 19968, 6656, 0x0003, 0x0000},
    {GGML_TYPE_IQ2_XXS, 0, 4096, 6656, 0x0002, 0x0001},
    {GGML_TYPE_IQ2_XXS, 0, 6656, 4096, 0x0000, 0x0001},
    {GGML_TYPE_IQ2_XXS, 0, 6656, 19968, 0x0001, 0x0000},
    {GGML_TYPE_IQ3_XXS, 2, 4096, 6656, 0x0000, 0x000b},
    {GGML_TYPE_IQ3_XXS, 2, 6656, 4096, 0x0000, 0x0003},
    {GGML_TYPE_IQ3_XXS, 2, 6656, 19968, 0x0008, 0x0003},
    {GGML_TYPE_IQ3_XXS, 1, 19968, 6656, 0x0001, 0x0000},
    {GGML_TYPE_IQ4_XS, 0, 6656, 202048, 0x000b, 0x0000},
    {GGML_TYPE_IQ4_XS, 1, 4096, 6656, 0x0003, 0x0000},
    {GGML_TYPE_IQ4_XS, 1, 19968, 6656, 0x0001, 0x0000},
    {GGML_TYPE_Q4_K, 0, 4096, 6656, 0x000b, 0x0000},
    {GGML_TYPE_Q4_K, 0, 6656, 4096, 0x0001, 0x0000},
#endif
