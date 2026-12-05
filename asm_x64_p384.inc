/* Copyright 2026, Kenneth MacKay. Licensed under the BSD 2-clause license. */

/* Scalar sparse-Montgomery x86-64 secp384r1 CIOS engine (BMI2+ADX and baseline
   x86-64, single top-level ISA dispatch).

   Exploits the special prime p384 = 2^384 - 2^128 - 2^96 + 2^32 - 1:
   - -p384^{-1} mod 2^64 = 2^32 + 1, so each 64-bit CIOS quotient is
     m = t0 + (t0 << 32) mod 2^64 (zero multiplies).
   - m * p384 = m * 2^384 - m * (2^128 + 2^96 - 2^32 + 1), reducing each CIOS
     word with 20 pure ALU instructions and zero multiplies or modulus loads.
   - Domain entry x * 2^384 mod p384 = x * D mod p384 uses zero multiplies
     (~10 ns), allowing direct on-the-fly conversion of standard-domain
     comb_G / verify_G / x64_dtbl tables with zero extra ROM tables.
   - All public APIs remain 100% standard-domain. */

#ifndef _UECC_ASM_X64_P384_H_
#define _UECC_ASM_X64_P384_H_

#if uECC_USE_X64_P384_MONT

#define X64_P384_OP_DBL_N           0ull
#define X64_P384_OP_DBL_MADD        1ull
#define X64_P384_OP_DBL_TOMONT_MADD 2ull
#define X64_P384_OP_APPLY_ZMUL      3ull
#define X64_P384_OP_COZ_STEP        4ull
#define X64_P384_OP_FROM_MONT       5ull
#define X64_P384_OP_TO_MONT_Q       6ull
#define uECC_X64_P384_USE_DBLU \
    (uECC_USE_COZ_DBLU && (uECC_MULT_WINDOW || (uECC_HAS_ECDSA && (uECC_VERIFY_METHOD == 3)) || \
     uECC_USE_VERIFY_RECOVERABLE_HALFSIZE))
#if uECC_X64_P384_USE_DBLU
#define X64_P384_OP_DBLU            7ull
#endif

typedef struct {
    uint64_t X[6];     /*   0 */
    uint64_t Y[6];     /*  48 */
    uint64_t Z[6];     /*  96 */
    uint64_t T0[6];    /* 144 */
    uint64_t T1[6];    /* 192 */
    uint64_t T2[6];    /* 240 */
    uint64_t T3[6];    /* 288 */
    uint64_t T4[6];    /* 336 */
    uint64_t Qx[6];    /* 384 */
    uint64_t Qy[6];    /* 432 */
    uint64_t n_dbl;    /* 480 */
    uint64_t op;       /* 488 */
    uint64_t hs_or;    /* 496 */
    uint64_t pad;      /* 504 */
} x64_p384_ws;

typedef void (*x64_p384_engine_fn_t)(x64_p384_ws *);
typedef void (*x64_p384_sel_fn_t)(uint64_t *, const uint64_t *, uint32_t, uint32_t);

/* R = 2^384 mod p384 = 2^128 + 2^96 - 2^32 + 1 (Montgomery representation of 1). */
static const uint64_t x64_p384_mont_one[6] = {
    0xFFFFFFFF00000001ull,
    0x00000000FFFFFFFFull,
    0x0000000000000001ull,
    0x0000000000000000ull,
    0x0000000000000000ull,
    0x0000000000000000ull
};

uECC_INLINE uECC_MAYBE_UNUSED uint64_t x64_p384_is_zero_mask(uint64_t v) {
    uint64_t mask = (uint64_t)(ct_is_nonzero_bit(v) - (uint64_t)1u);
    uECC_BARRIER_R(mask);
    return mask;
}

/* Constant-time conditional negation modulo p384 (GPR-only, zero XMM):
   if (neg != 0 && y != 0) y = p384 - y. */
uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_cneg_y(uint64_t *y, uint64_t neg) {
    uint64_t nz = y[0] | y[1] | y[2] | y[3] | y[4] | y[5];
    uint64_t mask = (uint64_t)0 - (ct_is_nonzero_bit(neg) & ct_is_nonzero_bit(nz));
    uint64_t d0, d1, d2, d3, d4, d5;
    uECC_BARRIER_R(mask);
    __asm__ volatile (
        "movl    $0xFFFFFFFF, %k[d0]\n\t"
        "movabsq $0xFFFFFFFF00000000, %[d1]\n\t"
        "movq    $-2, %[d2]\n\t"
        "movq    $-1, %[d3]\n\t"
        "movq    $-1, %[d4]\n\t"
        "movq    $-1, %[d5]\n\t"
        "subq    0(%[y]), %[d0]\n\t"
        "sbbq    8(%[y]), %[d1]\n\t"
        "sbbq    16(%[y]), %[d2]\n\t"
        "sbbq    24(%[y]), %[d3]\n\t"
        "sbbq    32(%[y]), %[d4]\n\t"
        "sbbq    40(%[y]), %[d5]\n\t"
        "testq   %[m], %[m]\n\t"
        "cmovzq  0(%[y]), %[d0]\n\t"
        "cmovzq  8(%[y]), %[d1]\n\t"
        "cmovzq  16(%[y]), %[d2]\n\t"
        "cmovzq  24(%[y]), %[d3]\n\t"
        "cmovzq  32(%[y]), %[d4]\n\t"
        "cmovzq  40(%[y]), %[d5]\n\t"
        : [d0] "=&r"(d0), [d1] "=&r"(d1), [d2] "=&r"(d2),
          [d3] "=&r"(d3), [d4] "=&r"(d4), [d5] "=&r"(d5)
        : [y] "r"(y), [m] "r"(mask)
        : "cc", "memory"
    );
    y[0] = d0; y[1] = d1; y[2] = d2; y[3] = d3; y[4] = d4; y[5] = d5;
}

/* Public conditional negation modulo p384 (for ECDSA verification). */
uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_neg_y_pub(uint64_t *y, int neg) {
    if (neg && (y[0] | y[1] | y[2] | y[3] | y[4] | y[5])) {
        uint64_t d0, d1, d2, d3, d4, d5;
        __asm__ volatile (
            "movl    $0xFFFFFFFF, %k[d0]\n\t"
            "movabsq $0xFFFFFFFF00000000, %[d1]\n\t"
            "movq    $-2, %[d2]\n\t"
            "movq    $-1, %[d3]\n\t"
            "movq    $-1, %[d4]\n\t"
            "movq    $-1, %[d5]\n\t"
            "subq    0(%[y]), %[d0]\n\t"
            "sbbq    8(%[y]), %[d1]\n\t"
            "sbbq    16(%[y]), %[d2]\n\t"
            "sbbq    24(%[y]), %[d3]\n\t"
            "sbbq    32(%[y]), %[d4]\n\t"
            "sbbq    40(%[y]), %[d5]\n\t"
            : [d0] "=&r"(d0), [d1] "=&r"(d1), [d2] "=&r"(d2),
              [d3] "=&r"(d3), [d4] "=&r"(d4), [d5] "=&r"(d5)
            : [y] "r"(y)
            : "cc", "memory"
        );
        y[0] = d0; y[1] = d1; y[2] = d2; y[3] = d3; y[4] = d4; y[5] = d5;
    }
}

/* ============================================================================
   Constant-time 96-byte affine point scanners (AVX2 + SSE2, zero AVX-512)
   ============================================================================ */

#if uECC_X64_CAN_AVX2
uECC_CT_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_AVX2
static void x64_p384_sel_96b_avx2(uint64_t *out,
                                  const uint64_t *tbl,
                                  uint32_t count,
                                  uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint32_t one = 1u;
    __asm__ volatile (
        "vpxor        %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor        %%ymm1, %%ymm1, %%ymm1\n\t"
        "vpxor        %%ymm2, %%ymm2, %%ymm2\n\t"
        "vmovd        %[idx], %%xmm3\n\t"
        "vpbroadcastd %%xmm3, %%ymm3\n\t"
        "vpxor        %%ymm4, %%ymm4, %%ymm4\n\t"
        "vmovd        %[one], %%xmm5\n\t"
        "vpbroadcastd %%xmm5, %%ymm5\n\t"
        "1:\n\t"
        "vmovdqu      0(%[p]), %%ymm7\n\t"
        "vmovdqu      32(%[p]), %%ymm8\n\t"
        "vmovdqu      64(%[p]), %%ymm9\n\t"
        "vpcmpeqd     %%ymm3, %%ymm4, %%ymm6\n\t"
        "vpaddd       %%ymm5, %%ymm4, %%ymm4\n\t"
        "vpand        %%ymm6, %%ymm7, %%ymm7\n\t"
        "vpand        %%ymm6, %%ymm8, %%ymm8\n\t"
        "vpand        %%ymm6, %%ymm9, %%ymm9\n\t"
        "vpor         %%ymm7, %%ymm0, %%ymm0\n\t"
        "vpor         %%ymm8, %%ymm1, %%ymm1\n\t"
        "vpor         %%ymm9, %%ymm2, %%ymm2\n\t"
        "addq         $96, %[p]\n\t"
        "decl         %[n]\n\t"
        "jnz          1b\n\t"
        "vmovdqu      %%ymm0, 0(%[out])\n\t"
        "vmovdqu      %%ymm1, 32(%[out])\n\t"
        "vmovdqu      %%ymm2, 64(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [idx] "r"(idx), [one] "r"(one), [out] "r"(out)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6",
          "ymm7", "ymm8", "ymm9", "cc", "memory"
    );
}
#endif /* uECC_X64_CAN_AVX2 */

#if !uECC_X64_STATIC_AVX2
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_sel_96b_sse2(uint64_t *out,
                                  const uint64_t *tbl,
                                  uint32_t count,
                                  uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint32_t one = 1u;
    __asm__ volatile (
        "pxor    %%xmm0, %%xmm0\n\t"
        "pxor    %%xmm1, %%xmm1\n\t"
        "pxor    %%xmm2, %%xmm2\n\t"
        "pxor    %%xmm3, %%xmm3\n\t"
        "pxor    %%xmm4, %%xmm4\n\t"
        "pxor    %%xmm5, %%xmm5\n\t"
        "movd    %[idx], %%xmm6\n\t"
        "pshufd  $0x00, %%xmm6, %%xmm6\n\t"
        "pxor    %%xmm7, %%xmm7\n\t"
        "movd    %[one], %%xmm8\n\t"
        "pshufd  $0x00, %%xmm8, %%xmm8\n\t"
        "1:\n\t"
        "movdqa  %%xmm7, %%xmm9\n\t"
        "pcmpeqd %%xmm6, %%xmm9\n\t"
        "paddd   %%xmm8, %%xmm7\n\t"
        "movdqu  0(%[p]), %%xmm10\n\t"
        "movdqu  16(%[p]), %%xmm11\n\t"
        "movdqu  32(%[p]), %%xmm12\n\t"
        "movdqu  48(%[p]), %%xmm13\n\t"
        "movdqu  64(%[p]), %%xmm14\n\t"
        "movdqu  80(%[p]), %%xmm15\n\t"
        "pand    %%xmm9, %%xmm10\n\t"
        "pand    %%xmm9, %%xmm11\n\t"
        "pand    %%xmm9, %%xmm12\n\t"
        "pand    %%xmm9, %%xmm13\n\t"
        "pand    %%xmm9, %%xmm14\n\t"
        "pand    %%xmm9, %%xmm15\n\t"
        "por     %%xmm10, %%xmm0\n\t"
        "por     %%xmm11, %%xmm1\n\t"
        "por     %%xmm12, %%xmm2\n\t"
        "por     %%xmm13, %%xmm3\n\t"
        "por     %%xmm14, %%xmm4\n\t"
        "por     %%xmm15, %%xmm5\n\t"
        "addq    $96, %[p]\n\t"
        "decl    %[n]\n\t"
        "jnz     1b\n\t"
        "movdqu  %%xmm0, 0(%[out])\n\t"
        "movdqu  %%xmm1, 16(%[out])\n\t"
        "movdqu  %%xmm2, 32(%[out])\n\t"
        "movdqu  %%xmm3, 48(%[out])\n\t"
        "movdqu  %%xmm4, 64(%[out])\n\t"
        "movdqu  %%xmm5, 80(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [idx] "r"(idx), [one] "r"(one), [out] "r"(out)
        : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
          "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
          "cc", "memory"
    );
}
#endif /* !uECC_X64_STATIC_AVX2 */


uECC_INLINE uECC_MAYBE_UNUSED x64_p384_sel_fn_t x64_p384_get_sel_small(void) {
#if uECC_X64_STATIC_AVX2
    return x64_p384_sel_96b_avx2;
#elif uECC_X64_CAN_AVX2
    return uECC_X64_HAS_AVX2() ? x64_p384_sel_96b_avx2 : x64_p384_sel_96b_sse2;
#else
    return x64_p384_sel_96b_sse2;
#endif
}

uECC_INLINE uECC_MAYBE_UNUSED x64_p384_sel_fn_t x64_p384_get_sel_desktop(void) {
    return x64_p384_get_sel_small();
}

/* ============================================================================
   P-384 GPR-only Field Arithmetic (zero XMM crossings, zero modulus loads)
   ============================================================================ */

uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_mod_add(uint64_t *r,
                                                    const uint64_t *a,
                                                    const uint64_t *b) {
    uint64_t r0, r1, r2, r3, r4, r5, top, d0, d1;
    __asm__ volatile (
        "movq    0(%[a]), %[r0]\n\t"
        "addq    0(%[b]), %[r0]\n\t"
        "movq    8(%[a]), %[r1]\n\t"
        "adcq    8(%[b]), %[r1]\n\t"
        "movq    16(%[a]), %[r2]\n\t"
        "adcq    16(%[b]), %[r2]\n\t"
        "movq    24(%[a]), %[r3]\n\t"
        "adcq    24(%[b]), %[r3]\n\t"
        "movq    32(%[a]), %[r4]\n\t"
        "adcq    32(%[b]), %[r4]\n\t"
        "movq    40(%[a]), %[r5]\n\t"
        "adcq    40(%[b]), %[r5]\n\t"
        "movl    $0, %k[top]\n\t"
        "adcq    $0, %[top]\n\t"
        "movabsq $0xFFFFFFFF00000001, %[d0]\n\t"
        "movl    $0xFFFFFFFF, %k[d1]\n\t"
        "addq    %[d0], %[r0]\n\t"
        "adcq    %[d1], %[r1]\n\t"
        "adcq    $1, %[r2]\n\t"
        "adcq    $0, %[r3]\n\t"
        "adcq    $0, %[r4]\n\t"
        "adcq    $0, %[r5]\n\t"
        "adcq    $0, %[top]\n\t"
        "subq    $1, %[top]\n\t"
        "sbbq    %[top], %[top]\n\t"
        "andq    %[top], %[d0]\n\t"
        "andq    %[top], %[d1]\n\t"
        "andl    $1, %k[top]\n\t"
        "subq    %[d0], %[r0]\n\t"
        "sbbq    %[d1], %[r1]\n\t"
        "sbbq    %[top], %[r2]\n\t"
        "sbbq    $0, %[r3]\n\t"
        "sbbq    $0, %[r4]\n\t"
        "sbbq    $0, %[r5]\n\t"
        : [r0] "=&r"(r0), [r1] "=&r"(r1), [r2] "=&r"(r2),
          [r3] "=&r"(r3), [r4] "=&r"(r4), [r5] "=&r"(r5),
          [top] "=&r"(top), [d0] "=&r"(d0), [d1] "=&r"(d1)
        : [a] "r"(a), [b] "r"(b)
        : "cc", "memory"
    );
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4; r[5] = r5;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_mod_dbl(uint64_t *r,
                                                    const uint64_t *a) {
    uint64_t r0, r1, r2, r3, r4, r5, top, d0, d1;
    __asm__ volatile (
        "movq    0(%[a]), %[r0]\n\t"
        "movq    8(%[a]), %[r1]\n\t"
        "movq    16(%[a]), %[r2]\n\t"
        "movq    24(%[a]), %[r3]\n\t"
        "movq    32(%[a]), %[r4]\n\t"
        "movq    40(%[a]), %[r5]\n\t"
        "addq    %[r0], %[r0]\n\t"
        "adcq    %[r1], %[r1]\n\t"
        "adcq    %[r2], %[r2]\n\t"
        "adcq    %[r3], %[r3]\n\t"
        "adcq    %[r4], %[r4]\n\t"
        "adcq    %[r5], %[r5]\n\t"
        "movl    $0, %k[top]\n\t"
        "adcq    $0, %[top]\n\t"
        "movabsq $0xFFFFFFFF00000001, %[d0]\n\t"
        "movl    $0xFFFFFFFF, %k[d1]\n\t"
        "addq    %[d0], %[r0]\n\t"
        "adcq    %[d1], %[r1]\n\t"
        "adcq    $1, %[r2]\n\t"
        "adcq    $0, %[r3]\n\t"
        "adcq    $0, %[r4]\n\t"
        "adcq    $0, %[r5]\n\t"
        "adcq    $0, %[top]\n\t"
        "subq    $1, %[top]\n\t"
        "sbbq    %[top], %[top]\n\t"
        "andq    %[top], %[d0]\n\t"
        "andq    %[top], %[d1]\n\t"
        "andl    $1, %k[top]\n\t"
        "subq    %[d0], %[r0]\n\t"
        "sbbq    %[d1], %[r1]\n\t"
        "sbbq    %[top], %[r2]\n\t"
        "sbbq    $0, %[r3]\n\t"
        "sbbq    $0, %[r4]\n\t"
        "sbbq    $0, %[r5]\n\t"
        : [r0] "=&r"(r0), [r1] "=&r"(r1), [r2] "=&r"(r2),
          [r3] "=&r"(r3), [r4] "=&r"(r4), [r5] "=&r"(r5),
          [top] "=&r"(top), [d0] "=&r"(d0), [d1] "=&r"(d1)
        : [a] "r"(a)
        : "cc", "memory"
    );
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4; r[5] = r5;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_mod_sub(uint64_t *r,
                                                    const uint64_t *a,
                                                    const uint64_t *b) {
    uint64_t r0, r1, r2, r3, r4, r5, mask, d0, d1;
    __asm__ volatile (
        "movq    0(%[a]), %[r0]\n\t"
        "subq    0(%[b]), %[r0]\n\t"
        "movq    8(%[a]), %[r1]\n\t"
        "sbbq    8(%[b]), %[r1]\n\t"
        "movq    16(%[a]), %[r2]\n\t"
        "sbbq    16(%[b]), %[r2]\n\t"
        "movq    24(%[a]), %[r3]\n\t"
        "sbbq    24(%[b]), %[r3]\n\t"
        "movq    32(%[a]), %[r4]\n\t"
        "sbbq    32(%[b]), %[r4]\n\t"
        "movq    40(%[a]), %[r5]\n\t"
        "sbbq    40(%[b]), %[r5]\n\t"
        "sbbq    %[mask], %[mask]\n\t"
        "movabsq $0xFFFFFFFF00000001, %[d0]\n\t"
        "andq    %[mask], %[d0]\n\t"
        "movl    $0xFFFFFFFF, %k[d1]\n\t"
        "andq    %[mask], %[d1]\n\t"
        "andl    $1, %k[mask]\n\t"
        "subq    %[d0], %[r0]\n\t"
        "sbbq    %[d1], %[r1]\n\t"
        "sbbq    %[mask], %[r2]\n\t"
        "sbbq    $0, %[r3]\n\t"
        "sbbq    $0, %[r4]\n\t"
        "sbbq    $0, %[r5]\n\t"
        : [r0] "=&r"(r0), [r1] "=&r"(r1), [r2] "=&r"(r2),
          [r3] "=&r"(r3), [r4] "=&r"(r4), [r5] "=&r"(r5),
          [mask] "=&r"(mask), [d0] "=&r"(d0), [d1] "=&r"(d1)
        : [a] "r"(a), [b] "r"(b)
        : "cc", "memory"
    );
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4; r[5] = r5;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_mod_half(uint64_t *a) {
    uint64_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5];
    uint64_t odd, mask, d0, d1;
    __asm__ volatile (
        "movq    %[a0], %[odd]\n\t"
        "andl    $1, %k[odd]\n\t"
        "movq    %[odd], %[mask]\n\t"
        "negq    %[mask]\n\t"
        "movabsq $0xFFFFFFFF00000001, %[d0]\n\t"
        "andq    %[mask], %[d0]\n\t"
        "movl    $0xFFFFFFFF, %k[d1]\n\t"
        "andq    %[mask], %[d1]\n\t"
        "subq    %[d0], %[a0]\n\t"
        "sbbq    %[d1], %[a1]\n\t"
        "sbbq    %[odd], %[a2]\n\t"
        "sbbq    $0, %[a3]\n\t"
        "sbbq    $0, %[a4]\n\t"
        "sbbq    $0, %[a5]\n\t"
        "sbbq    $0, %[odd]\n\t"
        "shrdq   $1, %[a1], %[a0]\n\t"
        "shrdq   $1, %[a2], %[a1]\n\t"
        "shrdq   $1, %[a3], %[a2]\n\t"
        "shrdq   $1, %[a4], %[a3]\n\t"
        "shrdq   $1, %[a5], %[a4]\n\t"
        "shrdq   $1, %[odd], %[a5]\n\t"
        : [a0] "+&r"(a0), [a1] "+&r"(a1), [a2] "+&r"(a2),
          [a3] "+&r"(a3), [a4] "+&r"(a4), [a5] "+&r"(a5),
          [odd] "=&r"(odd), [mask] "=&r"(mask), [d0] "=&r"(d0), [d1] "=&r"(d1)
        :
        : "cc"
    );
    a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4; a[5] = a5;
}

/* Zero-multiply domain entry: r = a * 2^384 mod p384 = a * (2^128 + 2^96 - 2^32 + 1) mod p384. */
uECC_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_to_mont(uint64_t *r, const uint64_t *a) {
    uint64_t s[7];
    uint64_t r0, r1, r2, r3, r4, r5, u0, u1, u2, t0;
    uint64_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5];
    s[0] = a0 << 32;
    s[1] = (a0 >> 32) | (a1 << 32);
    s[2] = (a1 >> 32) | (a2 << 32);
    s[3] = (a2 >> 32) | (a3 << 32);
    s[4] = (a3 >> 32) | (a4 << 32);
    s[5] = (a4 >> 32) | (a5 << 32);
    s[6] = a5 >> 32;
    __asm__ volatile (
        "movq   0(%[a]), %[r0]\n\t"
        "movq   8(%[a]), %[r1]\n\t"
        "movq   16(%[a]), %[r2]\n\t"
        "movq   24(%[a]), %[r3]\n\t"
        "movq   32(%[a]), %[r4]\n\t"
        "movq   40(%[a]), %[r5]\n\t"
        "movq   %[r4], %[u0]\n\t"
        "movq   %[r5], %[u1]\n\t"
        "xorl   %k[u2], %k[u2]\n\t"
        /* + (a << 128) */
        "addq   0(%[a]), %[r2]\n\t"
        "adcq   8(%[a]), %[r3]\n\t"
        "adcq   16(%[a]), %[r4]\n\t"
        "adcq   24(%[a]), %[r5]\n\t"
        "adcq   $0, %[u0]\n\t"
        "adcq   $0, %[u1]\n\t"
        "adcq   $0, %[u2]\n\t"
        /* + (a << 96) */
        "addq   0(%[s]), %[r1]\n\t"
        "adcq   8(%[s]), %[r2]\n\t"
        "adcq   16(%[s]), %[r3]\n\t"
        "adcq   24(%[s]), %[r4]\n\t"
        "adcq   32(%[s]), %[r5]\n\t"
        "adcq   40(%[s]), %[u0]\n\t"
        "adcq   48(%[s]), %[u1]\n\t"
        "adcq   $0, %[u2]\n\t"
        /* - (a << 32) */
        "subq   0(%[s]), %[r0]\n\t"
        "sbbq   8(%[s]), %[r1]\n\t"
        "sbbq   16(%[s]), %[r2]\n\t"
        "sbbq   24(%[s]), %[r3]\n\t"
        "sbbq   32(%[s]), %[r4]\n\t"
        "sbbq   40(%[s]), %[r5]\n\t"
        "sbbq   48(%[s]), %[u0]\n\t"
        "sbbq   $0, %[u1]\n\t"
        "sbbq   $0, %[u2]\n\t"
        /* Fold (u0, u1, u2) * D into (r0..r5, t0) */
        "xorl   %k[t0], %k[t0]\n\t"
        "addq   %[u0], %[r0]\n\t"
        "adcq   %[u1], %[r1]\n\t"
        "adcq   %[u2], %[r2]\n\t"
        "adcq   $0, %[r3]\n\t"
        "adcq   $0, %[r4]\n\t"
        "adcq   $0, %[r5]\n\t"
        "adcq   $0, %[t0]\n\t"
        "addq   %[u0], %[r2]\n\t"
        "adcq   %[u1], %[r3]\n\t"
        "adcq   %[u2], %[r4]\n\t"
        "adcq   $0, %[r5]\n\t"
        "adcq   $0, %[t0]\n\t"
        "shldq  $32, %[u1], %[u2]\n\t"
        "shldq  $32, %[u0], %[u1]\n\t"
        "shlq   $32, %[u0]\n\t"
        "addq   %[u0], %[r1]\n\t"
        "adcq   %[u1], %[r2]\n\t"
        "adcq   %[u2], %[r3]\n\t"
        "adcq   $0, %[r4]\n\t"
        "adcq   $0, %[r5]\n\t"
        "adcq   $0, %[t0]\n\t"
        "subq   %[u0], %[r0]\n\t"
        "sbbq   %[u1], %[r1]\n\t"
        "sbbq   %[u2], %[r2]\n\t"
        "sbbq   $0, %[r3]\n\t"
        "sbbq   $0, %[r4]\n\t"
        "sbbq   $0, %[r5]\n\t"
        "sbbq   $0, %[t0]\n\t"
        /* Canonical conditional subtraction of p384 via GPR-only +D/-D */
        "movabsq $0xFFFFFFFF00000001, %[u0]\n\t"
        "movl    $0xFFFFFFFF, %k[u1]\n\t"
        "addq    %[u0], %[r0]\n\t"
        "adcq    %[u1], %[r1]\n\t"
        "adcq    $1, %[r2]\n\t"
        "adcq    $0, %[r3]\n\t"
        "adcq    $0, %[r4]\n\t"
        "adcq    $0, %[r5]\n\t"
        "adcq    $0, %[t0]\n\t"
        "subq    $1, %[t0]\n\t"
        "sbbq    %[t0], %[t0]\n\t"
        "andq    %[t0], %[u0]\n\t"
        "andq    %[t0], %[u1]\n\t"
        "andl    $1, %k[t0]\n\t"
        "subq    %[u0], %[r0]\n\t"
        "sbbq    %[u1], %[r1]\n\t"
        "sbbq    %[t0], %[r2]\n\t"
        "sbbq    $0, %[r3]\n\t"
        "sbbq    $0, %[r4]\n\t"
        "sbbq    $0, %[r5]\n\t"
        : [r0] "=&r"(r0), [r1] "=&r"(r1), [r2] "=&r"(r2),
          [r3] "=&r"(r3), [r4] "=&r"(r4), [r5] "=&r"(r5),
          [u0] "=&r"(u0), [u1] "=&r"(u1), [u2] "=&r"(u2), [t0] "=&r"(t0)
        : [a] "r"(a), [s] "r"(s)
        : "cc", "memory"
    );
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4; r[5] = r5;
}


/* Zero-writeback, deferred-carry 3-step 128-bit sparse Montgomery reduction
   for secp384r1 (zero multiplies, baseline x86-64, 14 GPRs including T ptr).
   Exploits -p384^{-1} mod 2^128 = 2^64 + 2^32 + 1:
     M = (T0 + T1*2^64) * (1 + 2^32 + 2^64) mod 2^128 (2 adds + 1 shift),
     Q = (M * D) >> 128 where D = 2^128 + 2^96 - 2^32 + 1.
   Input: T[0..11] < p384 * 2^384 (e.g., a*b for a,b < p384).
   Output: r[0..5] = T * 2^{-384} mod p384 in [0, p384 - 1]. */
#define X64_P384_R128_M() \
    "movq   %[m0], %[a0]\n\t" \
    "shlq   $32, %[a0]\n\t" \
    "movq   %[m1], %[a1]\n\t" \
    "shldq  $32, %[m0], %[a1]\n\t" \
    "addq   %[m0], %[a0]\n\t" \
    "adcq   %[m1], %[a1]\n\t" \
    "addq   %[m0], %[a1]\n\t"

#define X64_P384_R128_Q() \
    "movq   %[a0], %[m0]\n\t" \
    "shlq   $32, %[m0]\n\t" \
    "movq   %[a1], %[m1]\n\t" \
    "shldq  $32, %[a0], %[m1]\n\t" \
    "movq   %[a1], %[a2]\n\t" \
    "shrq   $32, %[a2]\n\t" \
    "cmpq   %[m0], %[a0]\n\t" \
    "movq   %[a1], %[s1]\n\t" \
    "sbbq   %[m1], %[s1]\n\t" \
    "sbbq   %[a2], %[a0]\n\t" \
    "sbbq   $0, %[a1]\n\t" \
    "addq   %[m0], %[s1]\n\t" \
    "adcq   %[m1], %[a0]\n\t" \
    "adcq   %[a2], %[a1]\n\t" \
    "movl   $0, %k[a2]\n\t" \
    "adcq   $0, %[a2]\n\t"

uECC_INLINE uECC_MAYBE_UNUSED void x64_p384_mont_redc_12_inline(uint64_t *r,
                                                                const uint64_t *T) {
    uint64_t t6, t7, t8, t9, t10, t11;
    uint64_t m0, m1, a0, a1, a2, s1, c_br;
    __asm__ volatile (
        /* Step 0: eliminate T[0], T[1] */
        "movq   0(%[T]), %[m0]\n\t"
        "movq   8(%[T]), %[m1]\n\t"
        X64_P384_R128_M()
        "movq   48(%[T]), %[t6]\n\t"
        "movq   56(%[T]), %[t7]\n\t"
        "addq   %[a0], %[t6]\n\t"
        "adcq   %[a1], %[t7]\n\t"
        "movl   $0, %k[c_br]\n\t"
        "adcq   $0, %[c_br]\n\t"
        X64_P384_R128_Q()
        "movq   16(%[T]), %[m0]\n\t"
        "movq   24(%[T]), %[m1]\n\t"
        "movq   32(%[T]), %[t10]\n\t"
        "movq   40(%[T]), %[t11]\n\t"
        "subq   %[a0], %[m0]\n\t"
        "sbbq   %[a1], %[m1]\n\t"
        "sbbq   %[a2], %[t10]\n\t"
        "sbbq   $0, %[t11]\n\t"
        "movl   $0, %k[t9]\n\t"
        "adcq   $0, %[t9]\n\t"

        /* Step 1: eliminate T[2], T[3] */
        X64_P384_R128_M()
        "movq   64(%[T]), %[t8]\n\t"
        "btq    $0, %[c_br]\n\t"
        "adcq   %[a0], %[t8]\n\t"
        "movq   72(%[T]), %[c_br]\n\t"
        "adcq   %[a1], %[c_br]\n\t"
        "leaq   (,%[t9],2), %[t9]\n\t"
        "adcq   $0, %[t9]\n\t"
        X64_P384_R128_Q()
        "movq   %[t9], %[s1]\n\t"
        "shrq   $1, %[s1]\n\t"
        "addq   %[s1], %[a2]\n\t"
        "andl   $1, %k[t9]\n\t"
        "subq   %[a0], %[t10]\n\t"
        "sbbq   %[a1], %[t11]\n\t"
        "sbbq   %[a2], %[t6]\n\t"
        "sbbq   $0, %[t7]\n\t"
        "leaq   (,%[t9],2), %[t9]\n\t"
        "adcq   $0, %[t9]\n\t"

        /* Step 2: eliminate T[4], T[5] */
        "movq   %[t10], %[m0]\n\t"
        "movq   %[t11], %[m1]\n\t"
        X64_P384_R128_M()
        "movq   80(%[T]), %[t10]\n\t"
        "movq   88(%[T]), %[t11]\n\t"
        "btq    $1, %[t9]\n\t"
        "adcq   %[a0], %[t10]\n\t"
        "adcq   %[a1], %[t11]\n\t"
        "leaq   (,%[t9],2), %[t9]\n\t"
        "adcq   $0, %[t9]\n\t"
        X64_P384_R128_Q()
        "movq   %[t9], %[s1]\n\t"
        "shrq   $1, %[s1]\n\t"
        "andl   $1, %k[s1]\n\t"
        "addq   %[s1], %[a2]\n\t"
        "andl   $1, %k[t9]\n\t"
        "subq   %[a0], %[t6]\n\t"
        "sbbq   %[a1], %[t7]\n\t"
        "sbbq   %[a2], %[t8]\n\t"
        "sbbq   $0, %[c_br]\n\t"
        "sbbq   $0, %[t10]\n\t"
        "sbbq   $0, %[t11]\n\t"
        "sbbq   $0, %[t9]\n\t"

        /* Strict < p384 reduction via GPR-only +D/-D (T_out < 2*p384) */
        "movabsq $0xFFFFFFFF00000001, %[m0]\n\t"
        "movl   $0xFFFFFFFF, %k[m1]\n\t"
        "addq   %[m0], %[t6]\n\t"
        "adcq   %[m1], %[t7]\n\t"
        "adcq   $1, %[t8]\n\t"
        "adcq   $0, %[c_br]\n\t"
        "adcq   $0, %[t10]\n\t"
        "adcq   $0, %[t11]\n\t"
        "adcq   $0, %[t9]\n\t"
        "subq   $1, %[t9]\n\t"
        "sbbq   %[t9], %[t9]\n\t"
        "andq   %[t9], %[m0]\n\t"
        "andq   %[t9], %[m1]\n\t"
        "andl   $1, %k[t9]\n\t"
        "subq   %[m0], %[t6]\n\t"
        "sbbq   %[m1], %[t7]\n\t"
        "sbbq   %[t9], %[t8]\n\t"
        "sbbq   $0, %[c_br]\n\t"
        "sbbq   $0, %[t10]\n\t"
        "sbbq   $0, %[t11]\n\t"
        : [t6] "=&r"(t6), [t7] "=&r"(t7), [t8] "=&r"(t8), [t9] "=&r"(t9),
          [t10] "=&r"(t10), [t11] "=&r"(t11),
          [m0] "=&r"(m0), [m1] "=&r"(m1), [a0] "=&r"(a0),
          [a1] "=&r"(a1), [a2] "=&r"(a2), [s1] "=&r"(s1), [c_br] "=&r"(c_br)
        : [T] "r"(T)
        : "cc", "memory"
    );
    r[0] = t6; r[1] = t7; r[2] = t8; r[3] = c_br; r[4] = t10; r[5] = t11;
}

#undef X64_P384_R128_M
#undef X64_P384_R128_Q

/* Zero-multiply Montgomery exit: r = a * 2^{-384} mod p384. */
uECC_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_mont_redc_6(uint64_t *r, const uint64_t *a) {
    uint64_t T[12];
    T[0] = a[0]; T[1] = a[1]; T[2] = a[2]; T[3] = a[3]; T[4] = a[4]; T[5] = a[5];
    T[6] = 0ull; T[7] = 0ull; T[8] = 0ull; T[9] = 0ull; T[10] = 0ull; T[11] = 0ull;
    x64_p384_mont_redc_12_inline(r, T);
}

#if uECC_X64_CAN_ADX
uECC_INLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_ADX
void x64_p384_hot_mul_adx(uint64_t *r, const uint64_t *a, const uint64_t *b) {
    uint64_t prod[12];
    x64_mult_6_adx(prod, a, b);
    x64_p384_mont_redc_12_inline(r, prod);
}

uECC_INLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_ADX
void x64_p384_hot_sqr_adx(uint64_t *r, const uint64_t *a) {
#if uECC_X64_ASM && uECC_SQUARE_FUNC
    uint64_t prod[12];
    x64_square_6_adx(prod, a);
    x64_p384_mont_redc_12_inline(r, prod);
#else
    x64_p384_hot_mul_adx(r, a, a);
#endif
}

uECC_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_ADX
static void x64_p384_mont_mul_adx(uint64_t *r, const uint64_t *a, const uint64_t *b) {
    x64_p384_hot_mul_adx(r, a, b);
}

uECC_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_ADX
static void x64_p384_mont_sqr_adx(uint64_t *r, const uint64_t *a) {
    x64_p384_hot_sqr_adx(r, a);
}
#endif /* uECC_X64_CAN_ADX */

#if !uECC_X64_STATIC_ADX
uECC_INLINE uECC_MAYBE_UNUSED
void x64_p384_hot_mul_base(uint64_t *r, const uint64_t *a, const uint64_t *b) {
    uint64_t prod[12];
    x64_mult_6_base(prod, a, b);
    x64_p384_mont_redc_12_inline(r, prod);
}

uECC_INLINE uECC_MAYBE_UNUSED
void x64_p384_hot_sqr_base(uint64_t *r, const uint64_t *a) {
#if uECC_X64_ASM && uECC_SQUARE_FUNC
    uint64_t prod[12];
    x64_square_6_base(prod, a);
    x64_p384_mont_redc_12_inline(r, prod);
#else
    x64_p384_hot_mul_base(r, a, a);
#endif
}

uECC_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_mont_mul_base(uint64_t *r, const uint64_t *a, const uint64_t *b) {
    x64_p384_hot_mul_base(r, a, b);
}

uECC_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_mont_sqr_base(uint64_t *r, const uint64_t *a) {
    x64_p384_hot_sqr_base(r, a);
}
#endif /* !uECC_X64_STATIC_ADX */

/* ============================================================================
   Fused Single-Dispatch P-384 Montgomery Point Engine (ADX & Baseline)
   ============================================================================ */

#if uECC_X64_P384_USE_DBLU
#define X64_P384_DBLU_CASE(MUL_FN, SQR_FN) \
    if (op == X64_P384_OP_DBLU) { \
        x64_p384_mod_add(ws->Z, ws->Y, ws->Y);       /* Z  = 2*y */ \
        SQR_FN(ws->T1, ws->X);                       /* T1 = x^2 */ \
        SQR_FN(ws->T2, ws->Y);                       /* T2 = y^2 */ \
        x64_p384_mod_add(ws->T2, ws->T2, ws->T2);    /* T2 = 2*y^2 */ \
        x64_p384_mod_add(ws->Qx, ws->X, ws->T2);     /* Qx = x + 2*y^2 */ \
        SQR_FN(ws->Qx, ws->Qx);                      /* Qx = (x + 2*y^2)^2 */ \
        x64_p384_mod_sub(ws->Qx, ws->Qx, ws->T1);    /* Qx = 4*x*y^2 + 4*y^4 */ \
        SQR_FN(ws->Qy, ws->T2);                      /* Qy = 4*y^4 */ \
        x64_p384_mod_sub(ws->Qx, ws->Qx, ws->Qy);    /* Qx = B = 4*x*y^2 */ \
        x64_p384_mod_add(ws->Qy, ws->Qy, ws->Qy);    /* Qy = C = 8*y^4 */ \
        x64_p384_mod_sub(ws->T1, ws->T1, ws->T0);    /* T1 = x^2 - 1 (T0 = R) */ \
        x64_p384_mod_add(ws->T2, ws->T1, ws->T1);    /* T2 = 2*(x^2 - 1) */ \
        x64_p384_mod_add(ws->T1, ws->T2, ws->T1);    /* T1 = M = 3*(x^2 - 1) */ \
        SQR_FN(ws->X, ws->T1);                       /* X  = M^2 */ \
        x64_p384_mod_sub(ws->X, ws->X, ws->Qx); \
        x64_p384_mod_sub(ws->X, ws->X, ws->Qx);      /* X  = M^2 - 2*B */ \
        x64_p384_mod_sub(ws->T2, ws->Qx, ws->X);     /* T2 = B - X */ \
        MUL_FN(ws->Y, ws->T1, ws->T2);               /* Y  = M*(B - X) */ \
        x64_p384_mod_sub(ws->Y, ws->Y, ws->Qy);      /* Y  = M*(B - X) - C */ \
        if (nd != 0ull) { \
            SQR_FN(ws->T0, ws->T4);                  /* T0 = z^2 */ \
            MUL_FN(ws->T1, ws->T0, ws->T4);          /* T1 = z^3 */ \
            MUL_FN(ws->X, ws->X, ws->T0); \
            MUL_FN(ws->Qx, ws->Qx, ws->T0); \
            MUL_FN(ws->Y, ws->Y, ws->T1); \
            MUL_FN(ws->Qy, ws->Qy, ws->T1); \
            MUL_FN(ws->Z, ws->Z, ws->T4); \
        } \
        return; \
    }
#else
#define X64_P384_DBLU_CASE(MUL_FN, SQR_FN)
#endif

#define X64_P384_ENGINE_BODY(HMUL, HSQR, MUL_FN, SQR_FN) do { \
    uint64_t op = ws->op; \
    uint64_t nd = ws->n_dbl; \
    if (op <= X64_P384_OP_DBL_TOMONT_MADD) { \
        /* 4M + 4S Jacobian doubling (a = -3) with GPR-only modHalf */ \
        while (nd-- > 0ull) { \
            HSQR(ws->T0, ws->Z);                     /* T0 = Z^2 */ \
            x64_p384_mod_add(ws->T1, ws->X, ws->T0); /* T1 = X + Z^2 */ \
            x64_p384_mod_sub(ws->T0, ws->X, ws->T0); /* T0 = X - Z^2 */ \
            HMUL(ws->T1, ws->T1, ws->T0);            /* T1 = X^2 - Z^4 */ \
            x64_p384_mod_dbl(ws->T0, ws->T1); \
            x64_p384_mod_add(ws->T1, ws->T1, ws->T0);/* T1 = 3*(X^2 - Z^4) */ \
            x64_p384_mod_half(ws->T1);               /* T1 = alpha/2 */ \
            HMUL(ws->Z, ws->Y, ws->Z);               /* Z3 = Y*Z (Z3_full = 2*Y*Z) */ \
            HSQR(ws->Y, ws->Y);                      /* Y  = Y^2 */ \
            HMUL(ws->T0, ws->X, ws->Y);              /* T0 = X*Y^2 */ \
            HSQR(ws->Y, ws->Y);                      /* Y  = Y^4 */ \
            HSQR(ws->X, ws->T1);                     /* X  = (alpha/2)^2 */ \
            x64_p384_mod_sub(ws->X, ws->X, ws->T0); \
            x64_p384_mod_sub(ws->X, ws->X, ws->T0);  /* X3 = (alpha/2)^2 - 2*X*Y^2 */ \
            x64_p384_mod_sub(ws->T0, ws->T0, ws->X); /* T0 = X*Y^2 - X3 */ \
            HMUL(ws->T0, ws->T1, ws->T0);            /* T0 = (alpha/2)*(X*Y^2 - X3) */ \
            x64_p384_mod_sub(ws->Y, ws->T0, ws->Y);  /* Y3 */ \
        } \
        if (op == X64_P384_OP_DBL_N) { \
            return; \
        } \
        if (op == X64_P384_OP_DBL_TOMONT_MADD) { \
            x64_p384_to_mont(ws->Qx, ws->Qx); \
            x64_p384_to_mont(ws->Qy, ws->Qy); \
        } \
        /* Mixed Jacobian + affine addition (8M + 3S): (X,Y,Z) += (Qx, Qy, 1). \
           Sets ws->hs_or = (H_or | S_or), which is 0 iff P == Q. */ \
        HSQR(ws->T0, ws->Z);                         /* T0 = Z1^2 */ \
        HMUL(ws->T1, ws->Qx, ws->T0);                /* T1 = U2 = Qx*Z1^2 */ \
        HMUL(ws->T0, ws->T0, ws->Z);                 /* T0 = Z1^3 */ \
        HMUL(ws->T2, ws->Qy, ws->T0);                /* T2 = S2 = Qy*Z1^3 */ \
        x64_p384_mod_sub(ws->T1, ws->T1, ws->X);     /* T1 = H = U2 - X1 */ \
        x64_p384_mod_sub(ws->T2, ws->T2, ws->Y);     /* T2 = R = S2 - Y1 */ \
        ws->hs_or = (ws->T1[0] | ws->T1[1] | ws->T1[2] | ws->T1[3] | ws->T1[4] | ws->T1[5] | \
                     ws->T2[0] | ws->T2[1] | ws->T2[2] | ws->T2[3] | ws->T2[4] | ws->T2[5]); \
        HMUL(ws->Z, ws->Z, ws->T1);                  /* Z3 = Z1*H */ \
        HSQR(ws->T0, ws->T1);                        /* T0 = HH = H^2 */ \
        HMUL(ws->T3, ws->T0, ws->T1);                /* T3 = HHH = H^3 */ \
        HMUL(ws->T0, ws->X, ws->T0);                 /* T0 = V = X1*HH */ \
        HSQR(ws->X, ws->T2);                         /* X  = R^2 */ \
        x64_p384_mod_sub(ws->X, ws->X, ws->T3);      /* X  = R^2 - HHH */ \
        x64_p384_mod_sub(ws->X, ws->X, ws->T0); \
        x64_p384_mod_sub(ws->X, ws->X, ws->T0);      /* X3 = R^2 - HHH - 2*V */ \
        x64_p384_mod_sub(ws->T0, ws->T0, ws->X);     /* T0 = V - X3 */ \
        HMUL(ws->T2, ws->T2, ws->T0);                /* T2 = R*(V - X3) */ \
        HMUL(ws->T3, ws->Y, ws->T3);                 /* T3 = Y1*HHH */ \
        x64_p384_mod_sub(ws->Y, ws->T2, ws->T3);     /* Y3 */ \
        return; \
    } \
    if (op == X64_P384_OP_APPLY_ZMUL) { \
        SQR_FN(ws->T0, ws->Z);                       /* T0 = Z^2 */ \
        MUL_FN(ws->T1, ws->T0, ws->Z);               /* T1 = Z^3 */ \
        MUL_FN(ws->X, ws->X, ws->T0);                /* X *= Z^2 */ \
        MUL_FN(ws->Y, ws->Y, ws->T1);                /* Y *= Z^3 */ \
        if (nd != 0ull) { \
            MUL_FN(ws->Z, ws->Z, ws->Qx);            /* Z *= dz */ \
        } \
        return; \
    } \
    if (op == X64_P384_OP_COZ_STEP) { \
        x64_p384_mod_sub(ws->T0, ws->Qx, ws->X);     /* T0 = dz = Qx - X */ \
        x64_p384_mod_sub(ws->T1, ws->Qy, ws->Y);     /* T1 = Qy - Y */ \
        SQR_FN(ws->T2, ws->T0);                      /* T2 = dz^2 */ \
        SQR_FN(ws->T3, ws->T1);                      /* T3 = (Qy - Y)^2 */ \
        MUL_FN(ws->Z, ws->Z, ws->T0);                /* Z *= dz */ \
        MUL_FN(ws->X, ws->X, ws->T2);                /* X = B = X*dz^2 */ \
        MUL_FN(ws->T2, ws->Qx, ws->T2);              /* T2 = C = Qx*dz^2 */ \
        x64_p384_mod_sub(ws->T3, ws->T3, ws->X); \
        x64_p384_mod_sub(ws->Qx, ws->T3, ws->T2);    /* Qx = D - B - C */ \
        x64_p384_mod_sub(ws->T3, ws->X, ws->Qx);     /* T3 = B - Qx */ \
        MUL_FN(ws->T3, ws->T3, ws->T1);              /* T3 = (B - Qx)*(Qy - Y) */ \
        x64_p384_mod_sub(ws->T2, ws->T2, ws->X);     /* T2 = C - B */ \
        MUL_FN(ws->Y, ws->Y, ws->T2);                /* Y = Y*(C - B) */ \
        x64_p384_mod_sub(ws->Qy, ws->T3, ws->Y);     /* Qy = T3 - Y */ \
        return; \
    } \
    if (op == X64_P384_OP_FROM_MONT) { \
        x64_p384_mont_redc_6(ws->X, ws->X); \
        x64_p384_mont_redc_6(ws->Y, ws->Y); \
        if (nd != 0ull) { \
            x64_p384_mont_redc_6(ws->Z, ws->Z); \
        } \
        return; \
    } \
    if (op == X64_P384_OP_TO_MONT_Q) { \
        x64_p384_to_mont(ws->Qx, ws->Qx); \
        x64_p384_to_mont(ws->Qy, ws->Qy); \
        return; \
    } \
    X64_P384_DBLU_CASE(MUL_FN, SQR_FN) \
} while (0)

#if uECC_X64_CAN_ADX
uECC_CT_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_ADX
static void x64_p384_engine_adx(x64_p384_ws *ws) {
    X64_P384_ENGINE_BODY(x64_p384_hot_mul_adx, x64_p384_hot_sqr_adx, x64_p384_mont_mul_adx, x64_p384_mont_sqr_adx);
}
#endif

#if !uECC_X64_STATIC_ADX
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_engine_base(x64_p384_ws *ws) {
    X64_P384_ENGINE_BODY(x64_p384_hot_mul_base, x64_p384_hot_sqr_base, x64_p384_mont_mul_base, x64_p384_mont_sqr_base);
}
#endif

#undef X64_P384_ENGINE_BODY

uECC_INLINE uECC_MAYBE_UNUSED x64_p384_engine_fn_t x64_p384_get_engine(void) {
#if uECC_X64_STATIC_ADX
    return x64_p384_engine_adx;
#elif uECC_X64_CAN_ADX
    return uECC_X64_HAS_ADX() ? x64_p384_engine_adx : x64_p384_engine_base;
#else
    return x64_p384_engine_base;
#endif
}

/* ============================================================================
   High-level secp384r1 Montgomery Point Helpers (Windowed, Comb, Desktop, Verify)
   ============================================================================ */

/* Constant-time post-madd completion on final secret-scalar iterations:
   - when dbl_mask is all-ones (P == Q), selects 2*(Qx, Qy, 1);
   - when z0_mask is all-ones (pre-madd Z == 0), selects (Qx, Qy, 1). */
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_ct_finish_madd(x64_p384_ws *ws,
                                    x64_p384_engine_fn_t engine,
                                    uint64_t dbl_mask,
                                    uint64_t z0_mask) {
    uint64_t sx[6], sy[6], sz[6];
    unsigned i;
#if !uECC_CONSTANT_TIME
    if (!(dbl_mask | z0_mask)) {
        return;
    }
#endif
    for (i = 0; i < 6u; ++i) {
        sx[i] = ws->X[i];
        sy[i] = ws->Y[i];
        sz[i] = ws->Z[i];
        ws->X[i] = ws->Qx[i];
        ws->Y[i] = ws->Qy[i];
        ws->Z[i] = x64_p384_mont_one[i];
    }
    ws->n_dbl = 1ull;
    ws->op = X64_P384_OP_DBL_N;
    engine(ws);
    uECC_BARRIER_R(dbl_mask);
    uECC_BARRIER_R(z0_mask);
    for (i = 0; i < 6u; ++i) {
        uint64_t x = sx[i] ^ ((sx[i] ^ ws->X[i]) & dbl_mask);
        uint64_t y = sy[i] ^ ((sy[i] ^ ws->Y[i]) & dbl_mask);
        uint64_t z = sz[i] ^ ((sz[i] ^ ws->Z[i]) & dbl_mask);
        ws->X[i] = x ^ ((x ^ ws->Qx[i]) & z0_mask);
        ws->Y[i] = y ^ ((y ^ ws->Qy[i]) & z0_mask);
        ws->Z[i] = z ^ ((z ^ x64_p384_mont_one[i]) & z0_mask);
    }
}

/* Build Co-Z odd multiples {3P, 5P, ..., (2*num_pts+1)P} in Montgomery domain
   from Montgomery-domain base_pt[12]. Saves Z-update deltas in dz and final Z in z_out. */
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_precomp_coz(uint64_t *out_pts,
                                 uint64_t *dz,
                                 uint64_t *z_out,
                                 const uint64_t *base_pt_mont,
                                 const uint64_t *initial_Z_mont,
                                 unsigned num_pts,
                                 x64_p384_engine_fn_t engine) {
    x64_p384_ws ws __attribute__((aligned(32)));
#if !uECC_X64_P384_USE_DBLU
    uint64_t x2[6], y2[6];
#endif
    unsigned i, k;

#if uECC_X64_P384_USE_DBLU
    for (k = 0; k < 6u; ++k) {
        ws.X[k] = base_pt_mont[k];
        ws.Y[k] = base_pt_mont[6u + k];
        ws.T0[k] = x64_p384_mont_one[k];
    }
    if (initial_Z_mont) {
        for (k = 0; k < 6u; ++k) {
            ws.T4[k] = initial_Z_mont[k];
        }
        ws.n_dbl = 1ull;
    } else {
        ws.n_dbl = 0ull;
    }
    ws.op = X64_P384_OP_DBLU;
    engine(&ws); /* (ws.X, ws.Y)=2*P, (ws.Qx, ws.Qy)=1*P, ws.Z=Z' */
#else
    for (k = 0; k < 6u; ++k) {
        ws.X[k] = base_pt_mont[k];
        ws.Y[k] = base_pt_mont[6u + k];
    }
    if (initial_Z_mont) {
        for (k = 0; k < 6u; ++k) {
            ws.Z[k] = initial_Z_mont[k];
        }
        ws.n_dbl = 0ull;
        ws.op = X64_P384_OP_APPLY_ZMUL;
        engine(&ws);
    } else {
        for (k = 0; k < 6u; ++k) {
            ws.Z[k] = x64_p384_mont_one[k];
        }
    }
    ws.n_dbl = 1ull;
    ws.op = X64_P384_OP_DBL_N;
    engine(&ws); /* (ws.X, ws.Y, ws.Z) = 2*P */

    for (k = 0; k < 6u; ++k) {
        x2[k] = ws.X[k];
        y2[k] = ws.Y[k];
        ws.X[k] = base_pt_mont[k];
        ws.Y[k] = base_pt_mont[6u + k];
    }
    ws.n_dbl = 0ull;
    ws.op = X64_P384_OP_APPLY_ZMUL;
    engine(&ws); /* scale 1*P to share Z with 2*P */

    for (k = 0; k < 6u; ++k) {
        ws.Qx[k] = ws.X[k];
        ws.Qy[k] = ws.Y[k];
        ws.X[k] = x2[k];
        ws.Y[k] = y2[k];
    }
#endif

    for (i = 0; i < num_pts; ++i) {
        uint64_t *dst = out_pts + (size_t)i * 12u;
        ws.op = X64_P384_OP_COZ_STEP;
        engine(&ws);
        if (i > 0u) {
            uint64_t *d = dz + (size_t)(i - 1u) * 6u;
            for (k = 0; k < 6u; ++k) {
                d[k] = ws.T0[k];
            }
        }
        for (k = 0; k < 6u; ++k) {
            dst[k] = ws.Qx[k];
            dst[6u + k] = ws.Qy[k];
        }
    }
    for (k = 0; k < 6u; ++k) {
        z_out[k] = ws.Z[k];
    }
    if (initial_Z_mont) {
        X64_WIPE(ws);
    }
}

/* Convert Co-Z Montgomery out_pts[0..num_pts-1] to Montgomery affine coordinates using
   z_inv_mont = Z_last^-1 * R and dz[0..num_pts-2]. */
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_precomp_apply_z(uint64_t *out_pts,
                                     const uint64_t *dz,
                                     const uint64_t *z_inv_mont,
                                     unsigned num_pts,
                                     x64_p384_engine_fn_t engine) {
    x64_p384_ws ws __attribute__((aligned(32)));
    unsigned i, k;

    for (k = 0; k < 6u; ++k) {
        ws.Z[k] = z_inv_mont[k];
    }
    for (i = num_pts; i-- > 0u; ) {
        uint64_t *dst = out_pts + (size_t)i * 12u;
        for (k = 0; k < 6u; ++k) {
            ws.X[k] = dst[k];
            ws.Y[k] = dst[6u + k];
        }
        if (i > 0u) {
            const uint64_t *d = dz + (size_t)(i - 1u) * 6u;
            for (k = 0; k < 6u; ++k) {
                ws.Qx[k] = d[k];
            }
            ws.n_dbl = 1ull;
        } else {
            ws.n_dbl = 0ull;
        }
        ws.op = X64_P384_OP_APPLY_ZMUL;
        engine(&ws);
        for (k = 0; k < 6u; ++k) {
            dst[k] = ws.X[k];
            dst[6u + k] = ws.Y[k];
        }
    }
}

/* Finalize Montgomery Jacobian (rx, ry) with Montgomery z_inv_mont = Z^-1 * R:
   apply_z, conditional Y negation for even scalar, exit Montgomery domain to standard affine. */
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_finalize_affine(uint64_t *result,
                                     const uint64_t *rx,
                                     const uint64_t *ry,
                                     const uint64_t *z_inv_mont,
                                     uint64_t even,
                                     x64_p384_engine_fn_t engine) {
    x64_p384_ws ws __attribute__((aligned(32)));
    unsigned k;

    for (k = 0; k < 6u; ++k) {
        ws.X[k] = rx[k];
        ws.Y[k] = ry[k];
        ws.Z[k] = z_inv_mont[k];
    }
    ws.n_dbl = 0ull;
    ws.op = X64_P384_OP_APPLY_ZMUL;
    engine(&ws);
    x64_p384_cneg_y(ws.Y, even);
    ws.n_dbl = 0ull;
    ws.op = X64_P384_OP_FROM_MONT;
    engine(&ws);
    for (k = 0; k < 6u; ++k) {
        result[k] = ws.X[k];
        result[6u + k] = ws.Y[k];
    }
    X64_WIPE(ws);
}

/* Public ECDSA verification step: apply *nd pending doublings, then add affine point
   (pt[0..5], +-pt[6..11]). If from_std != 0, pt is in standard domain and converted
   via zero-multiply p384_to_mont; otherwise pt is already in Montgomery domain. */
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_p384_verify_add_pt(x64_p384_ws *ws,
                                   int *z_zero,
                                   int *nd,
                                   const uint64_t *pt,
                                   int neg,
                                   int from_std,
                                   x64_p384_engine_fn_t engine) {
    unsigned k;
    if (*z_zero) {
        if (from_std) {
            x64_p384_to_mont(ws->X, pt);
            x64_p384_to_mont(ws->Y, pt + 6u);
        } else {
            for (k = 0; k < 6u; ++k) {
                ws->X[k] = pt[k];
                ws->Y[k] = pt[6u + k];
            }
        }
        for (k = 0; k < 6u; ++k) {
            ws->Z[k] = x64_p384_mont_one[k];
        }
        x64_p384_neg_y_pub(ws->Y, neg);
        *z_zero = 0;
        *nd = 0;
        return;
    }
    for (k = 0; k < 6u; ++k) {
        ws->Qx[k] = pt[k];
        ws->Qy[k] = pt[6u + k];
    }
    if (from_std) {
        x64_p384_neg_y_pub(ws->Qy, neg);
        ws->op = X64_P384_OP_DBL_TOMONT_MADD;
    } else {
        x64_p384_neg_y_pub(ws->Qy, neg);
        ws->op = X64_P384_OP_DBL_MADD;
    }
    ws->n_dbl = (uint64_t)(*nd);
    *nd = 0;
    engine(ws);
    if (ws->hs_or == 0ull) {
        for (k = 0; k < 6u; ++k) {
            ws->X[k] = ws->Qx[k];
            ws->Y[k] = ws->Qy[k];
            ws->Z[k] = x64_p384_mont_one[k];
        }
        ws->n_dbl = 1ull;
        ws->op = X64_P384_OP_DBL_N;
        engine(ws);
    }
    *z_zero = ((ws->Z[0] | ws->Z[1] | ws->Z[2] | ws->Z[3] | ws->Z[4] | ws->Z[5]) == 0ull);
}

#endif /* uECC_USE_X64_P384_MONT */
#endif /* _UECC_ASM_X64_P384_H_ */
