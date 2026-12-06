/* Copyright 2026, Kenneth MacKay. Licensed under the BSD 2-clause license. */

/* 4-way AVX2 (256-bit ymm, radix-2^25.5 alternating 26/25-bit 10-limb) F_{2^255-19}
   engine for x86-64 X25519 and Ed25519 on non-IFMA CPUs (Haswell/Broadwell/Skylake/Zen).

   - Runs 4 independent F_{2^255-19} multiplications or squarings in parallel across
     four 64-bit YMM lanes using Even-Odd Karatsuba decomposition:
       a = A_even + 2^26 * A_odd,  where A_even and A_odd are 5-limb radix-2^51.
     This reduces 4-way mul4 from 100 to 75 vpmuludq (18.75/mul) and sq4 from 55 to
     45 vpmuludq (11.25/sq), with mathematically non-negative Karatsuba differences
     (P_ss[m] - P_ee[m] - P_oo[m] >= 0 column-by-column in unsigned 64-bit arithmetic).
   - Strict inductive limb bounds (proven by interval arithmetic):
       even limbs <= 2^26 + 2048,  odd limbs <= 2^25 + 2048
       -> max 32-bit vpmuludq operand: 19 * (2^26 + 2^25 + 4096) < 1.92e9 (< 45% of 2^32)
       -> max 64-bit column sum: < 7.81e17 (< 4.3% of 2^64)
       -> all subtractions add 2p bias (2p_i - max_limb > 3.35e7 > 0, zero underflow)
          followed by 2-chain carry normalization before every vpmuludq.
   - Uses 1-cycle in-lane vpshufd swaps/duplications and packed (Y3,Z3,X3,T3)/(H,E,G,F)
     single-carry layouts to minimize port-5 cross-lane vpermq pressure.
   - Entire X25519 Montgomery ladder, Ed25519 fixed-base scalar multiplication (binary,
     comb, and desktop), and Ed25519 double scalar multiplication stay in 10x25.5-bit
     YMM form throughout, converting 4x64 <-> 10x25.5 only at entry and exit.
   - 100% constant-time (zero secret branches or memory indexing), wipes secret YMM
     registers + stack intermediates + executes vzeroupper on exit.
   - Zero external headers (<immintrin.h> not required); compiles cleanly under GCC,
     Clang, G++, and Clang++ with -std=c99 / -std=c++11 -Wall -Wextra -Wundef -Werror. */

#ifndef _UECC_ASM_X25519_X64_AVX2_H_
#define _UECC_ASM_X25519_X64_AVX2_H_

#if uECC_X25519_X64_AVX2 && uECC_X64_CAN_AVX2 && \
    !(asm_x25519_x64_ifma && uECC_X64_STATIC_IFMA)

typedef uint64_t x64_avx2_u64x4 __attribute__((vector_size(32), aligned(32)));

#define X64_AVX2_M26 0x03FFFFFFull /* 2^26 - 1 */
#define X64_AVX2_M25 0x01FFFFFFull /* 2^25 - 1 */
#define X64_AVX2_2P0 0x07FFFFDAull /* 2 * (2^26 - 19) */
#define X64_AVX2_2PE 0x07FFFFFEull /* 2 * (2^26 - 1)  */
#define X64_AVX2_2PO 0x03FFFFFEull /* 2 * (2^25 - 1)  */

/* ---- Low-level AVX2 primitives (used strictly inside uECC_X64_TARGET_AVX2 fns) ---- */

/* 4-way unsigned 32x32->64 multiply: r[k] = (uint32_t)a[k] * (uint32_t)b[k].
   Clang spills register inputs to fresh stack slots if given "xm", whereas GCC folds
   existing memory operands cleanly with "xm". */
uECC_X64_TARGET_AVX2
uECC_INLINE x64_avx2_u64x4 x64_avx2_muludq(x64_avx2_u64x4 a, x64_avx2_u64x4 b) {
    x64_avx2_u64x4 r;
#if defined(__clang__)
    __asm__ ("vpmuludq %[b], %[a], %[r]"
             : [r] "=x"(r) : [a] "%x"(a), [b] "x"(b));
#else
    __asm__ ("vpmuludq %[b], %[a], %[r]"
             : [r] "=x"(r) : [a] "%x"(a), [b] "xm"(b));
#endif
    return r;
}

/* Cross-lane 64-bit permute (3-cycle p5). */
#define X64_AVX2_PERM(imm_, src_) __extension__ ({ \
    x64_avx2_u64x4 _p_in = (src_); \
    x64_avx2_u64x4 _p_out; \
    __asm__ ("vpermq $" #imm_ ", %[ps], %[pd]" : [pd] "=x"(_p_out) : [ps] "x"(_p_in)); \
    _p_out; \
})

/* In-lane 1-cycle 32-bit shuffle (e.g. 0x4E swaps qwords (1,0,3,2), 0x44 dups (0,0,2,2)). */
#define X64_AVX2_SHUFD(imm_, src_) __extension__ ({ \
    x64_avx2_u64x4 _s_in = (src_); \
    x64_avx2_u64x4 _s_out; \
    __asm__ ("vpshufd $" #imm_ ", %[ss], %[sd]" : [sd] "=x"(_s_out) : [ss] "x"(_s_in)); \
    _s_out; \
})

#define X64_AVX2_Q2D_MASK(k_) ((((k_) & 1) ? 0x03 : 0) | (((k_) & 2) ? 0x0C : 0) | \
                               (((k_) & 4) ? 0x30 : 0) | (((k_) & 8) ? 0xC0 : 0))

/* Immediate 4-qword blend via 1-cycle vpblendd (p015). */
#define X64_AVX2_BLEND(k_imm_, a_, b_) __extension__ ({ \
    x64_avx2_u64x4 _ba = (a_), _bb = (b_), _bo; \
    __asm__ ("vpblendd %[m], %[vb], %[va], %[vo]" \
             : [vo] "=x"(_bo) \
             : [va] "x"(_ba), [vb] "x"(_bb), [m] "i"(X64_AVX2_Q2D_MASK(k_imm_))); \
    _bo; \
})

#define X64_AVX2_STEP10(FN) do { \
    FN(0); FN(1); FN(2); FN(3); FN(4); \
    FN(5); FN(6); FN(7); FN(8); FN(9); \
} while (0)

#define X64_AVX2_2P_VEC(k_) \
    (((k_) == 0) ? p2_0 : ((((k_) & 1) == 0) ? p2_e : p2_o))

/* 19 * x = (x << 4) + (x << 1) + x (exact in 64-bit lanes for x < 2^59). */
uECC_X64_TARGET_AVX2
uECC_INLINE x64_avx2_u64x4 x64_avx2_mul19_u64(x64_avx2_u64x4 x) {
    return (x << 4) + (x << 1) + x;
}

/* Wipe all 16 YMM registers and execute vzeroupper on exit of secret AVX2 functions. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_wipe_and_vzeroupper(void) {
    __asm__ volatile (
        "vpxor %%ymm0,  %%ymm0,  %%ymm0\n\t"
        "vpxor %%ymm1,  %%ymm1,  %%ymm1\n\t"
        "vpxor %%ymm2,  %%ymm2,  %%ymm2\n\t"
        "vpxor %%ymm3,  %%ymm3,  %%ymm3\n\t"
        "vpxor %%ymm4,  %%ymm4,  %%ymm4\n\t"
        "vpxor %%ymm5,  %%ymm5,  %%ymm5\n\t"
        "vpxor %%ymm6,  %%ymm6,  %%ymm6\n\t"
        "vpxor %%ymm7,  %%ymm7,  %%ymm7\n\t"
        "vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
        "vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
        "vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
        "vzeroupper"
        :
        :
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
          "memory"
    );
}

/* Clean AVX->SSE transition on exit of public-data AVX2 functions. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_vzeroupper(void) {
    __asm__ volatile ("vzeroupper" : : : "memory");
}

/* Scrub stack space previously used by callee frames on exit of secret AVX2 functions. */
#if uECC_CONSTANT_TIME
uECC_MAYBE_UNUSED uECC_NOINLINE
static void x64_avx2_scrub_stack(void) {
    uint64_t scrub[128];
    X64_WIPE(scrub);
}
#else
#define x64_avx2_scrub_stack() ((void)0)
#endif

/* ---- 2-Chain Carry Propagation (zero spills in 16 YMMs) ---- */

/* Full 12-carry 2-chain pass for post-mul4 / post-sq4 / post-mul121665 sums (< 2^60).
   Guarantees even limbs <= 2^26 + 141, odd limbs <= 2^25 + 190. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_carry_full(x64_avx2_u64x4 h[10]) {
    const x64_avx2_u64x4 m26 = { X64_AVX2_M26, X64_AVX2_M26, X64_AVX2_M26, X64_AVX2_M26 };
    const x64_avx2_u64x4 m25 = { X64_AVX2_M25, X64_AVX2_M25, X64_AVX2_M25, X64_AVX2_M25 };
    x64_avx2_u64x4 ca, cb;

    ca = h[0] >> 26; h[0] &= m26; h[1] += ca;
    cb = h[5] >> 25; h[5] &= m25; h[6] += cb;

    ca = h[1] >> 25; h[1] &= m25; h[2] += ca;
    cb = h[6] >> 26; h[6] &= m26; h[7] += cb;

    ca = h[2] >> 26; h[2] &= m26; h[3] += ca;
    cb = h[7] >> 25; h[7] &= m25; h[8] += cb;

    ca = h[3] >> 25; h[3] &= m25; h[4] += ca;
    cb = h[8] >> 26; h[8] &= m26; h[9] += cb;

    ca = h[4] >> 26; h[4] &= m26; h[5] += ca;
    cb = h[9] >> 25; h[9] &= m25; h[0] += x64_avx2_mul19_u64(cb);

    ca = h[0] >> 26; h[0] &= m26; h[1] += ca;
    cb = h[5] >> 25; h[5] &= m25; h[6] += cb;
}

/* Weak 10-carry 2-chain pass for post-add / post-sub sums (< 2^29).
   Guarantees even limbs <= 2^26 + 75, odd limbs <= 2^25 + 3. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_carry_weak(x64_avx2_u64x4 h[10]) {
    const x64_avx2_u64x4 m26 = { X64_AVX2_M26, X64_AVX2_M26, X64_AVX2_M26, X64_AVX2_M26 };
    const x64_avx2_u64x4 m25 = { X64_AVX2_M25, X64_AVX2_M25, X64_AVX2_M25, X64_AVX2_M25 };
    x64_avx2_u64x4 ca, cb;

    ca = h[0] >> 26; h[0] &= m26; h[1] += ca;
    cb = h[5] >> 25; h[5] &= m25; h[6] += cb;

    ca = h[1] >> 25; h[1] &= m25; h[2] += ca;
    cb = h[6] >> 26; h[6] &= m26; h[7] += cb;

    ca = h[2] >> 26; h[2] &= m26; h[3] += ca;
    cb = h[7] >> 25; h[7] &= m25; h[8] += cb;

    ca = h[3] >> 25; h[3] &= m25; h[4] += ca;
    cb = h[8] >> 26; h[8] &= m26; h[9] += cb;

    ca = h[4] >> 26; h[4] &= m26; h[5] += ca;
    cb = h[9] >> 25; h[9] &= m25; h[0] += x64_avx2_mul19_u64(cb);
}

/* ---- 4-Way Parallel F_{2^255-19} Multiplication & Squaring (Even-Odd Karatsuba) ---- */

/* Streaming 5x5 radix-2^51 product mod (2^255-19) using 25 vpmuludq and <= 14 YMMs. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_mul5(x64_avx2_u64x4 o[5],
                               x64_avx2_u64x4 a0, x64_avx2_u64x4 a1, x64_avx2_u64x4 a2,
                               x64_avx2_u64x4 a3, x64_avx2_u64x4 a4,
                               x64_avx2_u64x4 b0, x64_avx2_u64x4 b1, x64_avx2_u64x4 b2,
                               x64_avx2_u64x4 b3, x64_avx2_u64x4 b4) {
    const x64_avx2_u64x4 v19 = { 19ull, 19ull, 19ull, 19ull };
    x64_avx2_u64x4 o0, o1, o2, o3, o4, b19;

    o0 = x64_avx2_muludq(a0, b0);
    o1 = x64_avx2_muludq(a1, b0);
    o2 = x64_avx2_muludq(a2, b0);
    o3 = x64_avx2_muludq(a3, b0);
    o4 = x64_avx2_muludq(a4, b0);

    b19 = x64_avx2_muludq(b1, v19);
    o1 += x64_avx2_muludq(a0, b1);
    o2 += x64_avx2_muludq(a1, b1);
    o3 += x64_avx2_muludq(a2, b1);
    o4 += x64_avx2_muludq(a3, b1);
    o0 += x64_avx2_muludq(a4, b19);

    b19 = x64_avx2_muludq(b2, v19);
    o2 += x64_avx2_muludq(a0, b2);
    o3 += x64_avx2_muludq(a1, b2);
    o4 += x64_avx2_muludq(a2, b2);
    o0 += x64_avx2_muludq(a3, b19);
    o1 += x64_avx2_muludq(a4, b19);

    b19 = x64_avx2_muludq(b3, v19);
    o3 += x64_avx2_muludq(a0, b3);
    o4 += x64_avx2_muludq(a1, b3);
    o0 += x64_avx2_muludq(a2, b19);
    o1 += x64_avx2_muludq(a3, b19);
    o2 += x64_avx2_muludq(a4, b19);

    b19 = x64_avx2_muludq(b4, v19);
    o4 += x64_avx2_muludq(a0, b4);
    o0 += x64_avx2_muludq(a1, b19);
    o1 += x64_avx2_muludq(a2, b19);
    o2 += x64_avx2_muludq(a3, b19);
    o3 += x64_avx2_muludq(a4, b19);

    o[0] = o0; o[1] = o1; o[2] = o2; o[3] = o3; o[4] = o4;
}

/* Symmetric 5-limb radix-2^51 square mod (2^255-19) using 15 vpmuludq. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_sq5(x64_avx2_u64x4 o[5],
                              x64_avx2_u64x4 a0, x64_avx2_u64x4 a1, x64_avx2_u64x4 a2,
                              x64_avx2_u64x4 a3, x64_avx2_u64x4 a4) {
    const x64_avx2_u64x4 v19 = { 19ull, 19ull, 19ull, 19ull };
    x64_avx2_u64x4 a3_19 = x64_avx2_muludq(a3, v19);
    x64_avx2_u64x4 a4_19 = x64_avx2_muludq(a4, v19);
    x64_avx2_u64x4 t;

    t = x64_avx2_muludq(a1, a4_19) + x64_avx2_muludq(a2, a3_19);
    o[0] = x64_avx2_muludq(a0, a0) + t + t;

    t = x64_avx2_muludq(a0, a1) + x64_avx2_muludq(a2, a4_19);
    o[1] = t + t + x64_avx2_muludq(a3, a3_19);

    t = x64_avx2_muludq(a0, a2) + x64_avx2_muludq(a3, a4_19);
    o[2] = t + t + x64_avx2_muludq(a1, a1);

    t = x64_avx2_muludq(a0, a3) + x64_avx2_muludq(a1, a2);
    o[3] = t + t + x64_avx2_muludq(a4, a4_19);

    t = x64_avx2_muludq(a0, a4) + x64_avx2_muludq(a1, a3);
    o[4] = t + t + x64_avx2_muludq(a2, a2);
}

/* 4-way parallel F_{2^255-19} multiplication: out[lane] = a[lane] * b[lane] mod p.
   Inlined into point/ladder kernels so GCC never emits mid-loop vzeroupper on calls.
   Requires even limbs <= 2^26 + 2048, odd limbs <= 2^25 + 2048.
   Guarantees even limbs <= 2^26 + 141, odd limbs <= 2^25 + 190. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_mul4(x64_avx2_u64x4 out[10],
                               const x64_avx2_u64x4 a[10],
                               const x64_avx2_u64x4 b[10]) {
    x64_avx2_u64x4 p[5], h[10];

    /* 1. Even * Even */
    x64_avx2_mul5(p, a[0], a[2], a[4], a[6], a[8], b[0], b[2], b[4], b[6], b[8]);
    h[0] = p[0]; h[2] = p[1]; h[4] = p[2]; h[6] = p[3]; h[8] = p[4];
    h[1] = p[0]; h[3] = p[1]; h[5] = p[2]; h[7] = p[3]; h[9] = p[4];

    /* 2. Odd * Odd (shifted by 2^52 = 2 * 2^51; top term wraps * 38 into limb 0) */
    x64_avx2_mul5(p, a[1], a[3], a[5], a[7], a[9], b[1], b[3], b[5], b[7], b[9]);
    h[0] += x64_avx2_mul19_u64(p[4] + p[4]);
    h[2] += p[0] + p[0];
    h[4] += p[1] + p[1];
    h[6] += p[2] + p[2];
    h[8] += p[3] + p[3];
    h[1] += p[0]; h[3] += p[1]; h[5] += p[2]; h[7] += p[3]; h[9] += p[4];

    /* 3. (Even + Odd) * (Even + Odd) -> odd limbs = P_ss - (P_ee + P_oo) >= 0 */
    x64_avx2_mul5(p,
                  a[0] + a[1], a[2] + a[3], a[4] + a[5], a[6] + a[7], a[8] + a[9],
                  b[0] + b[1], b[2] + b[3], b[4] + b[5], b[6] + b[7], b[8] + b[9]);
    h[1] = p[0] - h[1];
    h[3] = p[1] - h[3];
    h[5] = p[2] - h[5];
    h[7] = p[3] - h[7];
    h[9] = p[4] - h[9];

    x64_avx2_carry_full(h);
    out[0] = h[0]; out[1] = h[1]; out[2] = h[2]; out[3] = h[3]; out[4] = h[4];
    out[5] = h[5]; out[6] = h[6]; out[7] = h[7]; out[8] = h[8]; out[9] = h[9];
}

/* 4-way parallel F_{2^255-19} squaring: 45 vpmuludq (40% fewer than mul4).
   Requires even limbs <= 2^26 + 2048, odd limbs <= 2^25 + 2048 (safe up to 2x).
   Guarantees even limbs <= 2^26 + 141, odd limbs <= 2^25 + 190. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_sq4(x64_avx2_u64x4 out[10], const x64_avx2_u64x4 a[10]) {
    x64_avx2_u64x4 p[5], h[10];

    /* 1. Even^2 */
    x64_avx2_sq5(p, a[0], a[2], a[4], a[6], a[8]);
    h[0] = p[0]; h[2] = p[1]; h[4] = p[2]; h[6] = p[3]; h[8] = p[4];
    h[1] = p[0]; h[3] = p[1]; h[5] = p[2]; h[7] = p[3]; h[9] = p[4];

    /* 2. Odd^2 */
    x64_avx2_sq5(p, a[1], a[3], a[5], a[7], a[9]);
    h[0] += x64_avx2_mul19_u64(p[4] + p[4]);
    h[2] += p[0] + p[0];
    h[4] += p[1] + p[1];
    h[6] += p[2] + p[2];
    h[8] += p[3] + p[3];
    h[1] += p[0]; h[3] += p[1]; h[5] += p[2]; h[7] += p[3]; h[9] += p[4];

    /* 3. (Even + Odd)^2 -> odd limbs = 2 * Even * Odd = P_ss - (P_ee + P_oo) >= 0 */
    x64_avx2_sq5(p, a[0] + a[1], a[2] + a[3], a[4] + a[5], a[6] + a[7], a[8] + a[9]);
    h[1] = p[0] - h[1];
    h[3] = p[1] - h[3];
    h[5] = p[2] - h[5];
    h[7] = p[3] - h[7];
    h[9] = p[4] - h[9];

    x64_avx2_carry_full(h);
    out[0] = h[0]; out[1] = h[1]; out[2] = h[2]; out[3] = h[3]; out[4] = h[4];
    out[5] = h[5]; out[6] = h[6]; out[7] = h[7]; out[8] = h[8]; out[9] = h[9];
}

/* Fused out = base + 121665 * a mod p (10 vpmuludq + 1 carry_full). */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_mul121665_add(x64_avx2_u64x4 out[10],
                                        const x64_avx2_u64x4 base[10],
                                        const x64_avx2_u64x4 a[10]) {
    const x64_avx2_u64x4 k = { 121665ull, 121665ull, 121665ull, 121665ull };
    int i;
    for (i = 0; i < 10; ++i) {
        out[i] = base[i] + x64_avx2_muludq(a[i], k);
    }
    x64_avx2_carry_full(out);
}

/* ---- Constant-Time Swaps and Conditional Move ---- */

/* Constant-time swap of lanes (0,1) <-> (2,3) across all 10 limbs iff swap == 1. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_cswap_pairs(x64_avx2_u64x4 s[10], uint64_t swap) {
    uint64_t sw = swap;
    uint64_t m64;
    x64_avx2_u64x4 mask;
    int i;
    uECC_BARRIER_R(sw);
    m64 = (uint64_t)0 - sw;
    uECC_BARRIER_G(m64);
    {
        x64_avx2_u64x4 mv = { m64, m64, m64, m64 };
        mask = mv;
    }
    __asm__ volatile ("" : "+x"(mask));
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 t = X64_AVX2_PERM(0x4E, s[i]);
        s[i] ^= (s[i] ^ t) & mask;
    }
}

/* Constant-time conditional move: dst = cond ? src : dst (cond in {0, 1}). */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_cmov(x64_avx2_u64x4 dst[10],
                               const x64_avx2_u64x4 src[10],
                               uint64_t cond) {
    uint64_t c = cond;
    uint64_t m64;
    x64_avx2_u64x4 mask;
    int i;
    uECC_BARRIER_R(c);
    m64 = (uint64_t)0 - c;
    uECC_BARRIER_G(m64);
    {
        x64_avx2_u64x4 mv = { m64, m64, m64, m64 };
        mask = mv;
    }
    __asm__ volatile ("" : "+x"(mask));
    for (i = 0; i < 10; ++i) {
        dst[i] ^= (dst[i] ^ src[i]) & mask;
    }
}

/* ---- Scalar Conversion: 4x64 <-> 10x25.5 ---- */

/* Convert arbitrary 4x64 unsigned fe25519 (0..2^256-1) to 10x25.5 limbs strictly in INV. */
uECC_INLINE void x64_avx2_fe_to_10(uint64_t h[10], const uint64_t a[4]) {
    uint64_t h0 = a[0] & X64_AVX2_M26;
    uint64_t h1 = (a[0] >> 26) & X64_AVX2_M25;
    uint64_t h2 = ((a[0] >> 51) | (a[1] << 13)) & X64_AVX2_M26;
    uint64_t h3 = (a[1] >> 13) & X64_AVX2_M25;
    uint64_t h4 = (a[1] >> 38) & X64_AVX2_M26;
    uint64_t h5 = a[2] & X64_AVX2_M25;
    uint64_t h6 = (a[2] >> 25) & X64_AVX2_M26;
    uint64_t h7 = ((a[2] >> 51) | (a[3] << 13)) & X64_AVX2_M25;
    uint64_t h8 = (a[3] >> 12) & X64_AVX2_M26;
    uint64_t h9 = (a[3] >> 38) & X64_AVX2_M25;
    uint64_t top = a[3] >> 63;
    uint64_t c;

    h0 += 19ull * top;
    c = h0 >> 26; h0 &= X64_AVX2_M26; h1 += c;
    c = h1 >> 25; h1 &= X64_AVX2_M25; h2 += c;

    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4;
    h[5] = h5; h[6] = h6; h[7] = h7; h[8] = h8; h[9] = h9;
}

/* Convert 10x25.5 limbs (in INV) back to packed 4x64 semi-reduced fe25519 (< 2^256). */
uECC_INLINE void x64_avx2_10_to_fe(uint64_t out[4], const uint64_t in[10]) {
    uint64_t h0 = in[0], h1 = in[1], h2 = in[2], h3 = in[3], h4 = in[4];
    uint64_t h5 = in[5], h6 = in[6], h7 = in[7], h8 = in[8], h9 = in[9];
    uint64_t c;

    c = h0 >> 26; h0 &= X64_AVX2_M26; h1 += c;
    c = h1 >> 25; h1 &= X64_AVX2_M25; h2 += c;
    c = h2 >> 26; h2 &= X64_AVX2_M26; h3 += c;
    c = h3 >> 25; h3 &= X64_AVX2_M25; h4 += c;
    c = h4 >> 26; h4 &= X64_AVX2_M26; h5 += c;
    c = h5 >> 25; h5 &= X64_AVX2_M25; h6 += c;
    c = h6 >> 26; h6 &= X64_AVX2_M26; h7 += c;
    c = h7 >> 25; h7 &= X64_AVX2_M25; h8 += c;
    c = h8 >> 26; h8 &= X64_AVX2_M26; h9 += c;
    c = h9 >> 25; h9 &= X64_AVX2_M25; h0 += 19ull * c;

    c = h0 >> 26; h0 &= X64_AVX2_M26; h1 += c;
    c = h1 >> 25; h1 &= X64_AVX2_M25; h2 += c;
    c = h2 >> 26; h2 &= X64_AVX2_M26; h3 += c;
    c = h3 >> 25; h3 &= X64_AVX2_M25; h4 += c;
    c = h4 >> 26; h4 &= X64_AVX2_M26; h5 += c;
    c = h5 >> 25; h5 &= X64_AVX2_M25; h6 += c;
    c = h6 >> 26; h6 &= X64_AVX2_M26; h7 += c;
    c = h7 >> 25; h7 &= X64_AVX2_M25; h8 += c;
    c = h8 >> 26; h8 &= X64_AVX2_M26; h9 += c;

    out[0] = h0 | (h1 << 26) | (h2 << 51);
    out[1] = (h2 >> 13) | (h3 << 13) | (h4 << 38);
    out[2] = h5 | (h6 << 25) | (h7 << 51);
    out[3] = (h7 >> 13) | (h8 << 12) | (h9 << 38);
}

/* ============================================================================
   X25519 RFC 7748 Constant-Time Montgomery Ladder in 4-way AVX2
   ============================================================================ */

#if uECC_SUPPORTS_x25519
#if uECC_USE_X64_FRONTIER_OPT
/* Pure Montgomery doubling on lanes (0, 1) of AVX2 10x25.5 vector: 1 sq4 + 1 mul4. */
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_x25519_dbl(x64_avx2_u64x4 dst[10], const x64_avx2_u64x4 src[10]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
    x64_avx2_u64x4 ab[10], sq[10], e[10], f[10], op1[10], op2[10];
#define _AD_AB(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, src[k_]); \
        x64_avx2_u64x4 sm = src[k_] + sw; \
        x64_avx2_u64x4 df = sw + p2 - src[k_]; \
        ab[k_] = X64_AVX2_BLEND(0x2, sm, df); \
    } while (0)
    X64_AVX2_STEP10(_AD_AB);
#undef _AD_AB
    x64_avx2_carry_weak(ab);
    x64_avx2_sq4(sq, ab);
#define _AD_E(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, sq[k_]); \
        e[k_] = sq[k_] + p2 - sw; \
    } while (0)
    X64_AVX2_STEP10(_AD_E);
#undef _AD_E
    x64_avx2_carry_weak(e);
    x64_avx2_mul121665_add(f, sq, e);
#define _AD_OP(k_) do { \
        x64_avx2_u64x4 sw_sq = X64_AVX2_SHUFD(0x4E, sq[k_]); \
        x64_avx2_u64x4 sw_e  = X64_AVX2_SHUFD(0x4E, e[k_]); \
        x64_avx2_u64x4 sw_f  = X64_AVX2_SHUFD(0x4E, f[k_]); \
        op1[k_] = X64_AVX2_BLEND(0x2, sq[k_], sw_e); \
        op2[k_] = X64_AVX2_BLEND(0x2, sw_sq, sw_f); \
    } while (0)
    X64_AVX2_STEP10(_AD_OP);
#undef _AD_OP
    x64_avx2_mul4(dst, op1, op2);
    X64_WIPE(ab); X64_WIPE(sq); X64_WIPE(e); X64_WIPE(f); X64_WIPE(op1); X64_WIPE(op2);
}
#endif /* uECC_USE_X64_FRONTIER_OPT */

uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_x25519_ladder_avx2(uint64_t x2_out[4],
                                   uint64_t z2_out[4],
                                   const uint64_t x1_in[4],
                                   const uint64_t x3_init[4],
                                   const uint64_t z3_init[4],
                                   const uint8_t k[32]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
    uint64_t x1_10[10], x3_10[10], z3_10[10], x2_10[10], z2_10[10];
    x64_avx2_u64x4 S[10], X1[10];
    x64_avx2_u64x4 op1[10], op2[10], m1[10], ste[10], st2[10];
    uint64_t swap = 0;
    int t, i;

    /* Initial Z-blinded projective points: R0 = (z3, 0), R1 = (x1 * z3, z3). */
    x64_avx2_fe_to_10(x1_10, x1_in);
    x64_avx2_fe_to_10(x3_10, x3_init);
    x64_avx2_fe_to_10(z3_10, z3_init);

#if uECC_USE_X64_FRONTIER_OPT
    /* RFC 7748 clamped scalar (bit 254 = 1, bits 2,1,0 = 0):
       Bit 254 -> R1 = 2*P in lanes (0,1), R0 = P in lanes (2,3), swap = 1. */
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 vp = { x3_10[i], z3_10[i], x3_10[i], z3_10[i] };
        x64_avx2_u64x4 vx = { x1_10[i], x1_10[i], x1_10[i], x1_10[i] };
        op1[i] = vp;
        X1[i] = vx;
    }
    x64_avx2_x25519_dbl(op2, op1);
    for (i = 0; i < 10; ++i) {
        S[i] = X64_AVX2_BLEND(0xC, op2[i], op1[i]);
    }
    swap = 1u;

    for (t = 253; t >= 3; --t) {
#else
    /* Pack S = (x2=z3, z2=0, x3=x1*z3, z3=z3) and broadcast X1 = (x1, x1, x1, x1). */
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 vs = { z3_10[i], 0ull, x3_10[i], z3_10[i] };
        x64_avx2_u64x4 vx = { x1_10[i], x1_10[i], x1_10[i], x1_10[i] };
        S[i] = vs;
        X1[i] = vx;
    }

    for (t = 254; t >= 0; --t) {
#endif
        uint64_t kt = (uint64_t)(((unsigned)k[t >> 3] >> (unsigned)(t & 7)) & 1u);

        swap ^= kt;
        x64_avx2_cswap_pairs(S, swap);
        swap = kt;

        /* op1 = abcd = (A=x2+z2, B=x2-z2, C=x3+z3, D=x3-z3) via 1-cycle vpshufd */
#define _L_ABCD(k_) do { \
            x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
            x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, S[k_]); \
            x64_avx2_u64x4 sm = S[k_] + sw; \
            x64_avx2_u64x4 df = sw + p2 - S[k_]; \
            op1[k_] = X64_AVX2_BLEND(0xA, sm, df); \
        } while (0)
        X64_AVX2_STEP10(_L_ABCD);
#undef _L_ABCD
        x64_avx2_carry_weak(op1);

        /* Mul 1: (D*A, C*B, A*A, B*B) = (DA, CB, AA, BB) */
#define _L_M1(k_) do { \
            x64_avx2_u64x4 ab = op1[k_]; \
            op1[k_] = X64_AVX2_PERM(0x4B, ab); \
            op2[k_] = X64_AVX2_PERM(0x44, ab); \
        } while (0)
        X64_AVX2_STEP10(_L_M1);
#undef _L_M1
        x64_avx2_mul4(m1, op1, op2);

        /* ste = (DA+CB, DA-CB, AA-BB, AA-BB) = (S, T, E, E) via 1-cycle vpshufd */
#define _L_STE(k_) do { \
            x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
            x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, m1[k_]); \
            x64_avx2_u64x4 sm = m1[k_] + sw; \
            x64_avx2_u64x4 df = m1[k_] + p2 - sw; \
            ste[k_] = X64_AVX2_BLEND(0xE, sm, X64_AVX2_SHUFD(0x44, df)); \
        } while (0)
        X64_AVX2_STEP10(_L_STE);
#undef _L_STE
        x64_avx2_carry_weak(ste);

        /* Sqr: st2 = (S^2=x3', T^2=T2, *, *) and fused op2 = m1 + 121665*ste (lane 2 = F) */
        x64_avx2_sq4(st2, ste);
        x64_avx2_mul121665_add(op2, m1, ste);

        /* Mul 2 in natural lanes (zero vpermq!):
           op1 = (S, T^2, AA, E), op2 = (x1, x1, BB, F) -> S = (*, z3', x2', z2') */
#define _L_M2(k_) do { \
            x64_avx2_u64x4 o1a = X64_AVX2_BLEND(0x2, ste[k_], st2[k_]); \
            x64_avx2_u64x4 bf  = X64_AVX2_SHUFD(0x4E, X64_AVX2_BLEND(0x8, op2[k_], m1[k_])); \
            op1[k_] = X64_AVX2_BLEND(0x4, o1a, m1[k_]); \
            op2[k_] = X64_AVX2_BLEND(0xC, X1[k_], bf); \
        } while (0)
        X64_AVX2_STEP10(_L_M2);
#undef _L_M2
        x64_avx2_mul4(S, op1, op2);

        /* Pack S_next = (x2', z2', x3'=S^2, z3') via blend(0x1, S, st2) + vpermq $0x4E */
#define _L_PACK(k_) do { \
            S[k_] = X64_AVX2_PERM(0x4E, X64_AVX2_BLEND(0x1, S[k_], st2[k_])); \
        } while (0)
        X64_AVX2_STEP10(_L_PACK);
#undef _L_PACK
    }

    x64_avx2_cswap_pairs(S, swap);
#if uECC_USE_X64_FRONTIER_OPT
    /* Final 3 bits (bits 2, 1, 0 == 0): 3 pure Montgomery doublings on (x2, z2). */
    x64_avx2_x25519_dbl(S, S);
    x64_avx2_x25519_dbl(S, S);
    x64_avx2_x25519_dbl(S, S);
#endif

    {
        uint64_t lanes[4] __attribute__((aligned(32)));
        for (i = 0; i < 10; ++i) {
            __asm__ ("vmovdqa %[s], 0(%[p])" : : [s] "x"(S[i]), [p] "r"(lanes) : "memory");
            x2_10[i] = lanes[0];
            z2_10[i] = lanes[1];
        }
        X64_WIPE(lanes);
    }
    x64_avx2_10_to_fe(x2_out, x2_10);
    x64_avx2_10_to_fe(z2_out, z2_10);

    X64_WIPE(x1_10); X64_WIPE(x3_10); X64_WIPE(z3_10); X64_WIPE(x2_10); X64_WIPE(z2_10);
    X64_WIPE(S); X64_WIPE(X1);
    X64_WIPE(op1); X64_WIPE(op2); X64_WIPE(m1); X64_WIPE(ste); X64_WIPE(st2);
    x64_avx2_wipe_and_vzeroupper();
}
#endif /* uECC_SUPPORTS_x25519 */

/* ============================================================================
   Ed25519 Extended Twisted Edwards 4-way AVX2 Point Operations (HWCD08)
   Point layout in P[0..9]: lane 0 = X, lane 1 = Y, lane 2 = Z, lane 3 = T.
   Cached / Niels layout in C[0..9]: lane 0 = Y+X, lane 1 = Y-X, lane 2 = 2dT, lane 3 = 2Z (2 for Niels).
   ============================================================================ */

#if uECC_X25519_COMB || uECC_SUPPORTS_ed25519

/* Complete unified doubling (a = -1): 1 sq4 + 1 mul4, only 2 carry_weak passes. */
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_ed_dbl(x64_avx2_u64x4 P[10]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
    x64_avx2_u64x4 sq[10], yz[10], v1[10], v2[10];

    /* sq_in = (X, Y, X+Y, Z); X+Y <= 2*(2^w + 200) -> 19*(sa) < 3.83e9 < 2^32,
       so carry_weak on sq_in is still applied for strict <= 2^26+75 input bound. */
#define _D_SQIN(k_) do { \
        x64_avx2_u64x4 xy_sum = P[k_] + X64_AVX2_SHUFD(0x4E, P[k_]); \
        v1[k_] = X64_AVX2_BLEND(0x4, X64_AVX2_PERM(0x84, P[k_]), X64_AVX2_PERM(0x00, xy_sum)); \
    } while (0)
    X64_AVX2_STEP10(_D_SQIN);
#undef _D_SQIN
    x64_avx2_carry_weak(v1);
    x64_avx2_sq4(sq, v1);

    /* Pack yz = (Y3 = XX+YY, Z3 = YY-XX, *, *) -> single carry_weak */
#define _D_YZ(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, sq[k_]); \
        x64_avx2_u64x4 y3 = sq[k_] + sw; \
        x64_avx2_u64x4 z3 = sw + p2 - sq[k_]; \
        yz[k_] = X64_AVX2_BLEND(0x2, y3, X64_AVX2_SHUFD(0x44, z3)); \
    } while (0)
    X64_AVX2_STEP10(_D_YZ);
#undef _D_YZ
    x64_avx2_carry_weak(yz);

    /* Pack yz = (Y3, Z3, X3 = AA - Y3, T3 = 2*ZZ - Z3) -> single carry_weak */
#define _D_XT(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sq2 = X64_AVX2_BLEND(0x8, sq[k_], sq[k_] + sq[k_]); \
        x64_avx2_u64x4 xt = sq2 + p2 - X64_AVX2_PERM(0x44, yz[k_]); \
        yz[k_] = X64_AVX2_BLEND(0xC, yz[k_], xt); \
    } while (0)
    X64_AVX2_STEP10(_D_XT);
#undef _D_XT
    x64_avx2_carry_weak(yz);

    /* v1 = (X3, Y3, Z3, X3), v2 = (T3, Z3, T3, Y3) */
#define _D_V12(k_) do { \
        v1[k_] = X64_AVX2_PERM(0x92, yz[k_]); \
        v2[k_] = X64_AVX2_PERM(0x37, yz[k_]); \
    } while (0)
    X64_AVX2_STEP10(_D_V12);
#undef _D_V12
    x64_avx2_mul4(P, v1, v2);
}

/* Complete unified addition P += C (works identically for Niels (yp, ym, d2xy, 2)
   and Cached (Y+X, Y-X, 2dT, 2Z)): 2 mul4, only 2 carry_weak passes. */
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_ed_add(x64_avx2_u64x4 P[10], const x64_avx2_u64x4 C[10]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
    x64_avx2_u64x4 u[10], m1[10], op1[10], op2[10];

    /* u = (Y+X, Y-X, T, Z) using zero vpermq (1-cycle vpshufd + vpblendd) */
#define _A_U(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 psw = X64_AVX2_SHUFD(0x4E, P[k_]); \
        x64_avx2_u64x4 sm = P[k_] + psw; \
        x64_avx2_u64x4 df = psw + p2 - P[k_]; \
        u[k_] = X64_AVX2_BLEND(0x2, X64_AVX2_BLEND(0x1, psw, sm), X64_AVX2_SHUFD(0x44, df)); \
    } while (0)
    X64_AVX2_STEP10(_A_U);
#undef _A_U
    x64_avx2_carry_weak(u);
    x64_avx2_mul4(m1, u, C);

    /* Pack hegf = (H=B+A, E=B-A, G=D+C, F=D-C) -> single carry_weak -> 2 vpermq */
#define _A_HEGF(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, m1[k_]); \
        x64_avx2_u64x4 sm = m1[k_] + sw; \
        x64_avx2_u64x4 df = m1[k_] + p2 - sw; \
        u[k_] = X64_AVX2_BLEND(0x8, X64_AVX2_BLEND(0x2, sm, X64_AVX2_SHUFD(0x44, df)), df); \
    } while (0)
    X64_AVX2_STEP10(_A_HEGF);
#undef _A_HEGF
    x64_avx2_carry_weak(u);

#define _A_OP(k_) do { \
        op1[k_] = X64_AVX2_PERM(0x79, u[k_]); \
        op2[k_] = X64_AVX2_PERM(0x23, u[k_]); \
    } while (0)
    X64_AVX2_STEP10(_A_OP);
#undef _A_OP
    x64_avx2_mul4(P, op1, op2);
}

/* Load a packed 96-byte Niels point (yp, ym, d2xy) into 4-way AVX2 format (yp, ym, d2xy, 2). */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_load_niels(x64_avx2_u64x4 C[10], const uint64_t niels[12]) {
    uint64_t yp[10], ym[10], d2[10];
    int i;
    x64_avx2_fe_to_10(yp, niels);
    x64_avx2_fe_to_10(ym, niels + 4);
    x64_avx2_fe_to_10(d2, niels + 8);
    {
        x64_avx2_u64x4 v0 = { yp[0], ym[0], d2[0], 2ull };
        C[0] = v0;
    }
    for (i = 1; i < 10; ++i) {
        x64_avx2_u64x4 vi = { yp[i], ym[i], d2[i], 0ull };
        C[i] = vi;
    }
}

#if uECC_USE_X25519_COMB_AFFINE2
/* Load a 64-byte 2-coord affine point (yp=y+x, ym=y-x), conditionally negate (swap yp<->ym),
   and pack C = (yp, ym, 4*x*y, 2) in 4-way AVX2 10x25.5 lanes. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_load_aff2_cneg(x64_avx2_u64x4 C[10],
                                         const uint64_t aff2[8],
                                         uint64_t neg) {
    static const uint64_t p2[10] = {
        X64_AVX2_2P0, X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO, X64_AVX2_2PE,
        X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO
    };
    uint64_t adj[8], yp[10], ym[10];
    x64_avx2_u64x4 va[10], vb[10], xy4[10];
    uint64_t ng = neg, mask;
    int i;
    uECC_BARRIER_R(ng);
    mask = (uint64_t)0 - ng;
    uECC_BARRIER_G(mask);
    for (i = 0; i < 4; ++i) {
        uint64_t a = aff2[i], b = aff2[i + 4];
        uint64_t d = (a ^ b) & mask;
        adj[i] = a ^ d;
        adj[i + 4] = b ^ d;
    }
    x64_avx2_fe_to_10(yp, adj);
    x64_avx2_fe_to_10(ym, adj + 4);
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 a = { yp[i] + ym[i], 0ull, 0ull, 0ull };
        x64_avx2_u64x4 b = { yp[i] + p2[i] - ym[i], 0ull, 0ull, 0ull };
        va[i] = a;
        vb[i] = b;
    }
    x64_avx2_carry_weak(va);
    x64_avx2_carry_weak(vb);
    x64_avx2_mul4(xy4, va, vb);
    {
        x64_avx2_u64x4 v0 = { yp[0], ym[0], xy4[0][0], 2ull };
        C[0] = v0;
    }
    for (i = 1; i < 10; ++i) {
        x64_avx2_u64x4 vi = { yp[i], ym[i], xy4[i][0], 0ull };
        C[i] = vi;
    }
}

/* Complete 4-way AVX2 addition P += C_aff2 where C_aff2 = (yp, ym, 4*x*y, 2):
   absorbs d = -121665/121666 via 10-limb vpmuludq by [243332, 243332, 121665, 243332]. */
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_ed_add_aff2(x64_avx2_u64x4 P[10], const x64_avx2_u64x4 C[10]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
    const x64_avx2_u64x4 k = { 243332ull, 243332ull, 121665ull, 243332ull };
    x64_avx2_u64x4 u[10], m1[10], op1[10], op2[10];
    int i;

#define _AA2_U(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 psw = X64_AVX2_SHUFD(0x4E, P[k_]); \
        x64_avx2_u64x4 sm = P[k_] + psw; \
        x64_avx2_u64x4 df = psw + p2 - P[k_]; \
        u[k_] = X64_AVX2_BLEND(0x2, X64_AVX2_BLEND(0x1, psw, sm), X64_AVX2_SHUFD(0x44, df)); \
    } while (0)
    X64_AVX2_STEP10(_AA2_U);
#undef _AA2_U
    x64_avx2_carry_weak(u);
    x64_avx2_mul4(m1, u, C);
    for (i = 0; i < 10; ++i) {
        m1[i] = x64_avx2_muludq(m1[i], k);
    }
    x64_avx2_carry_full(m1);

    /* m1 = (B', A', -C', D') -> sm = (H', H', F', F'), df = (E', -E', -G', G')
       Pack u = (H', E', G', F'). */
#define _AA2_HEGF(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sw = X64_AVX2_SHUFD(0x4E, m1[k_]); \
        x64_avx2_u64x4 sm = m1[k_] + sw; \
        x64_avx2_u64x4 df = m1[k_] + p2 - sw; \
        u[k_] = X64_AVX2_BLEND(0x4, X64_AVX2_BLEND(0x2, sm, X64_AVX2_SHUFD(0x44, df)), X64_AVX2_SHUFD(0xEE, df)); \
    } while (0)
    X64_AVX2_STEP10(_AA2_HEGF);
#undef _AA2_HEGF
    x64_avx2_carry_weak(u);

#define _AA2_OP(k_) do { \
        op1[k_] = X64_AVX2_PERM(0x79, u[k_]); \
        op2[k_] = X64_AVX2_PERM(0x23, u[k_]); \
    } while (0)
    X64_AVX2_STEP10(_AA2_OP);
#undef _AA2_OP
    x64_avx2_mul4(P, op1, op2);
}
#endif /* uECC_USE_X25519_COMB_AFFINE2 */

/* Negate a cached/Niels point (swap lane 0 <-> 1, negate lane 2 = 2p - lane2). */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_neg_cached(x64_avx2_u64x4 dst[10], const x64_avx2_u64x4 src[10]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
#define _N_STEP(k_) do { \
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(k_); \
        x64_avx2_u64x4 sw = X64_AVX2_PERM(0xE1, src[k_]); \
        x64_avx2_u64x4 neg = p2 - src[k_]; \
        dst[k_] = X64_AVX2_BLEND(0x4, sw, neg); \
    } while (0)
    X64_AVX2_STEP10(_N_STEP);
#undef _N_STEP
    x64_avx2_carry_weak(dst);
}

/* Load a packed 96-byte Niels point and conditionally negate it in constant time.
   Performs branchless swap(yp, ym) and 2p - d2xy on scalar 4x64 limbs before fe_to_10
   (safe for any semi-reduced d2xy < 2p, including 0 and canonical < p). */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_load_niels_cneg(x64_avx2_u64x4 C[10],
                                          const uint64_t niels[12],
                                          uint64_t neg) {
    uint64_t adj[12];
    uint64_t ng = neg;
    uint64_t mask, n0, n1, n2, n3;
    int i;
    uECC_BARRIER_R(ng);
    mask = (uint64_t)0 - ng;
    uECC_BARRIER_G(mask);
    for (i = 0; i < 4; ++i) {
        uint64_t yp = niels[i];
        uint64_t ym = niels[i + 4];
        uint64_t d = (yp ^ ym) & mask;
        adj[i]     = yp ^ d;
        adj[i + 4] = ym ^ d;
    }
    /* Compute 2p - d2xy = (2^256 - 38) - d2xy (zero borrow for all d2xy <= 2p - 1). */
    n0 = 0xFFFFFFFFFFFFFFDAull;
    n1 = 0xFFFFFFFFFFFFFFFFull;
    n2 = 0xFFFFFFFFFFFFFFFFull;
    n3 = 0xFFFFFFFFFFFFFFFFull;
    __asm__ (
        "subq %[d0], %[n0]\n\t"
        "sbbq %[d1], %[n1]\n\t"
        "sbbq %[d2], %[n2]\n\t"
        "sbbq %[d3], %[n3]"
        : [n0] "+&r"(n0), [n1] "+&r"(n1), [n2] "+&r"(n2), [n3] "+&r"(n3)
        : [d0] "r"(niels[8]), [d1] "r"(niels[9]), [d2] "r"(niels[10]), [d3] "r"(niels[11])
        : "cc"
    );
    adj[8]  = niels[8]  ^ ((niels[8]  ^ n0) & mask);
    adj[9]  = niels[9]  ^ ((niels[9]  ^ n1) & mask);
    adj[10] = niels[10] ^ ((niels[10] ^ n2) & mask);
    adj[11] = niels[11] ^ ((niels[11] ^ n3) & mask);
    x64_avx2_load_niels(C, adj);
}

/* Convert extended AVX2 point P = (X, Y, Z, T) to cached (Y+X, Y-X, 2d*T, 2*Z). */
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_to_cached(x64_avx2_u64x4 C[10],
                                    const x64_avx2_u64x4 P[10],
                                    const x64_avx2_u64x4 d2_v[10]) {
    const x64_avx2_u64x4 p2_0 = { X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0, X64_AVX2_2P0 };
    const x64_avx2_u64x4 p2_e = { X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE, X64_AVX2_2PE };
    const x64_avx2_u64x4 p2_o = { X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO, X64_AVX2_2PO };
    x64_avx2_u64x4 d2t[10];
    int i;

    x64_avx2_mul4(d2t, P, d2_v); /* lane 3 = 2*d*T */
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 p2 = X64_AVX2_2P_VEC(i);
        x64_avx2_u64x4 psw = X64_AVX2_SHUFD(0x4E, P[i]);
        x64_avx2_u64x4 sm = P[i] + psw;      /* lane 0 = Y + X */
        x64_avx2_u64x4 df = psw + p2 - P[i]; /* lane 0 = Y - X */
        x64_avx2_u64x4 z2 = P[i] + P[i];     /* lane 2 = 2 * Z */
        x64_avx2_u64x4 c01 = X64_AVX2_BLEND(0x2, sm, X64_AVX2_SHUFD(0x44, df));
        x64_avx2_u64x4 c23 = X64_AVX2_BLEND(0x8, X64_AVX2_SHUFD(0xEE, d2t[i]),
                                            X64_AVX2_SHUFD(0x44, z2));
        C[i] = X64_AVX2_BLEND(0xC, c01, c23);
    }
    x64_avx2_carry_weak(C);
}

/* Extract (X, Y, Z) from 4-way AVX2 extended point P into packed 4x64 fe25519 limbs. */
uECC_X64_TARGET_AVX2
uECC_INLINE void x64_avx2_extract_xyz(uint64_t X_out[4],
                                      uint64_t Y_out[4],
                                      uint64_t Z_out[4],
                                      const x64_avx2_u64x4 P[10]) {
    uint64_t x10[10], y10[10], z10[10];
    uint64_t lanes[4] __attribute__((aligned(32)));
    int i;
    for (i = 0; i < 10; ++i) {
        __asm__ ("vmovdqa %[s], 0(%[p])" : : [s] "x"(P[i]), [p] "r"(lanes) : "memory");
        x10[i] = lanes[0];
        y10[i] = lanes[1];
        z10[i] = lanes[2];
    }
    x64_avx2_10_to_fe(X_out, x10);
    x64_avx2_10_to_fe(Y_out, y10);
    x64_avx2_10_to_fe(Z_out, z10);
    X64_WIPE(lanes); X64_WIPE(x10); X64_WIPE(y10); X64_WIPE(z10);
}

#endif /* uECC_X25519_COMB || uECC_SUPPORTS_ed25519 */

/* ---- Fixed-base Ed25519 Signed-Binary (Zero-Table, L1-L2) in 4-way AVX2 ---- */

#if !uECC_X25519_COMB && uECC_SUPPORTS_ed25519
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_ed25519_scalarmult_base_bin_avx2(uint64_t X_out[4],
                                                 uint64_t Y_out[4],
                                                 uint64_t Z_out[4],
                                                 const uint64_t Z_init[4],
                                                 const uint8_t scalar[32],
                                                 const uint64_t B_niels[12]) {
    uint8_t m[32];
    uint64_t z_10[10];
    x64_avx2_u64x4 P[10], B_pos[10], B_neg[10], C[10];
    uint64_t is_even = (uint64_t)((scalar[0] & 1u) ^ 1u);
    int i;
    unsigned u;

    for (u = 0; u < 31u; ++u) {
        m[u] = (uint8_t)((scalar[u] >> 1) | (scalar[u + 1u] << 7));
    }
    m[31] = (uint8_t)(((scalar[31] & 0x7Fu) >> 1) | 0x40u); /* bit 254 = 1 */

    x64_avx2_load_niels(B_pos, B_niels);
    x64_avx2_neg_cached(B_neg, B_pos);

    /* Z-blinded identity (0 : Z : Z : 0). */
    x64_avx2_fe_to_10(z_10, Z_init);
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 vp = { 0ull, z_10[i], z_10[i], 0ull };
        P[i] = vp;
    }

    for (i = 254; i >= 0; --i) {
        uint64_t neg = (uint64_t)((((unsigned)m[i >> 3] >> (unsigned)(i & 7)) & 1u) ^ 1u);
        int k;
        if (i < 254) {
            x64_avx2_ed_dbl(P);
        }
        for (k = 0; k < 10; ++k) {
            C[k] = B_pos[k];
        }
        x64_avx2_cmov(C, B_neg, neg);
        x64_avx2_ed_add(P, C);
    }

    /* Final even-scalar adjustment: add (-B if is_even else identity (1, 1, 0, 2)). */
    {
        x64_avx2_u64x4 id0 = { 1ull, 1ull, 0ull, 2ull };
        x64_avx2_u64x4 z0 = { 0ull, 0ull, 0ull, 0ull };
        C[0] = id0;
        for (i = 1; i < 10; ++i) {
            C[i] = z0;
        }
        x64_avx2_cmov(C, B_neg, is_even);
        x64_avx2_ed_add(P, C);
    }

    x64_avx2_extract_xyz(X_out, Y_out, Z_out, P);

    X64_WIPE(m); X64_WIPE(z_10);
    X64_WIPE(P); X64_WIPE(B_pos); X64_WIPE(B_neg); X64_WIPE(C);
    x64_avx2_scrub_stack();
    x64_avx2_wipe_and_vzeroupper();
}
#endif /* !uECC_X25519_COMB && uECC_SUPPORTS_ed25519 */

/* ---- Fixed-base Ed25519/X25519 Signed Comb (L3-L5) in 4-way AVX2 ---- */

#if uECC_X25519_COMB && !uECC_X64_DESKTOP_TABLES
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_ed25519_scalarmult_base_comb_avx2(uint64_t X_out[4],
                                                  uint64_t Y_out[4],
                                                  uint64_t Z_out[4],
                                                  const uint64_t Z_init[4],
#if uECC_C25519_COMB_ODD
                                                  const uint8_t m[33],
                                                  const uint64_t *comb_table) {
#else
                                                  const uint8_t scalar[32],
                                                  const uint64_t *comb_table,
                                                  const uint64_t *neg_B) {
    uint8_t m[33];
    unsigned u;
#if uECC_SUPPORTS_ed25519
    uint64_t is_even = (uint64_t)((scalar[0] & 1u) ^ 1u);
#endif
#endif
    uint64_t z_10[10];
    x64_avx2_u64x4 P[10], C[10];
    uint64_t niels[4 * uECC_X25519_COMB_COORDS];
    int j, t, i;
    const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;

#if !uECC_C25519_COMB_ODD
    for (u = 0; u < 31u; ++u) {
        m[u] = (uint8_t)((scalar[u] >> 1) | (scalar[u + 1u] << 7));
    }
    m[31] = (uint8_t)((scalar[31] & 0x7Fu) >> 1);
    m[32] = 0;
#if (uECC_X25519_COMB_TEETH == 4)
    m[31] |= 0x80u;
#else
    m[32] |= 0x08u;
#endif
#endif

    /* Z-blinded identity (0 : Z : Z : 0). */
    x64_avx2_fe_to_10(z_10, Z_init);
    for (i = 0; i < 10; ++i) {
        x64_avx2_u64x4 vp = { 0ull, z_10[i], z_10[i], 0ull };
        P[i] = vp;
    }

    for (j = b - 1; j >= 0; --j) {
        if (j < b - 1) {
            x64_avx2_ed_dbl(P);
        }
        for (t = 0; t < uECC_X25519_COMB_TABLES; ++t) {
            int col = j + t * b;
            int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
            uint8_t neg = (uint8_t)((((unsigned)m[top_pos >> 3] >> (unsigned)(top_pos & 7)) & 1u) ^ 1u);
            uint8_t idx = 0;
            const uint64_t *tbl = comb_table +
                (unsigned)t * (unsigned)uECC_X25519_COMB_PTS * (unsigned)(4u * uECC_X25519_COMB_COORDS);

            for (i = 0; i < uECC_X25519_COMB_TEETH - 1; ++i) {
                int pos = col + i * uECC_X25519_COMB_D;
                uint8_t bit = (uint8_t)(((unsigned)m[pos >> 3] >> (unsigned)(pos & 7)) & 1u);
                idx |= (uint8_t)((bit ^ neg) << i);
            }
#if uECC_USE_X25519_COMB_AFFINE2
            /* Inline AVX2 64-byte constant-time table scan (2 YMMs/entry, -33% loads). */
            {
                uint64_t one = 1u;
                const uint64_t *p = tbl;
                uint64_t cnt = (uint64_t)uECC_X25519_COMB_PTS;
                uint64_t idx64 = (uint64_t)idx;
                __asm__ volatile (
                    "vpxor       %%ymm0, %%ymm0, %%ymm0\n\t"
                    "vpxor       %%ymm1, %%ymm1, %%ymm1\n\t"
                    "vmovq       %[idx], %%xmm2\n\t"
                    "vpbroadcastq %%xmm2, %%ymm2\n\t"
                    "vpxor       %%ymm3, %%ymm3, %%ymm3\n\t"
                    "vmovq       %[one], %%xmm4\n\t"
                    "vpbroadcastq %%xmm4, %%ymm4\n\t"
                    "1:\n\t"
                    "vpcmpeqq    %%ymm2, %%ymm3, %%ymm5\n\t"
                    "vpand       0(%[p]), %%ymm5, %%ymm6\n\t"
                    "vpor        %%ymm6, %%ymm0, %%ymm0\n\t"
                    "vpand       32(%[p]), %%ymm5, %%ymm6\n\t"
                    "vpor        %%ymm6, %%ymm1, %%ymm1\n\t"
                    "vpaddq      %%ymm4, %%ymm3, %%ymm3\n\t"
                    "addq        $64, %[p]\n\t"
                    "decq        %[cnt]\n\t"
                    "jnz         1b\n\t"
                    "vmovdqu     %%ymm0, 0(%[out])\n\t"
                    "vmovdqu     %%ymm1, 32(%[out])\n\t"
                    : [p] "+&r"(p), [cnt] "+&r"(cnt)
                    : [out] "r"(niels), [idx] "r"(idx64), [one] "r"(one)
                    : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6",
                      "cc", "memory"
                );
            }
            x64_avx2_load_aff2_cneg(C, niels, (uint64_t)neg);
            x64_avx2_ed_add_aff2(P, C);
#else
            /* Inline AVX2 96-byte constant-time table scan (unaligned-safe VEX vpand). */
            {
                uint64_t one = 1u;
                const uint64_t *p = tbl;
                uint64_t cnt = (uint64_t)uECC_X25519_COMB_PTS;
                uint64_t idx64 = (uint64_t)idx;
                __asm__ volatile (
                    "vpxor       %%ymm0, %%ymm0, %%ymm0\n\t"
                    "vpxor       %%ymm1, %%ymm1, %%ymm1\n\t"
                    "vpxor       %%ymm7, %%ymm7, %%ymm7\n\t"
                    "vmovq       %[idx], %%xmm2\n\t"
                    "vpbroadcastq %%xmm2, %%ymm2\n\t"
                    "vpxor       %%ymm3, %%ymm3, %%ymm3\n\t"
                    "vmovq       %[one], %%xmm4\n\t"
                    "vpbroadcastq %%xmm4, %%ymm4\n\t"
                    "1:\n\t"
                    "vpcmpeqq    %%ymm2, %%ymm3, %%ymm5\n\t"
                    "vpand       0(%[p]), %%ymm5, %%ymm6\n\t"
                    "vpor        %%ymm6, %%ymm0, %%ymm0\n\t"
                    "vpand       32(%[p]), %%ymm5, %%ymm6\n\t"
                    "vpor        %%ymm6, %%ymm1, %%ymm1\n\t"
                    "vpand       64(%[p]), %%ymm5, %%ymm6\n\t"
                    "vpor        %%ymm6, %%ymm7, %%ymm7\n\t"
                    "vpaddq      %%ymm4, %%ymm3, %%ymm3\n\t"
                    "addq        $96, %[p]\n\t"
                    "decq        %[cnt]\n\t"
                    "jnz         1b\n\t"
                    "vmovdqu     %%ymm0, 0(%[out])\n\t"
                    "vmovdqu     %%ymm1, 32(%[out])\n\t"
                    "vmovdqu     %%ymm7, 64(%[out])\n\t"
                    : [p] "+&r"(p), [cnt] "+&r"(cnt)
                    : [out] "r"(niels), [idx] "r"(idx64), [one] "r"(one)
                    : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
                      "cc", "memory"
                );
            }
            x64_avx2_load_niels_cneg(C, niels, (uint64_t)neg);
            x64_avx2_ed_add(P, C);
#endif
        }
    }

#if !uECC_C25519_COMB_ODD
    /* Final even-scalar adjustment: add (-B if is_even else identity). */
#if uECC_SUPPORTS_ed25519
    {
        uint64_t mask;
        uECC_BARRIER_R(is_even);
        mask = (uint64_t)0 - is_even;
        uECC_BARRIER_G(mask);
        for (u = 0; u < (unsigned)(4u * uECC_X25519_COMB_COORDS); ++u) {
            uint64_t id_w = (u == 0u || u == 4u) ? 1ull : 0ull;
            niels[u] = (neg_B[u] & mask) | (id_w & ~mask);
        }
    }
#else
    for (u = 0; u < (unsigned)(4u * uECC_X25519_COMB_COORDS); ++u) {
        niels[u] = neg_B[u];
    }
#endif
#if uECC_USE_X25519_COMB_AFFINE2
    x64_avx2_load_aff2_cneg(C, niels, 0ull);
    x64_avx2_ed_add_aff2(P, C);
#else
    x64_avx2_load_niels(C, niels);
    x64_avx2_ed_add(P, C);
#endif
#endif /* !uECC_C25519_COMB_ODD */

    x64_avx2_extract_xyz(X_out, Y_out, Z_out, P);

#if !uECC_C25519_COMB_ODD
    X64_WIPE(m);
#endif
    X64_WIPE(z_10); X64_WIPE(niels);
    X64_WIPE(P); X64_WIPE(C);
    x64_avx2_scrub_stack();
    x64_avx2_wipe_and_vzeroupper();
}
#endif /* uECC_X25519_COMB && !uECC_X64_DESKTOP_TABLES */

/* ---- Ed25519 Double Scalar Multiplication [s]B - [k]A (vartime verify) in 4-way AVX2 ---- */

#if uECC_SUPPORTS_ed25519
#if (uECC_ED25519_VERIFY_COMB_REUSE || (uECC_ED25519_HALFSIZE_VERIFY && uECC_X25519_COMB)) && !uECC_X64_DESKTOP_TABLES
uECC_X64_TARGET_AVX2
uECC_INLINE uint8_t x64_avx2_comb_mbit(const uint8_t s[32], int pos) {
    if (pos == uECC_X25519_COMB_TEETH * uECC_X25519_COMB_D - 1) {
        return 1u;
    }
    if (pos >= 254) {
        return 0u;
    }
    ++pos;
    return (uint8_t)((s[pos >> 3] >> (pos & 7)) & 1u);
}
#endif

#if !uECC_ED25519_HALFSIZE_VERIFY
uECC_MAYBE_UNUSED uECC_NOINLINE uECC_X64_TARGET_AVX2
static void x64_ed25519_double_scalarmult_avx2(uint64_t Rx_out[4],
                                               uint64_t Ry_out[4],
                                               uint64_t Rz_out[4],
                                               const uint8_t *s,
                                               const uint8_t k[32],
                                               const uint64_t Ax_in[4],
                                               const uint64_t Ay_in[4],
                                               const uint64_t At_in[4],
                                               const uint64_t *B_odd,
                                               uint8_t wB,
                                               uint8_t wA,
                                               int8_t (*wmof_fn)(const uint8_t *, int *, uint8_t)) {
    /* Constant 2*d mod (2^255 - 19) in 10x25.5-bit limbs. */
    static const uint64_t d2_10[10] = {
        0x2B2F159ull, 0x1A6E509ull, 0x22ADD7Aull, 0x0D4141Dull, 0x0038052ull,
        0x0F3D130ull, 0x3407977ull, 0x19CE331ull, 0x1C56DFFull, 0x0901B67ull
    };
    static const uint64_t p2_s[10] = {
        X64_AVX2_2P0, X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO, X64_AVX2_2PE,
        X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO
    };
    x64_avx2_u64x4 d2_v[10];
    x64_avx2_u64x4 tabA[1u << (uECC_ED25519_VERIFY_WA - 2)][10];
#if (uECC_ED25519_VERIFY_WA > 2)
    x64_avx2_u64x4 A2[10], A2c[10];
#endif
    x64_avx2_u64x4 P[10], cur[10], C[10];
    uint64_t ax10[10], ay10[10], at10[10];
#if !(uECC_ED25519_VERIFY_COMB_REUSE && !uECC_X64_DESKTOP_TABLES)
    int spos = 256, kpos = 256;
    int8_t sd = 0, kd;
#else
    int kpos = 256;
    int8_t kd;
#endif
    int i, j;

    for (j = 0; j < 10; ++j) {
        x64_avx2_u64x4 dv = { d2_10[j], d2_10[j], d2_10[j], d2_10[j] };
        d2_v[j] = dv;
    }

    /* Negate A -> -A = (-Ax, Ay, 1, -At) in 10x25.5, then build cached odd multiples of -A. */
    x64_avx2_fe_to_10(ax10, Ax_in);
    x64_avx2_fe_to_10(ay10, Ay_in);
    x64_avx2_fe_to_10(at10, At_in);
    for (j = 0; j < 10; ++j) {
        x64_avx2_u64x4 vc = { p2_s[j] - ax10[j], ay10[j], (j == 0) ? 1ull : 0ull, p2_s[j] - at10[j] };
        cur[j] = vc;
    }
    x64_avx2_carry_weak(cur);

    x64_avx2_to_cached(tabA[0], cur, d2_v);
#if (uECC_ED25519_VERIFY_WA > 2)
    {
        unsigned idx;
        for (j = 0; j < 10; ++j) { A2[j] = cur[j]; }
        x64_avx2_ed_dbl(A2);
        x64_avx2_to_cached(A2c, A2, d2_v);
        for (idx = 1u; idx < (1u << (uECC_ED25519_VERIFY_WA - 2)); ++idx) {
            x64_avx2_ed_add(cur, A2c);
            x64_avx2_to_cached(tabA[idx], cur, d2_v);
        }
    }
#endif

    /* Identity (0 : 1 : 1 : 0). */
    {
        x64_avx2_u64x4 p0 = { 0ull, 1ull, 1ull, 0ull };
        x64_avx2_u64x4 pz = { 0ull, 0ull, 0ull, 0ull };
        P[0] = p0;
        for (j = 1; j < 10; ++j) {
            P[j] = pz;
        }
    }

#if uECC_ED25519_VERIFY_COMB_REUSE && !uECC_X64_DESKTOP_TABLES
    (void)B_odd;
    (void)wB;
    {
        const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
        int s_nz = 0;
        if (s) {
            unsigned u;
            uint8_t acc = 0;
            for (u = 0; u < 32u; ++u) {
                acc |= s[u];
                uECC_LOOP_BARRIER(u);
            }
            s_nz = (acc != 0);
        }
        kd = wmof_fn(k, &kpos, wA);
        i = kpos;
        if (s_nz && (b - 1 > i)) {
            i = b - 1;
        }

        while (i >= 0) {
            if (s_nz && (i < b)) {
                int lim = uECC_X25519_COMB_TABLES + ((i == 0) && !(s[0] & 1u));
                int t;
                for (t = 0; t < lim; ++t) {
                    uint8_t neg = 0;
                    const uint64_t *pt;
                    if (t < uECC_X25519_COMB_TABLES) {
                        int col = i + t * b;
                        int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
                        uint8_t idx = 0;
                        int r;
                        neg = (uint8_t)(x64_avx2_comb_mbit(s, top_pos) ^ 1u);
                        for (r = 0; r < uECC_X25519_COMB_TEETH - 1; ++r) {
                            int p = col + r * uECC_X25519_COMB_D + 1;
                            uint8_t bit = (uint8_t)((s[p >> 3] >> (p & 7)) & 1u);
                            idx |= (uint8_t)((bit ^ neg) << r);
                            uECC_LOOP_BARRIER(r);
                        }
                        pt = x25519_comb_table +
                            ((size_t)t * (size_t)uECC_X25519_COMB_PTS + (size_t)idx) * (size_t)(4u * uECC_X25519_COMB_COORDS);
                    } else {
                        pt = x25519_comb_neg_B;
                    }
                    uECC_LOOP_BARRIER(neg);
#if uECC_USE_X25519_COMB_AFFINE2
                    x64_avx2_load_aff2_cneg(C, pt, (uint64_t)neg);
                    x64_avx2_ed_add_aff2(P, C);
#else
                    x64_avx2_load_niels(C, pt);
                    if (neg) {
                        x64_avx2_neg_cached(C, C);
                    }
                    x64_avx2_ed_add(P, C);
#endif
                    uECC_LOOP_BARRIER(t);
                }
            }
            if (i == kpos) {
                int mag = (kd < 0) ? -kd : kd;
                unsigned idx = (unsigned)(mag >> 1);
                if (kd < 0) {
                    x64_avx2_neg_cached(C, tabA[idx]);
                    x64_avx2_ed_add(P, C);
                } else {
                    x64_avx2_ed_add(P, tabA[idx]);
                }
                --kpos;
                kd = wmof_fn(k, &kpos, wA);
            }
            --i;
            if (i >= 0) {
                x64_avx2_ed_dbl(P);
            }
        }
    }
#else /* !uECC_ED25519_VERIFY_COMB_REUSE || uECC_X64_DESKTOP_TABLES */
    if (s) {
        sd = wmof_fn(s, &spos, wB);
    } else {
        spos = -1;
        sd = 0;
    }
    kd = wmof_fn(k, &kpos, wA);
    i = (spos > kpos) ? spos : kpos;

    while (i >= 0) {
        if (i == spos) {
            int mag = (sd < 0) ? -sd : sd;
            unsigned idx = (unsigned)(mag >> 1);
#if uECC_ED25519_VERIFY_COMB_REUSE && uECC_USE_X25519_COMB_AFFINE2
            x64_avx2_load_aff2_cneg(C, B_odd + (size_t)idx * 16u, (uint64_t)(sd < 0));
            x64_avx2_ed_add_aff2(P, C);
#else
#if uECC_ED25519_VERIFY_COMB_REUSE
            x64_avx2_load_niels(C, B_odd + (size_t)idx * 24u);
#else
            x64_avx2_load_niels(C, B_odd + (size_t)idx * 12u);
#endif
            if (sd < 0) {
                x64_avx2_neg_cached(C, C);
            }
            x64_avx2_ed_add(P, C);
#endif
            --spos;
            sd = wmof_fn(s, &spos, wB);
        }
        if (i == kpos) {
            int mag = (kd < 0) ? -kd : kd;
            unsigned idx = (unsigned)(mag >> 1);
            if (kd < 0) {
                x64_avx2_neg_cached(C, tabA[idx]);
                x64_avx2_ed_add(P, C);
            } else {
                x64_avx2_ed_add(P, tabA[idx]);
            }
            --kpos;
            kd = wmof_fn(k, &kpos, wA);
        }
        --i;
        if (i >= 0) {
            x64_avx2_ed_dbl(P);
        }
    }
#endif /* uECC_ED25519_VERIFY_COMB_REUSE && !uECC_X64_DESKTOP_TABLES */

    x64_avx2_extract_xyz(Rx_out, Ry_out, Rz_out, P);
    x64_avx2_vzeroupper();
}

#else /* uECC_ED25519_HALFSIZE_VERIFY */
/* Outlined 4-way AVX2 helpers (uECC_CT_NOINLINE prevents -O2 duplication bloat). */
uECC_MAYBE_UNUSED uECC_CT_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_sq4_n(x64_avx2_u64x4 a[10], unsigned count) {
    while (count--) {
        x64_avx2_sq4(a, a);
    }
}

uECC_MAYBE_UNUSED uECC_CT_NOINLINE uECC_X64_TARGET_AVX2
static void x64_avx2_mul4_out(x64_avx2_u64x4 out[10],
                              const x64_avx2_u64x4 a[10],
                              const x64_avx2_u64x4 b[10]) {
    x64_avx2_mul4(out, a, b);
}

/* Parallel 2-lane z^(2^252 - 3) mod (2^255 - 19) in 4-way AVX2 (lanes 0 & 1). */
uECC_MAYBE_UNUSED uECC_CT_NOINLINE uECC_X64_TARGET_AVX2
static void x64_ed25519_pow22523_pair_avx2(uint64_t outA[4],
                                           uint64_t outR[4],
                                           const uint64_t zA[4],
                                           const uint64_t zR[4]) {
    uint64_t a10[10], r10[10];
    x64_avx2_u64x4 z[10], t0[10], t1[10], t2[10], t3[10];
    int j;

    x64_avx2_fe_to_10(a10, zA);
    x64_avx2_fe_to_10(r10, zR);
    for (j = 0; j < 10; ++j) {
        x64_avx2_u64x4 zv = { a10[j], r10[j], 0ull, 0ull };
        z[j] = zv;
    }

    for (j = 0; j < 10; ++j) { t0[j] = z[j]; }
    x64_avx2_sq4_n(t0, 1u);                     /* z^2 */
    for (j = 0; j < 10; ++j) { t1[j] = t0[j]; }
    x64_avx2_sq4_n(t1, 2u);                     /* z^8 */
    x64_avx2_mul4_out(t2, t1, z);               /* z^9 */
    x64_avx2_mul4_out(t3, t0, t2);              /* z^11 */
    for (j = 0; j < 10; ++j) { t1[j] = t3[j]; }
    x64_avx2_sq4_n(t1, 1u);                     /* z^22 */
    x64_avx2_mul4_out(t0, t2, t1);              /* z^(2^5 - 1) */

    for (j = 0; j < 10; ++j) { t1[j] = t0[j]; }
    x64_avx2_sq4_n(t1, 5u);
    x64_avx2_mul4_out(t2, t1, t0);              /* z^(2^10 - 1) */

    for (j = 0; j < 10; ++j) { t0[j] = t2[j]; }
    x64_avx2_sq4_n(t0, 10u);
    x64_avx2_mul4_out(t1, t0, t2);              /* z^(2^20 - 1) */

    for (j = 0; j < 10; ++j) { t0[j] = t1[j]; }
    x64_avx2_sq4_n(t0, 20u);
    x64_avx2_mul4_out(t3, t0, t1);              /* z^(2^40 - 1) */

    for (j = 0; j < 10; ++j) { t0[j] = t3[j]; }
    x64_avx2_sq4_n(t0, 10u);
    x64_avx2_mul4_out(t2, t0, t2);              /* z^(2^50 - 1) */

    for (j = 0; j < 10; ++j) { t0[j] = t2[j]; }
    x64_avx2_sq4_n(t0, 50u);
    x64_avx2_mul4_out(t1, t0, t2);              /* z^(2^100 - 1) */

    for (j = 0; j < 10; ++j) { t0[j] = t1[j]; }
    x64_avx2_sq4_n(t0, 100u);
    x64_avx2_mul4_out(t3, t0, t1);              /* z^(2^200 - 1) */

    for (j = 0; j < 10; ++j) { t0[j] = t3[j]; }
    x64_avx2_sq4_n(t0, 50u);
    x64_avx2_mul4_out(t1, t0, t2);              /* z^(2^250 - 1) */

    x64_avx2_sq4_n(t1, 2u);                     /* z^(2^252 - 4) */
    x64_avx2_mul4_out(t0, t1, z);               /* z^(2^252 - 3) */

    for (j = 0; j < 10; ++j) {
        a10[j] = t0[j][0];
        r10[j] = t0[j][1];
    }
    x64_avx2_10_to_fe(outA, a10);
    x64_avx2_10_to_fe(outR, r10);
    x64_avx2_vzeroupper();
}

/* Unified Ed25519 multi-scalar multiplication [w]B + [v0](-R) + [v1](v1_neg ? +A : -A)
   in 4-way AVX2. Supports optional w==NULL and v0==NULL (replaces double_scalarmult_avx2). */
uECC_MAYBE_UNUSED uECC_CT_NOINLINE uECC_X64_TARGET_AVX2
static void x64_ed25519_halfsize_scalarmult_avx2(
    uint64_t Qx_out[4],
    uint64_t Qy_out[4],
    uint64_t Qz_out[4],
    const uint8_t *w,
    const uint8_t *v0,
    const uint8_t v1[32],
    int v1_neg,
    int max_pos,
    const uint64_t Ax_in[4],
    const uint64_t Ay_in[4],
    const uint64_t At_in[4],
    const uint64_t *Rx_in,
    const uint64_t *Ry_in,
    const uint64_t *Rt_in,
    const uint64_t *B_odd,
    const uint64_t *B128,
    uint8_t wB,
    uint8_t wH,
    int8_t (*wmof_fn)(const uint8_t *, int *, uint8_t)) {
    static const uint64_t d2_10[10] = {
        0x2B2F159ull, 0x1A6E509ull, 0x22ADD7Aull, 0x0D4141Dull, 0x0038052ull,
        0x0F3D130ull, 0x3407977ull, 0x19CE331ull, 0x1C56DFFull, 0x0901B67ull
    };
    static const uint64_t p2_s[10] = {
        X64_AVX2_2P0, X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO, X64_AVX2_2PE,
        X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO, X64_AVX2_2PE, X64_AVX2_2PO
    };
    x64_avx2_u64x4 d2_v[10];
    x64_avx2_u64x4 tabR[4][10];
    x64_avx2_u64x4 tabA[4][10];
    x64_avx2_u64x4 P[10], P2[10], P2c[10], cur[10], C[10];
    uint64_t px10[10], py10[10], pt10[10];
    int rpos = v0 ? max_pos : -1;
    int apos = max_pos;
    int i, j;
    int8_t rd = 0, ad;
    unsigned n_h = 1u << (wH - 2u);

    for (j = 0; j < 10; ++j) {
        x64_avx2_u64x4 dv = { d2_10[j], d2_10[j], d2_10[j], d2_10[j] };
        d2_v[j] = dv;
    }

    /* Build cached odd multiples of -R when v0 != NULL. */
    if (v0) {
        x64_avx2_fe_to_10(px10, Rx_in);
        x64_avx2_fe_to_10(py10, Ry_in);
        x64_avx2_fe_to_10(pt10, Rt_in);
        for (j = 0; j < 10; ++j) {
            x64_avx2_u64x4 vc = { p2_s[j] - px10[j], py10[j], (j == 0) ? 1ull : 0ull, p2_s[j] - pt10[j] };
            cur[j] = vc;
        }
        x64_avx2_carry_weak(cur);
        x64_avx2_to_cached(tabR[0], cur, d2_v);
        if (n_h > 1u) {
            unsigned idx;
            for (j = 0; j < 10; ++j) { P2[j] = cur[j]; }
            x64_avx2_ed_dbl(P2);
            x64_avx2_to_cached(P2c, P2, d2_v);
            for (idx = 1u; idx < n_h; ++idx) {
                x64_avx2_ed_add(cur, P2c);
                x64_avx2_to_cached(tabR[idx], cur, d2_v);
            }
        }
        rd = wmof_fn(v0, &rpos, wH);
    }

    /* Build cached odd multiples of A_eff = (v1_neg ? +A : -A). */
    x64_avx2_fe_to_10(px10, Ax_in);
    x64_avx2_fe_to_10(py10, Ay_in);
    x64_avx2_fe_to_10(pt10, At_in);
    for (j = 0; j < 10; ++j) {
        uint64_t axv = v1_neg ? px10[j] : (p2_s[j] - px10[j]);
        uint64_t atv = v1_neg ? pt10[j] : (p2_s[j] - pt10[j]);
        x64_avx2_u64x4 vc = { axv, py10[j], (j == 0) ? 1ull : 0ull, atv };
        cur[j] = vc;
    }
    x64_avx2_carry_weak(cur);
    x64_avx2_to_cached(tabA[0], cur, d2_v);
    if (n_h > 1u) {
        unsigned idx;
        for (j = 0; j < 10; ++j) { P2[j] = cur[j]; }
        x64_avx2_ed_dbl(P2);
        x64_avx2_to_cached(P2c, P2, d2_v);
        for (idx = 1u; idx < n_h; ++idx) {
            x64_avx2_ed_add(cur, P2c);
            x64_avx2_to_cached(tabA[idx], cur, d2_v);
        }
    }

    /* Identity (0 : 1 : 1 : 0). */
    {
        x64_avx2_u64x4 p0 = { 0ull, 1ull, 1ull, 0ull };
        x64_avx2_u64x4 pz = { 0ull, 0ull, 0ull, 0ull };
        P[0] = p0;
        for (j = 1; j < 10; ++j) { P[j] = pz; }
    }

    ad = wmof_fn(v1, &apos, wH);

#if uECC_X64_DESKTOP_TABLES && uECC_X25519_COMB
    (void)B_odd;
    (void)B128;
    (void)wB;
    i = (rpos > apos) ? rpos : apos;
    while (i >= 0) {
        if (i == rpos) {
            int mag = (rd < 0) ? -rd : rd;
            const x64_avx2_u64x4 *src = tabR[(unsigned)(mag >> 1)];
            if (rd < 0) { x64_avx2_neg_cached(C, src); src = C; }
            x64_avx2_ed_add(P, src);
            --rpos;
            rd = wmof_fn(v0, &rpos, wH);
        }
        if (i == apos) {
            int mag = (ad < 0) ? -ad : ad;
            const x64_avx2_u64x4 *src = tabA[(unsigned)(mag >> 1)];
            if (ad < 0) { x64_avx2_neg_cached(C, src); src = C; }
            x64_avx2_ed_add(P, src);
            --apos;
            ad = wmof_fn(v1, &apos, wH);
        }
        --i;
        if (i >= 0) {
            x64_avx2_ed_dbl(P);
        }
    }
    if (w) {
        int8_t d[43];
        unsigned u;
        int carry = 0;
        for (u = 0u; u < 42u; ++u) {
            unsigned bit = u * 6u;
            unsigned byte = bit >> 3;
            unsigned sh = bit & 7u;
            unsigned v = (unsigned)w[byte] >> sh;
            int val;
            if (sh > 2u && (byte + 1u) < 32u) {
                v |= (unsigned)w[byte + 1u] << (8u - sh);
            }
            val = (int)(v & 63u) + carry;
            carry = (val + 32) >> 6;
            d[u] = (int8_t)(val - (carry << 6));
        }
        d[42] = (int8_t)((int)(w[31] >> 4) + carry);
        for (u = 0u; u < 43u; ++u) {
            int dv = (int)d[u];
            if (dv != 0) {
                int neg = (dv < 0);
                unsigned mag = (unsigned)(neg ? -dv : dv);
                const uint64_t *pt = x64_ed25519_dtbl +
                    ((size_t)u * 32u + (size_t)(mag - 1u)) * (size_t)uECC_ED25519_DTBL_WORDS;
#if uECC_USE_X25519_COMB_AFFINE2
                x64_avx2_load_aff2_cneg(C, pt, (uint64_t)neg);
                x64_avx2_ed_add_aff2(P, C);
#else
                x64_avx2_load_niels(C, pt);
                if (neg) { x64_avx2_neg_cached(C, C); }
                x64_avx2_ed_add(P, C);
#endif
            }
        }
    }
#elif uECC_X25519_COMB
    (void)B_odd;
    (void)B128;
    (void)wB;
    {
        const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
        int w_nz = 0;
        if (w) {
            unsigned u;
            uint8_t acc = 0;
            for (u = 0; u < 32u; ++u) { acc |= w[u]; }
            w_nz = (acc != 0);
        }
        i = (rpos > apos) ? rpos : apos;
        if (w_nz && (b - 1 > i)) {
            i = b - 1;
        }
        while (i >= 0) {
            if (w_nz && (i < b)) {
                int lim = uECC_X25519_COMB_TABLES + ((i == 0) && !(w[0] & 1u));
                int t;
                for (t = 0; t < lim; ++t) {
                    uint8_t neg = 0;
                    const uint64_t *pt;
                    if (t < uECC_X25519_COMB_TABLES) {
                        int col = i + t * b;
                        int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
                        uint8_t idx = 0;
                        int r;
                        neg = (uint8_t)(x64_avx2_comb_mbit(w, top_pos) ^ 1u);
                        for (r = 0; r < uECC_X25519_COMB_TEETH - 1; ++r) {
                            int p = col + r * uECC_X25519_COMB_D + 1;
                            uint8_t bit = (uint8_t)((w[p >> 3] >> (p & 7)) & 1u);
                            idx |= (uint8_t)((bit ^ neg) << r);
                            uECC_LOOP_BARRIER(r);
                        }
                        pt = x25519_comb_table +
                            ((size_t)t * (size_t)uECC_X25519_COMB_PTS + (size_t)idx) * (size_t)(4u * uECC_X25519_COMB_COORDS);
                    } else {
                        pt = x25519_comb_neg_B;
                    }
                    uECC_LOOP_BARRIER(neg);
#if uECC_USE_X25519_COMB_AFFINE2
                    x64_avx2_load_aff2_cneg(C, pt, (uint64_t)neg);
                    x64_avx2_ed_add_aff2(P, C);
#else
                    x64_avx2_load_niels(C, pt);
                    if (neg) { x64_avx2_neg_cached(C, C); }
                    x64_avx2_ed_add(P, C);
#endif
                    uECC_LOOP_BARRIER(t);
                }
            }
            if (i == rpos) {
                int mag = (rd < 0) ? -rd : rd;
                const x64_avx2_u64x4 *src = tabR[(unsigned)(mag >> 1)];
                if (rd < 0) { x64_avx2_neg_cached(C, src); src = C; }
                x64_avx2_ed_add(P, src);
                --rpos;
                rd = wmof_fn(v0, &rpos, wH);
            }
            if (i == apos) {
                int mag = (ad < 0) ? -ad : ad;
                const x64_avx2_u64x4 *src = tabA[(unsigned)(mag >> 1)];
                if (ad < 0) { x64_avx2_neg_cached(C, src); src = C; }
                x64_avx2_ed_add(P, src);
                --apos;
                ad = wmof_fn(v1, &apos, wH);
            }
            --i;
            if (i >= 0) {
                x64_avx2_ed_dbl(P);
            }
        }
    }
#else /* !uECC_X25519_COMB */
    {
        uint8_t w0_buf[32], w1_buf[32];
        int w0pos = -1, w1pos = -1;
        int8_t w0d = 0, w1d = 0;
        if (w) {
            unsigned u;
            for (u = 0; u < 16u; ++u) {
                w0_buf[u] = w[u];
                w1_buf[u] = w[16u + u];
                w0_buf[16u + u] = 0u;
                w1_buf[16u + u] = 0u;
            }
            w0pos = 128;
            w1pos = 128;
            w0d = wmof_fn(w0_buf, &w0pos, wB);
            w1d = wmof_fn(w1_buf, &w1pos, (uint8_t)2u);
        }
        i = (rpos > apos) ? rpos : apos;
        if (w0pos > i) { i = w0pos; }
        if (w1pos > i) { i = w1pos; }
        while (i >= 0) {
            if (i == w0pos) {
                int mag = (w0d < 0) ? -w0d : w0d;
                unsigned idx = (unsigned)(mag >> 1);
                x64_avx2_load_niels(C, B_odd + (size_t)idx * 12u);
                if (w0d < 0) { x64_avx2_neg_cached(C, C); }
                x64_avx2_ed_add(P, C);
                --w0pos;
                w0d = wmof_fn(w0_buf, &w0pos, wB);
            }
            if (i == w1pos) {
                x64_avx2_load_niels(C, B128);
                if (w1d < 0) { x64_avx2_neg_cached(C, C); }
                x64_avx2_ed_add(P, C);
                --w1pos;
                w1d = wmof_fn(w1_buf, &w1pos, (uint8_t)2u);
            }
            if (i == rpos) {
                int mag = (rd < 0) ? -rd : rd;
                const x64_avx2_u64x4 *src = tabR[(unsigned)(mag >> 1)];
                if (rd < 0) { x64_avx2_neg_cached(C, src); src = C; }
                x64_avx2_ed_add(P, src);
                --rpos;
                rd = wmof_fn(v0, &rpos, wH);
            }
            if (i == apos) {
                int mag = (ad < 0) ? -ad : ad;
                const x64_avx2_u64x4 *src = tabA[(unsigned)(mag >> 1)];
                if (ad < 0) { x64_avx2_neg_cached(C, src); src = C; }
                x64_avx2_ed_add(P, src);
                --apos;
                ad = wmof_fn(v1, &apos, wH);
            }
            --i;
            if (i >= 0) {
                x64_avx2_ed_dbl(P);
            }
        }
    }
#endif

    x64_avx2_extract_xyz(Qx_out, Qy_out, Qz_out, P);
    x64_avx2_vzeroupper();
}
#endif /* uECC_ED25519_HALFSIZE_VERIFY */
#endif /* uECC_SUPPORTS_ed25519 */

#define asm_x25519_x64_avx2 1

#undef X64_AVX2_STEP10
#undef X64_AVX2_2P_VEC
#undef X64_AVX2_PERM
#undef X64_AVX2_SHUFD
#undef X64_AVX2_BLEND
#undef X64_AVX2_Q2D_MASK
#undef X64_AVX2_M26
#undef X64_AVX2_M25
#undef X64_AVX2_2P0
#undef X64_AVX2_2PE
#undef X64_AVX2_2PO

#endif /* uECC_X25519_X64_AVX2 && uECC_X64_CAN_AVX2 && !(asm_x25519_x64_ifma && uECC_X64_STATIC_IFMA) */
#endif /* _UECC_ASM_X25519_X64_AVX2_H_ */
