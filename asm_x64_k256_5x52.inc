/* Copyright 2026, Kenneth MacKay. Licensed under the BSD 2-clause license. */

/* x86-64 5x52 redundant-limb secp256k1 field and point engine (Follow-up F5: X64-4).

   ============================================================================
   REPRESENTATION & MANDATORY MAGNITUDE PROOF
   ============================================================================
   Prime: p = 2^256 - 2^32 - 977 = 2^256 - 0x1000003D1.
   Reduction constant: 2^260 == 16 * (2^32 + 977) = 0x1000003D10 (mod p).
     R0 = 0x00000001000003D1ULL (< 2^32.0001)
     R  = 0x0000001000003D10ULL (< 2^36.0001)
     M  = 0x000FFFFFFFFFFFFFULL (= 2^52 - 1)
     M4 = 0x0000FFFFFFFFFFFFULL (= 2^48 - 1)
     p in 5x52:
       p0 = 0x000FFFFEFFFFFC2FULL, p1 = p2 = p3 = M, p4 = M4.

   A 5x52 field element a[5] represents:
     val(a) = a[0] + a[1]*2^52 + a[2]*2^104 + a[3]*2^156 + a[4]*2^208 (mod p).

   Magnitude invariant I(m) (for integer m >= 0):
     0 <= a[i] <= m * (2^52 - 1)       for i = 0, 1, 2, 3
     0 <= a[4] <= m * (2^48 + 2^40)    (< 1.004 * m * 2^48).

   1. fe52_from_4x64: canonical 256-bit input => a[0..3] <= 2^52 - 1, a[4] <= 2^48 - 1 => I(1).
   2. fe52_add(a, b) with a in I(m_a), b in I(m_b):
        limbwise addition without carries => I(m_a + m_b).
   3. fe52_mul_int(a, k) with a in I(m):
        limbwise multiply by small k => I(k * m).
   4. fe52_negate(a, m) with a in I(m), m <= 32:
        r[i] = (m + 1) * p_i - a[i].
        Underflow check:
          i = 0: (m+1)*(2^52 - R0) - m*(2^52 - 1) = 2^52 - (m+1)*R0 + m > 2^52 - 2^38 > 0.
          i = 1..3: (m+1)*(2^52 - 1) - m*(2^52 - 1) = 2^52 - 1 > 0.
          i = 4: (m+1)*(2^48 - 1) - m*(2^48 + 2^40) = 2^48 - m*2^40 - m - 1 > 0 (for m <= 255).
        Upper bound: r[0..3] <= (m+1)*(2^52-1), r[4] <= (m+1)*(2^48-1) => I(m + 1).
   5. fe52_normalize_weak(a) with a in I(m), m <= 1000:
        x = a[4] >> 48 <= 1002; a[4] &= M4;
        t0 = a[0] + x * R0 < 1000*2^52 + 1002*2^33 < 2^62 (no 64-bit overflow);
        carry propagate t0 -> t1 -> t2 -> t3 -> t4:
        r[0..3] <= 2^52 - 1, r[4] <= (2^48 - 1) + (m + 1) < 2^48 + 2^40 => I(1).
   6. fe52_mul(a, b) and fe52_sqr(a) with a in I(m_a), b in I(m_b), m_a, m_b <= 8:
        libsecp256k1 128-bit column accumulation order (Col 3 -> Col 4 -> Col 5/0 ->
        Col 6/1 -> Col 7/2 -> Col 3 finish -> Col 4 finish):
        - Col 3: d = a0*b3 + a1*b2 + a2*b1 + a3*b0 + (a4*b4 & M)*R
                 <= 4*(8*2^52)^2 + (2^52)*R < 256.001 * 2^104 < 2^112.01 (<< 2^128);
                 d >> 52 < 2^60.01 (<< 2^64);
                 c = a4*b4 <= (8*1.004*2^48)^2 < 2^102.02; c >> 52 < 2^50.02 (<< 2^64).
        - Col 4: d = (Col3>>52) + (a0*b4 + a1*b3 + a2*b2 + a3*b1 + a4*b0) + (c>>52)*R
                 <= 2^60.01 + 3.126*64*2^104 + 2^86.03 < 200.1 * 2^104 < 2^111.65 (<< 2^128);
                 d >> 52 < 2^59.65 (<< 2^64).
        - Col 5: c = (Col4>>52) + (a1*b4 + a2*b3 + a3*b2 + a4*b1)
                 < 2.126*64*2^104 + 2^59.65 < 136.1 * 2^104 < 2^111.1 (<< 2^128);
                 c >> 52 < 2^59.1 (<< 2^64).
        - Col 0: u0 = ((c & M) << 4) | tx (< 2^56); u0*R0 < 2^88.01;
                 d = a0*b0 + u0*R0 < 64.001 * 2^104 < 2^110.01 (<< 2^128);
                 d >> 52 < 2^58.01 (<< 2^64).
        - Col 6/1, 7/2: strictly smaller than Col 5/0;
                 at end of Col 7: c >> 52 < 2*(8*2^52)*(8*1.004*2^48)/2^52 + 2^8 < 2^55.01.
        - Col 3 finish: d = (Col2>>52) + t3 + (c>>52)*R < 2^59.6 + 2^52 + 2^91.02 < 2^91.03;
                 d >> 52 < 2^39.03 (< 5.51e11 < 2^40).
        - Col 4 finish: r[4] = t4 + (d >> 52) <= (2^48 - 1) + 5.51e11 < 2^48 + 2^40.
        Output: r[0..3] <= 2^52 - 1, r[4] < 2^48 + 2^40 => STRICTLY I(1)!
        (Algebraically safe up to m <= 24; our point formulas maintain every mul/sqr
        input strictly <= 8, leaving a 3x margin and >= 3 bits below 64-bit shifts.)
   7. Point-formula closed invariants (every mul/sqr input <= 8):
        - Jacobian J5: mag(X) <= 5, mag(Y) <= 4, mag(Z) <= 1.
          * dbl-2009-l (2M + 5S + 1 weak_norm):
            uses D = (X + 2B)^2 - A - (2B)^2; max mul/sqr input = 2*Y (mag <= 8),
            output mag(X) <= 4, mag(Y) <= 4, mag(Z) <= 1 => J5 closed!
          * madd-2004-hmv (8M + 3S, ZERO weak_norms) with affine mag(Qx) <= 1, mag(Qy) <= 2:
            H = U2 - X1 (mag <= 7), R = S2 - Y1 (mag <= 6), Z3 = Z1*H (mag = 1);
            output mag(X) <= 5, mag(Y) <= 3, mag(Z) <= 1 => J5 closed!
        - Co-Z (4M+2S add, 5M+3S addC, 2M+4S dblu):
          mag(X1,Y1,X2,Y2) <= 4, max mul/sqr input = Y2 + Y1 (mag <= 8);
          output mag <= 4, ZERO weak_norms inside ladder!
        - Hamburg Co-Z (8M + 3S per bit):
          mag(X0,X1) <= 2, mag(M) <= 4, mag(YP) <= 1; max mul/sqr input = 5;
          output mag(X0,X1) <= 2, mag(M) <= 4, mag(YP) <= 1, ZERO weak_norms!

   Design goals:
   - Dual-dispatch zero-spill x86-64 engine: BMI2 mulx (Haswell/Broadwell/Xeon/Zen)
     and portable mulq (Nehalem/all x86-64), selected via uECC_X64_HAS_AVX2_BMI2().
   - Register inputs ("+&D"(ws), "+&S"(kp)); %rbp holds M52 across the engine
     (saved/restored via pushq/popq %rbp; zero memory operands reference %rbp, safe
     under -O0..-O3/-Os, -fPIC, -fno-omit-frame-pointer, C99, and C++11).
   - %r15 holds ws and %r14 holds &x64_k256_kp[0][0] across all engine operations
     (restored from stack frame before ret in mul/sqr), eliminating reloads and
     inlining zero-call linear ops in hot dbl/madd/Co-Z/Hamburg loops.
   - 100% constant-time on all secret-key operations (op, n_dbl, aux are public;
     SIMD CT linear scanners for 64-byte ROM tables and 80-byte 5x52 RAM tables).
   - Minimal extra .rodata (120B k*p table; reuses 4x64 comb_G/verify_G/desktop tables). */

#ifndef _UECC_ASM_X64_K256_5X52_H_
#define _UECC_ASM_X64_K256_5X52_H_

#if uECC_USE_X64_K256_5X52

#define X64_K256_M52  0x000FFFFFFFFFFFFFULL
#define X64_K256_M48  0x0000FFFFFFFFFFFFULL
#define X64_K256_R0   0x00000001000003D1ULL
#define X64_K256_R    0x0000001000003D10ULL
#define X64_K256_P0   0x000FFFFEFFFFFC2FULL

/* Public engine opcodes (never secret). */
#define X64_K256_OP_DBL_N        0ull /* n_dbl doublings on (X, Y, Z) */
#define X64_K256_OP_DBL_MADD     1ull /* n_dbl doublings + optional Qx*=Beta (aux&1) + madd(Qx,Qy) */
#define X64_K256_OP_APPLY_ZMUL   2ull /* X*=Z^2, Y*=Z^3; if (aux&1) Z*=Qx */
#define X64_K256_OP_COZ_DBLU     3ull /* affine (X,Y) -> (X,Y)=2P, (Qx,Qy)=P', Z=2*Y */
#define X64_K256_OP_COZ_ADD      4ull /* XYcZ_add((X,Y),(Qx,Qy)); T0=Qx-X; if (aux&1) Z*=T0 */
#define X64_K256_OP_COZ_ADDC     5ull /* XYcZ_addC((X,Y),(Qx,Qy)); T0=Qx-X */
#define X64_K256_OP_COZ_LOOP     6ull /* fused Co-Z ladder loop i = n_dbl..1 (aux returns final swap) */
#define X64_K256_OP_HAMBURG_LOOP 7ull /* fused Hamburg Co-Z loop i = n_dbl..0 */
#define X64_K256_OP_MUL          8ull /* X = X * Qx (aux&1: X = X * Beta) */
#define X64_K256_OP_SQR          9ull /* X = X^2 */
#define X64_K256_OP_MOD_SQRT    10ull /* X = X^((p+1)/4) mod p (253S + 13M) */

/* Fixed-offset workspace passed via rdi. All 5x52 elements are 40 bytes. */
typedef struct {
    uint64_t X[5];          /*   0 */
    uint64_t Y[5];          /*  40 */
    uint64_t Z[5];          /*  80 */
    uint64_t Qx[5];         /* 120 */
    uint64_t Qy[5];         /* 160 */
    uint64_t T0[5];         /* 200 */
    uint64_t T1[5];         /* 240 */
    uint64_t T2[5];         /* 280 */
    uint64_t T3[5];         /* 320 */
    uint64_t T4[5];         /* 360 */
    uint64_t T5[5];         /* 400 */
    uint64_t T6[5];         /* 440 */
    uint64_t Beta[5];       /* 480 */
    uint64_t n_dbl;         /* 520 */
    uint64_t op;            /* 528 */
    uint64_t aux;           /* 536 */
    const uint64_t *scalar; /* 544 */
    uint64_t pad;           /* 552 */
} x64_k256_5x52_ws;

/* ============================================================================
   Inline 5x52 field helpers
   ============================================================================ */

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_set_zero(uint64_t r[5]) {
    r[0] = 0ull; r[1] = 0ull; r[2] = 0ull; r[3] = 0ull; r[4] = 0ull;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_set_one(uint64_t r[5]) {
    r[0] = 1ull; r[1] = 0ull; r[2] = 0ull; r[3] = 0ull; r[4] = 0ull;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_copy(uint64_t r[5], const uint64_t a[5]) {
    r[0] = a[0]; r[1] = a[1]; r[2] = a[2]; r[3] = a[3]; r[4] = a[4];
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_set_beta(uint64_t r[5]) {
    /* secp256k1 GLV beta = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE */
    r[0] = 0x00096C28719501EEULL;
    r[1] = 0x0007512F58995C13ULL;
    r[2] = 0x000C3434E99CF049ULL;
    r[3] = 0x00007106E64479EAULL;
    r[4] = 0x00007AE96A2B657CULL;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_from_4x64(uint64_t r[5], const uint64_t a[4]) {
    uint64_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    r[0] = a0 & X64_K256_M52;
    r[1] = ((a0 >> 52) | (a1 << 12)) & X64_K256_M52;
    r[2] = ((a1 >> 40) | (a2 << 24)) & X64_K256_M52;
    r[3] = ((a2 >> 28) | (a3 << 36)) & X64_K256_M52;
    r[4] = a3 >> 16;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_add(uint64_t r[5],
                                                     const uint64_t a[5],
                                                     const uint64_t b[5]) {
    r[0] = a[0] + b[0];
    r[1] = a[1] + b[1];
    r[2] = a[2] + b[2];
    r[3] = a[3] + b[3];
    r[4] = a[4] + b[4];
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_mul_int(uint64_t r[5],
                                                         const uint64_t a[5],
                                                         uint64_t k) {
    r[0] = a[0] * k;
    r[1] = a[1] * k;
    r[2] = a[2] * k;
    r[3] = a[3] * k;
    r[4] = a[4] * k;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_negate(uint64_t r[5],
                                                        const uint64_t a[5],
                                                        uint64_t m) {
    uint64_t k = m + 1ull;
    r[0] = k * X64_K256_P0  - a[0];
    r[1] = k * X64_K256_M52 - a[1];
    r[2] = k * X64_K256_M52 - a[2];
    r[3] = k * X64_K256_M52 - a[3];
    r[4] = k * X64_K256_M48 - a[4];
}

/* Weak normalization: brings any m <= 1000 down to I(1) with r[0..3] <= M52, r[4] <= M48 + m + 1. */
uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_normalize_weak(uint64_t r[5]) {
    uint64_t t0 = r[0], t1 = r[1], t2 = r[2], t3 = r[3], t4 = r[4];
    uint64_t x = t4 >> 48;
    t4 &= X64_K256_M48;
    t0 += x * X64_K256_R0;
    t1 += t0 >> 52; t0 &= X64_K256_M52;
    t2 += t1 >> 52; t1 &= X64_K256_M52;
    t3 += t2 >> 52; t2 &= X64_K256_M52;
    t4 += t3 >> 52; t3 &= X64_K256_M52;
    r[0] = t0; r[1] = t1; r[2] = t2; r[3] = t3; r[4] = t4;
}

/* Strictly constant-time canonical normalization to [0, p - 1] (zero branches). */
uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_normalize(uint64_t r[5]) {
    uint64_t t0 = r[0], t1 = r[1], t2 = r[2], t3 = r[3], t4 = r[4];
    uint64_t x = t4 >> 48;
    uint64_t u0, u1, u2, u3, u4, mask;

    t4 &= X64_K256_M48;
    t0 += x * X64_K256_R0;
    t1 += t0 >> 52; t0 &= X64_K256_M52;
    t2 += t1 >> 52; t1 &= X64_K256_M52;
    t3 += t2 >> 52; t2 &= X64_K256_M52;
    t4 += t3 >> 52; t3 &= X64_K256_M52;

    /* Value is now strictly < 2*p. Add R0 = 2^256 - p: carries past bit 255 iff val >= p. */
    u0 = t0 + X64_K256_R0;
    u1 = t1 + (u0 >> 52);
    u2 = t2 + (u1 >> 52);
    u3 = t3 + (u2 >> 52);
    u4 = t4 + (u3 >> 52);

    mask = (uint64_t)0 - (u4 >> 48);
    uECC_BARRIER_R(mask);
    r[0] = (t0 & ~mask) | ((u0 & X64_K256_M52) & mask);
    r[1] = (t1 & ~mask) | ((u1 & X64_K256_M52) & mask);
    r[2] = (t2 & ~mask) | ((u2 & X64_K256_M52) & mask);
    r[3] = (t3 & ~mask) | ((u3 & X64_K256_M52) & mask);
    r[4] = (t4 & ~mask) | ((u4 & X64_K256_M48) & mask);
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_to_4x64(uint64_t r[4], const uint64_t a[5]) {
    uint64_t t[5];
    x64_k256_fe52_copy(t, a);
    x64_k256_fe52_normalize(t);
    r[0] = t[0] | (t[1] << 52);
    r[1] = (t[1] >> 12) | (t[2] << 40);
    r[2] = (t[2] >> 24) | (t[3] << 28);
    r[3] = (t[3] >> 36) | (t[4] << 16);
}

/* Constant-time all-ones mask iff v == 0. */
uECC_INLINE uECC_MAYBE_UNUSED uint64_t x64_k256_is_zero_mask(uint64_t v) {
    uint64_t mask = (uint64_t)(ct_is_nonzero_bit(v) - 1ull);
    uECC_BARRIER_R(mask);
    return mask;
}

/* Constant-time all-ones mask iff a == 0 (mod p). Valid for any m <= 1000. */
uECC_INLINE uECC_MAYBE_UNUSED uint64_t x64_k256_fe52_is_zero_ct(const uint64_t a[5]) {
    uint64_t t[5];
    uint64_t or0, orp;
    x64_k256_fe52_copy(t, a);
    x64_k256_fe52_normalize_weak(t);
    /* After weak normalization, 0 <= val(t) < 2*p, so val(t) == 0 (mod p) iff t == 0 or t == p. */
    or0 = t[0] | t[1] | t[2] | t[3] | t[4];
    orp = (t[0] ^ X64_K256_P0) | (t[1] ^ X64_K256_M52) | (t[2] ^ X64_K256_M52) |
          (t[3] ^ X64_K256_M52) | (t[4] ^ X64_K256_M48);
    return x64_k256_is_zero_mask(or0) | x64_k256_is_zero_mask(orp);
}

/* Variable-time zero check mod p (public ECDSA verify only). */
uECC_INLINE uECC_MAYBE_UNUSED int x64_k256_fe52_is_zero_var(const uint64_t a[5]) {
    uint64_t t[5];
    x64_k256_fe52_copy(t, a);
    x64_k256_fe52_normalize_weak(t);
    if ((t[0] | t[1] | t[2] | t[3] | t[4]) == 0ull) {
        return 1;
    }
    return ((t[0] ^ X64_K256_P0) | (t[1] ^ X64_K256_M52) | (t[2] ^ X64_K256_M52) |
            (t[3] ^ X64_K256_M52) | (t[4] ^ X64_K256_M48)) == 0ull;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_cmov(uint64_t r[5],
                                                      const uint64_t a[5],
                                                      uint64_t mask) {
    uECC_BARRIER_R(mask);
    r[0] ^= (r[0] ^ a[0]) & mask;
    r[1] ^= (r[1] ^ a[1]) & mask;
    r[2] ^= (r[2] ^ a[2]) & mask;
    r[3] ^= (r[3] ^ a[3]) & mask;
    r[4] ^= (r[4] ^ a[4]) & mask;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_cswap(uint64_t a[5],
                                                       uint64_t b[5],
                                                       uint64_t mask) {
    uint64_t d;
    uECC_BARRIER_R(mask);
    d = (a[0] ^ b[0]) & mask; a[0] ^= d; b[0] ^= d;
    d = (a[1] ^ b[1]) & mask; a[1] ^= d; b[1] ^= d;
    d = (a[2] ^ b[2]) & mask; a[2] ^= d; b[2] ^= d;
    d = (a[3] ^ b[3]) & mask; a[3] ^= d; b[3] ^= d;
    d = (a[4] ^ b[4]) & mask; a[4] ^= d; b[4] ^= d;
}

uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_and_mask(uint64_t r[5], uint64_t mask) {
    uECC_BARRIER_R(mask);
    r[0] &= mask; r[1] &= mask; r[2] &= mask; r[3] &= mask; r[4] &= mask;
}

/* Constant-time conditional negate: if (neg != 0) r = -a (mod p), else r = a.
   Output magnitude <= m + 1. Safe when r == a. */
uECC_INLINE uECC_MAYBE_UNUSED void x64_k256_fe52_cneg(uint64_t r[5],
                                                      const uint64_t a[5],
                                                      uint64_t m,
                                                      uint64_t neg) {
    uint64_t t[5];
    uint64_t mask = (uint64_t)0 - ct_is_nonzero_bit(neg);
    x64_k256_fe52_negate(t, a, m);
    x64_k256_fe52_copy(r, a);
    x64_k256_fe52_cmov(r, t, mask);
}

/* ============================================================================
   Constant-time SIMD table scanners:
   - 64-byte (4x64 affine ROM comb/desktop tables): ZMM / AVX2 / SSE2
   - 80-byte (5x52 affine RAM windowed/GLV tables): AVX2 / SSE2
   ============================================================================ */

typedef void (*x64_k256_sel64_fn_t)(uint64_t *, const uint64_t *, uint32_t, uint32_t);
typedef void (*x64_k256_sel80_fn_t)(uint64_t *, const uint64_t *, uint32_t, uint32_t);

#if uECC_X64_CAN_IFMA
uECC_CT_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_IFMA
static void x64_k256_sel_64b_zmm(uint64_t *out,
                                 const uint64_t *tbl,
                                 uint32_t count,
                                 uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint64_t target = (uint64_t)idx;
    uint64_t one = 1ull;
    __asm__ volatile (
        "vpxorq       %%zmm0, %%zmm0, %%zmm0\n\t"
        "vpbroadcastq %[tgt], %%zmm2\n\t"
        "vpxorq       %%zmm3, %%zmm3, %%zmm3\n\t"
        "vpbroadcastq %[one], %%zmm4\n\t"
        ".Lk256_zmm64_%=:\n\t"
        "vmovdqu64    0(%[p]), %%zmm1\n\t"
        "vpcmpeqq     %%zmm2, %%zmm3, %%k1\n\t"
        "vpaddq       %%zmm4, %%zmm3, %%zmm3\n\t"
        "vmovdqa64    %%zmm1, %%zmm0%{%%k1%}\n\t"
        "addq         $64, %[p]\n\t"
        "decl         %[n]\n\t"
        "jnz          .Lk256_zmm64_%=\n\t"
        "vmovdqu64    %%zmm0, 0(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [tgt] "r"(target), [one] "r"(one), [out] "r"(out)
        : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "k1", "cc", "memory"
    );
}
#endif /* uECC_X64_CAN_IFMA */

#if uECC_X64_CAN_AVX2
uECC_CT_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_AVX2
static void x64_k256_sel_64b_avx2(uint64_t *out,
                                  const uint64_t *tbl,
                                  uint32_t count,
                                  uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint32_t one = 1u;
    __asm__ volatile (
        "vpxor        %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor        %%ymm1, %%ymm1, %%ymm1\n\t"
        "vmovd        %[idx], %%xmm2\n\t"
        "vpbroadcastd %%xmm2, %%ymm2\n\t"
        "vpxor        %%ymm3, %%ymm3, %%ymm3\n\t"
        "vmovd        %[one], %%xmm4\n\t"
        "vpbroadcastd %%xmm4, %%ymm4\n\t"
        ".Lk256_avx64_%=:\n\t"
        "vmovdqu      0(%[p]), %%ymm6\n\t"
        "vmovdqu      32(%[p]), %%ymm7\n\t"
        "vpcmpeqd     %%ymm2, %%ymm3, %%ymm5\n\t"
        "vpaddd       %%ymm4, %%ymm3, %%ymm3\n\t"
        "vpand        %%ymm5, %%ymm6, %%ymm6\n\t"
        "vpand        %%ymm5, %%ymm7, %%ymm7\n\t"
        "vpor         %%ymm6, %%ymm0, %%ymm0\n\t"
        "vpor         %%ymm7, %%ymm1, %%ymm1\n\t"
        "addq         $64, %[p]\n\t"
        "decl         %[n]\n\t"
        "jnz          .Lk256_avx64_%=\n\t"
        "vmovdqu      %%ymm0, 0(%[out])\n\t"
        "vmovdqu      %%ymm1, 32(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [idx] "r"(idx), [one] "r"(one), [out] "r"(out)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "cc", "memory"
    );
}

uECC_CT_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_AVX2
static void x64_k256_sel_80b_avx2(uint64_t *out,
                                  const uint64_t *tbl,
                                  uint32_t count,
                                  uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint32_t one = 1u;
    __asm__ volatile (
        "vpxor        %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor        %%ymm1, %%ymm1, %%ymm1\n\t"
        "vpxor        %%xmm2, %%xmm2, %%xmm2\n\t"
        "vmovd        %[idx], %%xmm3\n\t"
        "vpbroadcastd %%xmm3, %%ymm3\n\t"
        "vpxor        %%ymm4, %%ymm4, %%ymm4\n\t"
        "vmovd        %[one], %%xmm5\n\t"
        "vpbroadcastd %%xmm5, %%ymm5\n\t"
        ".Lk256_avx80_%=:\n\t"
        "vmovdqu      0(%[p]), %%ymm7\n\t"
        "vmovdqu      32(%[p]), %%ymm8\n\t"
        "vmovdqu      64(%[p]), %%xmm9\n\t"
        "vpcmpeqd     %%ymm3, %%ymm4, %%ymm6\n\t"
        "vpaddd       %%ymm5, %%ymm4, %%ymm4\n\t"
        "vpand        %%ymm6, %%ymm7, %%ymm7\n\t"
        "vpand        %%ymm6, %%ymm8, %%ymm8\n\t"
        "vpand        %%xmm6, %%xmm9, %%xmm9\n\t"
        "vpor         %%ymm7, %%ymm0, %%ymm0\n\t"
        "vpor         %%ymm8, %%ymm1, %%ymm1\n\t"
        "vpor         %%xmm9, %%xmm2, %%xmm2\n\t"
        "addq         $80, %[p]\n\t"
        "decl         %[n]\n\t"
        "jnz          .Lk256_avx80_%=\n\t"
        "vmovdqu      %%ymm0, 0(%[out])\n\t"
        "vmovdqu      %%ymm1, 32(%[out])\n\t"
        "vmovdqu      %%xmm2, 64(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [idx] "r"(idx), [one] "r"(one), [out] "r"(out)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
          "cc", "memory"
    );
}
#endif /* uECC_X64_CAN_AVX2 */

#if !uECC_X64_STATIC_AVX2
uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_k256_sel_64b_sse2(uint64_t *out,
                                  const uint64_t *tbl,
                                  uint32_t count,
                                  uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint32_t one = 1u;
    __asm__ volatile (
        "pxor     %%xmm0, %%xmm0\n\t"
        "pxor     %%xmm1, %%xmm1\n\t"
        "pxor     %%xmm2, %%xmm2\n\t"
        "pxor     %%xmm3, %%xmm3\n\t"
        "movd     %[idx], %%xmm4\n\t"
        "pshufd   $0, %%xmm4, %%xmm4\n\t"
        "pxor     %%xmm5, %%xmm5\n\t"
        "movd     %[one], %%xmm6\n\t"
        "pshufd   $0, %%xmm6, %%xmm6\n\t"
        ".Lk256_sse64_%=:\n\t"
        "movdqa   %%xmm5, %%xmm7\n\t"
        "pcmpeqd  %%xmm4, %%xmm7\n\t"
        "paddd    %%xmm6, %%xmm5\n\t"
        "movdqu   0(%[p]), %%xmm8\n\t"
        "pand     %%xmm7, %%xmm8\n\t"
        "por      %%xmm8, %%xmm0\n\t"
        "movdqu   16(%[p]), %%xmm8\n\t"
        "pand     %%xmm7, %%xmm8\n\t"
        "por      %%xmm8, %%xmm1\n\t"
        "movdqu   32(%[p]), %%xmm8\n\t"
        "pand     %%xmm7, %%xmm8\n\t"
        "por      %%xmm8, %%xmm2\n\t"
        "movdqu   48(%[p]), %%xmm8\n\t"
        "pand     %%xmm7, %%xmm8\n\t"
        "por      %%xmm8, %%xmm3\n\t"
        "addq     $64, %[p]\n\t"
        "decl     %[n]\n\t"
        "jnz      .Lk256_sse64_%=\n\t"
        "movdqu   %%xmm0, 0(%[out])\n\t"
        "movdqu   %%xmm1, 16(%[out])\n\t"
        "movdqu   %%xmm2, 32(%[out])\n\t"
        "movdqu   %%xmm3, 48(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [idx] "r"(idx), [one] "r"(one), [out] "r"(out)
        : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "cc", "memory"
    );
}

uECC_CT_NOINLINE uECC_MAYBE_UNUSED
static void x64_k256_sel_80b_sse2(uint64_t *out,
                                  const uint64_t *tbl,
                                  uint32_t count,
                                  uint32_t idx) {
    const uint64_t *p = tbl;
    uint32_t n = count;
    uint32_t one = 1u;
    __asm__ volatile (
        "pxor     %%xmm0, %%xmm0\n\t"
        "pxor     %%xmm1, %%xmm1\n\t"
        "pxor     %%xmm2, %%xmm2\n\t"
        "pxor     %%xmm3, %%xmm3\n\t"
        "pxor     %%xmm4, %%xmm4\n\t"
        "movd     %[idx], %%xmm5\n\t"
        "pshufd   $0, %%xmm5, %%xmm5\n\t"
        "pxor     %%xmm6, %%xmm6\n\t"
        "movd     %[one], %%xmm7\n\t"
        "pshufd   $0, %%xmm7, %%xmm7\n\t"
        ".Lk256_sse80_%=:\n\t"
        "movdqa   %%xmm6, %%xmm8\n\t"
        "pcmpeqd  %%xmm5, %%xmm8\n\t"
        "paddd    %%xmm7, %%xmm6\n\t"
        "movdqu   0(%[p]), %%xmm9\n\t"
        "pand     %%xmm8, %%xmm9\n\t"
        "por      %%xmm9, %%xmm0\n\t"
        "movdqu   16(%[p]), %%xmm9\n\t"
        "pand     %%xmm8, %%xmm9\n\t"
        "por      %%xmm9, %%xmm1\n\t"
        "movdqu   32(%[p]), %%xmm9\n\t"
        "pand     %%xmm8, %%xmm9\n\t"
        "por      %%xmm9, %%xmm2\n\t"
        "movdqu   48(%[p]), %%xmm9\n\t"
        "pand     %%xmm8, %%xmm9\n\t"
        "por      %%xmm9, %%xmm3\n\t"
        "movdqu   64(%[p]), %%xmm9\n\t"
        "pand     %%xmm8, %%xmm9\n\t"
        "por      %%xmm9, %%xmm4\n\t"
        "addq     $80, %[p]\n\t"
        "decl     %[n]\n\t"
        "jnz      .Lk256_sse80_%=\n\t"
        "movdqu   %%xmm0, 0(%[out])\n\t"
        "movdqu   %%xmm1, 16(%[out])\n\t"
        "movdqu   %%xmm2, 32(%[out])\n\t"
        "movdqu   %%xmm3, 48(%[out])\n\t"
        "movdqu   %%xmm4, 64(%[out])\n\t"
        : [p] "+&r"(p), [n] "+&r"(n)
        : [idx] "r"(idx), [one] "r"(one), [out] "r"(out)
        : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",
          "cc", "memory"
    );
}
#endif /* !uECC_X64_STATIC_AVX2 */

uECC_INLINE uECC_MAYBE_UNUSED x64_k256_sel64_fn_t x64_k256_get_sel_64b_small(void) {
#if uECC_X64_STATIC_AVX2
    return x64_k256_sel_64b_avx2;
#elif uECC_X64_CAN_AVX2
    return uECC_X64_HAS_AVX2() ? x64_k256_sel_64b_avx2 : x64_k256_sel_64b_sse2;
#else
    return x64_k256_sel_64b_sse2;
#endif
}

uECC_INLINE uECC_MAYBE_UNUSED x64_k256_sel64_fn_t x64_k256_get_sel_64b_large(void) {
#if uECC_X64_STATIC_IFMA
    return x64_k256_sel_64b_zmm;
#elif uECC_X64_STATIC_AVX2
    #if uECC_X64_CAN_IFMA
    if (uECC_X64_HAS_IFMA()) {
        return x64_k256_sel_64b_zmm;
    }
    #endif
    return x64_k256_sel_64b_avx2;
#else
    #if uECC_X64_CAN_IFMA
    if (uECC_X64_HAS_IFMA()) {
        return x64_k256_sel_64b_zmm;
    }
    #endif
    #if uECC_X64_CAN_AVX2
    if (uECC_X64_HAS_AVX2()) {
        return x64_k256_sel_64b_avx2;
    }
    #endif
    return x64_k256_sel_64b_sse2;
#endif
}

uECC_INLINE uECC_MAYBE_UNUSED x64_k256_sel80_fn_t x64_k256_get_sel_80b(void) {
#if uECC_X64_STATIC_AVX2
    return x64_k256_sel_80b_avx2;
#elif uECC_X64_CAN_AVX2
    return uECC_X64_HAS_AVX2() ? x64_k256_sel_80b_avx2 : x64_k256_sel_80b_sse2;
#else
    return x64_k256_sel_80b_sse2;
#endif
}

/* ============================================================================
   Compact zero-spill dual-dispatch 5x52 x86-64 point & field assembly engine
   ============================================================================
   - Runtime-dispatches between BMI2 (`mulx`, Haswell/Broadwell/Xeon/Zen) and
     portable baseline (`mulq`, Nehalem/all x86-64) via uECC_X64_HAS_AVX2_BMI2().
   - ZERO stack spills inside fe52_mul & fe52_sqr; %rbp holds M52 across the
     entire engine (saved/restored with pushq/popq %rbp; zero memory operands
     reference %rbp, safe under -fPIC -fno-omit-frame-pointer -O0).
   - madd-2004-hmv (8M + 3S, ZERO weak_norms, Z3 = Z1*H directly at mag 1).
   - dbl-2009-l (2M + 5S, 1 weak_norm).
   - Precomputed 120-byte k*p constant table (k = 2..6) avoids per-sub movabsq
     and imulq on Port 1, cutting engine .text by >3x!
   ============================================================================ */

/* Precomputed k * p in 5x52 for k = 2..6 (m = 1..5): 120 bytes total. */
static const uint64_t x64_k256_kp[5][3] = {
    { 2ull * X64_K256_P0, 2ull * X64_K256_M52, 2ull * X64_K256_M48 }, /* idx 0: m=1 (k=2) */
    { 3ull * X64_K256_P0, 3ull * X64_K256_M52, 3ull * X64_K256_M48 }, /* idx 1: m=2 (k=3) */
    { 4ull * X64_K256_P0, 4ull * X64_K256_M52, 4ull * X64_K256_M48 }, /* idx 2: m=3 (k=4) */
    { 5ull * X64_K256_P0, 5ull * X64_K256_M52, 5ull * X64_K256_M48 }, /* idx 3: m=4 (k=5) */
    { 6ull * X64_K256_P0, 6ull * X64_K256_M52, 6ull * X64_K256_M48 }  /* idx 4: m=5 (k=6) */
};

#define K52_X     "0"
#define K52_Y     "40"
#define K52_Z     "80"
#define K52_QX    "120"
#define K52_QY    "160"
#define K52_T0    "200"
#define K52_T1    "240"
#define K52_T2    "280"
#define K52_T3    "320"
#define K52_T4    "360"
#define K52_T5    "400"
#define K52_T6    "440"
#define K52_BETA  "480"
#define K52_NDBL  "520"
#define K52_OP    "528"
#define K52_AUX   "536"
#define K52_SCAL  "544"

/* Stack frame (32 bytes, 16-byte aligned before every internal `call` after pushq %rbp):
     0(%rsp)  = ws pointer  (inside depth-1 leaf calls: 8(%rsp))
     8(%rsp)  = kp pointer  (inside depth-1 leaf calls: 16(%rsp))
     16(%rsp) = loop counter
     24(%rsp) = ladder swap / prev_b
   Invariant throughout engine body: %r15 = ws, %r14 = kp, %rbp = M52. */
#define K52_MUL(dst, a, b) \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "leaq   " a "(%%r15), %%rsi\n\t" \
        "leaq   " b "(%%r15), %%rcx\n\t" \
        "call   .Lk256_mul_%=\n\t"

#define K52_SQR(dst, a) \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "leaq   " a "(%%r15), %%rsi\n\t" \
        "call   .Lk256_sqr_%=\n\t"

#define K52_WEAK_NORM(dst) \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "call   .Lk256_wn_%=\n\t"

/* Compact leaf-call linear ops (used in cold setup ops OP 3/4/5). */
#define K52_ADD_C(dst, a, b) \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "leaq   " a "(%%r15), %%rsi\n\t" \
        "leaq   " b "(%%r15), %%rcx\n\t" \
        "call   .Lk256_add_%=\n\t"

#define K52_MUL2_C(dst, a) \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "leaq   " a "(%%r15), %%rsi\n\t" \
        "call   .Lk256_m2_%=\n\t"

#define K52_MUL3_C(dst, a) \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "leaq   " a "(%%r15), %%rsi\n\t" \
        "call   .Lk256_m3_%=\n\t"

#define K52_SUB_C(dst, a, b, off) \
        "leaq   " off "(%%r14), %%rdx\n\t" \
        "leaq   " dst "(%%r15), %%rdi\n\t" \
        "leaq   " a "(%%r15), %%rsi\n\t" \
        "leaq   " b "(%%r15), %%rcx\n\t" \
        "call   .Lk256_sub_%=\n\t"

/* Zero-call inline linear ops (used in hot loops: dbl, madd, Co-Z ladder, Hamburg). */
#define K52_ADD_I(dst, a, b) \
        "movq   " a "+0(%%r15), %%r8\n\t"  "addq " b "+0(%%r15), %%r8\n\t"  "movq %%r8, " dst "+0(%%r15)\n\t" \
        "movq   " a "+8(%%r15), %%r9\n\t"  "addq " b "+8(%%r15), %%r9\n\t"  "movq %%r9, " dst "+8(%%r15)\n\t" \
        "movq   " a "+16(%%r15), %%r10\n\t" "addq " b "+16(%%r15), %%r10\n\t" "movq %%r10, " dst "+16(%%r15)\n\t" \
        "movq   " a "+24(%%r15), %%r11\n\t" "addq " b "+24(%%r15), %%r11\n\t" "movq %%r11, " dst "+24(%%r15)\n\t" \
        "movq   " a "+32(%%r15), %%r12\n\t" "addq " b "+32(%%r15), %%r12\n\t" "movq %%r12, " dst "+32(%%r15)\n\t"

#define K52_MUL2_I(dst, a) \
        "movq   " a "+0(%%r15), %%r8\n\t"  "addq %%r8, %%r8\n\t"   "movq %%r8, " dst "+0(%%r15)\n\t" \
        "movq   " a "+8(%%r15), %%r9\n\t"  "addq %%r9, %%r9\n\t"   "movq %%r9, " dst "+8(%%r15)\n\t" \
        "movq   " a "+16(%%r15), %%r10\n\t" "addq %%r10, %%r10\n\t" "movq %%r10, " dst "+16(%%r15)\n\t" \
        "movq   " a "+24(%%r15), %%r11\n\t" "addq %%r11, %%r11\n\t" "movq %%r11, " dst "+24(%%r15)\n\t" \
        "movq   " a "+32(%%r15), %%r12\n\t" "addq %%r12, %%r12\n\t" "movq %%r12, " dst "+32(%%r15)\n\t"

#define K52_MUL3_I(dst, a) \
        "movq   " a "+0(%%r15), %%r8\n\t"  "leaq (%%r8,%%r8,2), %%r8\n\t"   "movq %%r8, " dst "+0(%%r15)\n\t" \
        "movq   " a "+8(%%r15), %%r9\n\t"  "leaq (%%r9,%%r9,2), %%r9\n\t"   "movq %%r9, " dst "+8(%%r15)\n\t" \
        "movq   " a "+16(%%r15), %%r10\n\t" "leaq (%%r10,%%r10,2), %%r10\n\t" "movq %%r10, " dst "+16(%%r15)\n\t" \
        "movq   " a "+24(%%r15), %%r11\n\t" "leaq (%%r11,%%r11,2), %%r11\n\t" "movq %%r11, " dst "+24(%%r15)\n\t" \
        "movq   " a "+32(%%r15), %%r12\n\t" "leaq (%%r12,%%r12,2), %%r12\n\t" "movq %%r12, " dst "+32(%%r15)\n\t"

#define K52_SUB_I(dst, a, b, off) \
        "movq   " off "+8(%%r14), %%rax\n\t" \
        "movq   " off "+0(%%r14), %%r8\n\t"  "addq " a "+0(%%r15), %%r8\n\t"  "subq " b "+0(%%r15), %%r8\n\t"  "movq %%r8, " dst "+0(%%r15)\n\t" \
        "movq   %%rax, %%r9\n\t"             "addq " a "+8(%%r15), %%r9\n\t"  "subq " b "+8(%%r15), %%r9\n\t"  "movq %%r9, " dst "+8(%%r15)\n\t" \
        "movq   %%rax, %%r10\n\t"            "addq " a "+16(%%r15), %%r10\n\t" "subq " b "+16(%%r15), %%r10\n\t" "movq %%r10, " dst "+16(%%r15)\n\t" \
        "movq   %%rax, %%r11\n\t"            "addq " a "+24(%%r15), %%r11\n\t" "subq " b "+24(%%r15), %%r11\n\t" "movq %%r11, " dst "+24(%%r15)\n\t" \
        "movq   " off "+16(%%r14), %%r12\n\t" "addq " a "+32(%%r15), %%r12\n\t" "subq " b "+32(%%r15), %%r12\n\t" "movq %%r12, " dst "+32(%%r15)\n\t"

/* Constant-time conditional swap of two 5x52 workspace slots (mask in %rdx, ws in %r15). */
#define K52_CSWAP_ONE(a, b) \
        "movq   " a "+0(%%r15), %%r8\n\t"  "movq " b "+0(%%r15), %%r9\n\t" \
        "movq   %%r8, %%r10\n\t" "xorq %%r9, %%r10\n\t" "andq %%rdx, %%r10\n\t" \
        "xorq   %%r10, %%r8\n\t" "xorq %%r10, %%r9\n\t" \
        "movq   %%r8, " a "+0(%%r15)\n\t"  "movq %%r9, " b "+0(%%r15)\n\t" \
        "movq   " a "+8(%%r15), %%r8\n\t"  "movq " b "+8(%%r15), %%r9\n\t" \
        "movq   %%r8, %%r10\n\t" "xorq %%r9, %%r10\n\t" "andq %%rdx, %%r10\n\t" \
        "xorq   %%r10, %%r8\n\t" "xorq %%r10, %%r9\n\t" \
        "movq   %%r8, " a "+8(%%r15)\n\t"  "movq %%r9, " b "+8(%%r15)\n\t" \
        "movq   " a "+16(%%r15), %%r8\n\t" "movq " b "+16(%%r15), %%r9\n\t" \
        "movq   %%r8, %%r10\n\t" "xorq %%r9, %%r10\n\t" "andq %%rdx, %%r10\n\t" \
        "xorq   %%r10, %%r8\n\t" "xorq %%r10, %%r9\n\t" \
        "movq   %%r8, " a "+16(%%r15)\n\t" "movq %%r9, " b "+16(%%r15)\n\t" \
        "movq   " a "+24(%%r15), %%r8\n\t" "movq " b "+24(%%r15), %%r9\n\t" \
        "movq   %%r8, %%r10\n\t" "xorq %%r9, %%r10\n\t" "andq %%rdx, %%r10\n\t" \
        "xorq   %%r10, %%r8\n\t" "xorq %%r10, %%r9\n\t" \
        "movq   %%r8, " a "+24(%%r15)\n\t" "movq %%r9, " b "+24(%%r15)\n\t" \
        "movq   " a "+32(%%r15), %%r8\n\t" "movq " b "+32(%%r15), %%r9\n\t" \
        "movq   %%r8, %%r10\n\t" "xorq %%r9, %%r10\n\t" "andq %%rdx, %%r10\n\t" \
        "xorq   %%r10, %%r8\n\t" "xorq %%r10, %%r9\n\t" \
        "movq   %%r8, " a "+32(%%r15)\n\t" "movq %%r9, " b "+32(%%r15)\n\t"

#define K52_SQ_N(dst, src, cnt, lbl) \
        "movq   $" cnt ", 16(%%rsp)\n\t" \
        K52_SQR(dst, src) \
        "decq   16(%%rsp)\n\t" \
        "jz     .Lk256_sqd_" lbl "_%=\n\t" \
        ".Lk256_sql_" lbl "_%=:\n\t" \
        K52_SQR(dst, dst) \
        "decq   16(%%rsp)\n\t" \
        "jnz    .Lk256_sql_" lbl "_%=\n\t" \
        ".Lk256_sqd_" lbl "_%=:\n\t"

/* Co-Z add (4M + 2S): P1=(p1x,p1y)->P1', P2=(p2x,p2y)->P1+P2; leaves T0 = p2x - p1x. */
#define K52_COZ_ADD_BODY(p1x, p1y, p2x, p2y, ADD_OP, SUB_OP) \
        SUB_OP(K52_T0, p2x, p1x, "72") \
        K52_SQR(K52_T1, K52_T0) \
        K52_MUL(p1x, p1x, K52_T1) \
        K52_MUL(K52_T2, p2x, K52_T1) \
        SUB_OP(K52_T3, p2y, p1y, "72") \
        K52_SQR(K52_T4, K52_T3) \
        ADD_OP(K52_T5, p1x, K52_T2) \
        SUB_OP(p2x, K52_T4, K52_T5, "24") \
        SUB_OP(K52_T5, K52_T2, p1x, "0") \
        K52_MUL(p1y, p1y, K52_T5) \
        SUB_OP(K52_T5, p1x, p2x, "72") \
        K52_MUL(K52_T4, K52_T3, K52_T5) \
        SUB_OP(p2y, K52_T4, p1y, "0")

/* Co-Z addC (5M + 3S): P1=(X,Y)->P1-P2, P2=(Qx,Qy)->P1+P2; leaves T0 = Qx - X. */
#define K52_COZ_ADDC_BODY(ADD_OP, SUB_OP) \
        SUB_OP(K52_T0, K52_QX, K52_X, "72") \
        K52_SQR(K52_T1, K52_T0) \
        K52_MUL(K52_T2, K52_X, K52_T1) \
        K52_MUL(K52_T3, K52_QX, K52_T1) \
        ADD_OP(K52_T4, K52_QY, K52_Y) \
        SUB_OP(K52_T5, K52_QY, K52_Y, "72") \
        SUB_OP(K52_T6, K52_T3, K52_T2, "0") \
        K52_MUL(K52_Y, K52_Y, K52_T6) \
        ADD_OP(K52_T6, K52_T2, K52_T3) \
        K52_SQR(K52_T1, K52_T5) \
        SUB_OP(K52_QX, K52_T1, K52_T6, "24") \
        SUB_OP(K52_T1, K52_T2, K52_QX, "72") \
        K52_MUL(K52_T1, K52_T5, K52_T1) \
        SUB_OP(K52_QY, K52_T1, K52_Y, "0") \
        K52_SQR(K52_T1, K52_T4) \
        SUB_OP(K52_X, K52_T1, K52_T6, "24") \
        SUB_OP(K52_T1, K52_X, K52_T2, "0") \
        K52_MUL(K52_T1, K52_T4, K52_T1) \
        SUB_OP(K52_Y, K52_T1, K52_Y, "0")

/* ============================================================================
   Zero-spill BMI2 mulx leaf kernels (.Lk256_mul, .Lk256_sqr)
   %rbp = M52 preserved; %r15=ws and %r14=kp restored from stack before ret;
   100% alias-safe (r==a, r==b, a==b); valid for all m <= 9.
   ============================================================================ */
#define K52_MUL_SQR_BMI2 \
        ".p2align 4\n\t" \
        ".Lk256_mul_%=:\n\t" \
        /* Col 3 (r8:r9) + partial Col 4 (r10:r11) using a[0..3], b[0..3] first */ \
        "movq   0(%%rsi), %%rdx\n\t" \
        "mulx   24(%%rcx), %%r8, %%r9\n\t" \
        "movq   8(%%rsi), %%rdx\n\t" \
        "mulx   16(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   24(%%rcx), %%r10, %%r11\n\t" \
        "movq   16(%%rsi), %%rdx\n\t" \
        "mulx   8(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   16(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   24(%%rsi), %%rdx\n\t" \
        "mulx   0(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   8(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   0(%%rsi), %%rdx\n\t" \
        "mulx   32(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   32(%%rsi), %%rdx\n\t" \
        "mulx   0(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "mulx   32(%%rcx), %%r14, %%r15\n\t" /* Col 8 = a4*b4 */ \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "movq   %%r14, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "mulx   %%rax, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "shrdq  $52, %%r15, %%r14\n\t" \
        "mulx   %%r14, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r8, %%r12\n\t" "andq %%rbp, %%r12\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "addq   %%r8, %%r10\n\t" "adcq $0, %%r11\n\t" \
        "movabsq $0x0000FFFFFFFFFFFF, %%r13\n\t" \
        "andq   %%r10, %%r13\n\t" \
        "shrdq  $48, %%r11, %%r10\n\t" \
        "movq   %%r10, %%r14\n\t" \
        /* Col 5 (r8:r9) + Col 6 (r10:r11) */ \
        "movq   8(%%rsi), %%rdx\n\t" \
        "mulx   32(%%rcx), %%r8, %%r9\n\t" \
        "movq   16(%%rsi), %%rdx\n\t" \
        "mulx   24(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   32(%%rcx), %%r10, %%r11\n\t" \
        "movq   24(%%rsi), %%rdx\n\t" \
        "mulx   16(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   24(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   32(%%rsi), %%rdx\n\t" \
        "mulx   8(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   16(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        /* Fold ((c5&M52)<<4) + tx via R0 -> Col 0 */ \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "shlq   $4, %%rax\n\t" "addq %%r14, %%rax\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "addq   %%r10, %%r8\n\t" "adcq $0, %%r11\n\t" \
        "movq   %%r11, %%r9\n\t" \
        "movabsq $0x1000003D1, %%rdx\n\t" \
        "mulx   %%rax, %%r10, %%r11\n\t" \
        "movq   0(%%rsi), %%rdx\n\t" \
        "mulx   0(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%r14\n\t" "andq %%rbp, %%r14\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 1 */ \
        "mulx   8(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   8(%%rsi), %%rdx\n\t" \
        "mulx   0(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "mulx   %%rax, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%r15\n\t" "andq %%rbp, %%r15\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 7 + Col 2 */ \
        "shrdq  $52, %%r9, %%r8\n\t" "xorl %%r9d, %%r9d\n\t" \
        "movq   24(%%rsi), %%rdx\n\t" \
        "mulx   32(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "movq   32(%%rsi), %%rdx\n\t" \
        "mulx   24(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "mulx   %%rax, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   0(%%rsi), %%rdx\n\t" \
        "mulx   16(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   8(%%rsi), %%rdx\n\t" \
        "mulx   8(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   16(%%rsi), %%rdx\n\t" \
        "mulx   0(%%rcx), %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        /* All inputs a, b dead: write r[0..2] alias-safely */ \
        "movq   %%r14, 0(%%rdi)\n\t" \
        "movq   %%r15, 8(%%rdi)\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "movq   %%rax, 16(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 3 finish + Col 4 finish */ \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "mulx   %%r8, %%rax, %%rbx\n\t" \
        "addq   %%r12, %%r10\n\t" "adcq $0, %%r11\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "movq   %%rax, 24(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" \
        "addq   %%r13, %%r10\n\t" \
        "movq   %%r10, 32(%%rdi)\n\t" \
        "movq   8(%%rsp), %%r15\n\t" "movq 16(%%rsp), %%r14\n\t" "ret\n\t" \
        \
        ".p2align 4\n\t" \
        ".Lk256_sqr_%=:\n\t" \
        "movq   0(%%rsi), %%r12\n\t" \
        "movq   8(%%rsi), %%r13\n\t" \
        "movq   16(%%rsi), %%r14\n\t" \
        "movq   24(%%rsi), %%r15\n\t" \
        "movq   32(%%rsi), %%rcx\n\t" \
        "leaq   (%%r12,%%r12), %%rdx\n\t" \
        "mulx   %%r15, %%r8, %%r9\n\t" \
        "mulx   %%rcx, %%r10, %%r11\n\t" \
        "leaq   (%%r13,%%r13), %%rdx\n\t" \
        "mulx   %%r14, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "mulx   %%r15, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r14, %%rdx\n\t" \
        "mulx   %%r14, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%rcx, %%rdx\n\t" \
        "mulx   %%rcx, %%rax, %%rsi\n\t" \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "movq   %%rax, %%rbx\n\t" "andq %%rbp, %%rbx\n\t" \
        "shrdq  $52, %%rsi, %%rax\n\t" \
        "mulx   %%rbx, %%rbx, %%rsi\n\t" \
        "addq   %%rbx, %%r8\n\t" "adcq %%rsi, %%r9\n\t" \
        "mulx   %%rax, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 24(%%rdi)\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "addq   %%r8, %%r10\n\t" "adcq $0, %%r11\n\t" \
        "movabsq $0x0000FFFFFFFFFFFF, %%rax\n\t" \
        "andq   %%r10, %%rax\n\t" "movq %%rax, 32(%%rdi)\n\t" \
        "shrdq  $48, %%r11, %%r10\n\t" \
        "movq   %%r10, %%rsi\n\t" \
        "leaq   (%%rcx,%%rcx), %%rdx\n\t" \
        "mulx   %%r13, %%r8, %%r9\n\t" \
        "mulx   %%r14, %%r10, %%r11\n\t" \
        "leaq   (%%r14,%%r14), %%rdx\n\t" \
        "mulx   %%r15, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "movq   %%r15, %%rdx\n\t" \
        "mulx   %%r15, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "shlq   $4, %%rax\n\t" "addq %%rsi, %%rax\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "addq   %%r10, %%r8\n\t" "adcq $0, %%r11\n\t" \
        "movq   %%r11, %%r9\n\t" \
        "movabsq $0x1000003D1, %%rdx\n\t" \
        "mulx   %%rax, %%r10, %%r11\n\t" \
        "movq   %%r12, %%rdx\n\t" \
        "mulx   %%r12, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 0(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        "leaq   (%%r12,%%r12), %%rdx\n\t" \
        "mulx   %%r13, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "mulx   %%r14, %%r12, %%rsi\n\t" \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "mulx   %%rax, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 8(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" "xorl %%r9d, %%r9d\n\t" \
        "leaq   (%%r15,%%r15), %%rdx\n\t" \
        "mulx   %%rcx, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r8\n\t" "adcq %%rbx, %%r9\n\t" \
        "addq   %%r12, %%r10\n\t" "adcq %%rsi, %%r11\n\t" \
        "movq   %%r13, %%rdx\n\t" \
        "mulx   %%r13, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movabsq $0x1000003D10, %%rdx\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" \
        "mulx   %%rax, %%rax, %%rbx\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 16(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "mulx   %%r8, %%rax, %%rbx\n\t" \
        "addq   24(%%rdi), %%r10\n\t" "adcq $0, %%r11\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rbx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 24(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" \
        "addq   32(%%rdi), %%r10\n\t" \
        "movq   %%r10, 32(%%rdi)\n\t" \
        "movq   8(%%rsp), %%r15\n\t" "movq 16(%%rsp), %%r14\n\t" "ret\n\t"

/* ============================================================================
   Zero-spill portable mulq leaf kernels (.Lk256_mul, .Lk256_sqr) for Nehalem+
   %rbp = M52 preserved; %rbx = R = 0x1000003D10 held across entire mul/sqr!
   100% alias-safe (r==a, r==b, a==b); valid for all m <= 9.
   ============================================================================ */
#define K52_MUL_SQR_BASE \
        ".p2align 4\n\t" \
        ".Lk256_mul_%=:\n\t" \
        "movabsq $0x1000003D10, %%rbx\n\t" \
        /* Col 3 (r8:r9) */ \
        "movq   0(%%rsi), %%rax\n\t" "mulq 24(%%rcx)\n\t" "movq %%rax, %%r8\n\t" "movq %%rdx, %%r9\n\t" \
        "movq   8(%%rsi), %%rax\n\t" "mulq 16(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   16(%%rsi), %%rax\n\t" "mulq 8(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   24(%%rsi), %%rax\n\t" "mulq 0(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        /* Col 8 = a4*b4 -> fold into Col 3 (r8:r9) and init Col 4 (r10:r11) */ \
        "movq   32(%%rsi), %%rax\n\t" "mulq 32(%%rcx)\n\t" "movq %%rax, %%r14\n\t" "movq %%rdx, %%r15\n\t" \
        "andq   %%rbp, %%rax\n\t" "mulq %%rbx\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "shrdq  $52, %%r15, %%r14\n\t" \
        "movq   %%r14, %%rax\n\t" "mulq %%rbx\n\t" "movq %%rax, %%r10\n\t" "movq %%rdx, %%r11\n\t" \
        /* Save t3 in r12; carry Col 3 -> Col 4 */ \
        "movq   %%r8, %%r12\n\t" "andq %%rbp, %%r12\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" "addq %%r8, %%r10\n\t" "adcq $0, %%r11\n\t" \
        /* Col 4 += a0*b4 + a1*b3 + a2*b2 + a3*b1 + a4*b0 */ \
        "movq   0(%%rsi), %%rax\n\t"  "mulq 32(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   8(%%rsi), %%rax\n\t"  "mulq 24(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   16(%%rsi), %%rax\n\t" "mulq 16(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   24(%%rsi), %%rax\n\t" "mulq 8(%%rcx)\n\t"  "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   32(%%rsi), %%rax\n\t" "mulq 0(%%rcx)\n\t"  "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        /* t4 -> r13, tx -> r14 */ \
        "movabsq $0x0000FFFFFFFFFFFF, %%r13\n\t" "andq %%r10, %%r13\n\t" \
        "shrdq  $48, %%r11, %%r10\n\t" "movq %%r10, %%r14\n\t" \
        /* Col 5 (r8:r9) */ \
        "movq   8(%%rsi), %%rax\n\t"  "mulq 32(%%rcx)\n\t" "movq %%rax, %%r8\n\t" "movq %%rdx, %%r9\n\t" \
        "movq   16(%%rsi), %%rax\n\t" "mulq 24(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   24(%%rsi), %%rax\n\t" "mulq 16(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   32(%%rsi), %%rax\n\t" "mulq 8(%%rcx)\n\t"  "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        /* Col 0 = ((c5&M52)<<4 + tx) * R0 + a0*b0 */ \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "shlq $4, %%rax\n\t" "addq %%r14, %%rax\n\t" \
        "movq   %%rbx, %%r15\n\t" "shrq $4, %%r15\n\t" /* r15 = R0 = R >> 4 */ \
        "mulq   %%r15\n\t" "movq %%rax, %%r10\n\t" "movq %%rdx, %%r11\n\t" \
        "movq   0(%%rsi), %%rax\n\t" "mulq 0(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%r14\n\t" "andq %%rbp, %%r14\n\t" /* u0 in r14 */ \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 6 (r8:r9) + Col 1 (r10:r11) */ \
        "shrdq  $52, %%r9, %%r8\n\t" "xorl %%r9d, %%r9d\n\t" \
        "movq   16(%%rsi), %%rax\n\t" "mulq 32(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   24(%%rsi), %%rax\n\t" "mulq 24(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   32(%%rsi), %%rax\n\t" "mulq 16(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "mulq %%rbx\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   0(%%rsi), %%rax\n\t" "mulq 8(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   8(%%rsi), %%rax\n\t" "mulq 0(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%r15\n\t" "andq %%rbp, %%r15\n\t" /* u1 in r15 */ \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 7 (r8:r9) + Col 2 (r10:r11) */ \
        "shrdq  $52, %%r9, %%r8\n\t" "xorl %%r9d, %%r9d\n\t" \
        "movq   24(%%rsi), %%rax\n\t" "mulq 32(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   32(%%rsi), %%rax\n\t" "mulq 24(%%rcx)\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "mulq %%rbx\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   0(%%rsi), %%rax\n\t"  "mulq 16(%%rcx)\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   8(%%rsi), %%rax\n\t"  "mulq 8(%%rcx)\n\t"  "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   16(%%rsi), %%rax\n\t" "mulq 0(%%rcx)\n\t"  "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        /* Inputs dead: write r[0..2] */ \
        "movq   %%r14, 0(%%rdi)\n\t" \
        "movq   %%r15, 8(%%rdi)\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 16(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 3 finish + Col 4 finish */ \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "movq   %%r8, %%rax\n\t" "mulq %%rbx\n\t" \
        "addq   %%r12, %%r10\n\t" "adcq $0, %%r11\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 24(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" \
        "addq   %%r13, %%r10\n\t" \
        "movq   %%r10, 32(%%rdi)\n\t" \
        "movq   8(%%rsp), %%r15\n\t" "movq 16(%%rsp), %%r14\n\t" "ret\n\t" \
        \
        ".p2align 4\n\t" \
        ".Lk256_sqr_%=:\n\t" \
        "movabsq $0x1000003D10, %%rbx\n\t" \
        "movq   0(%%rsi), %%r12\n\t" \
        "movq   8(%%rsi), %%r13\n\t" \
        "movq   16(%%rsi), %%r14\n\t" \
        "movq   24(%%rsi), %%r15\n\t" \
        "movq   32(%%rsi), %%rcx\n\t" \
        /* Col 3 = 2*a0*a3 + 2*a1*a2 */ \
        "leaq   (%%r12,%%r12), %%rax\n\t" "mulq %%r15\n\t" "movq %%rax, %%r8\n\t" "movq %%rdx, %%r9\n\t" \
        "leaq   (%%r13,%%r13), %%rax\n\t" "mulq %%r14\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        /* Col 8 = a4*a4 -> fold into Col 3 and init Col 4 */ \
        "movq   %%rcx, %%rax\n\t" "mulq %%rcx\n\t" "movq %%rax, %%rsi\n\t" "movq %%rdx, %%r11\n\t" \
        "andq   %%rbp, %%rax\n\t" "mulq %%rbx\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "shrdq  $52, %%r11, %%rsi\n\t" \
        "movq   %%rsi, %%rax\n\t" "mulq %%rbx\n\t" "movq %%rax, %%r10\n\t" "movq %%rdx, %%r11\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 24(%%rdi)\n\t" \
        "shrdq  $52, %%r9, %%r8\n\t" "addq %%r8, %%r10\n\t" "adcq $0, %%r11\n\t" \
        /* Col 4 += 2*a0*a4 + 2*a1*a3 + a2*a2 */ \
        "leaq   (%%r12,%%r12), %%rax\n\t" "mulq %%rcx\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "leaq   (%%r13,%%r13), %%rax\n\t" "mulq %%r15\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r14, %%rax\n\t"         "mulq %%r14\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movabsq $0x0000FFFFFFFFFFFF, %%rax\n\t" "andq %%r10, %%rax\n\t" "movq %%rax, 32(%%rdi)\n\t" \
        "shrdq  $48, %%r11, %%r10\n\t" "movq %%r10, %%rsi\n\t" /* tx in rsi */ \
        /* Col 5 = 2*a1*a4 + 2*a2*a3 */ \
        "leaq   (%%r13,%%r13), %%rax\n\t" "mulq %%rcx\n\t" "movq %%rax, %%r8\n\t" "movq %%rdx, %%r9\n\t" \
        "leaq   (%%r14,%%r14), %%rax\n\t" "mulq %%r15\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        /* Col 0 = ((c5&M52)<<4 + tx)*R0 + a0*a0 */ \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "shlq $4, %%rax\n\t" "addq %%rsi, %%rax\n\t" \
        "movq   %%rbx, %%rsi\n\t" "shrq $4, %%rsi\n\t" \
        "mulq   %%rsi\n\t" "movq %%rax, %%r10\n\t" "movq %%rdx, %%r11\n\t" \
        "movq   %%r12, %%rax\n\t" "mulq %%r12\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 0(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 6 = (c5>>52) + 2*a2*a4 + a3*a3; Col 1 = carry0 + 2*a0*a1 + (c6&M52)*R */ \
        "shrdq  $52, %%r9, %%r8\n\t" "xorl %%r9d, %%r9d\n\t" \
        "leaq   (%%r14,%%r14), %%rax\n\t" "mulq %%rcx\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   %%r15, %%rax\n\t"         "mulq %%r15\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "mulq %%rbx\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "leaq   (%%r12,%%r12), %%rax\n\t" "mulq %%r13\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 8(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 7 = (c6>>52) + 2*a3*a4; Col 2 = carry1 + 2*a0*a2 + a1*a1 + (c7&M52)*R */ \
        "shrdq  $52, %%r9, %%r8\n\t" "xorl %%r9d, %%r9d\n\t" \
        "leaq   (%%r15,%%r15), %%rax\n\t" "mulq %%rcx\n\t" "addq %%rax, %%r8\n\t" "adcq %%rdx, %%r9\n\t" \
        "movq   %%r8, %%rax\n\t" "andq %%rbp, %%rax\n\t" "mulq %%rbx\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "leaq   (%%r12,%%r12), %%rax\n\t" "mulq %%r14\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r13, %%rax\n\t"         "mulq %%r13\n\t" "addq %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 16(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" "xorl %%r11d, %%r11d\n\t" \
        /* Col 3 finish + Col 4 finish */ \
        "shrdq  $52, %%r9, %%r8\n\t" \
        "movq   %%r8, %%rax\n\t" "mulq %%rbx\n\t" \
        "addq   24(%%rdi), %%r10\n\t" "adcq $0, %%r11\n\t" \
        "addq   %%rax, %%r10\n\t" "adcq %%rdx, %%r11\n\t" \
        "movq   %%r10, %%rax\n\t" "andq %%rbp, %%rax\n\t" "movq %%rax, 24(%%rdi)\n\t" \
        "shrdq  $52, %%r11, %%r10\n\t" \
        "addq   32(%%rdi), %%r10\n\t" \
        "movq   %%r10, 32(%%rdi)\n\t" \
        "movq   8(%%rsp), %%r15\n\t" "movq 16(%%rsp), %%r14\n\t" "ret\n\t"

/* Shared engine body parameterized by MUL_SQR_KERN (BMI2 or Base mulq). */
#define K52_ENGINE_BODY(MUL_SQR_KERN) \
        "pushq  %%rbp\n\t" \
        "subq   $32, %%rsp\n\t" \
        "movq   %%rdi, 0(%%rsp)\n\t" \
        "movq   %%rsi, 8(%%rsp)\n\t" \
        "movq   %%rdi, %%r15\n\t" \
        "movq   %%rsi, %%r14\n\t" \
        "movabsq $0x000FFFFFFFFFFFFF, %%rbp\n\t" \
        \
        "movq   " K52_OP "(%%r15), %%rax\n\t" \
        "cmpq   $1, %%rax\n\t" \
        "jbe    .Lk256_op_dbl_madd_%=\n\t" \
        "cmpq   $2, %%rax\n\t" \
        "je     .Lk256_op_apply_z_%=\n\t" \
        "cmpq   $3, %%rax\n\t" \
        "je     .Lk256_op_coz_dblu_%=\n\t" \
        "cmpq   $4, %%rax\n\t" \
        "je     .Lk256_op_coz_add_%=\n\t" \
        "cmpq   $5, %%rax\n\t" \
        "je     .Lk256_op_coz_addc_%=\n\t" \
        "cmpq   $6, %%rax\n\t" \
        "je     .Lk256_op_coz_loop_%=\n\t" \
        "cmpq   $7, %%rax\n\t" \
        "je     .Lk256_op_hamburg_loop_%=\n\t" \
        "cmpq   $8, %%rax\n\t" \
        "je     .Lk256_op_mul_%=\n\t" \
        "cmpq   $9, %%rax\n\t" \
        "je     .Lk256_op_sqr_%=\n\t" \
        "jmp    .Lk256_op_mod_sqrt_%=\n\t" \
        \
        /* Compact leaf add/mul2/mul3/sub subroutines (cold setup ops; preserve %r14/%r15). */ \
        ".p2align 4\n\t" \
        ".Lk256_add_%=:\n\t" \
        "movq   0(%%rsi), %%r8\n\t"  "addq 0(%%rcx), %%r8\n\t"  "movq %%r8, 0(%%rdi)\n\t" \
        "movq   8(%%rsi), %%r9\n\t"  "addq 8(%%rcx), %%r9\n\t"  "movq %%r9, 8(%%rdi)\n\t" \
        "movq   16(%%rsi), %%r10\n\t" "addq 16(%%rcx), %%r10\n\t" "movq %%r10, 16(%%rdi)\n\t" \
        "movq   24(%%rsi), %%r11\n\t" "addq 24(%%rcx), %%r11\n\t" "movq %%r11, 24(%%rdi)\n\t" \
        "movq   32(%%rsi), %%r12\n\t" "addq 32(%%rcx), %%r12\n\t" "movq %%r12, 32(%%rdi)\n\t" \
        "ret\n\t" \
        ".Lk256_m2_%=:\n\t" \
        "movq   0(%%rsi), %%r8\n\t"  "addq %%r8, %%r8\n\t"   "movq %%r8, 0(%%rdi)\n\t" \
        "movq   8(%%rsi), %%r9\n\t"  "addq %%r9, %%r9\n\t"   "movq %%r9, 8(%%rdi)\n\t" \
        "movq   16(%%rsi), %%r10\n\t" "addq %%r10, %%r10\n\t" "movq %%r10, 16(%%rdi)\n\t" \
        "movq   24(%%rsi), %%r11\n\t" "addq %%r11, %%r11\n\t" "movq %%r11, 24(%%rdi)\n\t" \
        "movq   32(%%rsi), %%r12\n\t" "addq %%r12, %%r12\n\t" "movq %%r12, 32(%%rdi)\n\t" \
        "ret\n\t" \
        ".Lk256_m3_%=:\n\t" \
        "movq   0(%%rsi), %%r8\n\t"  "leaq (%%r8,%%r8,2), %%r8\n\t"   "movq %%r8, 0(%%rdi)\n\t" \
        "movq   8(%%rsi), %%r9\n\t"  "leaq (%%r9,%%r9,2), %%r9\n\t"   "movq %%r9, 8(%%rdi)\n\t" \
        "movq   16(%%rsi), %%r10\n\t" "leaq (%%r10,%%r10,2), %%r10\n\t" "movq %%r10, 16(%%rdi)\n\t" \
        "movq   24(%%rsi), %%r11\n\t" "leaq (%%r11,%%r11,2), %%r11\n\t" "movq %%r11, 24(%%rdi)\n\t" \
        "movq   32(%%rsi), %%r12\n\t" "leaq (%%r12,%%r12,2), %%r12\n\t" "movq %%r12, 32(%%rdi)\n\t" \
        "ret\n\t" \
        ".Lk256_sub_%=:\n\t" \
        "movq   8(%%rdx), %%rax\n\t" \
        "movq   0(%%rdx), %%r8\n\t"  "addq 0(%%rsi), %%r8\n\t"  "subq 0(%%rcx), %%r8\n\t"  "movq %%r8, 0(%%rdi)\n\t" \
        "movq   %%rax, %%r9\n\t"     "addq 8(%%rsi), %%r9\n\t"  "subq 8(%%rcx), %%r9\n\t"  "movq %%r9, 8(%%rdi)\n\t" \
        "movq   %%rax, %%r10\n\t"    "addq 16(%%rsi), %%r10\n\t" "subq 16(%%rcx), %%r10\n\t" "movq %%r10, 16(%%rdi)\n\t" \
        "movq   %%rax, %%r11\n\t"    "addq 24(%%rsi), %%r11\n\t" "subq 24(%%rcx), %%r11\n\t" "movq %%r11, 24(%%rdi)\n\t" \
        "movq   16(%%rdx), %%r12\n\t" "addq 32(%%rsi), %%r12\n\t" "subq 32(%%rcx), %%r12\n\t" "movq %%r12, 32(%%rdi)\n\t" \
        "ret\n\t" \
        \
        /* Leaf weak normalization subroutine (rdi = slot; preserves %rbp, %r14, %r15) */ \
        ".p2align 4\n\t" \
        ".Lk256_wn_%=:\n\t" \
        "movq   32(%%rdi), %%r12\n\t" \
        "movq   %%r12, %%rax\n\t" \
        "shrq   $48, %%rax\n\t" \
        "movabsq $0x0000FFFFFFFFFFFF, %%rdx\n\t" \
        "andq   %%rdx, %%r12\n\t" \
        "movabsq $0x1000003D1, %%rcx\n\t" \
        "imulq  %%rcx, %%rax\n\t" \
        "addq   0(%%rdi), %%rax\n\t" \
        "movq   %%rax, %%r8\n\t" "andq %%rbp, %%r8\n\t" "movq %%r8, 0(%%rdi)\n\t" "shrq $52, %%rax\n\t" \
        "addq   8(%%rdi), %%rax\n\t" \
        "movq   %%rax, %%r8\n\t" "andq %%rbp, %%r8\n\t" "movq %%r8, 8(%%rdi)\n\t" "shrq $52, %%rax\n\t" \
        "addq   16(%%rdi), %%rax\n\t" \
        "movq   %%rax, %%r8\n\t" "andq %%rbp, %%r8\n\t" "movq %%r8, 16(%%rdi)\n\t" "shrq $52, %%rax\n\t" \
        "addq   24(%%rdi), %%rax\n\t" \
        "movq   %%rax, %%r8\n\t" "andq %%rbp, %%r8\n\t" "movq %%r8, 24(%%rdi)\n\t" "shrq $52, %%rax\n\t" \
        "addq   %%rax, %%r12\n\t" "movq %%r12, 32(%%rdi)\n\t" \
        "ret\n\t" \
        \
        MUL_SQR_KERN \
        \
        /* OP 0 (DBL_N) & OP 1 (DBL_MADD): inline dbl-2009-l (2M+5S) + madd-2004-hmv (8M+3S, 0 weak_norms) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_dbl_madd_%=:\n\t" \
        "movq   " K52_NDBL "(%%r15), %%rcx\n\t" \
        "testq  %%rcx, %%rcx\n\t" \
        "jz     .Lk256_after_dbl_%=\n\t" \
        "movq   %%rcx, 16(%%rsp)\n\t" \
        ".Lk256_dbl_loop_%=:\n\t" \
        K52_SQR(K52_T0, K52_X) \
        K52_SQR(K52_T1, K52_Y) \
        K52_MUL2_I(K52_T1, K52_T1) \
        K52_SQR(K52_T2, K52_T1) \
        K52_ADD_I(K52_T3, K52_X, K52_T1) \
        K52_SQR(K52_T3, K52_T3) \
        K52_ADD_I(K52_T5, K52_T0, K52_T2) \
        K52_SUB_I(K52_T3, K52_T3, K52_T5, "24") \
        K52_WEAK_NORM(K52_T3) \
        K52_MUL3_I(K52_T4, K52_T0) \
        K52_SQR(K52_T5, K52_T4) \
        K52_MUL2_I(K52_T1, K52_Y) \
        K52_MUL(K52_Z, K52_T1, K52_Z) \
        K52_MUL2_I(K52_T1, K52_T3) \
        K52_SUB_I(K52_X, K52_T5, K52_T1, "24") \
        K52_SUB_I(K52_T1, K52_T3, K52_X, "72") \
        K52_MUL(K52_T5, K52_T4, K52_T1) \
        K52_MUL2_I(K52_T2, K52_T2) \
        K52_SUB_I(K52_Y, K52_T5, K52_T2, "24") \
        "decq   16(%%rsp)\n\t" \
        "jnz    .Lk256_dbl_loop_%=\n\t" \
        ".Lk256_after_dbl_%=:\n\t" \
        "cmpq   $0, " K52_OP "(%%r15)\n\t" \
        "je     .Lk256_done_%=\n\t" \
        "testq  $1, " K52_AUX "(%%r15)\n\t" \
        "jz     .Lk256_madd_start_%=\n\t" \
        K52_MUL(K52_QX, K52_QX, K52_BETA) \
        ".Lk256_madd_start_%=:\n\t" \
        /* madd-2004-hmv (8M + 3S, 0 weak_norms): leaves H in T3 (<=7), R in T2 (<=6), Z3 = Z1*H (1). */ \
        K52_SQR(K52_T0, K52_Z) \
        K52_MUL(K52_T1, K52_QX, K52_T0) \
        K52_MUL(K52_T5, K52_Z, K52_T0) \
        K52_MUL(K52_T2, K52_QY, K52_T5) \
        K52_SUB_I(K52_T3, K52_T1, K52_X, "96") \
        K52_SUB_I(K52_T2, K52_T2, K52_Y, "72") \
        K52_MUL(K52_Z, K52_Z, K52_T3) \
        K52_SQR(K52_T4, K52_T3) \
        K52_MUL(K52_T5, K52_T3, K52_T4) \
        K52_MUL(K52_T1, K52_X, K52_T4) \
        K52_SQR(K52_X, K52_T2) \
        K52_MUL2_I(K52_T6, K52_T1) \
        K52_ADD_I(K52_T6, K52_T5, K52_T6) \
        K52_SUB_I(K52_X, K52_X, K52_T6, "48") \
        K52_MUL(K52_Y, K52_Y, K52_T5) \
        K52_SUB_I(K52_T1, K52_T1, K52_X, "96") \
        K52_MUL(K52_T5, K52_T2, K52_T1) \
        K52_SUB_I(K52_Y, K52_T5, K52_Y, "0") \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 2 (APPLY_ZMUL) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_apply_z_%=:\n\t" \
        K52_SQR(K52_T0, K52_Z) \
        K52_MUL(K52_X, K52_X, K52_T0) \
        K52_MUL(K52_T1, K52_T0, K52_Z) \
        K52_MUL(K52_Y, K52_Y, K52_T1) \
        "testq  $1, " K52_AUX "(%%r15)\n\t" \
        "jz     .Lk256_done_%=\n\t" \
        K52_MUL(K52_Z, K52_Z, K52_QX) \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 3 (COZ_DBLU — cold setup op) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_coz_dblu_%=:\n\t" \
        K52_SQR(K52_T0, K52_X) \
        K52_MUL3_C(K52_T4, K52_T0) \
        K52_SQR(K52_T1, K52_Y) \
        K52_MUL2_C(K52_T2, K52_T1) \
        K52_SQR(K52_T3, K52_T2) \
        K52_MUL2_C(K52_QY, K52_T3) \
        K52_MUL2_C(K52_T5, K52_X) \
        K52_MUL(K52_QX, K52_T5, K52_T2) \
        K52_MUL2_C(K52_Z, K52_Y) \
        K52_WEAK_NORM(K52_Z) \
        K52_SQR(K52_T5, K52_T4) \
        K52_MUL2_C(K52_T2, K52_QX) \
        K52_SUB_C(K52_X, K52_T5, K52_T2, "24") \
        K52_SUB_C(K52_T2, K52_QX, K52_X, "72") \
        K52_MUL(K52_T5, K52_T4, K52_T2) \
        K52_SUB_C(K52_Y, K52_T5, K52_QY, "24") \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 4 (COZ_ADD — precomp/endgame op) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_coz_add_%=:\n\t" \
        K52_COZ_ADD_BODY(K52_X, K52_Y, K52_QX, K52_QY, K52_ADD_C, K52_SUB_C) \
        "testq  $1, " K52_AUX "(%%r15)\n\t" \
        "jz     .Lk256_done_%=\n\t" \
        K52_MUL(K52_Z, K52_Z, K52_T0) \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 5 (COZ_ADDC — standalone test op) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_coz_addc_%=:\n\t" \
        K52_COZ_ADDC_BODY(K52_ADD_C, K52_SUB_C) \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 6 (COZ_LOOP — hot 255-bit ladder with zero-call inline linear ops) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_coz_loop_%=:\n\t" \
        "movq   " K52_NDBL "(%%r15), %%rcx\n\t" \
        "movq   %%rcx, 16(%%rsp)\n\t" \
        "movq   $0, 24(%%rsp)\n\t" \
        ".Lk256_coz_iter_%=:\n\t" \
        "movq   " K52_SCAL "(%%r15), %%rsi\n\t" \
        "movq   16(%%rsp), %%rcx\n\t" \
        "movq   %%rcx, %%rdx\n\t" \
        "shrq   $6, %%rdx\n\t" \
        "movq   (%%rsi,%%rdx,8), %%r8\n\t" \
        "shrq   %%cl, %%r8\n\t" \
        "andq   $1, %%r8\n\t" \
        "movq   24(%%rsp), %%rdx\n\t" \
        "movq   %%r8, 24(%%rsp)\n\t" \
        "xorq   %%r8, %%rdx\n\t" \
        "negq   %%rdx\n\t" \
        K52_CSWAP_ONE(K52_X, K52_QX) \
        K52_CSWAP_ONE(K52_Y, K52_QY) \
        K52_COZ_ADDC_BODY(K52_ADD_I, K52_SUB_I) \
        K52_COZ_ADD_BODY(K52_QX, K52_QY, K52_X, K52_Y, K52_ADD_I, K52_SUB_I) \
        "decq   16(%%rsp)\n\t" \
        "jnz    .Lk256_coz_iter_%=\n\t" \
        "movq   24(%%rsp), %%rdx\n\t" \
        "movq   %%rdx, " K52_AUX "(%%r15)\n\t" \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 7 (HAMBURG_LOOP — hot 255-bit ladder with zero-call inline linear ops) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_hamburg_loop_%=:\n\t" \
        "movq   " K52_NDBL "(%%r15), %%rcx\n\t" \
        "movq   %%rcx, 16(%%rsp)\n\t" \
        "movq   $1, 24(%%rsp)\n\t" \
        ".Lk256_hamb_iter_%=:\n\t" \
        "movq   " K52_SCAL "(%%r15), %%rsi\n\t" \
        "movq   16(%%rsp), %%rcx\n\t" \
        "movq   %%rcx, %%rdx\n\t" \
        "shrq   $6, %%rdx\n\t" \
        "movq   (%%rsi,%%rdx,8), %%r8\n\t" \
        "shrq   %%cl, %%r8\n\t" \
        "andq   $1, %%r8\n\t" \
        "movq   24(%%rsp), %%rdx\n\t" \
        "movq   %%r8, 24(%%rsp)\n\t" \
        "xorq   %%r8, %%rdx\n\t" \
        "negq   %%rdx\n\t" \
        K52_CSWAP_ONE(K52_X, K52_QX) \
        K52_MUL(K52_T0, K52_Y, K52_QX) \
        K52_MUL2_I(K52_T0, K52_T0) \
        K52_ADD_I(K52_T0, K52_T0, K52_Z) \
        K52_SUB_I(K52_X, K52_X, K52_QX, "24") \
        K52_MUL(K52_T1, K52_T0, K52_X) \
        K52_SQR(K52_X, K52_X) \
        K52_MUL(K52_QX, K52_QX, K52_X) \
        K52_MUL(K52_Y, K52_Y, K52_T1) \
        K52_MUL(K52_T1, K52_T1, K52_X) \
        K52_MUL(K52_Z, K52_Z, K52_T1) \
        K52_SQR(K52_T0, K52_T0) \
        K52_ADD_I(K52_X, K52_T0, K52_Y) \
        K52_ADD_I(K52_T1, K52_X, K52_Y) \
        K52_SUB_I(K52_Y, K52_QX, K52_X, "24") \
        K52_MUL(K52_X, K52_T0, K52_T1) \
        K52_SQR(K52_QX, K52_QX) \
        K52_ADD_I(K52_QX, K52_QX, K52_Z) \
        K52_MUL(K52_Z, K52_Z, K52_T0) \
        "subq   $1, 16(%%rsp)\n\t" \
        "jnc    .Lk256_hamb_iter_%=\n\t" \
        "movq   24(%%rsp), %%rdx\n\t" \
        "xorq   $1, %%rdx\n\t" \
        "negq   %%rdx\n\t" \
        K52_CSWAP_ONE(K52_X, K52_QX) \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 8 (MUL) & OP 9 (SQR) */ \
        ".p2align 4\n\t" \
        ".Lk256_op_mul_%=:\n\t" \
        "testq  $1, " K52_AUX "(%%r15)\n\t" \
        "jnz    .Lk256_op_mul_beta_%=\n\t" \
        K52_MUL(K52_X, K52_X, K52_QX) \
        "jmp    .Lk256_done_%=\n\t" \
        ".Lk256_op_mul_beta_%=:\n\t" \
        K52_MUL(K52_X, K52_X, K52_BETA) \
        "jmp    .Lk256_done_%=\n\t" \
        ".p2align 4\n\t" \
        ".Lk256_op_sqr_%=:\n\t" \
        K52_SQR(K52_X, K52_X) \
        "jmp    .Lk256_done_%=\n\t" \
        \
        /* OP 10 (MOD_SQRT): 253S + 13M */ \
        ".p2align 4\n\t" \
        ".Lk256_op_mod_sqrt_%=:\n\t" \
        K52_SQR(K52_T0, K52_X) \
        K52_MUL(K52_T0, K52_T0, K52_X) \
        K52_SQR(K52_T1, K52_T0) \
        K52_MUL(K52_T1, K52_T1, K52_X) \
        K52_SQ_N(K52_T5, K52_T1, "3", "a") \
        K52_MUL(K52_T5, K52_T5, K52_T1) \
        K52_SQ_N(K52_T5, K52_T5, "3", "b") \
        K52_MUL(K52_T5, K52_T5, K52_T1) \
        K52_SQ_N(K52_T5, K52_T5, "2", "c") \
        K52_MUL(K52_T5, K52_T5, K52_T0) \
        K52_SQ_N(K52_T2, K52_T5, "11", "d") \
        K52_MUL(K52_T2, K52_T2, K52_T5) \
        K52_SQ_N(K52_T3, K52_T2, "22", "e") \
        K52_MUL(K52_T3, K52_T3, K52_T2) \
        K52_SQ_N(K52_T4, K52_T3, "44", "f") \
        K52_MUL(K52_T4, K52_T4, K52_T3) \
        K52_SQ_N(K52_T5, K52_T4, "88", "g") \
        K52_MUL(K52_T5, K52_T5, K52_T4) \
        K52_SQ_N(K52_T5, K52_T5, "44", "h") \
        K52_MUL(K52_T5, K52_T5, K52_T3) \
        K52_SQ_N(K52_T5, K52_T5, "3", "i") \
        K52_MUL(K52_T5, K52_T5, K52_T1) \
        K52_SQ_N(K52_T5, K52_T5, "23", "j") \
        K52_MUL(K52_T5, K52_T5, K52_T2) \
        K52_SQ_N(K52_T5, K52_T5, "6", "k") \
        K52_MUL(K52_T5, K52_T5, K52_T0) \
        K52_SQ_N(K52_X, K52_T5, "2", "l") \
        \
        ".Lk256_done_%=:\n\t" \
        "addq   $32, %%rsp\n\t" \
        "popq   %%rbp\n\t"

#if uECC_X64_CAN_AVX2_BMI2
uECC_NOINLINE uECC_MAYBE_UNUSED uECC_X64_TARGET_AVX2_BMI2
static void x64_k256_5x52_engine_bmi2(x64_k256_5x52_ws *ws) {
    const void *kp = x64_k256_kp;
    __asm__ volatile (
        K52_ENGINE_BODY(K52_MUL_SQR_BMI2)
        : "+&D"(ws), "+&S"(kp)
        :
        : "rax", "rbx", "rcx", "rdx",
          "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "cc", "memory"
    );
}
#endif

#if !uECC_X64_STATIC_AVX2_BMI2
uECC_NOINLINE uECC_MAYBE_UNUSED
static void x64_k256_5x52_engine_base(x64_k256_5x52_ws *ws) {
    const void *kp = x64_k256_kp;
    __asm__ volatile (
        K52_ENGINE_BODY(K52_MUL_SQR_BASE)
        : "+&D"(ws), "+&S"(kp)
        :
        : "rax", "rbx", "rcx", "rdx",
          "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "cc", "memory"
    );
}
#endif

uECC_INLINE uECC_MAYBE_UNUSED
void x64_k256_5x52_engine(x64_k256_5x52_ws *ws) {
#if uECC_X64_STATIC_AVX2_BMI2
    x64_k256_5x52_engine_bmi2(ws);
#elif uECC_X64_CAN_AVX2_BMI2
    if (uECC_X64_HAS_AVX2_BMI2()) {
        x64_k256_5x52_engine_bmi2(ws);
    } else {
        x64_k256_5x52_engine_base(ws);
    }
#else
    x64_k256_5x52_engine_base(ws);
#endif
}

/* ============================================================================
   High-level 5x52 point helpers & standalone field/point wrappers
   ============================================================================ */

/* Convenience field wrappers (also usable by white-box tests). */
uECC_MAYBE_UNUSED
static void x64_k256_fe52_mul(uint64_t r[5], const uint64_t a[5], const uint64_t b[5]) {
    x64_k256_5x52_ws ws __attribute__((aligned(64)));
    x64_k256_fe52_copy(ws.X, a);
    x64_k256_fe52_copy(ws.Qx, b);
    ws.op = X64_K256_OP_MUL;
    ws.aux = 0ull;
    x64_k256_5x52_engine(&ws);
    x64_k256_fe52_copy(r, ws.X);
    X64_WIPE(ws);
}

uECC_MAYBE_UNUSED
static void x64_k256_fe52_sqr(uint64_t r[5], const uint64_t a[5]) {
    x64_k256_5x52_ws ws __attribute__((aligned(64)));
    x64_k256_fe52_copy(ws.X, a);
    ws.op = X64_K256_OP_SQR;
    x64_k256_5x52_engine(&ws);
    x64_k256_fe52_copy(r, ws.X);
    X64_WIPE(ws);
}

uECC_MAYBE_UNUSED
static void x64_k256_fe52_mod_sqrt_4x64(uint64_t a[4]) {
    x64_k256_5x52_ws ws __attribute__((aligned(64)));
    x64_k256_fe52_from_4x64(ws.X, a);
    ws.op = X64_K256_OP_MOD_SQRT;
    x64_k256_5x52_engine(&ws);
    x64_k256_fe52_to_4x64(a, ws.X);
}

/* Constant-time endgame finish after OP_DBL_MADD (handles P == Q, P == -Q, P == O).
   ws.T3 holds H and ws.T2 holds r_half from the preceding MADD; ws.Qx, ws.Qy hold the
   affine addend (already multiplied by Beta if phi was applied). */
uECC_INLINE uECC_MAYBE_UNUSED
void x64_k256_ct_finish_madd(x64_k256_5x52_ws *ws, uint64_t z0_mask) {
    uint64_t dbl_mask = x64_k256_fe52_is_zero_ct(ws->T3) & x64_k256_fe52_is_zero_ct(ws->T2);
    uint64_t sx[5], sy[5], sz[5], one[5];

    x64_k256_fe52_copy(sx, ws->X);
    x64_k256_fe52_copy(sy, ws->Y);
    x64_k256_fe52_copy(sz, ws->Z);

    /* Always compute 2*Q so execution trace is independent of dbl_mask. */
    x64_k256_fe52_copy(ws->X, ws->Qx);
    x64_k256_fe52_copy(ws->Y, ws->Qy);
    x64_k256_fe52_set_one(ws->Z);
    ws->n_dbl = 1ull;
    ws->op = X64_K256_OP_DBL_N;
    x64_k256_5x52_engine(ws);

    /* First select dbl result if P == Q; then select (Qx, Qy, 1) if input was O. */
    x64_k256_fe52_cmov(sx, ws->X, dbl_mask);
    x64_k256_fe52_cmov(sy, ws->Y, dbl_mask);
    x64_k256_fe52_cmov(sz, ws->Z, dbl_mask);

    x64_k256_fe52_set_one(one);
    x64_k256_fe52_cmov(sx, ws->Qx, z0_mask);
    x64_k256_fe52_cmov(sy, ws->Qy, z0_mask);
    x64_k256_fe52_cmov(sz, one, z0_mask);

    x64_k256_fe52_copy(ws->X, sx);
    x64_k256_fe52_copy(ws->Y, sy);
    x64_k256_fe52_copy(ws->Z, sz);
    X64_WIPE(sx);
    X64_WIPE(sy);
    X64_WIPE(sz);
}

/* Co-Z precomputation of odd multiples in 5x52:
   Given affine 4x64 Q (in standard form), populates:
     if include_p: tab[0] = P, tab[1..count-1] = 3P, 5P, ..., (2*count-1)P
     else:         tab[0..count-1] = 3P, 5P, ..., (2*count+1)P
   (each entry is 10 uint64_t = (X[5], Y[5])).
   Also populates dz[(n_add - 1) * 5] and z_out[4] (canonical 4x64 Z product to invert).
   Caller inverts z_out in 4x64, then calls x64_k256_precomp_apply_z(). */
uECC_MAYBE_UNUSED
static void x64_k256_precomp_coz(uint64_t *tab,
                                 uint64_t *dz,
                                 uint64_t z_out[4],
                                 const uint64_t Q[8],
                                 const uint64_t *initial_Z,
                                 unsigned count,
                                 int include_p) {
    x64_k256_5x52_ws ws __attribute__((aligned(64)));
    unsigned i;
    unsigned n_extra = include_p ? (count - 1u) : count;

    x64_k256_fe52_from_4x64(ws.X, Q);
    x64_k256_fe52_from_4x64(ws.Y, Q + 4);
    if (include_p) {
        x64_k256_fe52_copy(tab, ws.X);
        x64_k256_fe52_copy(tab + 5, ws.Y);
    }

    /* DBLU: (X, Y) = 2P, (Qx, Qy) = P', Z = 2*yP. */
    ws.op = X64_K256_OP_COZ_DBLU;
    x64_k256_5x52_engine(&ws);

    /* Optional initial_Z DPA blinding of 2P, P', Z for secret-key ECDH. */
    if (initial_Z) {
        uint64_t x2p[5], y2p[5], zp[5];
        x64_k256_fe52_copy(zp, ws.Z);
        x64_k256_fe52_from_4x64(ws.Z, initial_Z);
        /* Scale 2P = (X, Y) by initial_Z, saving 2P; then scale P' = (Qx, Qy) and Z *= zp. */
        ws.aux = 0ull;
        ws.op = X64_K256_OP_APPLY_ZMUL;
        x64_k256_5x52_engine(&ws);
        x64_k256_fe52_copy(x2p, ws.X);
        x64_k256_fe52_copy(y2p, ws.Y);
        x64_k256_fe52_copy(ws.X, ws.Qx);
        x64_k256_fe52_copy(ws.Y, ws.Qy);
        x64_k256_fe52_copy(ws.Qx, zp);
        ws.aux = 1ull;
        ws.op = X64_K256_OP_APPLY_ZMUL;
        x64_k256_5x52_engine(&ws);
        x64_k256_fe52_copy(ws.Qx, ws.X);
        x64_k256_fe52_copy(ws.Qy, ws.Y);
        x64_k256_fe52_copy(ws.X, x2p);
        x64_k256_fe52_copy(ws.Y, y2p);
        X64_WIPE(x2p);
        X64_WIPE(y2p);
        X64_WIPE(zp);
    }

    /* Chain Co-Z additions: cur starts at P' in (Qx, Qy), 2P in (X, Y).
       Step i produces (2i + 3)*P in (Qx, Qy) and updates 2P in (X, Y), Z *= (Qx - X). */
    for (i = 0u; i < n_extra; ++i) {
        uint64_t *dst = tab + (size_t)(include_p ? (i + 1u) : i) * 10u;
        ws.aux = 1ull;
        ws.op = X64_K256_OP_COZ_ADD;
        x64_k256_5x52_engine(&ws);
        if (i > 0u) {
            x64_k256_fe52_copy(dz + (size_t)(i - 1u) * 5u, ws.T0);
        }
        x64_k256_fe52_copy(dst, ws.Qx);
        x64_k256_fe52_copy(dst + 5, ws.Qy);
    }

    x64_k256_fe52_to_4x64(z_out, ws.Z);
    X64_WIPE(ws);
}

uECC_MAYBE_UNUSED
static void x64_k256_precomp_apply_z(uint64_t *tab,
                                     const uint64_t *dz,
                                     const uint64_t z_inv[4],
                                     unsigned count,
                                     int include_p) {
    x64_k256_5x52_ws ws __attribute__((aligned(64)));
    unsigned n_extra = include_p ? (count - 1u) : count;
    unsigned i;

    x64_k256_fe52_from_4x64(ws.Z, z_inv);
    for (i = n_extra; i-- > 0u; ) {
        uint64_t *dst = tab + (size_t)(include_p ? (i + 1u) : i) * 10u;
        x64_k256_fe52_copy(ws.X, dst);
        x64_k256_fe52_copy(ws.Y, dst + 5);
        if (i > 0u) {
            x64_k256_fe52_copy(ws.Qx, dz + (size_t)(i - 1u) * 5u);
            ws.aux = 1ull;
        } else {
            ws.aux = 0ull;
        }
        ws.op = X64_K256_OP_APPLY_ZMUL;
        x64_k256_5x52_engine(&ws);
        x64_k256_fe52_copy(dst, ws.X);
        x64_k256_fe52_copy(dst + 5, ws.Y);
    }
    X64_WIPE(ws);
}

/* Finalize Jacobian (ws->X, ws->Y) using inverted 4x64 z_inv, optional conditional
   negation of Y when neg_y != 0, and write canonical 4x64 affine point to result[8]. */
uECC_MAYBE_UNUSED
static void x64_k256_finalize_affine(uint64_t result[8],
                                     const uint64_t rx[5],
                                     const uint64_t ry[5],
                                     const uint64_t z_inv[4],
                                     uint64_t neg_y) {
    x64_k256_5x52_ws ws __attribute__((aligned(64)));
    x64_k256_fe52_copy(ws.X, rx);
    x64_k256_fe52_copy(ws.Y, ry);
    x64_k256_fe52_from_4x64(ws.Z, z_inv);
    ws.aux = 0ull;
    ws.op = X64_K256_OP_APPLY_ZMUL;
    x64_k256_5x52_engine(&ws);
    x64_k256_fe52_cneg(ws.Y, ws.Y, 1ull, neg_y);
    x64_k256_fe52_to_4x64(result, ws.X);
    x64_k256_fe52_to_4x64(result + 4, ws.Y);
    X64_WIPE(ws);
}

/* Public ECDSA verification helper: adds affine 5x52 point (px, py) (or 4x64 if from_4x64!=0)
   with optional negation and optional phi(x, y) = (beta*x, y) after *nd batched doublings. */
uECC_INLINE uECC_MAYBE_UNUSED
void x64_k256_verify_add_5x52(x64_k256_5x52_ws *ws,
                              int *z_zero,
                              int *nd,
                              const uint64_t *px,
                              const uint64_t *py,
                              int neg,
                              int apply_phi) {
    if (*z_zero) {
        x64_k256_fe52_copy(ws->X, px);
        if (neg) {
            x64_k256_fe52_negate(ws->Y, py, 1ull);
        } else {
            x64_k256_fe52_copy(ws->Y, py);
        }
        x64_k256_fe52_set_one(ws->Z);
        if (apply_phi) {
            ws->op = X64_K256_OP_MUL;
            ws->aux = 1ull;
            x64_k256_5x52_engine(ws);
        }
        *z_zero = 0;
        *nd = 0;
        return;
    }
    x64_k256_fe52_copy(ws->Qx, px);
    if (neg) {
        x64_k256_fe52_negate(ws->Qy, py, 1ull);
    } else {
        x64_k256_fe52_copy(ws->Qy, py);
    }
    ws->n_dbl = (uint64_t)(*nd);
    ws->aux = (uint64_t)(apply_phi ? 1ull : 0ull);
    ws->op = X64_K256_OP_DBL_MADD;
    x64_k256_5x52_engine(ws);
    *nd = 0;
    if (x64_k256_fe52_is_zero_var(ws->T3)) {
        if (x64_k256_fe52_is_zero_var(ws->T2)) {
            /* P == Q: ws->Qx already has Beta applied if apply_phi, ws->Qy already negated. */
            x64_k256_fe52_copy(ws->X, ws->Qx);
            x64_k256_fe52_copy(ws->Y, ws->Qy);
            x64_k256_fe52_set_one(ws->Z);
            ws->n_dbl = 1ull;
            ws->op = X64_K256_OP_DBL_N;
            x64_k256_5x52_engine(ws);
        } else {
            /* P == -Q: result is infinity. */
            *z_zero = 1;
        }
    }
}

uECC_INLINE uECC_MAYBE_UNUSED
void x64_k256_verify_add_4x64(x64_k256_5x52_ws *ws,
                              int *z_zero,
                              int *nd,
                              const uint64_t pt[8],
                              int neg,
                              int apply_phi) {
    uint64_t px[5], py[5];
    x64_k256_fe52_from_4x64(px, pt);
    x64_k256_fe52_from_4x64(py, pt + 4);
    x64_k256_verify_add_5x52(ws, z_zero, nd, px, py, neg, apply_phi);
}

#undef K52_X
#undef K52_Y
#undef K52_Z
#undef K52_QX
#undef K52_QY
#undef K52_T0
#undef K52_T1
#undef K52_T2
#undef K52_T3
#undef K52_T4
#undef K52_T5
#undef K52_T6
#undef K52_BETA
#undef K52_NDBL
#undef K52_OP
#undef K52_AUX
#undef K52_SCAL
#undef K52_MUL
#undef K52_SQR
#undef K52_ADD_C
#undef K52_MUL2_C
#undef K52_MUL3_C
#undef K52_SUB_C
#undef K52_ADD_I
#undef K52_MUL2_I
#undef K52_MUL3_I
#undef K52_SUB_I
#undef K52_MUL_SQR_BMI2
#undef K52_MUL_SQR_BASE
#undef K52_ENGINE_BODY
#undef K52_WEAK_NORM
#undef K52_CSWAP_ONE
#undef K52_SQ_N
#undef K52_COZ_ADD_BODY
#undef K52_COZ_ADDC_BODY

#endif /* uECC_USE_X64_K256_5X52 */
#endif /* _UECC_ASM_X64_K256_5X52_H_ */
