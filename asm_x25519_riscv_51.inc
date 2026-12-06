/* Copyright 2026, Kenneth MacKay. Licensed under the BSD 2-clause license. */

/* Constant-time 5x51-bit redundant-limb F_{2^255-19} engine for RV64IM(C)
   (enabled by uECC_RV_REDUNDANT=1 at optimization level >= 1).
   Eliminates carry-chain overhead in add/sub/addsub/mul121665/sq/sq_n across
   X25519 Montgomery ladder, fixed-base comb, Ed25519 signing, and Ed25519 verify.
   Uses only base RV64IM(C) instructions (no s0/fp, sp, ra, gp, tp clobbers).
   Included by x25519.inc. */

#ifndef _UECC_ASM_X25519_RISCV_51_H_
#define _UECC_ASM_X25519_RISCV_51_H_

#if uECC_RV_REDUNDANT && uECC_IS_RISCV64_ASM && (uECC_OPTIMIZATION_LEVEL >= 1)

#define RV64_FE51_MASK  0x0007FFFFFFFFFFFFull
/* 2*p and 4*p limb biases for branchless carryless subtraction in 5x51. */
#define RV64_FE51_2P0   0x000FFFFFFFFFFFDAull
#define RV64_FE51_2P1   0x000FFFFFFFFFFFFEull
#define RV64_FE51_4P0   0x001FFFFFFFFFFFB4ull
#define RV64_FE51_4P1   0x001FFFFFFFFFFFFCull

/* ============================================================================
   Core 5x51 RV64IM inline-asm field kernels (zero stack spills, alias-safe)
   ============================================================================ */

#define uECC_RV64_FE51_MAC(a, b) \
    "mul   t2, " a ", " b " \n\t" \
    "mulhu t3, " a ", " b " \n\t" \
    "add   t0, t0, t2 \n\t" \
    "sltu  t4, t0, t2 \n\t" \
    "add   t1, t1, t3 \n\t" \
    "add   t1, t1, t4 \n\t"

#define uECC_RV64_FE51_FIRST_C(a, b) \
    "mul   t0, " a ", " b " \n\t" \
    "mulhu t1, " a ", " b " \n\t" \
    "add   t0, t0, a7 \n\t" \
    "sltu  t4, t0, a7 \n\t" \
    "add   t1, t1, t4 \n\t"

#define uECC_RV64_FE51_EXTRACT(dst) \
    "and   " dst ", t0, t5 \n\t" \
    "srli  a7, t0, 51 \n\t" \
    "slli  t2, t1, 13 \n\t" \
    "or    a7, a7, t2 \n\t"

/* Constant-time 5x51 field multiplication: r = a * b mod (2^255 - 19).
   Requires input limbs a[i], b[i] < 2^54 (max col0 < 77 * 2^108 < 2^114.3,
   carry4 < 5 * 2^57, 19*carry4 + r0 < 2^64).
   Output limbs: r0,r2,r3,r4 < 2^51, r1 < 2^51 + 2^13.
   Alias-safe for any overlap between r, a, and b. Zero stack spills. */
uECC_NOINLINE static void rv64_fe51_mul(uint64_t r[5],
                                        const uint64_t a[5],
                                        const uint64_t b[5]) {
    register uint64_t *a0 __asm__("a0") = r;
    register const uint64_t *a1 __asm__("a1") = a;
    register const uint64_t *a2 __asm__("a2") = b;
    __asm__ volatile (
        "ld    s1, 0(a1) \n\t"
        "ld    s2, 8(a1) \n\t"
        "ld    s3, 16(a1) \n\t"
        "ld    s4, 24(a1) \n\t"
        "ld    s5, 32(a1) \n\t"
        "ld    s6, 0(a2) \n\t"
        "ld    s7, 8(a2) \n\t"
        "ld    s8, 16(a2) \n\t"
        "ld    s9, 24(a2) \n\t"
        "ld    s10, 32(a2) \n\t"
        "li    t6, 19 \n\t"
        "mul   a1, s7, t6 \n\t"     /* b1 * 19 */
        "mul   a2, s8, t6 \n\t"     /* b2 * 19 */
        "mul   a3, s9, t6 \n\t"     /* b3 * 19 */
        "mul   a4, s10, t6 \n\t"    /* b4 * 19 */
        "li    t5, -1 \n\t"
        "srli  t5, t5, 13 \n\t"     /* MASK51 */
        /* Col 0: a0*b0 + a1*b4_19 + a2*b3_19 + a3*b2_19 + a4*b1_19 */
        "mul   t0, s1, s6 \n\t"
        "mulhu t1, s1, s6 \n\t"
        uECC_RV64_FE51_MAC("s2", "a4")
        uECC_RV64_FE51_MAC("s3", "a3")
        uECC_RV64_FE51_MAC("s4", "a2")
        uECC_RV64_FE51_MAC("s5", "a1")
        uECC_RV64_FE51_EXTRACT("a5")
        /* Col 1: carry + a0*b1 + a1*b0 + a2*b4_19 + a3*b3_19 + a4*b2_19 */
        uECC_RV64_FE51_FIRST_C("s1", "s7")
        uECC_RV64_FE51_MAC("s2", "s6")
        uECC_RV64_FE51_MAC("s3", "a4")
        uECC_RV64_FE51_MAC("s4", "a3")
        uECC_RV64_FE51_MAC("s5", "a2")
        uECC_RV64_FE51_EXTRACT("a6")
        /* Col 2: carry + a0*b2 + a1*b1 + a2*b0 + a3*b4_19 + a4*b3_19 */
        uECC_RV64_FE51_FIRST_C("s1", "s8")
        uECC_RV64_FE51_MAC("s2", "s7")
        uECC_RV64_FE51_MAC("s3", "s6")
        uECC_RV64_FE51_MAC("s4", "a4")
        uECC_RV64_FE51_MAC("s5", "a3")
        uECC_RV64_FE51_EXTRACT("t3")
        "sd    t3, 16(a0) \n\t"
        /* Col 3: carry + a0*b3 + a1*b2 + a2*b1 + a3*b0 + a4*b4_19 */
        uECC_RV64_FE51_FIRST_C("s1", "s9")
        uECC_RV64_FE51_MAC("s2", "s8")
        uECC_RV64_FE51_MAC("s3", "s7")
        uECC_RV64_FE51_MAC("s4", "s6")
        uECC_RV64_FE51_MAC("s5", "a4")
        uECC_RV64_FE51_EXTRACT("t3")
        "sd    t3, 24(a0) \n\t"
        /* Col 4: carry + a0*b4 + a1*b3 + a2*b2 + a3*b1 + a4*b0 */
        uECC_RV64_FE51_FIRST_C("s1", "s10")
        uECC_RV64_FE51_MAC("s2", "s9")
        uECC_RV64_FE51_MAC("s3", "s8")
        uECC_RV64_FE51_MAC("s4", "s7")
        uECC_RV64_FE51_MAC("s5", "s6")
        uECC_RV64_FE51_EXTRACT("t3")
        "sd    t3, 32(a0) \n\t"
        /* Wrap carry4 * 19 into r0, carry into r1 */
        "mul   t2, a7, t6 \n\t"
        "add   a5, a5, t2 \n\t"
        "srli  t2, a5, 51 \n\t"
        "and   a5, a5, t5 \n\t"
        "add   a6, a6, t2 \n\t"
        "sd    a5, 0(a0) \n\t"
        "sd    a6, 8(a0) \n\t"
        : "+r" (a0), "+r" (a1), "+r" (a2)
        :
        : "a3", "a4", "a5", "a6", "a7",
          "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10",
          "memory"
    );
}

/* Constant-time 5x51 field squaring: r = a^2 mod (2^255 - 19).
   15 products (3 per column). Input limbs a[i] < 2^54.
   Alias-safe for r == a. Zero stack spills. */
uECC_NOINLINE static void rv64_fe51_sq(uint64_t r[5], const uint64_t a[5]) {
    register uint64_t *a0 __asm__("a0") = r;
    register const uint64_t *a1 __asm__("a1") = a;
    __asm__ volatile (
        "ld    s1, 0(a1) \n\t"
        "ld    s2, 8(a1) \n\t"
        "ld    s3, 16(a1) \n\t"
        "ld    s4, 24(a1) \n\t"
        "ld    s5, 32(a1) \n\t"
        "li    t6, 19 \n\t"
        "slli  a1, s1, 1 \n\t"      /* 2*a0 */
        "slli  a2, s2, 1 \n\t"      /* 2*a1 */
        "mul   s6, s4, t6 \n\t"     /* 19*a3 */
        "slli  s7, s6, 1 \n\t"      /* 38*a3 */
        "mul   s8, s5, t6 \n\t"     /* 19*a4 */
        "mul   a3, s2, t6 \n\t"
        "slli  a3, a3, 1 \n\t"      /* 38*a1 */
        "mul   a4, s3, t6 \n\t"
        "slli  a4, a4, 1 \n\t"      /* 38*a2 */
        "li    t5, -1 \n\t"
        "srli  t5, t5, 13 \n\t"     /* MASK51 */
        /* Col 0: a0*a0 + 38*a1*a4 + 38*a2*a3 */
        "mul   t0, s1, s1 \n\t"
        "mulhu t1, s1, s1 \n\t"
        uECC_RV64_FE51_MAC("a3", "s5")
        uECC_RV64_FE51_MAC("a4", "s4")
        uECC_RV64_FE51_EXTRACT("a5")
        /* Col 1: carry + 2*a0*a1 + 38*a2*a4 + 19*a3*a3 */
        uECC_RV64_FE51_FIRST_C("a1", "s2")
        uECC_RV64_FE51_MAC("a4", "s5")
        uECC_RV64_FE51_MAC("s6", "s4")
        uECC_RV64_FE51_EXTRACT("a6")
        /* Col 2: carry + 2*a0*a2 + a1*a1 + 38*a3*a4 */
        uECC_RV64_FE51_FIRST_C("a1", "s3")
        uECC_RV64_FE51_MAC("s2", "s2")
        uECC_RV64_FE51_MAC("s7", "s5")
        uECC_RV64_FE51_EXTRACT("t3")
        "sd    t3, 16(a0) \n\t"
        /* Col 3: carry + 2*a0*a3 + 2*a1*a2 + 19*a4*a4 */
        uECC_RV64_FE51_FIRST_C("a1", "s4")
        uECC_RV64_FE51_MAC("a2", "s3")
        uECC_RV64_FE51_MAC("s8", "s5")
        uECC_RV64_FE51_EXTRACT("t3")
        "sd    t3, 24(a0) \n\t"
        /* Col 4: carry + 2*a0*a4 + 2*a1*a3 + a2*a2 */
        uECC_RV64_FE51_FIRST_C("a1", "s5")
        uECC_RV64_FE51_MAC("a2", "s4")
        uECC_RV64_FE51_MAC("s3", "s3")
        uECC_RV64_FE51_EXTRACT("t3")
        "sd    t3, 32(a0) \n\t"
        /* Wrap carry4 * 19 into r0, carry into r1 */
        "mul   t2, a7, t6 \n\t"
        "add   a5, a5, t2 \n\t"
        "srli  t2, a5, 51 \n\t"
        "and   a5, a5, t5 \n\t"
        "add   a6, a6, t2 \n\t"
        "sd    a5, 0(a0) \n\t"
        "sd    a6, 8(a0) \n\t"
        : "+r" (a0), "+r" (a1)
        :
        : "a2", "a3", "a4", "a5", "a6", "a7",
          "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "memory"
    );
}

#if !uECC_X25519_USE_SAFEGCD || uECC_SUPPORTS_ed25519
/* Register-resident repeated squaring: r = a^(2^n) mod (2^255 - 19), n >= 1.
   Zero memory traffic between squaring iterations. Alias-safe for r == a. */
uECC_NOINLINE static void rv64_fe51_sq_n(uint64_t r[5],
                                         const uint64_t a[5],
                                         unsigned n) {
    register uint64_t *a0 __asm__("a0") = r;
    register const uint64_t *a1 __asm__("a1") = a;
    register uint64_t a2 __asm__("a2") = (uint64_t)n;
    __asm__ volatile (
        "ld    s1, 0(a1) \n\t"
        "ld    s2, 8(a1) \n\t"
        "ld    s3, 16(a1) \n\t"
        "ld    s4, 24(a1) \n\t"
        "ld    s5, 32(a1) \n\t"
        "mv    s9, a2 \n\t"
        "li    t6, 19 \n\t"
        "li    t5, -1 \n\t"
        "srli  t5, t5, 13 \n\t"     /* MASK51 */
        "1: \n\t"
        "slli  a1, s1, 1 \n\t"      /* 2*a0 */
        "slli  a2, s2, 1 \n\t"      /* 2*a1 */
        "mul   s6, s4, t6 \n\t"     /* 19*a3 */
        "slli  s7, s6, 1 \n\t"      /* 38*a3 */
        "mul   s8, s5, t6 \n\t"     /* 19*a4 */
        "mul   a3, s2, t6 \n\t"
        "slli  a3, a3, 1 \n\t"      /* 38*a1 */
        "mul   a4, s3, t6 \n\t"
        "slli  a4, a4, 1 \n\t"      /* 38*a2 */
        /* Col 0 */
        "mul   t0, s1, s1 \n\t"
        "mulhu t1, s1, s1 \n\t"
        uECC_RV64_FE51_MAC("a3", "s5")
        uECC_RV64_FE51_MAC("a4", "s4")
        uECC_RV64_FE51_EXTRACT("a5")
        /* Col 1 */
        uECC_RV64_FE51_FIRST_C("a1", "s2")
        uECC_RV64_FE51_MAC("a4", "s5")
        uECC_RV64_FE51_MAC("s6", "s4")
        uECC_RV64_FE51_EXTRACT("a6")
        /* Col 2 -> r2 in s6 */
        uECC_RV64_FE51_FIRST_C("a1", "s3")
        uECC_RV64_FE51_MAC("s2", "s2")
        uECC_RV64_FE51_MAC("s7", "s5")
        uECC_RV64_FE51_EXTRACT("s6")
        /* Col 3 -> r3 in s7 */
        uECC_RV64_FE51_FIRST_C("a1", "s4")
        uECC_RV64_FE51_MAC("a2", "s3")
        uECC_RV64_FE51_MAC("s8", "s5")
        uECC_RV64_FE51_EXTRACT("s7")
        /* Col 4 -> r4 in s5 */
        uECC_RV64_FE51_FIRST_C("a1", "s5")
        uECC_RV64_FE51_MAC("a2", "s4")
        uECC_RV64_FE51_MAC("s3", "s3")
        uECC_RV64_FE51_EXTRACT("s5")
        /* Wrap carry4 * 19 into r0, carry into r1 */
        "mul   t2, a7, t6 \n\t"
        "add   a5, a5, t2 \n\t"
        "srli  t2, a5, 51 \n\t"
        "and   s1, a5, t5 \n\t"
        "add   s2, a6, t2 \n\t"
        "mv    s3, s6 \n\t"
        "mv    s4, s7 \n\t"
        "addi  s9, s9, -1 \n\t"
        "bnez  s9, 1b \n\t"
        "sd    s1, 0(a0) \n\t"
        "sd    s2, 8(a0) \n\t"
        "sd    s3, 16(a0) \n\t"
        "sd    s4, 24(a0) \n\t"
        "sd    s5, 32(a0) \n\t"
        : "+r" (a0), "+r" (a1), "+r" (a2)
        :
        : "a3", "a4", "a5", "a6", "a7",
          "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
          "memory"
    );
}
#endif /* !uECC_X25519_USE_SAFEGCD || uECC_SUPPORTS_ed25519 */

#undef uECC_RV64_FE51_MAC
#undef uECC_RV64_FE51_FIRST_C
#undef uECC_RV64_FE51_EXTRACT

/* ============================================================================
   Inline 5x51 arithmetic helpers (zero carry-chain overhead)
   ============================================================================ */

uECC_INLINE void rv64_fe51_from4x64(uint64_t h[5], const uint64_t w[4]) {
    uint64_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    uint64_t top = w3 >> 63;
    h[0] = (w0 & RV64_FE51_MASK) + top * 19ull;
    h[1] = ((w0 >> 51) | (w1 << 13)) & RV64_FE51_MASK;
    h[2] = ((w1 >> 38) | (w2 << 26)) & RV64_FE51_MASK;
    h[3] = ((w2 >> 25) | (w3 << 39)) & RV64_FE51_MASK;
    h[4] = (w3 >> 12) & RV64_FE51_MASK;
}

/* Constant-time canonical reduction to [0, 2^255 - 20] and packing into 4x64. */
uECC_NOINLINE static void rv64_fe51_to4x64(uint64_t w[4], const uint64_t h[5]) {
    uint64_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4];
    uint64_t c, q;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    c = h1 >> 51; h1 &= RV64_FE51_MASK; h2 += c;
    c = h2 >> 51; h2 &= RV64_FE51_MASK; h3 += c;
    c = h3 >> 51; h3 &= RV64_FE51_MASK; h4 += c;
    c = h4 >> 51; h4 &= RV64_FE51_MASK; h0 += c * 19ull;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    c = h1 >> 51; h1 &= RV64_FE51_MASK; h2 += c;
    c = h2 >> 51; h2 &= RV64_FE51_MASK; h3 += c;
    c = h3 >> 51; h3 &= RV64_FE51_MASK; h4 += c;
    c = h4 >> 51; h4 &= RV64_FE51_MASK; h0 += c * 19ull;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    /* Canonical CT reduction mod (2^255 - 19): q = 1 iff value >= 2^255 - 19. */
    q = (h0 + 19ull) >> 51;
    q = (h1 + q) >> 51;
    q = (h2 + q) >> 51;
    q = (h3 + q) >> 51;
    q = (h4 + q) >> 51;
    h0 += 19ull * q;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    c = h1 >> 51; h1 &= RV64_FE51_MASK; h2 += c;
    c = h2 >> 51; h2 &= RV64_FE51_MASK; h3 += c;
    c = h3 >> 51; h3 &= RV64_FE51_MASK; h4 += c;
    h4 &= RV64_FE51_MASK;
    w[0] = h0 | (h1 << 51);
    w[1] = (h1 >> 13) | (h2 << 38);
    w[2] = (h2 >> 26) | (h3 << 25);
    w[3] = (h3 >> 39) | (h4 << 12);
}

uECC_INLINE void rv64_fe51_add(uint64_t r[5], const uint64_t a[5], const uint64_t b[5]) {
    r[0] = a[0] + b[0];
    r[1] = a[1] + b[1];
    r[2] = a[2] + b[2];
    r[3] = a[3] + b[3];
    r[4] = a[4] + b[4];
}

/* Subtraction with 2*p bias: requires b[i] < 2 * (2^51 - 19). */
uECC_INLINE void rv64_fe51_sub2(uint64_t r[5], const uint64_t a[5], const uint64_t b[5]) {
    r[0] = (a[0] + RV64_FE51_2P0) - b[0];
    r[1] = (a[1] + RV64_FE51_2P1) - b[1];
    r[2] = (a[2] + RV64_FE51_2P1) - b[2];
    r[3] = (a[3] + RV64_FE51_2P1) - b[3];
    r[4] = (a[4] + RV64_FE51_2P1) - b[4];
}

/* Subtraction with 4*p bias: requires b[i] < 4 * (2^51 - 19) (safe for unreduced sums/doubles). */
uECC_INLINE void rv64_fe51_sub4(uint64_t r[5], const uint64_t a[5], const uint64_t b[5]) {
    r[0] = (a[0] + RV64_FE51_4P0) - b[0];
    r[1] = (a[1] + RV64_FE51_4P1) - b[1];
    r[2] = (a[2] + RV64_FE51_4P1) - b[2];
    r[3] = (a[3] + RV64_FE51_4P1) - b[3];
    r[4] = (a[4] + RV64_FE51_4P1) - b[4];
}

/* Single-load addsub with 2*p bias on diff. Alias-safe for any overlap. */
uECC_INLINE void rv64_fe51_addsub2(uint64_t sum[5], uint64_t diff[5],
                                   const uint64_t a[5], const uint64_t b[5]) {
    uint64_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
    uint64_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4];
    sum[0] = a0 + b0; diff[0] = (a0 + RV64_FE51_2P0) - b0;
    sum[1] = a1 + b1; diff[1] = (a1 + RV64_FE51_2P1) - b1;
    sum[2] = a2 + b2; diff[2] = (a2 + RV64_FE51_2P1) - b2;
    sum[3] = a3 + b3; diff[3] = (a3 + RV64_FE51_2P1) - b3;
    sum[4] = a4 + b4; diff[4] = (a4 + RV64_FE51_2P1) - b4;
}

/* Negation with 2*p bias + 1-pass carry so output limbs < 2^51 + 1. */
uECC_INLINE void rv64_fe51_neg_norm(uint64_t r[5], const uint64_t a[5]) {
    uint64_t h0 = RV64_FE51_2P0 - a[0];
    uint64_t h1 = RV64_FE51_2P1 - a[1];
    uint64_t h2 = RV64_FE51_2P1 - a[2];
    uint64_t h3 = RV64_FE51_2P1 - a[3];
    uint64_t h4 = RV64_FE51_2P1 - a[4];
    uint64_t c;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    c = h1 >> 51; h1 &= RV64_FE51_MASK; h2 += c;
    c = h2 >> 51; h2 &= RV64_FE51_MASK; h3 += c;
    c = h3 >> 51; h3 &= RV64_FE51_MASK; h4 += c;
    c = h4 >> 51; h4 &= RV64_FE51_MASK; h0 += c * 19ull;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    r[0] = h0; r[1] = h1; r[2] = h2; r[3] = h3; r[4] = h4;
}

#if uECC_SUPPORTS_x25519
/* Fused r = aa + 121665 * e mod (2^255 - 19).
   Input bounds: e[i] < 4 * 2^51, aa[i] < 2 * 2^51.
   Output bounds: r0,r2,r3,r4 < 2^51, r1 < 2^51 + 2. Alias-safe. */
#define uECC_RV64_FE51_M121_STEP(er, aar) \
    "add   " aar ", " aar ", t3 \n\t" \
    "mul   t0, " er ", t6 \n\t" \
    "mulhu t1, " er ", t6 \n\t" \
    "add   t0, t0, " aar " \n\t" \
    "sltu  t2, t0, " aar " \n\t" \
    "add   t1, t1, t2 \n\t" \
    "and   " aar ", t0, t5 \n\t" \
    "srli  t3, t0, 51 \n\t" \
    "slli  t1, t1, 13 \n\t" \
    "or    t3, t3, t1 \n\t"

uECC_NOINLINE static void rv64_fe51_mul121665_add(uint64_t r[5],
                                                  const uint64_t e[5],
                                                  const uint64_t aa[5]) {
    register uint64_t *a0 __asm__("a0") = r;
    register const uint64_t *a1 __asm__("a1") = e;
    register const uint64_t *a2 __asm__("a2") = aa;
    __asm__ volatile (
        "ld    a3, 0(a1) \n\t"
        "ld    a4, 8(a1) \n\t"
        "ld    a5, 16(a1) \n\t"
        "ld    a6, 24(a1) \n\t"
        "ld    a7, 32(a1) \n\t"
        "ld    s1, 0(a2) \n\t"
        "ld    s2, 8(a2) \n\t"
        "ld    s3, 16(a2) \n\t"
        "ld    s4, 24(a2) \n\t"
        "ld    s5, 32(a2) \n\t"
        "li    t5, -1 \n\t"
        "srli  t5, t5, 13 \n\t"
        "li    t6, 121665 \n\t"
        "mul   t0, a3, t6 \n\t"
        "mulhu t1, a3, t6 \n\t"
        "add   t0, t0, s1 \n\t"
        "sltu  t2, t0, s1 \n\t"
        "add   t1, t1, t2 \n\t"
        "and   s1, t0, t5 \n\t"
        "srli  t3, t0, 51 \n\t"
        "slli  t1, t1, 13 \n\t"
        "or    t3, t3, t1 \n\t"
        uECC_RV64_FE51_M121_STEP("a4", "s2")
        uECC_RV64_FE51_M121_STEP("a5", "s3")
        uECC_RV64_FE51_M121_STEP("a6", "s4")
        uECC_RV64_FE51_M121_STEP("a7", "s5")
        "li    t6, 19 \n\t"
        "mul   t2, t3, t6 \n\t"
        "add   s1, s1, t2 \n\t"
        "srli  t2, s1, 51 \n\t"
        "and   s1, s1, t5 \n\t"
        "add   s2, s2, t2 \n\t"
        "sd    s1, 0(a0) \n\t"
        "sd    s2, 8(a0) \n\t"
        "sd    s3, 16(a0) \n\t"
        "sd    s4, 24(a0) \n\t"
        "sd    s5, 32(a0) \n\t"
        : "+r" (a0), "+r" (a1), "+r" (a2)
        :
        : "a3", "a4", "a5", "a6", "a7",
          "t0", "t1", "t2", "t3", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5",
          "memory"
    );
}
#undef uECC_RV64_FE51_M121_STEP

#if !uECC_X25519_COMB
/* Carryless 5x51 multiply by 9 for X25519 base_is_9 ladder (zero muls). */
uECC_INLINE void rv64_fe51_mul9(uint64_t r[5], const uint64_t a[5]) {
    uint64_t h0 = (a[0] << 3) + a[0];
    uint64_t h1 = (a[1] << 3) + a[1];
    uint64_t h2 = (a[2] << 3) + a[2];
    uint64_t h3 = (a[3] << 3) + a[3];
    uint64_t h4 = (a[4] << 3) + a[4];
    uint64_t c;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    c = h1 >> 51; h1 &= RV64_FE51_MASK; h2 += c;
    c = h2 >> 51; h2 &= RV64_FE51_MASK; h3 += c;
    c = h3 >> 51; h3 &= RV64_FE51_MASK; h4 += c;
    c = h4 >> 51; h4 &= RV64_FE51_MASK; h0 += c * 19ull;
    c = h0 >> 51; h0 &= RV64_FE51_MASK; h1 += c;
    r[0] = h0; r[1] = h1; r[2] = h2; r[3] = h3; r[4] = h4;
}
#endif

uECC_INLINE void rv64_fe51_cswap(uint64_t a[5], uint64_t b[5], uint64_t swap) {
    uint64_t m = (uint64_t)0 - swap;
    uint64_t t;
    uECC_BARRIER_R(m);
    t = (a[0] ^ b[0]) & m; a[0] ^= t; b[0] ^= t;
    t = (a[1] ^ b[1]) & m; a[1] ^= t; b[1] ^= t;
    t = (a[2] ^ b[2]) & m; a[2] ^= t; b[2] ^= t;
    t = (a[3] ^ b[3]) & m; a[3] ^= t; b[3] ^= t;
    t = (a[4] ^ b[4]) & m; a[4] ^= t; b[4] ^= t;
}

#if uECC_X25519_PTR_SWAP
uECC_INLINE void rv64_fe51_ptr_cswap(uint64_t **a, uint64_t **b, uint64_t swap) {
    uintptr_t mask = (uintptr_t)-(intptr_t)swap;
    uintptr_t pa = (uintptr_t)(*a);
    uintptr_t pb = (uintptr_t)(*b);
    uintptr_t diff = (pa ^ pb) & mask;
    uECC_BARRIER_R(diff);
    *a = (uint64_t *)(pa ^ diff);
    *b = (uint64_t *)(pb ^ diff);
}
#endif

uECC_INLINE void rv64_x25519_dbl_51(uint64_t x_out[5], uint64_t z_out[5],
                                    const uint64_t x_in[5], const uint64_t z_in[5],
                                    uint64_t t0[5], uint64_t t1[5]) {
    rv64_fe51_addsub2(t0, t1, x_in, z_in);
    rv64_fe51_sq(t0, t0);            /* AA */
    rv64_fe51_sq(t1, t1);            /* BB */
    rv64_fe51_mul(x_out, t0, t1);    /* x_out = AA * BB */
    rv64_fe51_sub2(t1, t0, t1);      /* E = AA - BB */
    rv64_fe51_mul121665_add(t0, t1, t0); /* AA + 121665 * E */
    rv64_fe51_mul(z_out, t1, t0);    /* z_out = E * (AA + 121665 * E) */
}

/* Complete constant-time 5x51 X25519 Montgomery ladder on RV64IM. */
uECC_NOINLINE static void rv64_x25519_ladder_51(uint64_t x2_out[4],
                                                uint64_t z2_out[4],
                                                const uint64_t x1_in[4],
                                                const uint64_t z3_in[4],
                                                const uint8_t k[32],
                                                int base_is_9) {
    uint64_t x1[5], xz0[10], xz1[10], t0[5], t1[5];
#if uECC_X25519_PTR_SWAP
    uint64_t *pxz0 = xz0;
    uint64_t *pxz1 = xz1;
    #define RV51_X2 (pxz0)
    #define RV51_Z2 (pxz0 + 5)
    #define RV51_X3 (pxz1)
    #define RV51_Z3 (pxz1 + 5)
#else
    #define RV51_X2 (xz0)
    #define RV51_Z2 (xz0 + 5)
    #define RV51_X3 (xz1)
    #define RV51_Z3 (xz1 + 5)
#endif
    uint64_t swap;
    int t;
#if uECC_X25519_COMB
    (void)base_is_9;
#endif

    rv64_fe51_from4x64(x1, x1_in);
    rv64_fe51_from4x64(RV51_Z3, z3_in);
    rv64_fe51_mul(RV51_X3, x1, RV51_Z3);

    /* Bit 254 is always 1 (clamped): R0 = (x1*z, z) in (X3, Z3), R1 = 2*P in (X2, Z2). */
    rv64_x25519_dbl_51(RV51_X2, RV51_Z2, RV51_X3, RV51_Z3, t0, t1);
    swap = 1ull;

    for (t = 253; t >= 3; --t) {
        uint64_t kt = (uint64_t)((k[t >> 3] >> (t & 7)) & 1u);
        swap ^= kt;
#if uECC_X25519_PTR_SWAP
        rv64_fe51_ptr_cswap(&pxz0, &pxz1, swap);
#else
        rv64_fe51_cswap(RV51_X2, RV51_X3, swap);
        rv64_fe51_cswap(RV51_Z2, RV51_Z3, swap);
#endif
        swap = kt;

        /* A = X2+Z2 (t0), B = X2-Z2 (t1), C = X3+Z3 (X3), D = X3-Z3 (Z3) */
        rv64_fe51_addsub2(t0, t1, RV51_X2, RV51_Z2);
        rv64_fe51_addsub2(RV51_X3, RV51_Z3, RV51_X3, RV51_Z3);
        rv64_fe51_mul(RV51_Z3, RV51_Z3, t0); /* DA = D * A */
        rv64_fe51_mul(RV51_X3, RV51_X3, t1); /* CB = C * B */
        rv64_fe51_sq(t0, t0);                /* AA = A^2 */
        rv64_fe51_sq(t1, t1);                /* BB = B^2 */
        rv64_fe51_mul(RV51_X2, t0, t1);      /* X2' = AA * BB */
        rv64_fe51_sub2(t1, t0, t1);          /* E = AA - BB */
        rv64_fe51_mul121665_add(t0, t1, t0); /* AA + 121665 * E */
        rv64_fe51_mul(RV51_Z2, t1, t0);      /* Z2' = E * (AA + 121665 * E) */
        rv64_fe51_addsub2(t0, t1, RV51_Z3, RV51_X3); /* DA+CB, DA-CB */
        rv64_fe51_sq(RV51_X3, t0);           /* X3' = (DA + CB)^2 */
        rv64_fe51_sq(t1, t1);                /* (DA - CB)^2 */
#if !uECC_X25519_COMB
        if (base_is_9) {
            rv64_fe51_mul9(RV51_Z3, t1);
        } else
#endif
        {
            rv64_fe51_mul(RV51_Z3, t1, x1);  /* Z3' = x1 * (DA - CB)^2 */
        }
    }

    /* Final swap before the 3 trailing zero bits (clamped k[0] & 7 == 0). */
#if uECC_X25519_PTR_SWAP
    rv64_fe51_ptr_cswap(&pxz0, &pxz1, swap);
#else
    rv64_fe51_cswap(RV51_X2, RV51_X3, swap);
    rv64_fe51_cswap(RV51_Z2, RV51_Z3, swap);
#endif
    rv64_x25519_dbl_51(RV51_X2, RV51_Z2, RV51_X2, RV51_Z2, t0, t1);
    rv64_x25519_dbl_51(RV51_X2, RV51_Z2, RV51_X2, RV51_Z2, t0, t1);
    rv64_x25519_dbl_51(RV51_X2, RV51_Z2, RV51_X2, RV51_Z2, t0, t1);

    rv64_fe51_to4x64(x2_out, RV51_X2);
    rv64_fe51_to4x64(z2_out, RV51_Z2);

#undef RV51_X2
#undef RV51_Z2
#undef RV51_X3
#undef RV51_Z3
}
#endif /* uECC_SUPPORTS_x25519 */

#if !uECC_X25519_USE_SAFEGCD || uECC_SUPPORTS_ed25519
/* Fast 5x51 addition chain z^(2^250 - 1) and optional z^11 using zero-spill rv64_fe51_sq_n. */
uECC_NOINLINE static void rv64_fe51_pow250m1(uint64_t out250[4],
                                             uint64_t *out11,
                                             const uint64_t z_in[4]) {
    uint64_t z[5], t0[5], t1[5], t2[5];
    rv64_fe51_from4x64(z, z_in);
    rv64_fe51_sq(t0, z);               /* z^2 */
    rv64_fe51_sq_n(t1, t0, 2u);        /* z^8 */
    rv64_fe51_mul(t1, t1, z);          /* z^9 */
    rv64_fe51_mul(t0, t0, t1);         /* z^11 */
    if (out11) {
        rv64_fe51_to4x64(out11, t0);
    }
    rv64_fe51_sq(t2, t0);              /* z^22 */
    rv64_fe51_mul(t1, t1, t2);         /* z^(2^5 - 1) */
    rv64_fe51_sq_n(t0, t1, 5u);
    rv64_fe51_mul(t1, t0, t1);         /* z^(2^10 - 1) */
    rv64_fe51_sq_n(t0, t1, 10u);
    rv64_fe51_mul(t0, t0, t1);         /* z^(2^20 - 1) */
    rv64_fe51_sq_n(t2, t0, 20u);
    rv64_fe51_mul(t0, t2, t0);         /* z^(2^40 - 1) */
    rv64_fe51_sq_n(t0, t0, 10u);
    rv64_fe51_mul(t1, t0, t1);         /* z^(2^50 - 1) */
    rv64_fe51_sq_n(t0, t1, 50u);
    rv64_fe51_mul(t0, t0, t1);         /* z^(2^100 - 1) */
    rv64_fe51_sq_n(t2, t0, 100u);
    rv64_fe51_mul(t0, t2, t0);         /* z^(2^200 - 1) */
    rv64_fe51_sq_n(t0, t0, 50u);
    rv64_fe51_mul(t2, t0, t1);         /* z^(2^250 - 1) */
    rv64_fe51_to4x64(out250, t2);
}
#endif /* !uECC_X25519_USE_SAFEGCD || uECC_SUPPORTS_ed25519 */

/* ============================================================================
   5x51 Twisted Edwards point arithmetic (for X25519 comb & Ed25519)
   ============================================================================ */
#if uECC_X25519_COMB || uECC_SUPPORTS_ed25519

typedef struct {
    uint64_t X[5], Y[5], Z[5], T[5];
} rv64_ed51_pt;

typedef struct {
    uint64_t yp[5], ym[5], d2xy[5];
} rv64_ed51_niels;

typedef struct {
    uint64_t yp[5], ym[5], Z[5], d2t[5];
} rv64_ed51_cached;

/* Extended Edwards point doubling (dbl-2008-hwcd, a = -1): 4S + 3M (or 4M with need_T). */
uECC_NOINLINE static void rv64_ed51_dbl(rv64_ed51_pt *P, int need_T) {
    uint64_t XX[5], YY[5], AA[5], B[5], Y3[5], Z3[5], X3[5], T3[5];
    rv64_fe51_sq(XX, P->X);            /* XX = X^2 */
    rv64_fe51_sq(YY, P->Y);            /* YY = Y^2 */
    rv64_fe51_add(AA, P->X, P->Y);     /* X + Y */
    rv64_fe51_sq(AA, AA);              /* AA = (X + Y)^2 */
    rv64_fe51_sq(B, P->Z);             /* Z^2 */
    B[0] <<= 1; B[1] <<= 1; B[2] <<= 1; B[3] <<= 1; B[4] <<= 1; /* B = 2 * Z^2 */
    rv64_fe51_addsub2(Y3, Z3, YY, XX); /* Y3 = YY + XX (< 2.002*2^51), Z3 = YY - XX (< 3.001*2^51) */
    rv64_fe51_sub4(X3, AA, Y3);        /* X3 = AA - Y3 (< 5.001*2^51 < 2^54) */
    rv64_fe51_sub4(T3, B, Z3);         /* T3 = B - Z3 (< 6.002*2^51 < 2^54) */
    rv64_fe51_mul(P->X, X3, T3);       /* X' = X3 * T3 */
    if (need_T) {
        rv64_fe51_mul(P->T, X3, Y3);   /* T' = X3 * Y3 */
    }
    rv64_fe51_mul(P->Y, Y3, Z3);       /* Y' = Y3 * Z3 */
    rv64_fe51_mul(P->Z, Z3, T3);       /* Z' = Z3 * T3 */
}

/* Mixed extended + affine Niels addition (madd-2008-hwcd-3): 7M (or 6M if !need_T). */
uECC_MAYBE_UNUSED uECC_NOINLINE static void rv64_ed51_add_niels(rv64_ed51_pt *P,
                                              const rv64_ed51_niels *N,
                                              int need_T,
                                              int need_X) {
    uint64_t A[5], B[5], C[5], D[5], E[5], F[5], G[5], H[5];
    rv64_fe51_addsub2(B, A, P->Y, P->X); /* B = Y+X, A = Y-X */
    rv64_fe51_mul(A, A, N->ym);          /* A = (Y-X)*(y-x) */
    rv64_fe51_mul(B, B, N->yp);          /* B = (Y+X)*(y+x) */
    rv64_fe51_mul(C, P->T, N->d2xy);     /* C = T * (2*d*x*y) */
    D[0] = P->Z[0] << 1; D[1] = P->Z[1] << 1; D[2] = P->Z[2] << 1;
    D[3] = P->Z[3] << 1; D[4] = P->Z[4] << 1; /* D = 2*Z (< 2.002 * 2^51) */
    rv64_fe51_addsub2(H, E, B, A);       /* H = B+A, E = B-A */
    rv64_fe51_addsub2(G, F, D, C);       /* G = D+C, F = D-C */
    if (need_X) {
        rv64_fe51_mul(P->X, E, F);       /* X' = E * F */
    }
    rv64_fe51_mul(P->Y, G, H);           /* Y' = G * H */
    rv64_fe51_mul(P->Z, F, G);           /* Z' = F * G */
    if (need_T) {
        rv64_fe51_mul(P->T, E, H);       /* T' = E * H */
    }
}

uECC_INLINE void rv64_ed51_load_niels_4x64(rv64_ed51_niels *N, const uint64_t pt[12]) {
    rv64_fe51_from4x64(N->yp, pt);
    rv64_fe51_from4x64(N->ym, pt + 4);
    rv64_fe51_from4x64(N->d2xy, pt + 8);
}

#if uECC_USE_X25519_COMB_AFFINE2
/* Mixed extended + 2-coord affine (yp=y+x, ym=y-x) addition in 5x51: 9M (8M if !need_T). */
uECC_NOINLINE static void rv64_ed51_add_aff2(rv64_ed51_pt *P,
                                             const uint64_t yp[5],
                                             const uint64_t ym[5],
                                             int need_T,
                                             int need_X) {
    static const uint64_t d_half_51[5] = {
        0x0005A6E509ACBC48ull, 0x0004D4141D8AB75Eull,
        0x0006F3D13000E014ull, 0x00079CE331D01E5Dull,
        0x0006901B67715B7Full
    };
    uint64_t A[5], B[5], C[5], D[5], E[5], F[5], G[5], H[5];
    rv64_fe51_addsub2(B, A, yp, ym);     /* B = 2*y, A = 2*x */
    rv64_fe51_mul(C, B, A);              /* C = 4*x*y */
    rv64_fe51_mul(C, P->T, C);           /* C = 4*T*x*y */
    rv64_fe51_mul(C, C, d_half_51);      /* C = (d/2) * 4*T*x*y = 2*d*T*x*y */
    rv64_fe51_addsub2(B, A, P->Y, P->X); /* B = Y+X, A = Y-X */
    rv64_fe51_mul(A, A, ym);             /* A = (Y-X)*(y-x) */
    rv64_fe51_mul(B, B, yp);             /* B = (Y+X)*(y+x) */
    D[0] = P->Z[0] << 1; D[1] = P->Z[1] << 1; D[2] = P->Z[2] << 1;
    D[3] = P->Z[3] << 1; D[4] = P->Z[4] << 1;
    rv64_fe51_addsub2(H, E, B, A);
    rv64_fe51_addsub2(G, F, D, C);
    if (need_X) {
        rv64_fe51_mul(P->X, E, F);
    }
    rv64_fe51_mul(P->Y, G, H);
    rv64_fe51_mul(P->Z, F, G);
    if (need_T) {
        rv64_fe51_mul(P->T, E, H);
    }
}
#endif

#if uECC_X25519_COMB
/* Constant-time RV64IM Niels comb table scan -> unpack directly to 5x51 with conditional
   negation (swap yp <-> ym and negate d2xy). Reuses existing 4x64 comb tables (0 extra .rodata). */
/* Single-pass zero-stack CT comb table scan + conditional swap/neg + direct 5x51 unpack. */
#define uECC_RV64_UNPACK_4TO5_SD(w0, w1, w2, w3, base_off) \
    "and   t0, " w0 ", t5 \n\t" \
    "srai  t1, " w3 ", 63 \n\t" \
    "andi  t1, t1, 19 \n\t" \
    "add   t0, t0, t1 \n\t" \
    "sd    t0, " #base_off "(a0) \n\t" \
    "srli  t0, " w0 ", 51 \n\t" \
    "slli  t1, " w1 ", 13 \n\t" \
    "or    t0, t0, t1 \n\t" \
    "and   t0, t0, t5 \n\t" \
    "sd    t0, " #base_off "+8(a0) \n\t" \
    "srli  t0, " w1 ", 38 \n\t" \
    "slli  t1, " w2 ", 26 \n\t" \
    "or    t0, t0, t1 \n\t" \
    "and   t0, t0, t5 \n\t" \
    "sd    t0, " #base_off "+16(a0) \n\t" \
    "srli  t0, " w2 ", 25 \n\t" \
    "slli  t1, " w3 ", 39 \n\t" \
    "or    t0, t0, t1 \n\t" \
    "and   t0, t0, t5 \n\t" \
    "sd    t0, " #base_off "+24(a0) \n\t" \
    "srli  t0, " w3 ", 12 \n\t" \
    "and   t0, t0, t5 \n\t" \
    "sd    t0, " #base_off "+32(a0) \n\t"

#define uECC_RV64_SEL_NEG_SD(val, bias, off) \
    "sub   t1, " bias ", " val " \n\t" \
    "xor   t1, t1, " val " \n\t" \
    "and   t1, t1, t2 \n\t" \
    "xor   " val ", " val ", t1 \n\t" \
    "sd    " val ", " #off "(a0) \n\t"

#if uECC_USE_X25519_COMB_AFFINE2
typedef struct {
    uint64_t yp[5], ym[5];
} rv64_ed51_aff2;

uECC_NOINLINE static void rv64_ed51_comb_select(rv64_ed51_aff2 *out,
                                                const uint64_t *tbl,
                                                uint8_t idx,
                                                uint8_t neg) {
    register rv64_ed51_aff2 *a0 __asm__("a0") = out;
    register const uint64_t *a1 __asm__("a1") = tbl;
    register uint64_t a2 __asm__("a2") = (uint64_t)idx;
    register uint64_t a3 __asm__("a3") = (uint64_t)neg;
    register uint64_t a4 __asm__("a4") = (uint64_t)uECC_X25519_COMB_PTS;
    __asm__ volatile (
        "mv    t4, a3 \n\t"
        "mv    t6, a4 \n\t"
        "li    s1, 0 \n\t" "li    s2, 0 \n\t" "li    s3, 0 \n\t" "li    s4, 0 \n\t"
        "li    s5, 0 \n\t" "li    s6, 0 \n\t" "li    s7, 0 \n\t" "li    s8, 0 \n\t"
        "li    t0, 0 \n\t"
        "1: \n\t"
        "xor   t2, t0, a2 \n\t"
        "sltiu t2, t2, 1 \n\t"
        "sub   t2, zero, t2 \n\t"
        "ld    t3, 0(a1) \n\t"  "and t3, t3, t2 \n\t" "or s1, s1, t3 \n\t"
        "ld    t3, 8(a1) \n\t"  "and t3, t3, t2 \n\t" "or s2, s2, t3 \n\t"
        "ld    t3, 16(a1) \n\t" "and t3, t3, t2 \n\t" "or s3, s3, t3 \n\t"
        "ld    t3, 24(a1) \n\t" "and t3, t3, t2 \n\t" "or s4, s4, t3 \n\t"
        "ld    t3, 32(a1) \n\t" "and t3, t3, t2 \n\t" "or s5, s5, t3 \n\t"
        "ld    t3, 40(a1) \n\t" "and t3, t3, t2 \n\t" "or s6, s6, t3 \n\t"
        "ld    t3, 48(a1) \n\t" "and t3, t3, t2 \n\t" "or s7, s7, t3 \n\t"
        "ld    t3, 56(a1) \n\t" "and t3, t3, t2 \n\t" "or s8, s8, t3 \n\t"
        "addi  a1, a1, 64 \n\t"
        "addi  t0, t0, 1 \n\t"
        "bne   t0, t6, 1b \n\t"
        "sub   t2, zero, t4 \n\t"
        "xor   t3, s1, s5 \n\t" "and t3, t3, t2 \n\t" "xor s1, s1, t3 \n\t" "xor s5, s5, t3 \n\t"
        "xor   t3, s2, s6 \n\t" "and t3, t3, t2 \n\t" "xor s2, s2, t3 \n\t" "xor s6, s6, t3 \n\t"
        "xor   t3, s3, s7 \n\t" "and t3, t3, t2 \n\t" "xor s3, s3, t3 \n\t" "xor s7, s7, t3 \n\t"
        "xor   t3, s4, s8 \n\t" "and t3, t3, t2 \n\t" "xor s4, s4, t3 \n\t" "xor s8, s8, t3 \n\t"
        "li    t5, -1 \n\t"
        "srli  t5, t5, 13 \n\t"
        uECC_RV64_UNPACK_4TO5_SD("s1", "s2", "s3", "s4", 0)
        uECC_RV64_UNPACK_4TO5_SD("s5", "s6", "s7", "s8", 40)
        : "+r" (a0), "+r" (a1), "+r" (a2), "+r" (a3), "+r" (a4)
        :
        : "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          "memory"
    );
}
#else
uECC_NOINLINE static void rv64_ed51_comb_select(rv64_ed51_niels *out,
                                                const uint64_t *tbl,
                                                uint8_t idx,
                                                uint8_t neg) {
    register rv64_ed51_niels *a0 __asm__("a0") = out;
    register const uint64_t *a1 __asm__("a1") = tbl;
    register uint64_t a2 __asm__("a2") = (uint64_t)idx;
    register uint64_t a3 __asm__("a3") = (uint64_t)neg;
    register uint64_t a4 __asm__("a4") = (uint64_t)uECC_X25519_COMB_PTS;
    __asm__ volatile (
        "mv    t4, a3 \n\t"
        "mv    t6, a4 \n\t"
        "li    s1, 0 \n\t" "li    s2, 0 \n\t" "li    s3, 0 \n\t" "li    s4, 0 \n\t"
        "li    s5, 0 \n\t" "li    s6, 0 \n\t" "li    s7, 0 \n\t" "li    s8, 0 \n\t"
        "li    s9, 0 \n\t" "li    s10, 0 \n\t" "li    s11, 0 \n\t" "li    a7, 0 \n\t"
        "li    t0, 0 \n\t"
        "1: \n\t"
        "xor   t2, t0, a2 \n\t"
        "sltiu t2, t2, 1 \n\t"
        "sub   t2, zero, t2 \n\t"
        "ld    t3, 0(a1) \n\t"  "and t3, t3, t2 \n\t" "or s1, s1, t3 \n\t"
        "ld    t3, 8(a1) \n\t"  "and t3, t3, t2 \n\t" "or s2, s2, t3 \n\t"
        "ld    t3, 16(a1) \n\t" "and t3, t3, t2 \n\t" "or s3, s3, t3 \n\t"
        "ld    t3, 24(a1) \n\t" "and t3, t3, t2 \n\t" "or s4, s4, t3 \n\t"
        "ld    t3, 32(a1) \n\t" "and t3, t3, t2 \n\t" "or s5, s5, t3 \n\t"
        "ld    t3, 40(a1) \n\t" "and t3, t3, t2 \n\t" "or s6, s6, t3 \n\t"
        "ld    t3, 48(a1) \n\t" "and t3, t3, t2 \n\t" "or s7, s7, t3 \n\t"
        "ld    t3, 56(a1) \n\t" "and t3, t3, t2 \n\t" "or s8, s8, t3 \n\t"
        "ld    t3, 64(a1) \n\t" "and t3, t3, t2 \n\t" "or s9, s9, t3 \n\t"
        "ld    t3, 72(a1) \n\t" "and t3, t3, t2 \n\t" "or s10, s10, t3 \n\t"
        "ld    t3, 80(a1) \n\t" "and t3, t3, t2 \n\t" "or s11, s11, t3 \n\t"
        "ld    t3, 88(a1) \n\t" "and t3, t3, t2 \n\t" "or a7, a7, t3 \n\t"
        "addi  a1, a1, 96 \n\t"
        "addi  t0, t0, 1 \n\t"
        "bne   t0, t6, 1b \n\t"
        /* Conditional swap yp (s1..s4) <-> ym (s5..s8) when neg == 1 */
        "sub   t2, zero, t4 \n\t"
        "xor   t3, s1, s5 \n\t" "and t3, t3, t2 \n\t" "xor s1, s1, t3 \n\t" "xor s5, s5, t3 \n\t"
        "xor   t3, s2, s6 \n\t" "and t3, t3, t2 \n\t" "xor s2, s2, t3 \n\t" "xor s6, s6, t3 \n\t"
        "xor   t3, s3, s7 \n\t" "and t3, t3, t2 \n\t" "xor s3, s3, t3 \n\t" "xor s7, s7, t3 \n\t"
        "xor   t3, s4, s8 \n\t" "and t3, t3, t2 \n\t" "xor s4, s4, t3 \n\t" "xor s8, s8, t3 \n\t"
        /* Unpack yp -> 0(a0) and ym -> 40(a0) directly as 5x51 */
        "li    t5, -1 \n\t"
        "srli  t5, t5, 13 \n\t"
        uECC_RV64_UNPACK_4TO5_SD("s1", "s2", "s3", "s4", 0)
        uECC_RV64_UNPACK_4TO5_SD("s5", "s6", "s7", "s8", 40)
        /* Unpack d2xy (s9..s11, a7) -> 5x51, conditionally negate with 2*p bias, store -> 80(a0) */
        "slli  t3, t5, 1 \n\t"      /* t3 = 2*(2^51 - 1) = 2P1 */
        "addi  t4, t3, -36 \n\t"    /* t4 = 2*(2^51 - 19) = 2P0 */
        "and   t0, s9, t5 \n\t"
        "srai  t1, a7, 63 \n\t"
        "andi  t1, t1, 19 \n\t"
        "add   t0, t0, t1 \n\t"
        uECC_RV64_SEL_NEG_SD("t0", "t4", 80)
        "srli  t0, s9, 51 \n\t"
        "slli  t1, s10, 13 \n\t"
        "or    t0, t0, t1 \n\t"
        "and   t0, t0, t5 \n\t"
        uECC_RV64_SEL_NEG_SD("t0", "t3", 88)
        "srli  t0, s10, 38 \n\t"
        "slli  t1, s11, 26 \n\t"
        "or    t0, t0, t1 \n\t"
        "and   t0, t0, t5 \n\t"
        uECC_RV64_SEL_NEG_SD("t0", "t3", 96)
        "srli  t0, s11, 25 \n\t"
        "slli  t1, a7, 39 \n\t"
        "or    t0, t0, t1 \n\t"
        "and   t0, t0, t5 \n\t"
        uECC_RV64_SEL_NEG_SD("t0", "t3", 104)
        "srli  t0, a7, 12 \n\t"
        "and   t0, t0, t5 \n\t"
        uECC_RV64_SEL_NEG_SD("t0", "t3", 112)
        : "+r" (a0), "+r" (a1), "+r" (a2), "+r" (a3), "+r" (a4)
        :
        : "a7", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
          "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
          "memory"
    );
}
#endif
#undef uECC_RV64_UNPACK_4TO5_SD
#undef uECC_RV64_SEL_NEG_SD

#if uECC_C25519_COMB_ODD
/* Scale a 5x51 field element by 2^shift (shift in {1, 2}) and normalize limbs < 2^51 + 1. */
uECC_INLINE void rv64_fe51_scale_norm(uint64_t r[5], unsigned shift) {
    const uint64_t mask51 = ((uint64_t)1ull << 51) - 1ull;
    uint64_t h0 = r[0] << shift;
    uint64_t h1 = (r[1] << shift) + (h0 >> 51);
    uint64_t h2 = (r[2] << shift) + (h1 >> 51);
    uint64_t h3 = (r[3] << shift) + (h2 >> 51);
    uint64_t h4 = (r[4] << shift) + (h3 >> 51);
    h0 = (h0 & mask51) + (h4 >> 51) * 19ull;
    r[0] = h0 & mask51;
    r[1] = (h1 & mask51) + (h0 >> 51);
    r[2] = h2 & mask51;
    r[3] = h3 & mask51;
    r[4] = h4 & mask51;
}

/* Constant-time fixed-base Ed25519/X25519 signed comb in 5x51 on RV64IM using
   pre-encoded odd scalar m[33] (eliminating trailing -B add and identity init add). */
uECC_NOINLINE static void rv64_ed25519_scalarmult_base_comb_51(uint64_t X_out[4],
                                                               uint64_t Y_out[4],
                                                               uint64_t Z_out[4],
                                                               const uint64_t Z_init[4],
                                                               const uint8_t m[33],
                                                               const uint64_t *comb_table,
                                                               int need_X) {
    rv64_ed51_pt P;
#if uECC_USE_X25519_COMB_AFFINE2
    rv64_ed51_aff2 N;
#else
    rv64_ed51_niels N;
#endif
    int j, t, i;
    const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;

    rv64_fe51_from4x64(P.Z, Z_init);

    for (j = b - 1; j >= 0; --j) {
        if (j < b - 1) {
            rv64_ed51_dbl(&P, 1);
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
            rv64_ed51_comb_select(&N, tbl, idx, neg);
            if ((j == b - 1) && (t == 0)) {
                uint64_t t0[5], t1[5];
                rv64_fe51_addsub2(t0, t1, N.yp, N.ym); /* t0 = 2y, t1 = 2x */
                rv64_fe51_mul(P.X, t1, P.Z);           /* 2x * Z0 */
                rv64_fe51_mul(P.Y, t0, P.Z);           /* 2y * Z0 */
#if (uECC_X25519_COMB_TABLES > 1)
                rv64_fe51_mul(P.T, P.X, t0);           /* 4xy * Z0 */
                rv64_fe51_scale_norm(P.X, 1u);         /* 4x * Z0 */
                rv64_fe51_scale_norm(P.Y, 1u);         /* 4y * Z0 */
                rv64_fe51_scale_norm(P.Z, 2u);         /* 4 * Z0 */
#else
                rv64_fe51_scale_norm(P.Z, 1u);         /* 2 * Z0 */
#endif
            } else {
                int need_T = (t != uECC_X25519_COMB_TABLES - 1);
                int step_need_X = (j != 0) || (t != uECC_X25519_COMB_TABLES - 1) || need_X;
#if uECC_USE_X25519_COMB_AFFINE2
                rv64_ed51_add_aff2(&P, N.yp, N.ym, need_T, step_need_X);
#else
                rv64_ed51_add_niels(&P, &N, need_T, step_need_X);
#endif
            }
        }
    }

    if (need_X) {
        rv64_fe51_to4x64(X_out, P.X);
    }
    rv64_fe51_to4x64(Y_out, P.Y);
    rv64_fe51_to4x64(Z_out, P.Z);
}
#else /* !uECC_C25519_COMB_ODD */
/* Constant-time fixed-base Ed25519/X25519 signed comb in 5x51 on RV64IM. */
uECC_NOINLINE static void rv64_ed25519_scalarmult_base_comb_51(uint64_t X_out[4],
                                                               uint64_t Y_out[4],
                                                               uint64_t Z_out[4],
                                                               const uint64_t Z_init[4],
                                                               const uint8_t scalar[32],
                                                               const uint64_t *comb_table,
                                                               const uint64_t *neg_B,
                                                               int need_X) {
    uint8_t m[33];
    rv64_ed51_pt P;
#if uECC_USE_X25519_COMB_AFFINE2
    rv64_ed51_aff2 N;
#else
    rv64_ed51_niels N;
#endif
    int j, t, i;
    unsigned u;
    const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
#if uECC_SUPPORTS_ed25519
    uint64_t is_even = (uint64_t)((scalar[0] & 1u) ^ 1u);
#endif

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

    rv64_fe51_from4x64(P.Z, Z_init);
    for (i = 0; i < 5; ++i) {
        P.X[i] = 0ull;
        P.Y[i] = P.Z[i];
        P.T[i] = 0ull;
    }

    for (j = b - 1; j >= 0; --j) {
        if (j < b - 1) {
            rv64_ed51_dbl(&P, 1);
        }
        for (t = 0; t < uECC_X25519_COMB_TABLES; ++t) {
            int col = j + t * b;
            int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
            uint8_t neg = (uint8_t)((((unsigned)m[top_pos >> 3] >> (unsigned)(top_pos & 7)) & 1u) ^ 1u);
            uint8_t idx = 0;
            const uint64_t *tbl = comb_table +
                (unsigned)t * (unsigned)uECC_X25519_COMB_PTS * (unsigned)(4u * uECC_X25519_COMB_COORDS);
            int need_T = (t != uECC_X25519_COMB_TABLES - 1) || (j == 0);

            for (i = 0; i < uECC_X25519_COMB_TEETH - 1; ++i) {
                int pos = col + i * uECC_X25519_COMB_D;
                uint8_t bit = (uint8_t)(((unsigned)m[pos >> 3] >> (unsigned)(pos & 7)) & 1u);
                idx |= (uint8_t)((bit ^ neg) << i);
            }
            rv64_ed51_comb_select(&N, tbl, idx, neg);
#if uECC_USE_X25519_COMB_AFFINE2
            rv64_ed51_add_aff2(&P, N.yp, N.ym, need_T, 1);
#else
            rv64_ed51_add_niels(&P, &N, need_T, 1);
#endif
        }
    }

#if uECC_USE_X25519_COMB_AFFINE2
    rv64_fe51_from4x64(N.yp, neg_B);
    rv64_fe51_from4x64(N.ym, neg_B + 4);
#if uECC_SUPPORTS_ed25519
    {
        uint64_t mask = (uint64_t)0 - is_even;
        uint64_t nmask = ~mask;
        uECC_BARRIER_R(mask);
        N.yp[0] = (N.yp[0] & mask) | (1ull & nmask);
        N.ym[0] = (N.ym[0] & mask) | (1ull & nmask);
        for (i = 1; i < 5; ++i) {
            N.yp[i] &= mask;
            N.ym[i] &= mask;
        }
    }
#endif
    rv64_ed51_add_aff2(&P, N.yp, N.ym, 0, need_X);
#else
    rv64_ed51_load_niels_4x64(&N, neg_B);
#if uECC_SUPPORTS_ed25519
    {
        uint64_t mask = (uint64_t)0 - is_even;
        uint64_t nmask = ~mask;
        uECC_BARRIER_R(mask);
        /* Identity Niels = (1, 1, 0). Select neg_B if is_even else identity. */
        N.yp[0] = (N.yp[0] & mask) | (1ull & nmask);
        N.ym[0] = (N.ym[0] & mask) | (1ull & nmask);
        N.d2xy[0] &= mask;
        for (i = 1; i < 5; ++i) {
            N.yp[i] &= mask;
            N.ym[i] &= mask;
            N.d2xy[i] &= mask;
        }
    }
#endif
    rv64_ed51_add_niels(&P, &N, 0, need_X);
#endif

    if (need_X) {
        rv64_fe51_to4x64(X_out, P.X);
    }
    rv64_fe51_to4x64(Y_out, P.Y);
    rv64_fe51_to4x64(Z_out, P.Z);
}
#endif /* uECC_C25519_COMB_ODD */
#endif /* uECC_X25519_COMB */

#if uECC_SUPPORTS_ed25519

#if !uECC_X25519_COMB
/* Constant-time zero-table signed-binary base-point mult in 5x51 for Ed25519 L1..L3. */
uECC_NOINLINE static void rv64_ed25519_scalarmult_base_bin_51(uint64_t X_out[4],
                                                              uint64_t Y_out[4],
                                                              uint64_t Z_out[4],
                                                              const uint64_t Z_init[4],
                                                              const uint8_t scalar[32],
                                                              const uint64_t *B_niels_4x64) {
    uint8_t m[32];
    rv64_ed51_pt P;
    rv64_ed51_niels B_pos, B_neg, N;
    uint64_t is_even = (uint64_t)((scalar[0] & 1u) ^ 1u);
    int i, k;
    unsigned u;

    for (u = 0; u < 31u; ++u) {
        m[u] = (uint8_t)((scalar[u] >> 1) | (scalar[u + 1u] << 7));
    }
    m[31] = (uint8_t)(((scalar[31] & 0x7Fu) >> 1) | 0x40u);

    rv64_ed51_load_niels_4x64(&B_pos, B_niels_4x64);
    for (k = 0; k < 5; ++k) {
        B_neg.yp[k] = B_pos.ym[k];
        B_neg.ym[k] = B_pos.yp[k];
    }
    rv64_fe51_neg_norm(B_neg.d2xy, B_pos.d2xy);

    rv64_fe51_from4x64(P.Z, Z_init);
    for (k = 0; k < 5; ++k) {
        P.X[k] = 0ull;
        P.Y[k] = P.Z[k];
        P.T[k] = 0ull;
    }

    for (i = 254; i >= 0; --i) {
        uint64_t neg = (uint64_t)(((m[i >> 3] >> (i & 7)) & 1u) ^ 1u);
        uint64_t mask = (uint64_t)0 - neg;
        uECC_BARRIER_R(mask);
        if (i < 254) {
            rv64_ed51_dbl(&P, 1);
        }
        for (k = 0; k < 5; ++k) {
            N.yp[k] = B_pos.yp[k] ^ ((B_pos.yp[k] ^ B_neg.yp[k]) & mask);
            N.ym[k] = B_pos.ym[k] ^ ((B_pos.ym[k] ^ B_neg.ym[k]) & mask);
            N.d2xy[k] = B_pos.d2xy[k] ^ ((B_pos.d2xy[k] ^ B_neg.d2xy[k]) & mask);
        }
        rv64_ed51_add_niels(&P, &N, (i == 0), 1);
    }

    {
        uint64_t mask = (uint64_t)0 - is_even;
        uint64_t nmask = ~mask;
        uECC_BARRIER_R(mask);
        N.yp[0] = (B_neg.yp[0] & mask) | (1ull & nmask);
        N.ym[0] = (B_neg.ym[0] & mask) | (1ull & nmask);
        N.d2xy[0] = B_neg.d2xy[0] & mask;
        for (k = 1; k < 5; ++k) {
            N.yp[k] = B_neg.yp[k] & mask;
            N.ym[k] = B_neg.ym[k] & mask;
            N.d2xy[k] = B_neg.d2xy[k] & mask;
        }
    }
    rv64_ed51_add_niels(&P, &N, 0, 1);
    rv64_fe51_to4x64(X_out, P.X);
    rv64_fe51_to4x64(Y_out, P.Y);
    rv64_fe51_to4x64(Z_out, P.Z);
}
#endif /* !uECC_X25519_COMB */

/* Convert extended 5x51 point to cached representation (Y+X, Y-X, 2*Z, 2*d*T). */
static void rv64_ed51_to_cached(rv64_ed51_cached *C, const rv64_ed51_pt *P) {
    static const uint64_t d2_51[5] = {
        0x00069B9426B2F159ull, 0x00035050762ADD7Aull, 0x0003CF44C0038052ull,
        0x0006738CC7407977ull, 0x0002406D9DC56DFFull
    };
    rv64_fe51_addsub2(C->yp, C->ym, P->Y, P->X);
    C->Z[0] = P->Z[0] << 1; C->Z[1] = P->Z[1] << 1; C->Z[2] = P->Z[2] << 1;
    C->Z[3] = P->Z[3] << 1; C->Z[4] = P->Z[4] << 1;
    rv64_fe51_mul(C->d2t, P->T, d2_51);
}

/* Extended + cached point addition (or subtraction when sub != 0): 8M. */
uECC_NOINLINE static void rv64_ed51_add_cached(rv64_ed51_pt *P,
                                               const rv64_ed51_cached *C,
                                               int sub,
                                               int need_T) {
    uint64_t A[5], B[5], CC[5], D[5], E[5], F[5], G[5], H[5];
    rv64_fe51_addsub2(B, A, P->Y, P->X);
    if (sub) {
        rv64_fe51_mul(A, A, C->yp);
        rv64_fe51_mul(B, B, C->ym);
    } else {
        rv64_fe51_mul(A, A, C->ym);
        rv64_fe51_mul(B, B, C->yp);
    }
    rv64_fe51_mul(CC, P->T, C->d2t);
    rv64_fe51_mul(D, P->Z, C->Z);
    rv64_fe51_addsub2(H, E, B, A);
    if (sub) {
        rv64_fe51_addsub2(F, G, D, CC);
    } else {
        rv64_fe51_addsub2(G, F, D, CC);
    }
    rv64_fe51_mul(P->X, E, F);
    rv64_fe51_mul(P->Y, G, H);
    rv64_fe51_mul(P->Z, F, G);
    if (need_T) {
        rv64_fe51_mul(P->T, E, H);
    }
}

/* Variable-time affine Niels add or sub for Ed25519 verify. */
#if uECC_USE_X25519_COMB_AFFINE2
uECC_MAYBE_UNUSED uECC_NOINLINE static void rv64_ed51_add_aff2_vt(rv64_ed51_pt *P,
                                                const uint64_t *pt,
                                                int sub,
                                                int need_T) {
    uint64_t yp[5], ym[5];
    rv64_fe51_from4x64(yp, pt);
    rv64_fe51_from4x64(ym, pt + 4);
    if (sub) {
        rv64_ed51_add_aff2(P, ym, yp, need_T, 1);
    } else {
        rv64_ed51_add_aff2(P, yp, ym, need_T, 1);
    }
}
#endif

uECC_MAYBE_UNUSED uECC_NOINLINE static void rv64_ed51_add_niels_vt(rv64_ed51_pt *P,
                                                 const uint64_t pt[12],
                                                 int sub,
                                                 int need_T) {
    rv64_ed51_niels N;
    uint64_t A[5], B[5], C[5], D[5], E[5], F[5], G[5], H[5];
    rv64_ed51_load_niels_4x64(&N, pt);
    rv64_fe51_addsub2(B, A, P->Y, P->X);
    if (sub) {
        rv64_fe51_mul(A, A, N.yp);
        rv64_fe51_mul(B, B, N.ym);
    } else {
        rv64_fe51_mul(A, A, N.ym);
        rv64_fe51_mul(B, B, N.yp);
    }
    rv64_fe51_mul(C, P->T, N.d2xy);
    D[0] = P->Z[0] << 1; D[1] = P->Z[1] << 1; D[2] = P->Z[2] << 1;
    D[3] = P->Z[3] << 1; D[4] = P->Z[4] << 1;
    rv64_fe51_addsub2(H, E, B, A);
    if (sub) {
        rv64_fe51_addsub2(F, G, D, C);
    } else {
        rv64_fe51_addsub2(G, F, D, C);
    }
    rv64_fe51_mul(P->X, E, F);
    rv64_fe51_mul(P->Y, G, H);
    rv64_fe51_mul(P->Z, F, G);
    if (need_T) {
        rv64_fe51_mul(P->T, E, H);
    }
}

#if uECC_ED25519_VERIFY_COMB_REUSE || (uECC_ED25519_HALFSIZE_VERIFY && uECC_X25519_COMB)
uECC_INLINE uint8_t rv64_ed51_comb_mbit(const uint8_t s[32], int pos) {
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
/* Ed25519 variable-time double scalar mult [s]B - [k]A in 5x51 on RV64IM. */
uECC_NOINLINE static void rv64_ed25519_double_scalarmult_51(
    uint64_t Rx_out[4],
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
    rv64_ed51_cached tabA[1u << (uECC_ED25519_VERIFY_WA - 2u)];
    rv64_ed51_pt P, A2, cur;
    rv64_ed51_cached A2c;
#if !uECC_ED25519_VERIFY_COMB_REUSE
    int spos = 256;
    int8_t sd = 0;
#endif
    int kpos = 256, i, j;
    int8_t kd;
    unsigned n_a = 1u << (wA - 2u);

    /* Negate A -> -A = (-Ax, Ay, 1, -At) and precompute odd multiples of -A. */
    rv64_fe51_from4x64(cur.X, Ax_in);
    rv64_fe51_neg_norm(cur.X, cur.X);
    rv64_fe51_from4x64(cur.Y, Ay_in);
    cur.Z[0] = 1ull; cur.Z[1] = cur.Z[2] = cur.Z[3] = cur.Z[4] = 0ull;
    rv64_fe51_from4x64(cur.T, At_in);
    rv64_fe51_neg_norm(cur.T, cur.T);

    rv64_ed51_to_cached(&tabA[0], &cur);
    if (n_a > 1u) {
        unsigned idx;
        A2 = cur;
        rv64_ed51_dbl(&A2, 1);
        rv64_ed51_to_cached(&A2c, &A2);
        for (idx = 1u; idx < n_a; ++idx) {
            rv64_ed51_add_cached(&cur, &A2c, 0, 1);
            rv64_ed51_to_cached(&tabA[idx], &cur);
        }
    }

    for (j = 0; j < 5; ++j) {
        P.X[j] = 0ull; P.Y[j] = 0ull; P.Z[j] = 0ull; P.T[j] = 0ull;
    }
    P.Y[0] = 1ull; P.Z[0] = 1ull;

#if uECC_ED25519_VERIFY_COMB_REUSE
    (void)B_odd;
    (void)wB;
    {
        const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
        int s_nz = 0;
        if (s) {
            unsigned u;
            uint8_t acc = 0;
            for (u = 0; u < 32u; ++u) { acc |= s[u]; }
            s_nz = (acc != 0);
        }
        kd = wmof_fn(k, &kpos, wA);
        i = kpos;
        if (s_nz && (b - 1 > i)) { i = b - 1; }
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
                        neg = (uint8_t)(rv64_ed51_comb_mbit(s, top_pos) ^ 1u);
                        for (r = 0; r < uECC_X25519_COMB_TEETH - 1; ++r) {
                            int p = col + r * uECC_X25519_COMB_D + 1;
                            uint8_t bit = (uint8_t)((s[p >> 3] >> (p & 7)) & 1u);
                            idx |= (uint8_t)((bit ^ neg) << r);
                        }
                        pt = x25519_comb_table +
                            ((size_t)t * (size_t)uECC_X25519_COMB_PTS + (size_t)idx) * (size_t)(4u * uECC_X25519_COMB_COORDS);
                    } else {
                        pt = x25519_comb_neg_B;
                    }
                    int more = (t + 1 < lim) || (i == kpos);
#if uECC_USE_X25519_COMB_AFFINE2
                    rv64_ed51_add_aff2_vt(&P, pt, (int)neg, more);
#else
                    rv64_ed51_add_niels_vt(&P, pt, (int)neg, more);
#endif
                }
            }
            if (i == kpos) {
                int mag = (kd < 0) ? -kd : kd;
                rv64_ed51_add_cached(&P, &tabA[(unsigned)(mag >> 1)], (kd < 0), 0);
                --kpos;
                kd = wmof_fn(k, &kpos, wA);
            }
            --i;
            if (i >= 0) {
                int next_add = (s_nz && (i < b)) || (i == kpos);
                rv64_ed51_dbl(&P, next_add);
            }
        }
    }
#else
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
            rv64_ed51_add_niels_vt(&P, B_odd + (size_t)(unsigned)(mag >> 1) * 12u, (sd < 0), (i == kpos));
            --spos;
            sd = wmof_fn(s, &spos, wB);
        }
        if (i == kpos) {
            int mag = (kd < 0) ? -kd : kd;
            rv64_ed51_add_cached(&P, &tabA[(unsigned)(mag >> 1)], (kd < 0), 0);
            --kpos;
            kd = wmof_fn(k, &kpos, wA);
        }
        --i;
        if (i >= 0) {
            rv64_ed51_dbl(&P, (i == spos) || (i == kpos));
        }
    }
#endif
    rv64_fe51_to4x64(Rx_out, P.X);
    rv64_fe51_to4x64(Ry_out, P.Y);
    rv64_fe51_to4x64(Rz_out, P.Z);
}
#endif /* !uECC_ED25519_HALFSIZE_VERIFY */

#if uECC_ED25519_HALFSIZE_VERIFY
/* Ed25519 half-size scalar verify [w]B - [v0]R +/- [v1]A in 5x51 on RV64IM. */
uECC_NOINLINE static void rv64_ed25519_halfsize_scalarmult_51(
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
    rv64_ed51_cached tabR[4], tabA[4], P2c;
    rv64_ed51_pt P, P2, cur;
    int rpos = v0 ? max_pos : -1;
    int apos = max_pos;
    int i, j;
    int8_t rd = 0, ad;
    unsigned n_h = 1u << (wH - 2u);

    if (v0) {
        rv64_fe51_from4x64(cur.X, Rx_in);
        rv64_fe51_neg_norm(cur.X, cur.X);
        rv64_fe51_from4x64(cur.Y, Ry_in);
        cur.Z[0] = 1ull; cur.Z[1] = cur.Z[2] = cur.Z[3] = cur.Z[4] = 0ull;
        rv64_fe51_from4x64(cur.T, Rt_in);
        rv64_fe51_neg_norm(cur.T, cur.T);
        rv64_ed51_to_cached(&tabR[0], &cur);
        if (n_h > 1u) {
            unsigned idx;
            P2 = cur;
            rv64_ed51_dbl(&P2, 1);
            rv64_ed51_to_cached(&P2c, &P2);
            for (idx = 1u; idx < n_h; ++idx) {
                rv64_ed51_add_cached(&cur, &P2c, 0, 1);
                rv64_ed51_to_cached(&tabR[idx], &cur);
            }
        }
        rd = wmof_fn(v0, &rpos, wH);
    }

    rv64_fe51_from4x64(cur.X, Ax_in);
    rv64_fe51_from4x64(cur.Y, Ay_in);
    cur.Z[0] = 1ull; cur.Z[1] = cur.Z[2] = cur.Z[3] = cur.Z[4] = 0ull;
    rv64_fe51_from4x64(cur.T, At_in);
    if (!v1_neg) {
        rv64_fe51_neg_norm(cur.X, cur.X);
        rv64_fe51_neg_norm(cur.T, cur.T);
    }
    rv64_ed51_to_cached(&tabA[0], &cur);
    if (n_h > 1u) {
        unsigned idx;
        P2 = cur;
        rv64_ed51_dbl(&P2, 1);
        rv64_ed51_to_cached(&P2c, &P2);
        for (idx = 1u; idx < n_h; ++idx) {
            rv64_ed51_add_cached(&cur, &P2c, 0, 1);
            rv64_ed51_to_cached(&tabA[idx], &cur);
        }
    }

    for (j = 0; j < 5; ++j) {
        P.X[j] = 0ull; P.Y[j] = 0ull; P.Z[j] = 0ull; P.T[j] = 0ull;
    }
    P.Y[0] = 1ull; P.Z[0] = 1ull;

    ad = wmof_fn(v1, &apos, wH);

#if uECC_X25519_COMB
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
        if (w_nz && (b - 1 > i)) { i = b - 1; }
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
                        neg = (uint8_t)(rv64_ed51_comb_mbit(w, top_pos) ^ 1u);
                        for (r = 0; r < uECC_X25519_COMB_TEETH - 1; ++r) {
                            int p = col + r * uECC_X25519_COMB_D + 1;
                            uint8_t bit = (uint8_t)((w[p >> 3] >> (p & 7)) & 1u);
                            idx |= (uint8_t)((bit ^ neg) << r);
                        }
                        pt = x25519_comb_table +
                            ((size_t)t * (size_t)uECC_X25519_COMB_PTS + (size_t)idx) * (size_t)(4u * uECC_X25519_COMB_COORDS);
                    } else {
                        pt = x25519_comb_neg_B;
                    }
                    int more = (t + 1 < lim) || (i == rpos) || (i == apos);
#if uECC_USE_X25519_COMB_AFFINE2
                    rv64_ed51_add_aff2_vt(&P, pt, (int)neg, more);
#else
                    rv64_ed51_add_niels_vt(&P, pt, (int)neg, more);
#endif
                }
            }
            if (i == rpos) {
                int mag = (rd < 0) ? -rd : rd;
                rv64_ed51_add_cached(&P, &tabR[(unsigned)(mag >> 1)], (rd < 0), (i == apos));
                --rpos;
                rd = wmof_fn(v0, &rpos, wH);
            }
            if (i == apos) {
                int mag = (ad < 0) ? -ad : ad;
                rv64_ed51_add_cached(&P, &tabA[(unsigned)(mag >> 1)], (ad < 0), 0);
                --apos;
                ad = wmof_fn(v1, &apos, wH);
            }
            --i;
            if (i >= 0) {
                int next_add = (w_nz && (i < b)) || (i == rpos) || (i == apos);
                rv64_ed51_dbl(&P, next_add);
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
                rv64_ed51_add_niels_vt(&P, B_odd + (size_t)(unsigned)(mag >> 1) * 12u, (w0d < 0),
                                       (i == w1pos) || (i == rpos) || (i == apos));
                --w0pos;
                w0d = wmof_fn(w0_buf, &w0pos, wB);
            }
            if (i == w1pos) {
                rv64_ed51_add_niels_vt(&P, B128, (w1d < 0), (i == rpos) || (i == apos));
                --w1pos;
                w1d = wmof_fn(w1_buf, &w1pos, (uint8_t)2u);
            }
            if (i == rpos) {
                int mag = (rd < 0) ? -rd : rd;
                rv64_ed51_add_cached(&P, &tabR[(unsigned)(mag >> 1)], (rd < 0), (i == apos));
                --rpos;
                rd = wmof_fn(v0, &rpos, wH);
            }
            if (i == apos) {
                int mag = (ad < 0) ? -ad : ad;
                rv64_ed51_add_cached(&P, &tabA[(unsigned)(mag >> 1)], (ad < 0), 0);
                --apos;
                ad = wmof_fn(v1, &apos, wH);
            }
            --i;
            if (i >= 0) {
                rv64_ed51_dbl(&P, (i == w0pos) || (i == w1pos) || (i == rpos) || (i == apos));
            }
        }
    }
#endif
    rv64_fe51_to4x64(Qx_out, P.X);
    rv64_fe51_to4x64(Qy_out, P.Y);
    rv64_fe51_to4x64(Qz_out, P.Z);
}
#endif /* uECC_ED25519_HALFSIZE_VERIFY */

#endif /* uECC_SUPPORTS_ed25519 */
#endif /* uECC_X25519_COMB || uECC_SUPPORTS_ed25519 */

#define asm_x25519_rv64_51 1

#endif /* uECC_RV_REDUNDANT && uECC_IS_RISCV64_ASM && (uECC_OPTIMIZATION_LEVEL >= 1) */

#endif /* _UECC_ASM_X25519_RISCV_51_H_ */
