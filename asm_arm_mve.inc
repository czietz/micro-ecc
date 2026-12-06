/* Copyright 2026, Kenneth MacKay. Licensed under the BSD 2-clause license. */

/* Armv8.1-M Helium MVE (Cortex-M55 / Cortex-M85) vector kernels (uECC_ARM_MVE=1).
   Included in two sections when uECC_USE_ARM_MVE == 1:
     1. Core VLI / Weierstrass section (from asm_arm.inc):
        - Split-16 vmlaldava.u32 + lsrl + dls/le 256-bit and 384-bit mult/square at L1
          (zero 64-bit accumulator overflow: max sum <= 12 * 2^48 < 2^52 << 2^64).
        - Constant-time linear MVE table scanners (ct_select_comb_point and
          ct_select_ram_point) using vldrw.u32 + vcmp.u32 + vpsel + dls/le
          (strictly linear scan, zero secret-indexed gathers).
     2. Curve25519 / Ed25519 section (from x25519.inc with uECC_ASM_ARM_MVE_X25519):
        - Constant-time linear MVE fe25519_comb_select (vldrw.u32 + vcmp.u32 + vpsel).
        - 10-limb radix-2^25.5 vmlaldava.u32 + lsrl + dls/le Curve25519 / Ed25519
          engine (X25519 Montgomery ladder, Ed25519 fixed-base binary/comb, Ed25519
          double-scalarmult and half-size verify, and fe25519_pow250m1).
   OPT-IN FPCA NOTICE: Touches Q0..Q7 (setting CONTROL.FPCA=1). Every MVE routine
   wipes all touched secret Q registers (veor qN, qN, qN), clears VPR.P0
   (vcmp.u32 ne, q0, q0), and wipes secret stack temporaries before returning. */

#if !defined(uECC_ASM_ARM_MVE_X25519)

#ifndef _UECC_ASM_ARM_MVE_CORE_H_
#define _UECC_ASM_ARM_MVE_CORE_H_

#if uECC_USE_ARM_MVE

/* ============================================================================
   1. MVE L1 Split-16 vmlaldava.u32 + lsrl + dls/le 256-bit and 384-bit mult/sq
   ============================================================================ */
#if !uECC_ASM_MULT_UNROLL

#if uECC_ARM_NEED_8 || uECC_ENABLE_VLI_API
/* 256x256 -> 512 bit multiplication via split-16 vmlaldava.u32 + lsrl + dls/le.
   a[i] = a_lo[i] + 2^16 * a_hi[i] (< 2^16 each). Max column sum <= 8 * 2^48 = 2^51 << 2^64.
   Wipes q0..q5 and stack B_rev before return. */
uECC_NOINLINE static void mve_vli_mult_8(uint32_t *result,
                                         const uint32_t *left,
                                         const uint32_t *right) {
    uint32_t B[24];
    register uint32_t *r0 __asm__("r0") = result;
    register const uint32_t *r1 __asm__("r1") = left;
    register const uint32_t *r2 __asm__("r2") = right;
    register uint32_t *r3 __asm__("r3") = B;
    __asm__ volatile (
        ".syntax unified \n\t"
        /* Zero B[0..7] and B[16..23] */
        "veor      q5, q5, q5 \n\t"
        "vstrw.32  q5, [r3, #0] \n\t"
        "vstrw.32  q5, [r3, #16] \n\t"
        "vstrw.32  q5, [r3, #64] \n\t"
        "vstrw.32  q5, [r3, #80] \n\t"
        /* Load a[0..7] -> a_lo in q0..q1, a_hi in q2..q3 */
        "movw      r12, #0xFFFF \n\t"
        "vdup.32   q5, r12 \n\t"
        "vldrw.u32 q0, [r1, #0] \n\t"
        "vldrw.u32 q1, [r1, #16] \n\t"
        "vshr.u32  q2, q0, #16 \n\t"
        "vshr.u32  q3, q1, #16 \n\t"
        "vand      q0, q0, q5 \n\t"
        "vand      q1, q1, q5 \n\t"
        /* Reverse b[0..7] into B[15..8] (offsets 60 down to 32) */
        "ldmia     r2!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #60] \n\t"
        "str       r5, [r3, #56] \n\t"
        "str       r6, [r3, #52] \n\t"
        "str       r7, [r3, #48] \n\t"
        "ldmia     r2,  {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #44] \n\t"
        "str       r5, [r3, #40] \n\t"
        "str       r6, [r3, #36] \n\t"
        "str       r7, [r3, #32] \n\t"

        "add       r3, r3, #60 \n\t" /* r3 = &B[15] */
        "movs      r4, #0 \n\t"
        "movs      r5, #0 \n\t"

        /* Phase 1: cols 0..3 (1 chunk: q0/q2) */
        "movs      r12, #4 \n\t"
        "dls       lr, r12 \n\t"
        "1: \n\t"
        "vldrw.u32     q4, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q0, q4 \n\t"
        "vmlaldav.u32  r6, r7, q2, q4 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 1b \n\t"

        /* Phase 2: cols 4..10 (2 chunks: q0/q2 at +0, q1/q3 at +16) */
        "movs      r12, #7 \n\t"
        "dls       lr, r12 \n\t"
        "2: \n\t"
        "vldrw.u32     q4, [r3, #16] \n\t"
        "vmlaldava.u32 r4, r5, q1, q4 \n\t"
        "vmlaldav.u32  r6, r7, q3, q4 \n\t"
        "vldrw.u32     q4, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q0, q4 \n\t"
        "vmlaldava.u32 r6, r7, q2, q4 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 2b \n\t"

        /* Phase 3: cols 11..14 (1 chunk: q1/q3 at +16) */
        "add       r3, r3, #16 \n\t"
        "movs      r12, #4 \n\t"
        "dls       lr, r12 \n\t"
        "3: \n\t"
        "vldrw.u32     q4, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q1, q4 \n\t"
        "vmlaldav.u32  r6, r7, q3, q4 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 3b \n\t"

        "str       r4, [r0] \n\t"

        /* Wipe vector regs q0..q5 and B[8..15] (r3 now points to &B[4]) */
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "veor      q4, q4, q4 \n\t"
        "veor      q5, q5, q5 \n\t"
        "vstrw.32  q0, [r3, #16] \n\t"
        "vstrw.32  q0, [r3, #32] \n\t"
        : "+r" (r0), "+r" (r1), "+r" (r2), "+r" (r3)
        :
        : "r4", "r5", "r6", "r7", "r12", "lr",
          "q0", "q1", "q2", "q3", "q4", "q5", "cc", "memory"
    );
}
#endif /* uECC_ARM_NEED_8 || uECC_ENABLE_VLI_API */

#if uECC_ARM_NEED_12 || uECC_ENABLE_VLI_API
/* 384x384 -> 768 bit multiplication via split-16 vmlaldava.u32 + lsrl + dls/le.
   a[i] = a_lo[i] + 2^16 * a_hi[i] (< 2^16 each). Max column sum <= 12 * 2^48 < 2^52 << 2^64.
   Wipes q0..q7 and stack B_rev before return. */
uECC_NOINLINE static void mve_vli_mult_12(uint32_t *result,
                                          const uint32_t *left,
                                          const uint32_t *right) {
    uint32_t B[36];
    register uint32_t *r0 __asm__("r0") = result;
    register const uint32_t *r1 __asm__("r1") = left;
    register const uint32_t *r2 __asm__("r2") = right;
    register uint32_t *r3 __asm__("r3") = B;
    __asm__ volatile (
        ".syntax unified \n\t"
        /* Zero B[0..11] and B[24..35] */
        "veor      q7, q7, q7 \n\t"
        "vstrw.32  q7, [r3, #0] \n\t"
        "vstrw.32  q7, [r3, #16] \n\t"
        "vstrw.32  q7, [r3, #32] \n\t"
        "vstrw.32  q7, [r3, #96] \n\t"
        "vstrw.32  q7, [r3, #112] \n\t"
        "vstrw.32  q7, [r3, #128] \n\t"
        /* Load a[0..11] -> a_lo (q0..q2) and a_hi (q3..q5) */
        "movw      r12, #0xFFFF \n\t"
        "vdup.32   q7, r12 \n\t"
        "vldrw.u32 q0, [r1, #0] \n\t"
        "vldrw.u32 q1, [r1, #16] \n\t"
        "vldrw.u32 q2, [r1, #32] \n\t"
        "vshr.u32  q3, q0, #16 \n\t"
        "vshr.u32  q4, q1, #16 \n\t"
        "vshr.u32  q5, q2, #16 \n\t"
        "vand      q0, q0, q7 \n\t"
        "vand      q1, q1, q7 \n\t"
        "vand      q2, q2, q7 \n\t"
        /* Reverse b[0..11] into B[23..12] (offsets 92 down to 48) */
        "ldmia     r2!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #92] \n\t"
        "str       r5, [r3, #88] \n\t"
        "str       r6, [r3, #84] \n\t"
        "str       r7, [r3, #80] \n\t"
        "ldmia     r2!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #76] \n\t"
        "str       r5, [r3, #72] \n\t"
        "str       r6, [r3, #68] \n\t"
        "str       r7, [r3, #64] \n\t"
        "ldmia     r2,  {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #60] \n\t"
        "str       r5, [r3, #56] \n\t"
        "str       r6, [r3, #52] \n\t"
        "str       r7, [r3, #48] \n\t"

        "add       r3, r3, #92 \n\t" /* r3 = &B[23] */
        "movs      r4, #0 \n\t"
        "movs      r5, #0 \n\t"

        /* Phase 1: cols 0..3 (1 chunk: q0/q3) */
        "movs      r12, #4 \n\t"
        "dls       lr, r12 \n\t"
        "1: \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q0, q6 \n\t"
        "vmlaldav.u32  r6, r7, q3, q6 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 1b \n\t"

        /* Phase 2: cols 4..7 (2 chunks: q0/q3, q1/q4) */
        "movs      r12, #4 \n\t"
        "dls       lr, r12 \n\t"
        "2: \n\t"
        "vldrw.u32     q6, [r3, #16] \n\t"
        "vmlaldava.u32 r4, r5, q1, q6 \n\t"
        "vmlaldav.u32  r6, r7, q4, q6 \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q0, q6 \n\t"
        "vmlaldava.u32 r6, r7, q3, q6 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 2b \n\t"

        /* Phase 3: cols 8..14 (3 chunks: q0/q3, q1/q4, q2/q5) */
        "movs      r12, #7 \n\t"
        "dls       lr, r12 \n\t"
        "3: \n\t"
        "vldrw.u32     q6, [r3, #32] \n\t"
        "vmlaldava.u32 r4, r5, q2, q6 \n\t"
        "vmlaldav.u32  r6, r7, q5, q6 \n\t"
        "vldrw.u32     q6, [r3, #16] \n\t"
        "vmlaldava.u32 r4, r5, q1, q6 \n\t"
        "vmlaldava.u32 r6, r7, q4, q6 \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q0, q6 \n\t"
        "vmlaldava.u32 r6, r7, q3, q6 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 3b \n\t"

        /* Phase 4: cols 15..18 (2 chunks: q1/q4 at +16, q2/q5 at +32) */
        "add       r3, r3, #16 \n\t"
        "movs      r12, #4 \n\t"
        "dls       lr, r12 \n\t"
        "4: \n\t"
        "vldrw.u32     q6, [r3, #16] \n\t"
        "vmlaldava.u32 r4, r5, q2, q6 \n\t"
        "vmlaldav.u32  r6, r7, q5, q6 \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q1, q6 \n\t"
        "vmlaldava.u32 r6, r7, q4, q6 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 4b \n\t"

        /* Phase 5: cols 19..22 (1 chunk: q2/q5 at +16 from current r3) */
        "add       r3, r3, #16 \n\t"
        "movs      r12, #4 \n\t"
        "dls       lr, r12 \n\t"
        "5: \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q2, q6 \n\t"
        "vmlaldav.u32  r6, r7, q5, q6 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "adds          r4, r4, r6 \n\t"
        "adc           r5, r5, r7 \n\t"
        "strh          r4, [r0], #2 \n\t"
        "lsrl          r4, r5, #16 \n\t"
        "le            lr, 5b \n\t"

        "str       r4, [r0] \n\t"

        /* Wipe vector regs q0..q7 and B[12..23] (r3 is now &B[8], so +16..+48 = B[12..23]) */
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "veor      q4, q4, q4 \n\t"
        "veor      q5, q5, q5 \n\t"
        "veor      q6, q6, q6 \n\t"
        "veor      q7, q7, q7 \n\t"
        "vstrw.32  q0, [r3, #16] \n\t"
        "vstrw.32  q0, [r3, #32] \n\t"
        "vstrw.32  q0, [r3, #48] \n\t"
        : "+r" (r0), "+r" (r1), "+r" (r2), "+r" (r3)
        :
        : "r4", "r5", "r6", "r7", "r12", "lr",
          "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "cc", "memory"
    );
}
#endif /* uECC_ARM_NEED_12 || uECC_ENABLE_VLI_API */

#endif /* !uECC_ASM_MULT_UNROLL */

/* ============================================================================
   2. MVE Constant-Time Linear Table Scanners (zero secret-indexed gathers)
   ============================================================================ */

#if uECC_HAS_WEIERSTRASS && uECC_FIXED_BASE_COMB
/* MVE constant-time linear scan of comb table (vldrw.u32 + vcmp.u32 + vpsel + dls/le).
   Single-pass for 256-bit (16 words = 4 Q-regs) and 384-bit (24 words = 6 Q-regs);
   chunked 4-word + 2-word tail scan for 160/192/224-bit curves.
   Wipes all touched Q registers and clears VPR.P0 before exit. */
#define asm_ct_select_comb_point 1
#define uECC_COMB_SELECT_CONTIG 1
uECC_MAYBE_UNUSED uECC_NOINLINE
static void ct_select_comb_point(uECC_word_t *out,
                                 const uECC_word_t *tbl,
                                 uint8_t idx,
                                 uint8_t neg,
                                 uECC_Curve curve) {
    uECC_word_t ny[uECC_MAX_WORDS];
    uECC_word_t nmask = (uECC_word_t)0 - (uECC_word_t)neg;
    wordcount_t nw = uECC_CURVE_NUM_WORDS(curve);
    unsigned nw_u = (unsigned)nw;
    unsigned n2 = 2u * nw_u;
    uECC_word_t *oy = out + nw_u;
    unsigned j;

    if (n2 == 16u) {
        const uint32_t *p = tbl;
        uint32_t r_idx = (uint32_t)idx;
        uint32_t r_one = 1u;
        uint32_t r_pts = (uint32_t)uECC_COMB_PTS;
        __asm__ volatile (
            ".syntax unified \n\t"
            "veor      q0, q0, q0 \n\t"
            "veor      q1, q1, q1 \n\t"
            "veor      q2, q2, q2 \n\t"
            "veor      q3, q3, q3 \n\t"
            "veor      q5, q5, q5 \n\t"
            "dls       lr, %[pts] \n\t"
            "1: \n\t"
            "vcmp.u32  eq, q5, %[idx] \n\t"
            "vldrw.u32 q4, [%[p]], #16 \n\t"
            "vpsel     q0, q4, q0 \n\t"
            "vldrw.u32 q4, [%[p]], #16 \n\t"
            "vpsel     q1, q4, q1 \n\t"
            "vldrw.u32 q4, [%[p]], #16 \n\t"
            "vpsel     q2, q4, q2 \n\t"
            "vldrw.u32 q4, [%[p]], #16 \n\t"
            "vpsel     q3, q4, q3 \n\t"
            "vadd.i32  q5, q5, %[one] \n\t"
            "le        lr, 1b \n\t"
            "vstrw.32  q0, [%[out], #0] \n\t"
            "vstrw.32  q1, [%[out], #16] \n\t"
            "vstrw.32  q2, [%[out], #32] \n\t"
            "vstrw.32  q3, [%[out], #48] \n\t"
            "veor      q0, q0, q0 \n\t"
            "veor      q1, q1, q1 \n\t"
            "veor      q2, q2, q2 \n\t"
            "veor      q3, q3, q3 \n\t"
            "veor      q4, q4, q4 \n\t"
            "veor      q5, q5, q5 \n\t"
            "vcmp.u32  ne, q0, q0 \n\t"
            : [p] "+&r" (p)
            : [out] "r" (out), [idx] "r" (r_idx), [one] "r" (r_one), [pts] "r" (r_pts)
            : "q0", "q1", "q2", "q3", "q4", "q5", "lr", "memory"
        );
    } else if (n2 == 24u) {
        const uint32_t *p = tbl;
        uint32_t r_idx = (uint32_t)idx;
        uint32_t r_one = 1u;
        uint32_t r_pts = (uint32_t)uECC_COMB_PTS;
        __asm__ volatile (
            ".syntax unified \n\t"
            "veor      q0, q0, q0 \n\t"
            "veor      q1, q1, q1 \n\t"
            "veor      q2, q2, q2 \n\t"
            "veor      q3, q3, q3 \n\t"
            "veor      q4, q4, q4 \n\t"
            "veor      q5, q5, q5 \n\t"
            "veor      q7, q7, q7 \n\t"
            "dls       lr, %[pts] \n\t"
            "1: \n\t"
            "vcmp.u32  eq, q7, %[idx] \n\t"
            "vldrw.u32 q6, [%[p]], #16 \n\t"
            "vpsel     q0, q6, q0 \n\t"
            "vldrw.u32 q6, [%[p]], #16 \n\t"
            "vpsel     q1, q6, q1 \n\t"
            "vldrw.u32 q6, [%[p]], #16 \n\t"
            "vpsel     q2, q6, q2 \n\t"
            "vldrw.u32 q6, [%[p]], #16 \n\t"
            "vpsel     q3, q6, q3 \n\t"
            "vldrw.u32 q6, [%[p]], #16 \n\t"
            "vpsel     q4, q6, q4 \n\t"
            "vldrw.u32 q6, [%[p]], #16 \n\t"
            "vpsel     q5, q6, q5 \n\t"
            "vadd.i32  q7, q7, %[one] \n\t"
            "le        lr, 1b \n\t"
            "vstrw.32  q0, [%[out], #0] \n\t"
            "vstrw.32  q1, [%[out], #16] \n\t"
            "vstrw.32  q2, [%[out], #32] \n\t"
            "vstrw.32  q3, [%[out], #48] \n\t"
            "vstrw.32  q4, [%[out], #64] \n\t"
            "vstrw.32  q5, [%[out], #80] \n\t"
            "veor      q0, q0, q0 \n\t"
            "veor      q1, q1, q1 \n\t"
            "veor      q2, q2, q2 \n\t"
            "veor      q3, q3, q3 \n\t"
            "veor      q4, q4, q4 \n\t"
            "veor      q5, q5, q5 \n\t"
            "veor      q6, q6, q6 \n\t"
            "veor      q7, q7, q7 \n\t"
            "vcmp.u32  ne, q0, q0 \n\t"
            : [p] "+&r" (p)
            : [out] "r" (out), [idx] "r" (r_idx), [one] "r" (r_one), [pts] "r" (r_pts)
            : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "lr", "memory"
        );
    } else {
        uint32_t stride = (uint32_t)n2 * 4u;
        uint32_t r_idx = (uint32_t)idx;
        uint32_t r_one = 1u;
        uint32_t r_pts = (uint32_t)uECC_COMB_PTS;
        for (j = 0; j + 4u <= n2; j += 4u) {
            const uint32_t *p = tbl + j;
            uint32_t *dst = out + j;
            __asm__ volatile (
                ".syntax unified \n\t"
                "veor      q0, q0, q0 \n\t"
                "veor      q2, q2, q2 \n\t"
                "dls       lr, %[pts] \n\t"
                "1: \n\t"
                "vcmp.u32  eq, q2, %[idx] \n\t"
                "vldrw.u32 q1, [%[p]] \n\t"
                "vpsel     q0, q1, q0 \n\t"
                "add       %[p], %[p], %[st] \n\t"
                "vadd.i32  q2, q2, %[one] \n\t"
                "le        lr, 1b \n\t"
                "vstrw.32  q0, [%[dst]] \n\t"
                "veor      q0, q0, q0 \n\t"
                "veor      q1, q1, q1 \n\t"
                "veor      q2, q2, q2 \n\t"
                "vcmp.u32  ne, q0, q0 \n\t"
                : [p] "+&r" (p)
                : [dst] "r" (dst), [st] "r" (stride), [idx] "r" (r_idx),
                  [one] "r" (r_one), [pts] "r" (r_pts)
                : "q0", "q1", "q2", "lr", "memory"
            );
        }
        if (j < n2) {
            const uint32_t *p = tbl + j;
            uint32_t a0 = 0u, a1 = 0u;
            uint8_t m;
            for (m = 0; m < (uint8_t)uECC_COMB_PTS; ++m, p += n2) {
                uint32_t mk = ct_eq_mask(m, idx);
                a0 |= p[0] & mk;
                a1 |= p[1] & mk;
            }
            out[j] = a0;
            out[j + 1u] = a1;
        }
    }

    uECC_vli_sub(ny, curve->p, oy, nw);
    uECC_BARRIER_G(nmask);
    for (j = 0; j < nw_u; ++j) {
        oy[j] ^= (oy[j] ^ ny[j]) & nmask;
    }
}
#endif /* uECC_HAS_WEIERSTRASS && uECC_FIXED_BASE_COMB */

#if uECC_HAS_WEIERSTRASS && uECC_MULT_WINDOW
/* MVE constant-time linear scan of RAM window table (vldrw.u32 + vcmp.u32 + vpsel + dls/le). */
#define asm_ct_select_ram_point 1
uECC_MAYBE_UNUSED uECC_CT_NOINLINE
static void ct_select_ram_point(uECC_word_t *ox,
                                uECC_word_t *oy,
                                const uECC_word_t *point,
                                const uECC_word_t *tab_x,
                                const uECC_word_t *tab_y,
                                uint8_t idx,
                                uint8_t neg,
                                uECC_Curve curve) {
    uECC_word_t ny[uECC_MAX_WORDS];
    uECC_word_t bn = (uECC_word_t)neg;
    uECC_word_t nmask;
    wordcount_t nw = uECC_CURVE_NUM_WORDS(curve);
    unsigned nw_u = (unsigned)nw;
    unsigned j;
    uint32_t num_pts = (uint32_t)((1u << (uECC_MULT_WINDOW - 1)) - 1u);
    uint32_t r_idx = (uint32_t)idx;
    uint32_t r_one = 1u;

    uECC_BARRIER_R(bn);
    nmask = (uECC_word_t)0 - bn;

    if (nw_u == 8u) {
        const uint32_t *px = tab_x;
        const uint32_t *py = tab_y;
        __asm__ volatile (
            ".syntax unified \n\t"
            "vldrw.u32 q0, [%[pt], #0] \n\t"
            "vldrw.u32 q1, [%[pt], #16] \n\t"
            "vldrw.u32 q2, [%[pt], #32] \n\t"
            "vldrw.u32 q3, [%[pt], #48] \n\t"
            "vdup.32   q5, %[one] \n\t"
            "dls       lr, %[n] \n\t"
            "1: \n\t"
            "vcmp.u32  eq, q5, %[idx] \n\t"
            "vldrw.u32 q4, [%[px]], #16 \n\t"
            "vpsel     q0, q4, q0 \n\t"
            "vldrw.u32 q4, [%[px]], #16 \n\t"
            "vpsel     q1, q4, q1 \n\t"
            "vldrw.u32 q4, [%[py]], #16 \n\t"
            "vpsel     q2, q4, q2 \n\t"
            "vldrw.u32 q4, [%[py]], #16 \n\t"
            "vpsel     q3, q4, q3 \n\t"
            "vadd.i32  q5, q5, %[one] \n\t"
            "le        lr, 1b \n\t"
            "vstrw.32  q0, [%[ox], #0] \n\t"
            "vstrw.32  q1, [%[ox], #16] \n\t"
            "vstrw.32  q2, [%[oy], #0] \n\t"
            "vstrw.32  q3, [%[oy], #16] \n\t"
            "veor      q0, q0, q0 \n\t"
            "veor      q1, q1, q1 \n\t"
            "veor      q2, q2, q2 \n\t"
            "veor      q3, q3, q3 \n\t"
            "veor      q4, q4, q4 \n\t"
            "veor      q5, q5, q5 \n\t"
            "vcmp.u32  ne, q0, q0 \n\t"
            : [px] "+&r" (px), [py] "+&r" (py)
            : [pt] "r" (point), [ox] "r" (ox), [oy] "r" (oy),
              [idx] "r" (r_idx), [one] "r" (r_one), [n] "r" (num_pts)
            : "q0", "q1", "q2", "q3", "q4", "q5", "lr", "memory"
        );
    } else if (nw_u == 12u) {
        const uint32_t *px = tab_x;
        const uint32_t *py = tab_y;
        __asm__ volatile (
            ".syntax unified \n\t"
            "vldrw.u32 q0, [%[pt], #0] \n\t"
            "vldrw.u32 q1, [%[pt], #16] \n\t"
            "vldrw.u32 q2, [%[pt], #32] \n\t"
            "vldrw.u32 q3, [%[pt], #48] \n\t"
            "vldrw.u32 q4, [%[pt], #64] \n\t"
            "vldrw.u32 q5, [%[pt], #80] \n\t"
            "vdup.32   q7, %[one] \n\t"
            "dls       lr, %[n] \n\t"
            "1: \n\t"
            "vcmp.u32  eq, q7, %[idx] \n\t"
            "vldrw.u32 q6, [%[px]], #16 \n\t"
            "vpsel     q0, q6, q0 \n\t"
            "vldrw.u32 q6, [%[px]], #16 \n\t"
            "vpsel     q1, q6, q1 \n\t"
            "vldrw.u32 q6, [%[px]], #16 \n\t"
            "vpsel     q2, q6, q2 \n\t"
            "vldrw.u32 q6, [%[py]], #16 \n\t"
            "vpsel     q3, q6, q3 \n\t"
            "vldrw.u32 q6, [%[py]], #16 \n\t"
            "vpsel     q4, q6, q4 \n\t"
            "vldrw.u32 q6, [%[py]], #16 \n\t"
            "vpsel     q5, q6, q5 \n\t"
            "vadd.i32  q7, q7, %[one] \n\t"
            "le        lr, 1b \n\t"
            "vstrw.32  q0, [%[ox], #0] \n\t"
            "vstrw.32  q1, [%[ox], #16] \n\t"
            "vstrw.32  q2, [%[ox], #32] \n\t"
            "vstrw.32  q3, [%[oy], #0] \n\t"
            "vstrw.32  q4, [%[oy], #16] \n\t"
            "vstrw.32  q5, [%[oy], #32] \n\t"
            "veor      q0, q0, q0 \n\t"
            "veor      q1, q1, q1 \n\t"
            "veor      q2, q2, q2 \n\t"
            "veor      q3, q3, q3 \n\t"
            "veor      q4, q4, q4 \n\t"
            "veor      q5, q5, q5 \n\t"
            "veor      q6, q6, q6 \n\t"
            "veor      q7, q7, q7 \n\t"
            "vcmp.u32  ne, q0, q0 \n\t"
            : [px] "+&r" (px), [py] "+&r" (py)
            : [pt] "r" (point), [ox] "r" (ox), [oy] "r" (oy),
              [idx] "r" (r_idx), [one] "r" (r_one), [n] "r" (num_pts)
            : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "lr", "memory"
        );
    } else {
        uint8_t m;
        uECC_word_t m0 = ct_eq_mask(0u, idx);
        for (j = 0; j < nw_u; ++j) {
            ox[j] = point[j] & m0;
            oy[j] = point[nw_u + j] & m0;
        }
        for (m = 1u; m <= (uint8_t)num_pts; ++m) {
            uECC_word_t mk = ct_eq_mask(m, idx);
            unsigned off = (unsigned)(m - 1u) * nw_u;
            for (j = 0; j < nw_u; ++j) {
                ox[j] |= tab_x[off + j] & mk;
                oy[j] |= tab_y[off + j] & mk;
            }
        }
    }

    uECC_vli_sub(ny, curve->p, oy, nw);
    for (j = 0; j < nw_u; ++j) {
        oy[j] ^= (oy[j] ^ ny[j]) & nmask;
    }
}
#endif /* uECC_HAS_WEIERSTRASS && uECC_MULT_WINDOW */

#endif /* uECC_USE_ARM_MVE */
#endif /* _UECC_ASM_ARM_MVE_CORE_H_ */

#else /* defined(uECC_ASM_ARM_MVE_X25519) */

#ifndef _UECC_ASM_ARM_MVE_X25519_H_
#define _UECC_ASM_ARM_MVE_X25519_H_

#if uECC_USE_ARM_MVE

/* ============================================================================
   3. MVE Constant-Time Curve25519 / Ed25519 Comb Selector
   ============================================================================ */

#if uECC_X25519_COMB
#if uECC_USE_X25519_COMB_AFFINE2
/* Single-pass MVE CT 2-coord affine comb selector (64 B = 4 Q-regs):
   4 vldrw.u32 + vpsel per entry and MVE yp <-> ym swap (no d2xy negation). */
#define asm_fe25519_comb_select 1
uECC_MAYBE_UNUSED uECC_NOINLINE
static void fe25519_comb_select(uint32_t *niels_out,
                                uint32_t *tmp,
                                const uint32_t *tbl,
                                uint8_t idx,
                                uint8_t neg) {
    const uint32_t *p = tbl;
    uint32_t r_idx = (uint32_t)idx;
    uint32_t r_neg = (uint32_t)neg;
    uint32_t r_one = 1u;
    uint32_t r_pts = (uint32_t)uECC_X25519_COMB_PTS;
    (void)tmp;

    __asm__ volatile (
        ".syntax unified \n\t"
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "veor      q7, q7, q7 \n\t"
        "dls       lr, %[pts] \n\t"
        "1: \n\t"
        "vcmp.u32  eq, q7, %[idx] \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q0, q6, q0 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q1, q6, q1 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q2, q6, q2 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q3, q6, q3 \n\t"
        "vadd.i32  q7, q7, %[one] \n\t"
        "le        lr, 1b \n\t"
        "veor      q7, q7, q7 \n\t"
        "vcmp.u32  ne, q7, %[neg] \n\t"
        "vpsel     q6, q2, q0 \n\t"
        "vpsel     q2, q0, q2 \n\t"
        "vstrw.32  q6, [%[out], #0] \n\t"
        "vstrw.32  q2, [%[out], #32] \n\t"
        "vpsel     q6, q3, q1 \n\t"
        "vpsel     q3, q1, q3 \n\t"
        "vstrw.32  q6, [%[out], #16] \n\t"
        "vstrw.32  q3, [%[out], #48] \n\t"
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "veor      q6, q6, q6 \n\t"
        "veor      q7, q7, q7 \n\t"
        "vcmp.u32  ne, q0, q0 \n\t"
        : [p] "+&r" (p)
        : [out] "r" (niels_out), [idx] "r" (r_idx), [neg] "r" (r_neg),
          [one] "r" (r_one), [pts] "r" (r_pts)
        : "q0", "q1", "q2", "q3", "q6", "q7", "lr", "memory"
    );
}
#else
/* Single-pass MVE constant-time Niels comb selector (96 B = 6 Q-regs) using
   vldrw.u32 + vcmp.u32 + vpsel + dls/le, with MVE yp <-> ym swap and constant-time
   d2xy negation mod (2^256 - 38). Wipes q0..q7 and clears VPR.P0 on exit. */
#define asm_fe25519_comb_select 1
uECC_MAYBE_UNUSED uECC_NOINLINE
static void fe25519_comb_select(uint32_t *niels_out,
                                uint32_t *tmp,
                                const uint32_t *tbl,
                                uint8_t idx,
                                uint8_t neg) {
    const uint32_t *p = tbl;
    uint32_t r_idx = (uint32_t)idx;
    uint32_t r_neg = (uint32_t)neg;
    uint32_t r_one = 1u;
    uint32_t r_pts = (uint32_t)uECC_X25519_COMB_PTS;
    (void)tmp;

    __asm__ volatile (
        ".syntax unified \n\t"
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "veor      q4, q4, q4 \n\t"
        "veor      q5, q5, q5 \n\t"
        "veor      q7, q7, q7 \n\t"
        "dls       lr, %[pts] \n\t"
        "1: \n\t"
        "vcmp.u32  eq, q7, %[idx] \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q0, q6, q0 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q1, q6, q1 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q2, q6, q2 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q3, q6, q3 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q4, q6, q4 \n\t"
        "vldrw.u32 q6, [%[p]], #16 \n\t"
        "vpsel     q5, q6, q5 \n\t"
        "vadd.i32  q7, q7, %[one] \n\t"
        "le        lr, 1b \n\t"
        /* Conditional swap (q0,q1) <-> (q2,q3) when neg != 0 */
        "veor      q7, q7, q7 \n\t"
        "vcmp.u32  ne, q7, %[neg] \n\t"
        "vpsel     q6, q2, q0 \n\t"
        "vpsel     q2, q0, q2 \n\t"
        "vstrw.32  q6, [%[out], #0] \n\t"
        "vstrw.32  q2, [%[out], #32] \n\t"
        "vpsel     q6, q3, q1 \n\t"
        "vpsel     q3, q1, q3 \n\t"
        "vstrw.32  q6, [%[out], #16] \n\t"
        "vstrw.32  q3, [%[out], #48] \n\t"
        "vstrw.32  q4, [%[out], #64] \n\t"
        "vstrw.32  q5, [%[out], #80] \n\t"
        /* Wipe all Q regs and VPR.P0 */
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "veor      q4, q4, q4 \n\t"
        "veor      q5, q5, q5 \n\t"
        "veor      q6, q6, q6 \n\t"
        "veor      q7, q7, q7 \n\t"
        "vcmp.u32  ne, q0, q0 \n\t"
        : [p] "+&r" (p)
        : [out] "r" (niels_out), [idx] "r" (r_idx), [neg] "r" (r_neg),
          [one] "r" (r_one), [pts] "r" (r_pts)
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "lr", "memory"
    );

    /* Constant-time negate d2xy = niels_out[16..23] -> (2^256 - 38) - d2xy when neg == 1. */
    {
        register uint32_t *r0 __asm__("r0") = niels_out + 16;
        register uint32_t r2 __asm__("r2") = (uint32_t)neg;
        __asm__ volatile (
            ".syntax unified \n\t"
            "rsbs  r2, r2, #0 \n\t"
            "ldmia r0, {r3-r10} \n\t"
            "mvn   r12, #37 \n\t"
            "subs  r11, r12, r3 \n\t"
            "eor   r11, r11, r3 \n\t" "and r11, r11, r2 \n\t" "eor r3, r3, r11 \n\t"
            "mvn   r12, #0 \n\t"
            "sbcs  r11, r12, r4 \n\t"
            "eor   r11, r11, r4 \n\t" "and r11, r11, r2 \n\t" "eor r4, r4, r11 \n\t"
            "sbcs  r11, r12, r5 \n\t"
            "eor   r11, r11, r5 \n\t" "and r11, r11, r2 \n\t" "eor r5, r5, r11 \n\t"
            "sbcs  r11, r12, r6 \n\t"
            "eor   r11, r11, r6 \n\t" "and r11, r11, r2 \n\t" "eor r6, r6, r11 \n\t"
            "sbcs  r11, r12, r7 \n\t"
            "eor   r11, r11, r7 \n\t" "and r11, r11, r2 \n\t" "eor r7, r7, r11 \n\t"
            "sbcs  r11, r12, r8 \n\t"
            "eor   r11, r11, r8 \n\t" "and r11, r11, r2 \n\t" "eor r8, r8, r11 \n\t"
            "sbcs  r11, r12, r9 \n\t"
            "eor   r11, r11, r9 \n\t" "and r11, r11, r2 \n\t" "eor r9, r9, r11 \n\t"
            "sbc   r11, r12, r10 \n\t"
            "eor   r11, r11, r10 \n\t" "and r11, r11, r2 \n\t" "eor r10, r10, r11 \n\t"
            "stmia r0, {r3-r10} \n\t"
            : "+r" (r0), "+r" (r2)
            :
            : "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "cc", "memory"
        );
    }
}
#endif /* uECC_USE_X25519_COMB_AFFINE2 */
#endif /* uECC_X25519_COMB */


#if uECC_ASM_MULT_UNROLL && !uECC_X25519_PTR_SWAP && uECC_SUPPORTS_x25519
/* MVE constant-time 256-bit (8-word = 2 Q-regs) conditional swap for X25519 ladder.
   Wipes q0..q3 and clears VPR.P0 on exit. */
#define asm_fe25519_cswap 1
uECC_MAYBE_UNUSED static void fe25519_cswap(uint32_t *a, uint32_t *b, uint32_t swap) {
    __asm__ volatile (
        ".syntax unified \n\t"
        "veor      q3, q3, q3 \n\t"
        "vcmp.u32  ne, q3, %[sw] \n\t"
        "vldrw.u32 q0, [%[a], #0] \n\t"
        "vldrw.u32 q1, [%[b], #0] \n\t"
        "vpsel     q2, q1, q0 \n\t"
        "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[a], #0] \n\t"
        "vstrw.32  q1, [%[b], #0] \n\t"
        "vldrw.u32 q0, [%[a], #16] \n\t"
        "vldrw.u32 q1, [%[b], #16] \n\t"
        "vpsel     q2, q1, q0 \n\t"
        "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[a], #16] \n\t"
        "vstrw.32  q1, [%[b], #16] \n\t"
        "veor      q0, q0, q0 \n\t"
        "veor      q1, q1, q1 \n\t"
        "veor      q2, q2, q2 \n\t"
        "veor      q3, q3, q3 \n\t"
        "vcmp.u32  ne, q0, q0 \n\t"
        : : [a] "r" (a), [b] "r" (b), [sw] "r" (swap)
        : "q0", "q1", "q2", "q3", "memory"
    );
}
#endif /* uECC_ASM_MULT_UNROLL && !uECC_X25519_PTR_SWAP && uECC_SUPPORTS_x25519 */

#if !uECC_ASM_MULT_UNROLL
/* ============================================================================
   4. MVE 10-limb Radix-2^25.5 Curve25519 / Ed25519 Engine
   ============================================================================ */

/* 10 limbs stored in 12 uint32_t words (limbs 10 and 11 always 0 for aligned 3-Q-reg loads). */
typedef struct {
    uint32_t v[12];
} mve_fe10;

static const uint32_t MVE_FE10_MUL2_ODD[4] = {1u, 2u, 1u, 2u};
static const uint32_t MVE_FE10_2P[12] = {
    0x07FFFFDAu, 0x03FFFFFEu, 0x07FFFFFEu, 0x03FFFFFEu,
    0x07FFFFFEu, 0x03FFFFFEu, 0x07FFFFFEu, 0x03FFFFFEu,
    0x07FFFFFEu, 0x03FFFFFEu, 0u,          0u
};
static const uint32_t MVE_FE10_4P[12] = {
    0x0FFFFFB4u, 0x07FFFFFCu, 0x0FFFFFFCu, 0x07FFFFFCu,
    0x0FFFFFFCu, 0x07FFFFFCu, 0x0FFFFFFCu, 0x07FFFFFCu,
    0x0FFFFFFCu, 0x07FFFFFCu, 0u,          0u
};

static inline void mve_wipe_all_q(void) {
    __asm__ volatile (
        ".syntax unified \n\t"
        "veor     q0, q0, q0 \n\t"
        "veor     q1, q1, q1 \n\t"
        "veor     q2, q2, q2 \n\t"
        "veor     q3, q3, q3 \n\t"
        "veor     q4, q4, q4 \n\t"
        "veor     q5, q5, q5 \n\t"
        "veor     q6, q6, q6 \n\t"
        "veor     q7, q7, q7 \n\t"
        "vcmp.u32 ne, q0, q0 \n\t"
        : : : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "memory"
    );
}

static inline void mve_wipe_mem(void *p, unsigned bytes) {
    volatile uint32_t *vp = (volatile uint32_t *)p;
    unsigned n = bytes >> 2;
    while (n--) {
        *vp++ = 0u;
    }
}

/* Convert packed 8x32-bit semi-reduced (mod 2^256 - 38) -> 10x25.5-bit limbs. */
static void mve_fe10_from8x32(mve_fe10 *out, const uint32_t in[8]) {
    uint32_t w0 = in[0], w1 = in[1], w2 = in[2], w3 = in[3];
    uint32_t w4 = in[4], w5 = in[5], w6 = in[6], w7 = in[7];
    uint32_t top = (w7 >> 31) * 19u;
    out->v[0] = (w0 & 0x03FFFFFFu) + top;
    out->v[1] = ((w0 >> 26) | (w1 << 6)) & 0x01FFFFFFu;
    out->v[2] = ((w1 >> 19) | (w2 << 13)) & 0x03FFFFFFu;
    out->v[3] = ((w2 >> 13) | (w3 << 19)) & 0x01FFFFFFu;
    out->v[4] =  (w3 >> 6);
    out->v[5] =   w4 & 0x01FFFFFFu;
    out->v[6] = ((w4 >> 25) | (w5 << 7)) & 0x03FFFFFFu;
    out->v[7] = ((w5 >> 19) | (w6 << 13)) & 0x01FFFFFFu;
    out->v[8] = ((w6 >> 12) | (w7 << 20)) & 0x03FFFFFFu;
    out->v[9] =  (w7 >> 6) & 0x01FFFFFFu;
    out->v[10] = 0u;
    out->v[11] = 0u;
    /* Normalize top carry if out->v[0] >= 2^26. */
    out->v[1] += out->v[0] >> 26;
    out->v[0] &= 0x03FFFFFFu;
}

/* Full carry normalize 10x25.5-bit limbs -> strictly canonical-width even < 2^26, odd < 2^25
   (with v[1] <= 2^25 + 1). */
static void mve_fe10_carry(mve_fe10 *a) {
    uint32_t c;
    c = a->v[0] >> 26; a->v[0] &= 0x03FFFFFFu; a->v[1] += c;
    c = a->v[1] >> 25; a->v[1] &= 0x01FFFFFFu; a->v[2] += c;
    c = a->v[2] >> 26; a->v[2] &= 0x03FFFFFFu; a->v[3] += c;
    c = a->v[3] >> 25; a->v[3] &= 0x01FFFFFFu; a->v[4] += c;
    c = a->v[4] >> 26; a->v[4] &= 0x03FFFFFFu; a->v[5] += c;
    c = a->v[5] >> 25; a->v[5] &= 0x01FFFFFFu; a->v[6] += c;
    c = a->v[6] >> 26; a->v[6] &= 0x03FFFFFFu; a->v[7] += c;
    c = a->v[7] >> 25; a->v[7] &= 0x01FFFFFFu; a->v[8] += c;
    c = a->v[8] >> 26; a->v[8] &= 0x03FFFFFFu; a->v[9] += c;
    c = a->v[9] >> 25; a->v[9] &= 0x01FFFFFFu; a->v[0] += c * 19u;
    c = a->v[0] >> 26; a->v[0] &= 0x03FFFFFFu; a->v[1] += c;
}

/* Convert 10x25.5-bit limbs -> packed 8x32-bit semi-reduced (mod 2^256 - 38). */
static void mve_fe10_to8x32(uint32_t out[8], const mve_fe10 *in) {
    mve_fe10 t = *in;
    uint32_t c;
    mve_fe10_carry(&t);
    /* Second pass guarantees v[1] < 2^25 and every limb strictly within width. */
    c = t.v[1] >> 25; t.v[1] &= 0x01FFFFFFu; t.v[2] += c;
    c = t.v[2] >> 26; t.v[2] &= 0x03FFFFFFu; t.v[3] += c;
    c = t.v[3] >> 25; t.v[3] &= 0x01FFFFFFu; t.v[4] += c;
    c = t.v[4] >> 26; t.v[4] &= 0x03FFFFFFu; t.v[5] += c;
    c = t.v[5] >> 25; t.v[5] &= 0x01FFFFFFu; t.v[6] += c;
    c = t.v[6] >> 26; t.v[6] &= 0x03FFFFFFu; t.v[7] += c;
    c = t.v[7] >> 25; t.v[7] &= 0x01FFFFFFu; t.v[8] += c;
    c = t.v[8] >> 26; t.v[8] &= 0x03FFFFFFu; t.v[9] += c;
    c = t.v[9] >> 25; t.v[9] &= 0x01FFFFFFu; t.v[0] += c * 19u;
    c = t.v[0] >> 26; t.v[0] &= 0x03FFFFFFu; t.v[1] += c;
    /* Note: since c <= 1 and t.v[1] was <= 1 after carry if it overflowed, all limbs fit. */
    out[0] =  t.v[0] | (t.v[1] << 26);
    out[1] = (t.v[1] >> 6)  | (t.v[2] << 19);
    out[2] = (t.v[2] >> 13) | (t.v[3] << 13);
    out[3] = (t.v[3] >> 19) | (t.v[4] << 6);
    out[4] =  t.v[5] | (t.v[6] << 25);
    out[5] = (t.v[6] >> 7)  | (t.v[7] << 19);
    out[6] = (t.v[7] >> 13) | (t.v[8] << 12);
    out[7] = (t.v[8] >> 20) | (t.v[9] << 6);
}

/* MVE 10-limb add: r = a + b (3 Q-reg vadd.i32). */
static inline void mve_fe10_add(mve_fe10 *r, const mve_fe10 *a, const mve_fe10 *b) {
    __asm__ volatile (
        ".syntax unified \n\t"
        "vldrw.u32 q0, [%[a], #0] \n\t"
        "vldrw.u32 q1, [%[a], #16] \n\t"
        "vldrw.u32 q2, [%[a], #32] \n\t"
        "vldrw.u32 q3, [%[b], #0] \n\t"
        "vadd.i32  q0, q0, q3 \n\t"
        "vldrw.u32 q3, [%[b], #16] \n\t"
        "vadd.i32  q1, q1, q3 \n\t"
        "vldrw.u32 q3, [%[b], #32] \n\t"
        "vadd.i32  q2, q2, q3 \n\t"
        "vstrw.32  q0, [%[r], #0] \n\t"
        "vstrw.32  q1, [%[r], #16] \n\t"
        "vstrw.32  q2, [%[r], #32] \n\t"
        : : [r] "r" (r->v), [a] "r" (a->v), [b] "r" (b->v)
        : "q0", "q1", "q2", "q3", "memory"
    );
}

/* MVE 10-limb sub with +2p bias: r = a + 2p - b (safe when b <= 2p). */
static inline void mve_fe10_sub2p(mve_fe10 *r, const mve_fe10 *a, const mve_fe10 *b) {
    const uint32_t *p2 = MVE_FE10_2P;
    __asm__ volatile (
        ".syntax unified \n\t"
        "vldrw.u32 q0, [%[a], #0] \n\t"
        "vldrw.u32 q3, [%[p2], #0] \n\t"
        "vadd.i32  q0, q0, q3 \n\t"
        "vldrw.u32 q3, [%[b], #0] \n\t"
        "vsub.i32  q0, q0, q3 \n\t"
        "vstrw.32  q0, [%[r], #0] \n\t"
        "vldrw.u32 q1, [%[a], #16] \n\t"
        "vldrw.u32 q3, [%[p2], #16] \n\t"
        "vadd.i32  q1, q1, q3 \n\t"
        "vldrw.u32 q3, [%[b], #16] \n\t"
        "vsub.i32  q1, q1, q3 \n\t"
        "vstrw.32  q1, [%[r], #16] \n\t"
        "vldrw.u32 q2, [%[a], #32] \n\t"
        "vldrw.u32 q3, [%[p2], #32] \n\t"
        "vadd.i32  q2, q2, q3 \n\t"
        "vldrw.u32 q3, [%[b], #32] \n\t"
        "vsub.i32  q2, q2, q3 \n\t"
        "vstrw.32  q2, [%[r], #32] \n\t"
        : : [r] "r" (r->v), [a] "r" (a->v), [b] "r" (b->v), [p2] "r" (p2)
        : "q0", "q1", "q2", "q3", "memory"
    );
}

/* MVE 10-limb sub with +4p bias + carry: r = carry(a + 4p - b) (safe when b <= 4p). */
uECC_MAYBE_UNUSED static void mve_fe10_sub4p_carry(mve_fe10 *r, const mve_fe10 *a, const mve_fe10 *b) {
    const uint32_t *p4 = MVE_FE10_4P;
    __asm__ volatile (
        ".syntax unified \n\t"
        "vldrw.u32 q0, [%[a], #0] \n\t"
        "vldrw.u32 q3, [%[p4], #0] \n\t"
        "vadd.i32  q0, q0, q3 \n\t"
        "vldrw.u32 q3, [%[b], #0] \n\t"
        "vsub.i32  q0, q0, q3 \n\t"
        "vstrw.32  q0, [%[r], #0] \n\t"
        "vldrw.u32 q1, [%[a], #16] \n\t"
        "vldrw.u32 q3, [%[p4], #16] \n\t"
        "vadd.i32  q1, q1, q3 \n\t"
        "vldrw.u32 q3, [%[b], #16] \n\t"
        "vsub.i32  q1, q1, q3 \n\t"
        "vstrw.32  q1, [%[r], #16] \n\t"
        "vldrw.u32 q2, [%[a], #32] \n\t"
        "vldrw.u32 q3, [%[p4], #32] \n\t"
        "vadd.i32  q2, q2, q3 \n\t"
        "vldrw.u32 q3, [%[b], #32] \n\t"
        "vsub.i32  q2, q2, q3 \n\t"
        "vstrw.32  q2, [%[r], #32] \n\t"
        : : [r] "r" (r->v), [a] "r" (a->v), [b] "r" (b->v), [p4] "r" (p4)
        : "q0", "q1", "q2", "q3", "memory"
    );
    mve_fe10_carry(r);
}

/* MVE 10-limb fused addsub: sum = a + b, diff = a + 2p - b (alias-safe for sum/diff == a/b). */
static inline void mve_fe10_addsub(mve_fe10 *sum, mve_fe10 *diff,
                                   const mve_fe10 *a, const mve_fe10 *b) {
    const uint32_t *p2 = MVE_FE10_2P;
    __asm__ volatile (
        ".syntax unified \n\t"
        /* Chunk 0 */
        "vldrw.u32 q0, [%[a], #0] \n\t"
        "vldrw.u32 q1, [%[b], #0] \n\t"
        "vldrw.u32 q2, [%[p2], #0] \n\t"
        "vadd.i32  q3, q0, q1 \n\t"
        "vadd.i32  q0, q0, q2 \n\t"
        "vsub.i32  q0, q0, q1 \n\t"
        "vstrw.32  q3, [%[s], #0] \n\t"
        "vstrw.32  q0, [%[d], #0] \n\t"
        /* Chunk 1 */
        "vldrw.u32 q0, [%[a], #16] \n\t"
        "vldrw.u32 q1, [%[b], #16] \n\t"
        "vldrw.u32 q2, [%[p2], #16] \n\t"
        "vadd.i32  q3, q0, q1 \n\t"
        "vadd.i32  q0, q0, q2 \n\t"
        "vsub.i32  q0, q0, q1 \n\t"
        "vstrw.32  q3, [%[s], #16] \n\t"
        "vstrw.32  q0, [%[d], #16] \n\t"
        /* Chunk 2 */
        "vldrw.u32 q0, [%[a], #32] \n\t"
        "vldrw.u32 q1, [%[b], #32] \n\t"
        "vldrw.u32 q2, [%[p2], #32] \n\t"
        "vadd.i32  q3, q0, q1 \n\t"
        "vadd.i32  q0, q0, q2 \n\t"
        "vsub.i32  q0, q0, q1 \n\t"
        "vstrw.32  q3, [%[s], #32] \n\t"
        "vstrw.32  q0, [%[d], #32] \n\t"
        : : [s] "r" (sum->v), [d] "r" (diff->v), [a] "r" (a->v), [b] "r" (b->v), [p2] "r" (p2)
        : "q0", "q1", "q2", "q3", "memory"
    );
}

/* MVE constant-time conditional swap of two 10-limb field pairs (x0<->x1, z0<->z1). */
uECC_MAYBE_UNUSED static inline void mve_fe10_cswap2(mve_fe10 *x0, mve_fe10 *x1,
                                                     mve_fe10 *z0, mve_fe10 *z1,
                                                     uint32_t swap) {
    __asm__ volatile (
        ".syntax unified \n\t"
        "veor      q3, q3, q3 \n\t"
        "vcmp.u32  ne, q3, %[sw] \n\t"
        /* x0 <-> x1 */
        "vldrw.u32 q0, [%[x0], #0] \n\t"  "vldrw.u32 q1, [%[x1], #0] \n\t"
        "vpsel     q2, q1, q0 \n\t"       "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[x0], #0] \n\t"  "vstrw.32  q1, [%[x1], #0] \n\t"
        "vldrw.u32 q0, [%[x0], #16] \n\t" "vldrw.u32 q1, [%[x1], #16] \n\t"
        "vpsel     q2, q1, q0 \n\t"       "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[x0], #16] \n\t" "vstrw.32  q1, [%[x1], #16] \n\t"
        "vldrw.u32 q0, [%[x0], #32] \n\t" "vldrw.u32 q1, [%[x1], #32] \n\t"
        "vpsel     q2, q1, q0 \n\t"       "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[x0], #32] \n\t" "vstrw.32  q1, [%[x1], #32] \n\t"
        /* z0 <-> z1 */
        "vldrw.u32 q0, [%[z0], #0] \n\t"  "vldrw.u32 q1, [%[z1], #0] \n\t"
        "vpsel     q2, q1, q0 \n\t"       "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[z0], #0] \n\t"  "vstrw.32  q1, [%[z1], #0] \n\t"
        "vldrw.u32 q0, [%[z0], #16] \n\t" "vldrw.u32 q1, [%[z1], #16] \n\t"
        "vpsel     q2, q1, q0 \n\t"       "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[z0], #16] \n\t" "vstrw.32  q1, [%[z1], #16] \n\t"
        "vldrw.u32 q0, [%[z0], #32] \n\t" "vldrw.u32 q1, [%[z1], #32] \n\t"
        "vpsel     q2, q1, q0 \n\t"       "vpsel     q1, q0, q1 \n\t"
        "vstrw.32  q2, [%[z0], #32] \n\t" "vstrw.32  q1, [%[z1], #32] \n\t"
        : : [x0] "r" (x0->v), [x1] "r" (x1->v), [z0] "r" (z0->v), [z1] "r" (z1->v), [sw] "r" (swap)
        : "q0", "q1", "q2", "q3", "memory"
    );
}

/* Inner 10-limb MVE fe25519_mul using caller-provided 24-word scratch B_rev.
   Caller wipes Q regs + B_rev before returning from top-level MVE entry point.
   Safe for inputs up to 3*2^26 (even) / 3*2^25 + 2^17 (odd): max 32-bit operand < 3.83e9 < 2^32,
   max 64-bit column sum < 2^62.5 << 2^64. Alias-safe for r == a, r == b, a == b. */
uECC_NOINLINE static void mve_fe10_mul_inner(mve_fe10 *r,
                                             const mve_fe10 *a,
                                             const mve_fe10 *b,
                                             uint32_t B_rev[24]) {
    register uint32_t *r0 __asm__("r0") = r->v;
    register const uint32_t *r1 __asm__("r1") = a->v;
    register const uint32_t *r2 __asm__("r2") = b->v;
    register uint32_t *r3 __asm__("r3") = B_rev;
    register const uint32_t *r8 __asm__("r8") = MVE_FE10_MUL2_ODD;
    __asm__ volatile (
        ".syntax unified \n\t"
        "vldrw.u32 q7, [r8] \n\t"
        "vldrw.u32 q0, [r1, #0] \n\t"
        "vldrw.u32 q1, [r1, #16] \n\t"
        "vldrw.u32 q2, [r1, #32] \n\t"
        "vmul.i32  q3, q0, q7 \n\t"
        "vmul.i32  q4, q1, q7 \n\t"
        "vmul.i32  q5, q2, q7 \n\t"

        "ldmia     r2!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #36] \n\t"
        "str       r5, [r3, #32] \n\t"
        "str       r6, [r3, #28] \n\t"
        "str       r7, [r3, #24] \n\t"
        "ldmia     r2!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r3, #20] \n\t"
        "str       r5, [r3, #16] \n\t"
        "str       r6, [r3, #12] \n\t"
        "str       r7, [r3, #8] \n\t"
        "ldrd      r4, r5, [r2] \n\t"
        "str       r4, [r3, #4] \n\t"
        "str       r5, [r3, #0] \n\t"

        "movs      r12, #19 \n\t"
        "vldrw.u32 q6, [r3, #0] \n\t"
        "vmul.i32  q6, q6, r12 \n\t"
        "vstrw.32  q6, [r3, #40] \n\t"
        "vldrw.u32 q6, [r3, #16] \n\t"
        "vmul.i32  q6, q6, r12 \n\t"
        "vstrw.32  q6, [r3, #56] \n\t"
        "ldr       r4, [r3, #32] \n\t"
        "mul       r4, r4, r12 \n\t"
        "str       r4, [r3, #72] \n\t"

        "add       r3, r3, #36 \n\t"
        "movs      r4, #0 \n\t"
        "movs      r5, #0 \n\t"
        "mvn       r6, #0xFC000000 \n\t"
        "mvn       r7, #0xFE000000 \n\t"
        "movs      r12, #5 \n\t"
        "dls       lr, r12 \n\t"
        "1: \n\t"
        "vldrw.u32     q6, [r3, #32] \n\t"
        "vmlaldava.u32 r4, r5, q5, q6 \n\t"
        "vldrw.u32     q6, [r3, #16] \n\t"
        "vmlaldava.u32 r4, r5, q4, q6 \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q3, q6 \n\t"
        "and           r12, r4, r6 \n\t"
        "str           r12, [r0], #4 \n\t"
        "lsrl          r4, r5, #26 \n\t"

        "vldrw.u32     q6, [r3, #32] \n\t"
        "vmlaldava.u32 r4, r5, q2, q6 \n\t"
        "vldrw.u32     q6, [r3, #16] \n\t"
        "vmlaldava.u32 r4, r5, q1, q6 \n\t"
        "vldrw.u32     q6, [r3], #-4 \n\t"
        "vmlaldava.u32 r4, r5, q0, q6 \n\t"
        "and           r12, r4, r7 \n\t"
        "str           r12, [r0], #4 \n\t"
        "lsrl          r4, r5, #25 \n\t"
        "le            lr, 1b \n\t"

        "movs      r12, #0 \n\t"
        "strd      r12, r12, [r0] \n\t"
        "sub       r0, r0, #40 \n\t"
        "ldr       r2, [r0, #0] \n\t"
        "movs      r12, #19 \n\t"
        "movs      r1, #0 \n\t"
        "umaal     r2, r1, r4, r12 \n\t"
        "mla       r1, r5, r12, r1 \n\t"
        "and       r4, r2, r6 \n\t"
        "str       r4, [r0, #0] \n\t"
        "lsrl      r2, r1, #26 \n\t"
        "ldr       r4, [r0, #4] \n\t"
        "add       r4, r4, r2 \n\t"
        "str       r4, [r0, #4] \n\t"
        : "+r" (r0), "+r" (r1), "+r" (r2), "+r" (r3), "+r" (r8)
        :
        : "r4", "r5", "r6", "r7", "r12", "lr",
          "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "cc", "memory"
    );
}

/* Inner 10-limb MVE fe25519_sq using half-product vmlaldava.u32 + umlal (~115 insns).
   Uses caller-provided 24-word scratch S_buf (S[0..9]=a[9..0], S[10..18]=19*a[9..1]).
   Safe for inputs up to 3*2^26 (even) / 3*2^25 + 2^17 (odd). Alias-safe for r == a. */
uECC_NOINLINE static void mve_fe10_sq_inner(mve_fe10 *r,
                                            const mve_fe10 *a,
                                            uint32_t S[24]) {
    uint32_t Ae[12];
    register uint32_t *r0 __asm__("r0") = r->v;
    register const uint32_t *r1 __asm__("r1") = a->v;
    register uint32_t *r2 __asm__("r2") = S;
    register uint32_t *r3 __asm__("r3") = Ae;
    register const uint32_t *r8 __asm__("r8") = MVE_FE10_MUL2_ODD;
    __asm__ volatile (
        ".syntax unified \n\t"
        /* q0,q1,q2 = Ao = 2*a[0..9]; Ae = {2a0, 4a1, 2a2, 4a3, ...} in q3,q4,q5 & [r3] */
        "vldrw.u32 q7, [r8] \n\t"
        "vldrw.u32 q0, [r1, #0] \n\t"
        "vldrw.u32 q1, [r1, #16] \n\t"
        "vldrw.u32 q2, [r1, #32] \n\t"
        "vadd.i32  q0, q0, q0 \n\t"     /* Ao[0..3] = 2*a[0..3] */
        "vadd.i32  q1, q1, q1 \n\t"     /* Ao[4..7] = 2*a[4..7] */
        "vadd.i32  q2, q2, q2 \n\t"     /* Ao[8..9] = 2*a[8..9] */
        "vmul.i32  q3, q0, q7 \n\t"     /* Ae[0..3] */
        "vmul.i32  q4, q1, q7 \n\t"     /* Ae[4..7] */
        "vmul.i32  q5, q2, q7 \n\t"     /* Ae[8..9] */
        "vstrw.32  q3, [r3, #0] \n\t"
        "vstrw.32  q4, [r3, #16] \n\t"
        "vstrw.32  q5, [r3, #32] \n\t"

        /* Build S[0..9] = a[9..0] and S[10..18] = 19*a[9..1] */
        "ldmia     r1!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r2, #36] \n\t"  /* S[9]=a0 */
        "str       r5, [r2, #32] \n\t"  /* S[8]=a1 */
        "str       r6, [r2, #28] \n\t"  /* S[7]=a2 */
        "str       r7, [r2, #24] \n\t"  /* S[6]=a3 */
        "ldmia     r1!, {r4, r5, r6, r7} \n\t"
        "str       r4, [r2, #20] \n\t"  /* S[5]=a4 */
        "str       r5, [r2, #16] \n\t"  /* S[4]=a5 */
        "str       r6, [r2, #12] \n\t"  /* S[3]=a6 */
        "str       r7, [r2, #8] \n\t"   /* S[2]=a7 */
        "ldrd      r4, r5, [r1] \n\t"
        "str       r4, [r2, #4] \n\t"   /* S[1]=a8 */
        "str       r5, [r2, #0] \n\t"   /* S[0]=a9 */

        "movs      r12, #19 \n\t"
        "vldrw.u32 q6, [r2, #0] \n\t"
        "vmul.i32  q6, q6, r12 \n\t"
        "vstrw.32  q6, [r2, #40] \n\t"  /* S[10..13]=w9,w8,w7,w6 */
        "vldrw.u32 q6, [r2, #16] \n\t"
        "vmul.i32  q6, q6, r12 \n\t"
        "vstrw.32  q6, [r2, #56] \n\t"  /* S[14..17]=w5,w4,w3,w2 */
        "ldr       r4, [r2, #32] \n\t"
        "mul       r4, r4, r12 \n\t"
        "str       r4, [r2, #72] \n\t"  /* S[18]=w1 */

        "mvn       r6, #0xFC000000 \n\t" /* r6 = M26 */
        "mvn       r7, #0xFE000000 \n\t" /* r7 = M25 */

        /* k=0: a0*a0 + Ae[1..4].S[10..13] + 2*a5*w5 */
        "ldr       r8, [r2, #36] \n\t"
        "umull     r4, r5, r8, r8 \n\t"         /* a0*a0 */
        "vldrw.u32 q6, [r3, #4] \n\t"           /* Ae[1..4] */
        "vldrw.u32 q7, [r2, #40] \n\t"          /* S[10..13] = w9,w8,w7,w6 */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"
        "ldr       r8, [r2, #16] \n\t"          /* a5 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a5 */
        "ldr       r12, [r2, #56] \n\t"         /* w5 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r6 \n\t"
        "str       r12, [r0, #0] \n\t"
        "lsrl      r4, r5, #26 \n\t"

        /* k=1: Ao[0]*a1 + Ao[2..5].S[10..13] (q7 still holds S[10..13]!) */
        "ldr       r8, [r3, #0] \n\t"           /* 2*a0 */
        "ldr       r12, [r2, #32] \n\t"         /* a1 */
        "umlal     r4, r5, r8, r12 \n\t"
        /* Build Ao[2..5] in q6 via r1 (r1 now points to &a[8]; r1-32=&a[0], r1-24=&a[2]) */
        "vldrw.u32 q6, [r1, #-24] \n\t"         /* a[2..5] */
        "vadd.i32  q6, q6, q6 \n\t"             /* Ao[2..5] = 2*a[2..5] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"
        "and       r12, r4, r7 \n\t"
        "str       r12, [r0, #4] \n\t"
        "lsrl      r4, r5, #25 \n\t"

        /* k=2: 2*a0*a2 + 2*a1*a1 + (q3*w9 + d4*w8 + q5*w7 + a6*w6)
           Note: Ae[3..6].S[10..13] has 2*a6*w6 instead of a6*w6; subtract a6*w6 or load directly:
           Use vldrw q6=[r3,#12] (Ae[3..6]), replace lane 3 with a6 (1 vmov!), then vmlaldava! */
        "vldrw.u32 q6, [r3, #12] \n\t"          /* [q3, d4, q5, d6] */
        "ldr       r8, [r2, #12] \n\t"          /* a6 */
        "vmov.32   q6[3], r8 \n\t"              /* [q3, d4, q5, a6] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"     /* q7 still holds S[10..13]! */
        "ldr       r8, [r3, #0] \n\t"           /* 2*a0 */
        "ldr       r12, [r2, #28] \n\t"         /* a2 */
        "umlal     r4, r5, r8, r12 \n\t"
        "ldr       r8, [r2, #32] \n\t"          /* a1 */
        "lsl       r12, r8, #1 \n\t"            /* 2*a1 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r6 \n\t"
        "str       r12, [r0, #8] \n\t"
        "lsrl      r4, r5, #26 \n\t"

        /* k=3: 2*a0*a3 + 2*a1*a2 + 2*a4*w9 + 2*a5*w8 + 2*a6*w7
           Use q1=[d4,d5,d6,d7] with lane 3 zeroed -> q6, dot q7=[w9,w8,w7,w6]! */
        "movs      r12, #0 \n\t"
        "vmov      q6, q1 \n\t"
        "vmov.32   q6[3], r12 \n\t"             /* [d4, d5, d6, 0] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"
        "ldr       r8, [r3, #0] \n\t"           /* 2*a0 */
        "ldr       r12, [r2, #24] \n\t"         /* a3 */
        "umlal     r4, r5, r8, r12 \n\t"
        "ldr       r8, [r2, #32] \n\t"          /* a1 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a1 */
        "ldr       r12, [r2, #28] \n\t"         /* a2 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r7 \n\t"
        "str       r12, [r0, #12] \n\t"
        "lsrl      r4, r5, #25 \n\t"

        /* k=4: 2*a0*a4 + 4*a1*a3 + a2*a2 + 4*a5*w9 + 2*a6*w8 + 2*a7*w7 */
        "vldrw.u32 q6, [r3, #20] \n\t"          /* [q5, d6, q7, d8] */
        "ldr       r8, [r2, #8] \n\t"           /* a7 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a7 */
        "vmov.32   q6[2], r8 \n\t"              /* [q5, d6, 2*a7, d8] */
        "movs      r12, #0 \n\t"
        "vmov.32   q6[3], r12 \n\t"             /* [q5, d6, 2*a7, 0] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"     /* 4*a5*w9 + 2*a6*w8 + 2*a7*w7 */
        "vmov      q6, q3 \n\t"                 /* [d0, q1, d2, q3] */
        "ldr       r8, [r2, #28] \n\t"          /* a2 */
        "vmov.32   q6[2], r8 \n\t"              /* [d0, q1, a2, q3] */
        "vmov.32   q6[3], r12 \n\t"             /* [d0, q1, a2, 0] */
        "vldrw.u32 q7, [r2, #20] \n\t"          /* S[5..8] = [a4, a3, a2, a1] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"     /* d0*a4 + q1*a3 + a2*a2 */
        "and       r12, r4, r6 \n\t"
        "str       r12, [r0, #16] \n\t"
        "lsrl      r4, r5, #26 \n\t"

        /* k=5: [d0, d1, d2, 0].[a5, a4, a3, a2] + 2*a6*w9 + 2*a7*w8 */
        "vmov      q6, q0 \n\t"
        "movs      r12, #0 \n\t"
        "vmov.32   q6[3], r12 \n\t"             /* [d0, d1, d2, 0] */
        "vldrw.u32 q7, [r2, #16] \n\t"          /* S[4..7] = [a5, a4, a3, a2] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"
        "ldr       r8, [r2, #12] \n\t"          /* a6 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a6 */
        "ldr       r12, [r2, #40] \n\t"         /* w9 */
        "umlal     r4, r5, r8, r12 \n\t"
        "ldr       r8, [r2, #8] \n\t"           /* a7 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a7 */
        "ldr       r12, [r2, #44] \n\t"         /* w8 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r7 \n\t"
        "str       r12, [r0, #20] \n\t"
        "lsrl      r4, r5, #25 \n\t"

        /* k=6: [d0, q1, d2, 2*a3].[a6, a5, a4, a3] + 4*a7*w9 + a8*w8 */
        "vmov      q6, q3 \n\t"
        "ldr       r8, [r2, #24] \n\t"          /* a3 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a3 */
        "vmov.32   q6[3], r8 \n\t"
        "vldrw.u32 q7, [r2, #12] \n\t"          /* S[3..6] = [a6, a5, a4, a3] */
        "vmlaldava.u32 r4, r5, q6, q7 \n\t"
        "ldr       r8, [r3, #28] \n\t"          /* q7 = 4*a7 */
        "ldr       r12, [r2, #40] \n\t"         /* w9 */
        "umlal     r4, r5, r8, r12 \n\t"
        "ldr       r8, [r2, #4] \n\t"           /* a8 */
        "ldr       r12, [r2, #44] \n\t"         /* w8 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r6 \n\t"
        "str       r12, [r0, #24] \n\t"
        "lsrl      r4, r5, #26 \n\t"

        /* k=7: Ao[0..3].[a7, a6, a5, a4] + 2*a8*w9 */
        "vldrw.u32 q7, [r2, #8] \n\t"           /* S[2..5] = [a7, a6, a5, a4] */
        "vmlaldava.u32 r4, r5, q0, q7 \n\t"
        "ldr       r8, [r2, #4] \n\t"           /* a8 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a8 */
        "ldr       r12, [r2, #40] \n\t"         /* w9 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r7 \n\t"
        "str       r12, [r0, #28] \n\t"
        "lsrl      r4, r5, #25 \n\t"

        /* k=8: Ae[0..3].[a8, a7, a6, a5] + a4*a4 + 2*a9*w9 */
        "vldrw.u32 q7, [r2, #4] \n\t"           /* S[1..4] = [a8, a7, a6, a5] */
        "vmlaldava.u32 r4, r5, q3, q7 \n\t"
        "ldr       r8, [r2, #20] \n\t"          /* a4 */
        "umlal     r4, r5, r8, r8 \n\t"         /* a4*a4 */
        "ldr       r8, [r2, #0] \n\t"           /* a9 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a9 */
        "ldr       r12, [r2, #40] \n\t"         /* w9 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r6 \n\t"
        "str       r12, [r0, #32] \n\t"
        "lsrl      r4, r5, #26 \n\t"

        /* k=9: Ao[0..3].[a9, a8, a7, a6] + 2*a4*a5 */
        "vldrw.u32 q7, [r2, #0] \n\t"           /* S[0..3] = [a9, a8, a7, a6] */
        "vmlaldava.u32 r4, r5, q0, q7 \n\t"
        "ldr       r8, [r2, #20] \n\t"          /* a4 */
        "lsl       r8, r8, #1 \n\t"             /* 2*a4 */
        "ldr       r12, [r2, #16] \n\t"         /* a5 */
        "umlal     r4, r5, r8, r12 \n\t"
        "and       r12, r4, r7 \n\t"
        "str       r12, [r0, #36] \n\t"
        "lsrl      r4, r5, #25 \n\t"

        /* Pad r[10..11] = 0, wrap 19 * {r4, r5} -> r[0] -> r[1] */
        "movs      r12, #0 \n\t"
        "strd      r12, r12, [r0, #40] \n\t"
        "ldr       r2, [r0, #0] \n\t"
        "movs      r12, #19 \n\t"
        "movs      r1, #0 \n\t"
        "umaal     r2, r1, r4, r12 \n\t"
        "mla       r1, r5, r12, r1 \n\t"
        "and       r4, r2, r6 \n\t"
        "str       r4, [r0, #0] \n\t"
        "lsrl      r2, r1, #26 \n\t"
        "ldr       r4, [r0, #4] \n\t"
        "add       r4, r4, r2 \n\t"
        "str       r4, [r0, #4] \n\t"

        /* Wipe local stack Ae */
        "veor      q6, q6, q6 \n\t"
        "vstrw.32  q6, [r3, #0] \n\t"
        "vstrw.32  q6, [r3, #16] \n\t"
        "vstrw.32  q6, [r3, #32] \n\t"
        : "+r" (r0), "+r" (r1), "+r" (r2), "+r" (r3), "+r" (r8)
        :
        : "r4", "r5", "r6", "r7", "r12",
          "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "cc", "memory"
    );
}

/* Fused r = AA + 121665 * E where E = AA + 2p - BB (for X25519 ladder step).
   E[i] <= 3*2^26 -> 121665 * E[i] < 2.45e13 < 2^45 (exact 64-bit carry propagation). */
uECC_MAYBE_UNUSED uECC_NOINLINE
static void mve_fe10_mul121665_add(mve_fe10 *r, const mve_fe10 *aa, const mve_fe10 *e) {
    uint64_t acc = 0u;
    unsigned i;
    for (i = 0; i < 10u; i += 2u) {
        acc += (uint64_t)aa->v[i] + (uint64_t)e->v[i] * 121665ull;
        r->v[i] = (uint32_t)acc & 0x03FFFFFFu;
        acc >>= 26;
        acc += (uint64_t)aa->v[i + 1u] + (uint64_t)e->v[i + 1u] * 121665ull;
        r->v[i + 1u] = (uint32_t)acc & 0x01FFFFFFu;
        acc >>= 25;
    }
    r->v[10] = 0u;
    r->v[11] = 0u;
    acc = (uint64_t)r->v[0] + acc * 19ull;
    r->v[0] = (uint32_t)acc & 0x03FFFFFFu;
    r->v[1] += (uint32_t)(acc >> 26);
}

/* Repeated squaring in 10-limb MVE. */
uECC_MAYBE_UNUSED static void mve_fe10_sq_n(mve_fe10 *r, const mve_fe10 *a,
                                            unsigned n, uint32_t S[24]) {
    mve_fe10_sq_inner(r, a, S);
    while (--n) {
        mve_fe10_sq_inner(r, r, S);
    }
}

/* MVE fe25519_pow250m1: computes out250 = z^(2^250 - 1) and optionally out11 = z^11. */
uECC_MAYBE_UNUSED uECC_NOINLINE
static void mve_fe25519_pow250m1(uint32_t out250[8], uint32_t out11[8], const uint32_t z[8]) {
    mve_fe10 z10, t0, t1, t2;
    uint32_t S[24];
    mve_fe10_from8x32(&z10, z);
    mve_fe10_sq_inner(&t0, &z10, S);          /* z^2 */
    mve_fe10_sq_n(&t1, &t0, 2u, S);           /* z^8 */
    mve_fe10_mul_inner(&t1, &t1, &z10, S);    /* z^9 */
    mve_fe10_mul_inner(&t0, &t0, &t1, S);     /* z^11 */
    if (out11) {
        mve_fe10_to8x32(out11, &t0);
    }
    mve_fe10_sq_inner(&t2, &t0, S);           /* z^22 */
    mve_fe10_mul_inner(&t1, &t1, &t2, S);     /* z^(2^5 - 1) */
    mve_fe10_sq_n(&t2, &t1, 5u, S);
    mve_fe10_mul_inner(&t1, &t2, &t1, S);     /* z^(2^10 - 1) */
    mve_fe10_sq_n(&t2, &t1, 10u, S);
    mve_fe10_mul_inner(&t2, &t2, &t1, S);     /* z^(2^20 - 1) */
    mve_fe10_sq_n(&t0, &t2, 20u, S);
    mve_fe10_mul_inner(&t2, &t0, &t2, S);     /* z^(2^40 - 1) */
    mve_fe10_sq_n(&t0, &t2, 10u, S);
    mve_fe10_mul_inner(&t1, &t0, &t1, S);     /* z^(2^50 - 1) */
    mve_fe10_sq_n(&t2, &t1, 50u, S);
    mve_fe10_mul_inner(&t2, &t2, &t1, S);     /* z^(2^100 - 1) */
    mve_fe10_sq_n(&t0, &t2, 100u, S);
    mve_fe10_mul_inner(&t0, &t0, &t2, S);     /* z^(2^200 - 1) */
    mve_fe10_sq_n(&t0, &t0, 50u, S);
    mve_fe10_mul_inner(&t0, &t0, &t1, S);     /* z^(2^250 - 1) */
    mve_fe10_to8x32(out250, &t0);

    mve_wipe_all_q();
    mve_wipe_mem(S, sizeof(S));
    mve_wipe_mem(&z10, sizeof(z10));
    mve_wipe_mem(&t0, sizeof(t0));
    mve_wipe_mem(&t1, sizeof(t1));
    mve_wipe_mem(&t2, sizeof(t2));
}

#if uECC_SUPPORTS_x25519
/* Full MVE 10-limb X25519 Montgomery ladder (RFC 7748 clamped scalar, projective Z rand). */
uECC_NOINLINE static void mve_x25519_ladder(uint32_t x2_out[8],
                                            uint32_t z2_out[8],
                                            const uint32_t x1_in[8],
                                            const uint32_t z3_in[8],
                                            const uint8_t k[32],
                                            int base_is_9) {
    mve_fe10 x1, x2, z2, x3, z3, A, B, C, D, AA, BB, E, t0;
    uint32_t S[24];
    uint32_t swap;
    int t;
    unsigned i;

    mve_fe10_from8x32(&x1, x1_in);
    mve_fe10_from8x32(&z3, z3_in);
    mve_fe10_mul_inner(&x3, &x1, &z3, S);

#if uECC_X25519_CLAMP_TAIL
    /* Bit 254 is always 1: initial R0 = (x1*z, z) in (x3, z3), R1 = 2*P in (x2, z2). */
    mve_fe10_addsub(&A, &B, &x3, &z3);
    mve_fe10_sq_inner(&AA, &A, S);
    mve_fe10_sq_inner(&BB, &B, S);
    mve_fe10_sub2p(&E, &AA, &BB);
    mve_fe10_mul121665_add(&t0, &AA, &E);
    mve_fe10_mul_inner(&x2, &AA, &BB, S);
    mve_fe10_mul_inner(&z2, &E, &t0, S);
    swap = 1u;
    for (t = 253; t >= 3; --t) {
#else
    x2 = z3;
    for (i = 0; i < 12u; ++i) z2.v[i] = 0u;
    swap = 0u;
    for (t = 254; t >= 0; --t) {
#endif
        uint32_t kt = (uint32_t)((k[t >> 3] >> (t & 7)) & 1u);
        swap ^= kt;
        mve_fe10_cswap2(&x2, &x3, &z2, &z3, swap);
        swap = kt;

        mve_fe10_addsub(&A, &B, &x2, &z2);
        mve_fe10_addsub(&C, &D, &x3, &z3);
        mve_fe10_mul_inner(&z3, &D, &A, S);      /* DA */
        mve_fe10_mul_inner(&x3, &C, &B, S);      /* CB */
        mve_fe10_sq_inner(&AA, &A, S);
        mve_fe10_sq_inner(&BB, &B, S);
        mve_fe10_addsub(&A, &B, &z3, &x3);       /* DA+CB, DA-CB */
        mve_fe10_sq_inner(&x3, &A, S);           /* (DA+CB)^2 */
        mve_fe10_sq_inner(&A, &B, S);            /* (DA-CB)^2 */
        if (base_is_9) {
            /* 9 * A = A + 8 * A (carry-normalized) */
            uint64_t acc = 0u;
            for (i = 0; i < 10u; i += 2u) {
                acc += (uint64_t)A.v[i] * 9ull;
                z3.v[i] = (uint32_t)acc & 0x03FFFFFFu;
                acc >>= 26;
                acc += (uint64_t)A.v[i + 1u] * 9ull;
                z3.v[i + 1u] = (uint32_t)acc & 0x01FFFFFFu;
                acc >>= 25;
            }
            z3.v[10] = 0u; z3.v[11] = 0u;
            acc = (uint64_t)z3.v[0] + acc * 19ull;
            z3.v[0] = (uint32_t)acc & 0x03FFFFFFu;
            z3.v[1] += (uint32_t)(acc >> 26);
        } else {
            mve_fe10_mul_inner(&z3, &A, &x1, S);
        }
        mve_fe10_sub2p(&E, &AA, &BB);
        mve_fe10_mul121665_add(&t0, &AA, &E);
        mve_fe10_mul_inner(&x2, &AA, &BB, S);
        mve_fe10_mul_inner(&z2, &E, &t0, S);
    }
    mve_fe10_cswap2(&x2, &x3, &z2, &z3, swap);

#if uECC_X25519_CLAMP_TAIL
    /* Final 3 doublings (bits 2, 1, 0 are 0 by RFC 7748 clamping). */
    for (t = 0; t < 3; ++t) {
        mve_fe10_addsub(&A, &B, &x2, &z2);
        mve_fe10_sq_inner(&AA, &A, S);
        mve_fe10_sq_inner(&BB, &B, S);
        mve_fe10_sub2p(&E, &AA, &BB);
        mve_fe10_mul121665_add(&t0, &AA, &E);
        mve_fe10_mul_inner(&x2, &AA, &BB, S);
        mve_fe10_mul_inner(&z2, &E, &t0, S);
    }
#endif

    mve_fe10_to8x32(x2_out, &x2);
    mve_fe10_to8x32(z2_out, &z2);

    mve_wipe_all_q();
    mve_wipe_mem(S, sizeof(S));
    mve_wipe_mem(&x1, sizeof(x1)); mve_wipe_mem(&x2, sizeof(x2));
    mve_wipe_mem(&z2, sizeof(z2)); mve_wipe_mem(&x3, sizeof(x3));
    mve_wipe_mem(&z3, sizeof(z3)); mve_wipe_mem(&A, sizeof(A));
    mve_wipe_mem(&B, sizeof(B));   mve_wipe_mem(&C, sizeof(C));
    mve_wipe_mem(&D, sizeof(D));   mve_wipe_mem(&AA, sizeof(AA));
    mve_wipe_mem(&BB, sizeof(BB)); mve_wipe_mem(&E, sizeof(E));
    mve_wipe_mem(&t0, sizeof(t0));
}
#endif /* uECC_SUPPORTS_x25519 */

/* ---- Ed25519 / X25519 Comb Extended Point Ops in 10-limb MVE ---- */

typedef struct {
    mve_fe10 X, Y, Z, T;
} mve_ed10_pt;

typedef struct {
    mve_fe10 yp, ym, d2xy;
} mve_ed10_niels;

#if uECC_SUPPORTS_ed25519
typedef struct {
    mve_fe10 yp, ym, z2, d2t;
} mve_ed10_cached;
#endif

uECC_MAYBE_UNUSED static void mve_ed10_dbl(mve_ed10_pt *P, int need_T, uint32_t S[24]) {
    mve_fe10 A, B, C, D, E, F, G, H;
    mve_fe10_sq_inner(&A, &P->X, S);          /* A = X^2 */
    mve_fe10_sq_inner(&B, &P->Y, S);          /* B = Y^2 */
    mve_fe10_sq_inner(&C, &P->Z, S);
    mve_fe10_add(&C, &C, &C);                 /* C = 2*Z^2 (<= 2*2^26) */
    mve_fe10_add(&D, &P->X, &P->Y);
    mve_fe10_sq_inner(&D, &D, S);             /* D = (X+Y)^2 */
    mve_fe10_addsub(&H, &G, &B, &A);          /* H = B+A (<= 2*2^26), G = B-A (<= 3*2^26) */
    mve_fe10_sub4p_carry(&E, &D, &H);         /* E = (X+Y)^2 - (A+B) = 2XY */
    mve_fe10_sub4p_carry(&F, &C, &G);         /* F = 2*Z^2 - (B-A) */
    mve_fe10_mul_inner(&P->X, &E, &F, S);
    mve_fe10_mul_inner(&P->Y, &G, &H, S);
    mve_fe10_mul_inner(&P->Z, &F, &G, S);
    if (need_T) {
        mve_fe10_mul_inner(&P->T, &E, &H, S);
    }
}

uECC_MAYBE_UNUSED static void mve_ed10_add_niels(mve_ed10_pt *P,
                                                 const mve_ed10_niels *N,
                                                 int need_T,
                                                 int need_X,
                                                 uint32_t S[24]) {
    mve_fe10 t0, t1, A, B, C, D, E, F, G, H;
    mve_fe10_addsub(&t0, &t1, &P->Y, &P->X);  /* t0 = Y+X, t1 = Y-X */
    mve_fe10_mul_inner(&B, &t0, &N->yp, S);   /* B = (Y+X)*(y+x) */
    mve_fe10_mul_inner(&A, &t1, &N->ym, S);   /* A = (Y-X)*(y-x) */
    mve_fe10_mul_inner(&C, &P->T, &N->d2xy, S);
    mve_fe10_add(&D, &P->Z, &P->Z);           /* D = 2*Z */
    mve_fe10_addsub(&H, &E, &B, &A);          /* H = B+A, E = B-A */
    mve_fe10_add(&G, &D, &C);                 /* G = D+C (<= 3*2^26) */
    mve_fe10_sub4p_carry(&F, &D, &C);         /* F = D-C */
    if (need_X) {
        mve_fe10_mul_inner(&P->X, &E, &F, S);
    }
    mve_fe10_mul_inner(&P->Y, &G, &H, S);
    mve_fe10_mul_inner(&P->Z, &F, &G, S);
    if (need_T) {
        mve_fe10_mul_inner(&P->T, &E, &H, S);
    }
}

#if uECC_USE_X25519_COMB_AFFINE2
typedef struct {
    mve_fe10 yp, ym;
} mve_ed10_aff2;

/* d/2 = (-121665/243332) mod (2^255 - 19). */
static const uint32_t MVE_ED25519_DHALF_8X32[8] = {
    0x09acbc48u, 0xbaf5a6e5u, 0xa0a0ec55u, 0x00380526u,
    0xbbbcf44cu, 0xc663a03cu, 0x15b7ff39u, 0x6901b677u
};

uECC_MAYBE_UNUSED static void mve_ed10_add_aff2(mve_ed10_pt *P,
                                                const mve_ed10_aff2 *N,
                                                const mve_fe10 *dh,
                                                int need_T,
                                                int need_X,
                                                uint32_t S[24]) {
    mve_fe10 t0, t1, A, B, C, D, E, F, G, H;
    mve_fe10_addsub(&t0, &t1, &P->Y, &P->X);  /* t0 = Y+X, t1 = Y-X */
    mve_fe10_mul_inner(&B, &t0, &N->yp, S);   /* B = (Y+X)*(y+x) */
    mve_fe10_mul_inner(&A, &t1, &N->ym, S);   /* A = (Y-X)*(y-x) */
    mve_fe10_addsub(&t0, &t1, &N->yp, &N->ym);/* t0 = 2*y, t1 = 2*x */
    mve_fe10_mul_inner(&C, &t0, &t1, S);      /* C = 4*x*y */
    mve_fe10_mul_inner(&C, &C, dh, S);        /* C = 2*d*x*y */
    mve_fe10_mul_inner(&C, &P->T, &C, S);     /* C = 2*d*x*y*T */
    mve_fe10_add(&D, &P->Z, &P->Z);           /* D = 2*Z */
    mve_fe10_addsub(&H, &E, &B, &A);          /* H = B+A, E = B-A */
    mve_fe10_add(&G, &D, &C);                 /* G = D+C */
    mve_fe10_sub4p_carry(&F, &D, &C);         /* F = D-C */
    if (need_X) {
        mve_fe10_mul_inner(&P->X, &E, &F, S);
    }
    mve_fe10_mul_inner(&P->Y, &G, &H, S);
    mve_fe10_mul_inner(&P->Z, &F, &G, S);
    if (need_T) {
        mve_fe10_mul_inner(&P->T, &E, &H, S);
    }
}
#endif /* uECC_USE_X25519_COMB_AFFINE2 */

#if uECC_X25519_COMB
/* MVE fixed-base comb scalar mult (both uECC_C25519_COMB_ODD=0 and 1). */
uECC_NOINLINE static void mve_ed25519_scalarmult_base_comb(uint32_t X_out[8],
                                                           uint32_t Y_out[8],
                                                           uint32_t Z_out[8],
                                                           const uint32_t z_rand[8],
#if uECC_C25519_COMB_ODD
                                                           const uint8_t m[33],
#else
                                                           const uint8_t scalar[32],
                                                           const uint32_t *neg_B,
#endif
                                                           const uint32_t *comb_tbl,
                                                           int need_X) {
    mve_ed10_pt P;
#if uECC_USE_X25519_COMB_AFFINE2
    mve_ed10_aff2 N;
    mve_fe10 dh;
    uint32_t niels_raw[16], tmp8[8], S[24];
#else
    mve_ed10_niels N;
    uint32_t niels_raw[24], tmp8[8], S[24];
#endif
    int j, t, i;
    const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
#if !uECC_C25519_COMB_ODD
    uint8_t m[33];
    unsigned u;
#if uECC_SUPPORTS_ed25519
    uint32_t is_even = (uint32_t)((scalar[0] & 1u) ^ 1u);
#endif
    for (u = 0; u < 31u; ++u) {
        m[u] = (uint8_t)((scalar[u] >> 1) | (scalar[u + 1u] << 7));
    }
    m[31] = (uint8_t)((scalar[31] & 0x7Fu) >> 1);
    m[32] = 0u;
#if (uECC_X25519_COMB_TEETH == 4)
    m[31] |= 0x80u;
#else
    m[32] |= 0x08u;
#endif
#endif

#if uECC_USE_X25519_COMB_AFFINE2
    mve_fe10_from8x32(&dh, MVE_ED25519_DHALF_8X32);
#endif
    for (i = 0; i < 12; ++i) { P.X.v[i] = 0u; P.T.v[i] = 0u; }
    mve_fe10_from8x32(&P.Z, z_rand);
    P.Y = P.Z;

    for (j = b - 1; j >= 0; --j) {
        if (j < b - 1) {
            mve_ed10_dbl(&P, 1, S);
        }
        for (t = 0; t < uECC_X25519_COMB_TABLES; ++t) {
            int col = j + t * b;
            int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
            uint8_t neg = (uint8_t)(((m[top_pos >> 3] >> (top_pos & 7)) & 1u) ^ 1u);
            uint8_t idx = 0u;
            const uint32_t *tbl = comb_tbl + (unsigned)t * (unsigned)uECC_X25519_COMB_PTS *
                (unsigned)(8u * uECC_X25519_COMB_COORDS);
#if uECC_C25519_COMB_ODD
            int last_step = (j == 0) && (t == uECC_X25519_COMB_TABLES - 1);
#endif
            int need_T =
#if uECC_C25519_COMB_ODD
                !last_step;
#else
                (t != uECC_X25519_COMB_TABLES - 1) || (j == 0);
#endif
            for (i = 0; i < uECC_X25519_COMB_TEETH - 1; ++i) {
                int pos = col + i * uECC_X25519_COMB_D;
                uint8_t bit = (uint8_t)((m[pos >> 3] >> (pos & 7)) & 1u);
                idx |= (uint8_t)((bit ^ neg) << i);
            }
            fe25519_comb_select(niels_raw, tmp8, tbl, idx, neg);
            mve_fe10_from8x32(&N.yp, niels_raw);
            mve_fe10_from8x32(&N.ym, niels_raw + 8);
#if uECC_USE_X25519_COMB_AFFINE2
            mve_ed10_add_aff2(&P, &N, &dh, need_T,
#if uECC_C25519_COMB_ODD
                              last_step ? need_X : 1,
#else
                              1,
#endif
                              S);
#else
            mve_fe10_from8x32(&N.d2xy, niels_raw + 16);
            mve_ed10_add_niels(&P, &N, need_T,
#if uECC_C25519_COMB_ODD
                               last_step ? need_X : 1,
#else
                               1,
#endif
                               S);
#endif
        }
    }

#if !uECC_C25519_COMB_ODD
#if uECC_SUPPORTS_ed25519
    {
        uint32_t mask = (uint32_t)0 - is_even;
        uECC_BARRIER_G(mask);
        for (u = 0; u < (unsigned)(8u * uECC_X25519_COMB_COORDS); ++u) {
            uint32_t id_w = (u == 0u || u == 8u) ? 1u : 0u;
            niels_raw[u] = (neg_B[u] & mask) | (id_w & ~mask);
        }
    }
#else
    for (u = 0; u < (unsigned)(8u * uECC_X25519_COMB_COORDS); ++u) niels_raw[u] = neg_B[u];
#endif
    mve_fe10_from8x32(&N.yp, niels_raw);
    mve_fe10_from8x32(&N.ym, niels_raw + 8);
#if uECC_USE_X25519_COMB_AFFINE2
    mve_ed10_add_aff2(&P, &N, &dh, 0, need_X, S);
#else
    mve_fe10_from8x32(&N.d2xy, niels_raw + 16);
    mve_ed10_add_niels(&P, &N, 0, need_X, S);
#endif
#endif

    if (need_X) mve_fe10_to8x32(X_out, &P.X);
    mve_fe10_to8x32(Y_out, &P.Y);
    mve_fe10_to8x32(Z_out, &P.Z);

    mve_wipe_all_q();
    mve_wipe_mem(S, sizeof(S));
    mve_wipe_mem(niels_raw, sizeof(niels_raw));
    mve_wipe_mem(tmp8, sizeof(tmp8));
    mve_wipe_mem(&P, sizeof(P));
    mve_wipe_mem(&N, sizeof(N));
#if !uECC_C25519_COMB_ODD
    mve_wipe_mem(m, sizeof(m));
#endif
}
#endif /* uECC_X25519_COMB */

#if uECC_SUPPORTS_ed25519

#if !uECC_X25519_COMB
/* MVE zero-table constant-time signed-binary base-point multiplication (L1-L2). */
uECC_NOINLINE static void mve_ed25519_scalarmult_base_bin(uint32_t X_out[8],
                                                          uint32_t Y_out[8],
                                                          uint32_t Z_out[8],
                                                          const uint32_t z_rand[8],
                                                          const uint8_t scalar[32],
                                                          const uint32_t B_tbl[24]) {
    uint8_t m[32];
    mve_ed10_pt P;
    mve_ed10_niels Bpos, Bneg, N;
    uint32_t S[24];
    uint32_t is_even = (uint32_t)((scalar[0] & 1u) ^ 1u);
    int i;
    unsigned u;

    for (u = 0; u < 31u; ++u) {
        m[u] = (uint8_t)((scalar[u] >> 1) | (scalar[u + 1u] << 7));
    }
    m[31] = (uint8_t)((scalar[31] & 0x7Fu) >> 1) | 0x80u;

    mve_fe10_from8x32(&Bpos.yp, B_tbl);
    mve_fe10_from8x32(&Bpos.ym, B_tbl + 8);
    mve_fe10_from8x32(&Bpos.d2xy, B_tbl + 16);
    Bneg.yp = Bpos.ym;
    Bneg.ym = Bpos.yp;
    for (u = 0; u < 12u; ++u) N.d2xy.v[u] = 0u;
    mve_fe10_sub2p(&Bneg.d2xy, &N.d2xy, &Bpos.d2xy);
    mve_fe10_carry(&Bneg.d2xy);

    for (u = 0; u < 12u; ++u) { P.X.v[u] = 0u; P.T.v[u] = 0u; }
    mve_fe10_from8x32(&P.Z, z_rand);
    P.Y = P.Z;

    for (i = 255; i >= 0; --i) {
        uint32_t sign = (uint32_t)(((m[i >> 3] >> (i & 7)) & 1u) ^ 1u);
        uint32_t mask = (uint32_t)0 - sign;
        if (i < 255) {
            mve_ed10_dbl(&P, 1, S);
        }
        uECC_BARRIER_G(mask);
        for (u = 0; u < 10u; ++u) {
            N.yp.v[u]   = (Bpos.yp.v[u]   & ~mask) | (Bneg.yp.v[u]   & mask);
            N.ym.v[u]   = (Bpos.ym.v[u]   & ~mask) | (Bneg.ym.v[u]   & mask);
            N.d2xy.v[u] = (Bpos.d2xy.v[u] & ~mask) | (Bneg.d2xy.v[u] & mask);
        }
        N.yp.v[10] = 0u; N.yp.v[11] = 0u;
        N.ym.v[10] = 0u; N.ym.v[11] = 0u;
        N.d2xy.v[10] = 0u; N.d2xy.v[11] = 0u;
        mve_ed10_add_niels(&P, &N, 1, 1, S);
    }

    /* Adjust [scalar + is_even]B -> [scalar]B */
    {
        uint32_t mask = (uint32_t)0 - is_even;
        uECC_BARRIER_G(mask);
        for (u = 0; u < 10u; ++u) {
            uint32_t id_w = (u == 0u) ? 1u : 0u;
            N.yp.v[u]   = (Bneg.yp.v[u]   & mask) | (id_w & ~mask);
            N.ym.v[u]   = (Bneg.ym.v[u]   & mask) | (id_w & ~mask);
            N.d2xy.v[u] = (Bneg.d2xy.v[u] & mask);
        }
        N.yp.v[10] = 0u; N.yp.v[11] = 0u;
        N.ym.v[10] = 0u; N.ym.v[11] = 0u;
        N.d2xy.v[10] = 0u; N.d2xy.v[11] = 0u;
    }
    mve_ed10_add_niels(&P, &N, 0, 1, S);

    mve_fe10_to8x32(X_out, &P.X);
    mve_fe10_to8x32(Y_out, &P.Y);
    mve_fe10_to8x32(Z_out, &P.Z);

    mve_wipe_all_q();
    mve_wipe_mem(S, sizeof(S));
    mve_wipe_mem(m, sizeof(m));
    mve_wipe_mem(&P, sizeof(P));
    mve_wipe_mem(&N, sizeof(N));
}
#endif /* !uECC_X25519_COMB */

/* ---- Public Ed25519 verification helpers (double-scalarmult & half-size verify) ---- */

static void mve_ed10_to_cached(mve_ed10_cached *C, const mve_ed10_pt *P,
                               const mve_fe10 *d2_10, uint32_t S[24]) {
    mve_fe10_addsub(&C->yp, &C->ym, &P->Y, &P->X);
    mve_fe10_carry(&C->yp);
    mve_fe10_carry(&C->ym);
    mve_fe10_add(&C->z2, &P->Z, &P->Z);
    mve_fe10_carry(&C->z2);
    mve_fe10_mul_inner(&C->d2t, &P->T, d2_10, S);
}

static void mve_ed10_add_cached(mve_ed10_pt *P, const mve_ed10_cached *C,
                                int neg, int need_T, uint32_t S[24]) {
    mve_fe10 t0, t1, A, B, Cc, D, E, F, G, H;
    mve_fe10_addsub(&t0, &t1, &P->Y, &P->X);
    if (neg) {
        mve_fe10_mul_inner(&B, &t0, &C->ym, S);
        mve_fe10_mul_inner(&A, &t1, &C->yp, S);
        mve_fe10_mul_inner(&Cc, &P->T, &C->d2t, S);
        mve_fe10_mul_inner(&D, &P->Z, &C->z2, S);
        mve_fe10_addsub(&H, &E, &B, &A);
        mve_fe10_sub4p_carry(&G, &D, &Cc);
        mve_fe10_add(&F, &D, &Cc);
    } else {
        mve_fe10_mul_inner(&B, &t0, &C->yp, S);
        mve_fe10_mul_inner(&A, &t1, &C->ym, S);
        mve_fe10_mul_inner(&Cc, &P->T, &C->d2t, S);
        mve_fe10_mul_inner(&D, &P->Z, &C->z2, S);
        mve_fe10_addsub(&H, &E, &B, &A);
        mve_fe10_add(&G, &D, &Cc);
        mve_fe10_sub4p_carry(&F, &D, &Cc);
    }
    mve_fe10_mul_inner(&P->X, &E, &F, S);
    mve_fe10_mul_inner(&P->Y, &G, &H, S);
    mve_fe10_mul_inner(&P->Z, &F, &G, S);
    if (need_T) {
        mve_fe10_mul_inner(&P->T, &E, &H, S);
    }
}

#if uECC_USE_X25519_COMB_AFFINE2
uECC_MAYBE_UNUSED static void mve_ed10_add_aff2_rom_vt(mve_ed10_pt *P, const uint32_t *pt,
                                                       const mve_fe10 *dh, int neg,
                                                       int need_T, uint32_t S[24]) {
    mve_ed10_aff2 N;
    mve_fe10_from8x32(neg ? &N.ym : &N.yp, pt);
    mve_fe10_from8x32(neg ? &N.yp : &N.ym, pt + 8);
    mve_ed10_add_aff2(P, &N, dh, need_T, 1, S);
}
#endif

uECC_MAYBE_UNUSED static void mve_ed10_add_niels_rom_vt(mve_ed10_pt *P, const uint32_t *pt,
                                      int neg, int need_T, uint32_t S[24]) {
    mve_ed10_niels N;
    mve_fe10 t0, t1, A, B, C, D, E, F, G, H;
    mve_fe10_from8x32(&N.yp, pt);
    mve_fe10_from8x32(&N.ym, pt + 8);
    mve_fe10_from8x32(&N.d2xy, pt + 16);
    mve_fe10_addsub(&t0, &t1, &P->Y, &P->X);
    if (neg) {
        mve_fe10_mul_inner(&B, &t0, &N.ym, S);
        mve_fe10_mul_inner(&A, &t1, &N.yp, S);
        mve_fe10_mul_inner(&C, &P->T, &N.d2xy, S);
        mve_fe10_add(&D, &P->Z, &P->Z);
        mve_fe10_addsub(&H, &E, &B, &A);
        mve_fe10_sub4p_carry(&G, &D, &C);
        mve_fe10_add(&F, &D, &C);
    } else {
        mve_fe10_mul_inner(&B, &t0, &N.yp, S);
        mve_fe10_mul_inner(&A, &t1, &N.ym, S);
        mve_fe10_mul_inner(&C, &P->T, &N.d2xy, S);
        mve_fe10_add(&D, &P->Z, &P->Z);
        mve_fe10_addsub(&H, &E, &B, &A);
        mve_fe10_add(&G, &D, &C);
        mve_fe10_sub4p_carry(&F, &D, &C);
    }
    mve_fe10_mul_inner(&P->X, &E, &F, S);
    mve_fe10_mul_inner(&P->Y, &G, &H, S);
    mve_fe10_mul_inner(&P->Z, &F, &G, S);
    if (need_T) {
        mve_fe10_mul_inner(&P->T, &E, &H, S);
    }
}

/* d2 = 2 * (-121665/121666) mod (2^255 - 19). */
static const uint32_t MVE_ED25519_D2_8X32[8] = {
    0x26b2f159u, 0xebd69b94u, 0x8283b156u, 0x00e0149au,
    0xeef3d130u, 0x198e80f2u, 0x56dffce7u, 0x2406d9dcu
};

#if !uECC_ED25519_HALFSIZE_VERIFY
uECC_MAYBE_UNUSED static uint8_t mve_ed10_comb_mbit(const uint8_t s[32], int pos) {
#if uECC_X25519_COMB
    if (pos == uECC_X25519_COMB_TEETH * uECC_X25519_COMB_D - 1) {
        return 1u;
    }
#endif
    if (pos >= 254) {
        return 0u;
    }
    return (uint8_t)((s[(pos + 1) >> 3] >> ((pos + 1) & 7)) & 1u);
}

uECC_NOINLINE static void mve_ed25519_double_scalarmult(
    uint32_t X_out[8], uint32_t Y_out[8], uint32_t Z_out[8],
    const uint8_t s[32], const uint8_t k[32],
    const uint32_t Ax[8], const uint32_t Ay[8], const uint32_t At[8],
    const uint32_t *B_odd_tbl, uint8_t wB, uint8_t wA,
    int8_t (*wmof_next)(const uint8_t *, int *, uint8_t)) {
    mve_ed10_pt P, A2;
    mve_ed10_cached tabA[1u << (uECC_ED25519_VERIFY_WA - 2)];
    mve_fe10 d2_10;
    uint32_t S[24];
    unsigned a_pts = 1u << (wA - 2u);
    int kpos = 255, i;
    int8_t kdig;
    unsigned u;
    (void)B_odd_tbl; (void)wB;

    mve_fe10_from8x32(&d2_10, MVE_ED25519_D2_8X32);
    /* Build tabA[0] = -A (negate X and T) */
    mve_fe10_from8x32(&P.X, Ax);
    mve_fe10_from8x32(&P.Y, Ay);
    for (u = 0; u < 12u; ++u) { P.Z.v[u] = 0u; A2.X.v[u] = 0u; }
    P.Z.v[0] = 1u;
    mve_fe10_from8x32(&P.T, At);
    mve_fe10_sub2p(&P.X, &A2.X, &P.X); mve_fe10_carry(&P.X);
    mve_fe10_sub2p(&P.T, &A2.X, &P.T); mve_fe10_carry(&P.T);
    mve_ed10_to_cached(&tabA[0], &P, &d2_10, S);
    if (a_pts > 1u) {
        A2 = P;
        mve_ed10_dbl(&A2, 1, S);
        mve_ed10_cached C2;
        mve_ed10_to_cached(&C2, &A2, &d2_10, S);
        for (u = 1u; u < a_pts; ++u) {
            mve_ed10_add_cached(&P, &C2, 0, 1, S);
            mve_ed10_to_cached(&tabA[u], &P, &d2_10, S);
        }
    }

    /* Identity point (0 : 1 : 1 : 0) */
    for (u = 0; u < 12u; ++u) { P.X.v[u] = 0u; P.Y.v[u] = 0u; P.Z.v[u] = 0u; P.T.v[u] = 0u; }
    P.Y.v[0] = 1u; P.Z.v[0] = 1u;

#if uECC_ED25519_VERIFY_COMB_REUSE && uECC_X25519_COMB
    {
        const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
        uint8_t s_nz = 0u;
#if uECC_USE_X25519_COMB_AFFINE2
        mve_fe10 dh;
        mve_fe10_from8x32(&dh, MVE_ED25519_DHALF_8X32);
#endif
        if (s) {
            for (u = 0; u < 32u; ++u) s_nz |= s[u];
        }
        kdig = wmof_next(k, &kpos, wA);
        i = (s_nz && (b - 1 > kpos)) ? (b - 1) : kpos;
        for (; i >= 0; --i) {
            if (s_nz && (i < b)) {
                int t;
                for (t = 0; t < uECC_X25519_COMB_TABLES; ++t) {
                    int col = i + t * b;
                    int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
                    uint8_t neg = (uint8_t)(mve_ed10_comb_mbit(s, top_pos) ^ 1u);
                    uint8_t idx = 0u;
                    int ti;
                    const uint32_t *pt;
                    for (ti = 0; ti < uECC_X25519_COMB_TEETH - 1; ++ti) {
                        uint8_t bit = mve_ed10_comb_mbit(s, col + ti * uECC_X25519_COMB_D);
                        idx |= (uint8_t)((bit ^ neg) << ti);
                    }
                    pt = x25519_comb_table +
                         ((unsigned)t * (unsigned)uECC_X25519_COMB_PTS + (unsigned)idx) *
                         (unsigned)(8u * uECC_X25519_COMB_COORDS);
#if uECC_USE_X25519_COMB_AFFINE2
                    mve_ed10_add_aff2_rom_vt(&P, pt, &dh, (int)neg, 1, S);
#else
                    mve_ed10_add_niels_rom_vt(&P, pt, (int)neg, 1, S);
#endif
                }
            }
            if (i == kpos) {
                int neg = (kdig < 0);
                unsigned mag = (unsigned)(neg ? -kdig : kdig);
                mve_ed10_add_cached(&P, &tabA[mag >> 1], neg, 1, S);
                --kpos;
                kdig = wmof_next(k, &kpos, wA);
            }
            if (i > 0) {
                mve_ed10_dbl(&P, (s_nz && (i - 1 < b)) || (i - 1 == kpos), S);
            }
        }
        if (s_nz && ((s[0] & 1u) == 0u)) {
#if uECC_USE_X25519_COMB_AFFINE2
            mve_ed10_add_aff2_rom_vt(&P, x25519_comb_neg_B, &dh, 0, 0, S);
#else
            mve_ed10_add_niels_rom_vt(&P, x25519_comb_neg_B, 0, 0, S);
#endif
        }
    }
#else
    {
        int spos = 255;
        int8_t sdig = 0;
        if (s) {
            sdig = wmof_next(s, &spos, wB);
        } else {
            spos = -1;
        }
        kdig = wmof_next(k, &kpos, wA);
        i = (spos > kpos) ? spos : kpos;
        for (; i >= 0; --i) {
            if (i == spos) {
                int neg = (sdig < 0);
                unsigned mag = (unsigned)(neg ? -sdig : sdig);
                mve_ed10_add_niels_rom_vt(&P, B_odd_tbl + (mag >> 1) * 24u, neg, 1, S);
                --spos;
                sdig = wmof_next(s, &spos, wB);
            }
            if (i == kpos) {
                int neg = (kdig < 0);
                unsigned mag = (unsigned)(neg ? -kdig : kdig);
                mve_ed10_add_cached(&P, &tabA[mag >> 1], neg, 1, S);
                --kpos;
                kdig = wmof_next(k, &kpos, wA);
            }
            if (i > 0) {
                mve_ed10_dbl(&P, (i - 1 == spos) || (i - 1 == kpos), S);
            }
        }
    }
#endif

    mve_fe10_to8x32(X_out, &P.X);
    mve_fe10_to8x32(Y_out, &P.Y);
    mve_fe10_to8x32(Z_out, &P.Z);
    mve_wipe_all_q();
}
#else /* uECC_ED25519_HALFSIZE_VERIFY */
uECC_MAYBE_UNUSED static uint8_t mve_ed10_comb_mbit_half(const uint8_t s[32], int pos) {
#if uECC_X25519_COMB
    if (pos == uECC_X25519_COMB_TEETH * uECC_X25519_COMB_D - 1) {
        return 1u;
    }
#endif
    if (pos >= 254) {
        return 0u;
    }
    return (uint8_t)((s[(pos + 1) >> 3] >> ((pos + 1) & 7)) & 1u);
}

uECC_NOINLINE static void mve_ed25519_halfsize_scalarmult(
    uint32_t X_out[8], uint32_t Y_out[8], uint32_t Z_out[8],
    const uint8_t *w, const uint8_t *v0, const uint8_t v1[32],
    int v1_neg, int max_pos,
    const uint32_t Ax[8], const uint32_t Ay[8], const uint32_t At[8],
    const uint32_t Rx[8], const uint32_t Ry[8], const uint32_t Rt[8],
    const uint32_t *B_odd_tbl, const uint32_t *B128_tbl,
    uint8_t wB, uint8_t wHalf,
    int8_t (*wmof_next)(const uint8_t *, int *, uint8_t)) {
    mve_ed10_pt P, P2;
    mve_ed10_cached tabR[1u << (((uECC_ED25519_VERIFY_WA > 4) ? 4 : uECC_ED25519_VERIFY_WA) - 2)], tabA[1u << (((uECC_ED25519_VERIFY_WA > 4) ? 4 : uECC_ED25519_VERIFY_WA) - 2)], C2;
    mve_fe10 d2_10;
    uint32_t S[24];
    unsigned h_pts = 1u << (wHalf - 2u);
    int rpos = v0 ? max_pos : -1, apos = max_pos, i;
    int8_t rdig = 0, adig;
    unsigned u;
    (void)B_odd_tbl; (void)B128_tbl; (void)wB;

    mve_fe10_from8x32(&d2_10, MVE_ED25519_D2_8X32);

    /* Build tabR[0..h_pts-1] for -R (only when v0 != NULL) */
    if (v0) {
        mve_fe10_from8x32(&P.X, Rx);
        mve_fe10_from8x32(&P.Y, Ry);
        for (u = 0; u < 12u; ++u) { P.Z.v[u] = 0u; P2.X.v[u] = 0u; }
        P.Z.v[0] = 1u;
        mve_fe10_from8x32(&P.T, Rt);
        mve_fe10_sub2p(&P.X, &P2.X, &P.X); mve_fe10_carry(&P.X);
        mve_fe10_sub2p(&P.T, &P2.X, &P.T); mve_fe10_carry(&P.T);
        mve_ed10_to_cached(&tabR[0], &P, &d2_10, S);
        if (h_pts > 1u) {
            P2 = P; mve_ed10_dbl(&P2, 1, S);
            mve_ed10_to_cached(&C2, &P2, &d2_10, S);
            for (u = 1u; u < h_pts; ++u) {
                mve_ed10_add_cached(&P, &C2, 0, 1, S);
                mve_ed10_to_cached(&tabR[u], &P, &d2_10, S);
            }
        }
    }

    /* Build tabA[0..h_pts-1] for (v1_neg ? +A : -A) */
    mve_fe10_from8x32(&P.X, Ax);
    mve_fe10_from8x32(&P.Y, Ay);
    for (u = 0; u < 12u; ++u) { P.Z.v[u] = 0u; P2.X.v[u] = 0u; }
    P.Z.v[0] = 1u;
    mve_fe10_from8x32(&P.T, At);
    if (!v1_neg) {
        mve_fe10_sub2p(&P.X, &P2.X, &P.X); mve_fe10_carry(&P.X);
        mve_fe10_sub2p(&P.T, &P2.X, &P.T); mve_fe10_carry(&P.T);
    }
    mve_ed10_to_cached(&tabA[0], &P, &d2_10, S);
    if (h_pts > 1u) {
        P2 = P; mve_ed10_dbl(&P2, 1, S);
        mve_ed10_to_cached(&C2, &P2, &d2_10, S);
        for (u = 1u; u < h_pts; ++u) {
            mve_ed10_add_cached(&P, &C2, 0, 1, S);
            mve_ed10_to_cached(&tabA[u], &P, &d2_10, S);
        }
    }

    /* Identity */
    for (u = 0; u < 12u; ++u) { P.X.v[u] = 0u; P.Y.v[u] = 0u; P.Z.v[u] = 0u; P.T.v[u] = 0u; }
    P.Y.v[0] = 1u; P.Z.v[0] = 1u;

    if (v0) { rdig = wmof_next(v0, &rpos, wHalf); }
    adig = wmof_next(v1, &apos, wHalf);

#if uECC_X25519_COMB
    {
        const int b = uECC_X25519_COMB_D / uECC_X25519_COMB_TABLES;
        uint8_t w_nz = 0u;
#if uECC_USE_X25519_COMB_AFFINE2
        mve_fe10 dh;
        mve_fe10_from8x32(&dh, MVE_ED25519_DHALF_8X32);
#endif
        if (w) {
            for (u = 0; u < 32u; ++u) w_nz |= w[u];
        }
        i = (rpos > apos) ? rpos : apos;
        if (w_nz && (b - 1 > i)) i = b - 1;
        for (; i >= 0; --i) {
            if (w_nz && (i < b)) {
                int t;
                for (t = 0; t < uECC_X25519_COMB_TABLES; ++t) {
                    int col = i + t * b;
                    int top_pos = col + (uECC_X25519_COMB_TEETH - 1) * uECC_X25519_COMB_D;
                    uint8_t neg = (uint8_t)(mve_ed10_comb_mbit_half(w, top_pos) ^ 1u);
                    uint8_t idx = 0u;
                    int ti;
                    const uint32_t *pt;
                    for (ti = 0; ti < uECC_X25519_COMB_TEETH - 1; ++ti) {
                        uint8_t bit = mve_ed10_comb_mbit_half(w, col + ti * uECC_X25519_COMB_D);
                        idx |= (uint8_t)((bit ^ neg) << ti);
                    }
                    pt = x25519_comb_table +
                         ((unsigned)t * (unsigned)uECC_X25519_COMB_PTS + (unsigned)idx) *
                         (unsigned)(8u * uECC_X25519_COMB_COORDS);
#if uECC_USE_X25519_COMB_AFFINE2
                    mve_ed10_add_aff2_rom_vt(&P, pt, &dh, (int)neg, 1, S);
#else
                    mve_ed10_add_niels_rom_vt(&P, pt, (int)neg, 1, S);
#endif
                }
            }
            if (i == rpos) {
                int neg = (rdig < 0);
                unsigned mag = (unsigned)(neg ? -rdig : rdig);
                mve_ed10_add_cached(&P, &tabR[mag >> 1], neg, 1, S);
                --rpos;
                rdig = wmof_next(v0, &rpos, wHalf);
            }
            if (i == apos) {
                int neg = (adig < 0);
                unsigned mag = (unsigned)(neg ? -adig : adig);
                mve_ed10_add_cached(&P, &tabA[mag >> 1], neg, 1, S);
                --apos;
                adig = wmof_next(v1, &apos, wHalf);
            }
            if (i > 0) {
                mve_ed10_dbl(&P, (w_nz && (i - 1 < b)) || (i - 1 == rpos) || (i - 1 == apos), S);
            }
        }
        if (w_nz && ((w[0] & 1u) == 0u)) {
#if uECC_USE_X25519_COMB_AFFINE2
            mve_ed10_add_aff2_rom_vt(&P, x25519_comb_neg_B, &dh, 0, 0, S);
#else
            mve_ed10_add_niels_rom_vt(&P, x25519_comb_neg_B, 0, 0, S);
#endif
        }
    }
#else
    {
        uint8_t w0_buf[32], w1_buf[32];
        int b0pos = -1, b1pos = -1;
        int8_t b0dig = 0, b1dig = 0;
        if (w) {
            for (u = 0u; u < 16u; ++u) {
                w0_buf[u] = w[u];
                w1_buf[u] = w[16u + u];
                w0_buf[16u + u] = 0u;
                w1_buf[16u + u] = 0u;
            }
            b0pos = 128;
            b1pos = 128;
            b0dig = wmof_next(w0_buf, &b0pos, wB);
            b1dig = wmof_next(w1_buf, &b1pos, (uint8_t)2u);
        }
        i = (rpos > apos) ? rpos : apos;
        if (b0pos > i) i = b0pos;
        if (b1pos > i) i = b1pos;
        for (; i >= 0; --i) {
            if (i == b0pos) {
                int neg = (b0dig < 0);
                unsigned mag = (unsigned)(neg ? -b0dig : b0dig);
                mve_ed10_add_niels_rom_vt(&P, B_odd_tbl + (mag >> 1) * 24u, neg, 1, S);
                --b0pos;
                b0dig = wmof_next(w0_buf, &b0pos, wB);
            }
            if (i == b1pos) {
                mve_ed10_add_niels_rom_vt(&P, B128_tbl, (b1dig < 0), 1, S);
                --b1pos;
                b1dig = wmof_next(w1_buf, &b1pos, (uint8_t)2u);
            }
            if (i == rpos) {
                int neg = (rdig < 0);
                unsigned mag = (unsigned)(neg ? -rdig : rdig);
                mve_ed10_add_cached(&P, &tabR[mag >> 1], neg, 1, S);
                --rpos;
                rdig = wmof_next(v0, &rpos, wHalf);
            }
            if (i == apos) {
                int neg = (adig < 0);
                unsigned mag = (unsigned)(neg ? -adig : adig);
                mve_ed10_add_cached(&P, &tabA[mag >> 1], neg, 1, S);
                --apos;
                adig = wmof_next(v1, &apos, wHalf);
            }
            if (i > 0) {
                mve_ed10_dbl(&P, (i - 1 == b0pos) || (i - 1 == b1pos) ||
                                 (i - 1 == rpos) || (i - 1 == apos), S);
            }
        }
    }
#endif

    mve_fe10_to8x32(X_out, &P.X);
    mve_fe10_to8x32(Y_out, &P.Y);
    mve_fe10_to8x32(Z_out, &P.Z);
    mve_wipe_all_q();
}
#endif /* uECC_ED25519_HALFSIZE_VERIFY */

#endif /* uECC_SUPPORTS_ed25519 */

#define asm_x25519_arm_mve 1
#endif /* !uECC_ASM_MULT_UNROLL */

#endif /* uECC_USE_ARM_MVE */
#endif /* _UECC_ASM_ARM_MVE_X25519_H_ */

#endif /* uECC_ASM_ARM_MVE_X25519 */
