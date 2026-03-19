/* Copyright 2026, Christian Zietz. Licensed under the BSD 2-clause license. */
/* Portions Copyright 2015, Kenneth MacKay. */

#ifndef _UECC_ASM_M68K_H_
#define _UECC_ASM_M68K_H_

#if (uECC_OPTIMIZATION_LEVEL >= 2)

#define asm_mult 1

/*
 * The 68000/010/060 CPUs don't have a 32 bit x 32 bit = 64 bit multiply. The
 * compiler uses a library call that performs a full 64 bit x 64 bit multiply,
 * which is wasteful. multWord2Dword implements the 32 bit x 32 bit = 64 bit multiply.
 */

#if (uECC_WORD_SIZE == 4) && \
    ( defined(__mc68060__) || (!defined(__mc68020__) && \
     !defined(__mc68030__) &&  !defined(__mc68040__)))
/* when building for 68060 or not building for 68020-040 */
static inline uECC_dword_t multWord2Dword(uECC_word_t a, uECC_word_t b)
{
    uECC_dword_t result;

    __asm volatile(
    "move.l     %1,%0\n\t"
    "swap       %0\n\t"         // ResH = AH (temp)
    "move.l     %2,%R0\n\t"
    "swap       %R0\n\t"        // ResL = BH (temp)

    "move.w     %R0,%%d0\n\t"
    "mulu.w     %1,%%d0\n\t"    // D0 = AL x BH
    "move.w     %0,%%d1\n\t"
    "mulu.w     %2,%%d1\n\t"    // D1 = AH x BL

    "mulu.w     %R0,%0\n\t"     // ResH = AH x BH
    "add.l      %%d0,%%d1\n\t"  // D1 = (AH x BL) + (AL x BH)
    "bcc.s      1f\n\t"
    "addi.l     #65536,%0\n\t"  // carry from (AH x BL) + (AL x BH) into ResH

    "1:\n\t"
    "move.w     %1,%R0\n\t"
    "mulu.w     %2,%R0\n\t"     // ResL = AL x BL

    "move.l     %%d1,%%d0\n\t"
    "swap       %%d0\n\t"
    "clr.w      %%d0\n\t"
    "add.l      %%d0,%R0\n\t"   // ResL = (AL x BL) + (D1.L << 16)

    "clr.w      %%d1\n\t"
    "swap       %%d1\n\t"
    "addx.l     %%d1,%0\n\t"    // ResH = (AH x BH) + D1.H + carries
    : "=&d"(result) : "d"(a), "d"(b) : "d0","d1");
    return result;
}
#else
/* On 68020-040 there is a 32 bit x 32 bit multiply. Let the compiler use it. */
#define multWord2Dword(a,b) (uECC_dword_t)a * b;
#endif

/* The following code taken from uECC.c */

static void muladd(uECC_word_t a,
                   uECC_word_t b,
                   uECC_word_t *r0,
                   uECC_word_t *r1,
                   uECC_word_t *r2) {
    uECC_dword_t p = multWord2Dword(a,b);
    uECC_dword_t r01 = ((uECC_dword_t)(*r1) << uECC_WORD_BITS) | *r0;
    r01 += p;
    *r2 += (r01 < p);
    *r1 = r01 >> uECC_WORD_BITS;
    *r0 = (uECC_word_t)r01;
}

uECC_VLI_API void uECC_vli_mult(uECC_word_t *result,
                                const uECC_word_t *left,
                                const uECC_word_t *right,
                                wordcount_t num_words) {
    uECC_word_t r0 = 0;
    uECC_word_t r1 = 0;
    uECC_word_t r2 = 0;
    wordcount_t i, k;

    /* Compute each digit of result in sequence, maintaining the carries. */
    for (k = 0; k < num_words; ++k) {
        for (i = 0; i <= k; ++i) {
            muladd(left[i], right[k - i], &r0, &r1, &r2);
        }
        result[k] = r0;
        r0 = r1;
        r1 = r2;
        r2 = 0;
    }
    for (k = num_words; k < num_words * 2 - 1; ++k) {
        for (i = (k + 1) - num_words; i < num_words; ++i) {
            muladd(left[i], right[k - i], &r0, &r1, &r2);
        }
        result[k] = r0;
        r0 = r1;
        r1 = r2;
        r2 = 0;
    }
    result[num_words * 2 - 1] = r0;
}

#endif // (uECC_OPTIMIZATION_LEVEL >= 2)

#endif // _UECC_ASM_M68K_H_