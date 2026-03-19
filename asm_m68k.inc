/* Copyright 2026, Christian Zietz. Licensed under the BSD 2-clause license. */
/* Portions Copyright 2015, Kenneth MacKay. */

#ifndef _UECC_ASM_M68K_H_
#define _UECC_ASM_M68K_H_

#if (uECC_OPTIMIZATION_LEVEL >= 2)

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

#define uECC_MUL_WORD(a,b) multWord2Dword(a,b)
#endif

#endif // (uECC_OPTIMIZATION_LEVEL >= 2)

#endif // _UECC_ASM_M68K_H_