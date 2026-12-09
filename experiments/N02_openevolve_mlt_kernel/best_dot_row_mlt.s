; N02 evolved MLT dot-product kernel (agy iteration 1)
; Specialized N=64 and N=256 paths, zero-activation skipping, HL accumulator, IX base +128 for N=256.
; Preserves IX, IY, and SP. Returns 24-bit unsigned sum in HL.

        .assume adl=1
        .section .text.dot_row_mlt,"ax",@progbits
        .globl _dot_row_mlt_sum
_dot_row_mlt_sum:
; EVOLVE-BLOCK-START
        push    ix
        ld      ix, (_mlt_row_pointer)
        ld      de, (_mlt_activation_pointer)
        ld      hl, 0
        ld      a, (_mlt_element_count+1)
        or      a, a
        jp      nz, dot_row_mlt_256
        ; Fast path: N = 64 (no outer loop, no push/pop af)
        .set    off64, 0
        .rept   64
        ld      a, (de)
        inc     de
        or      a, a
        jr      z, 1f
        ld      c, a
        ld      b, (ix+off64)
        mlt     bc
        add     hl, bc
1:
        .set    off64, off64+1
        .endr
        pop     ix
        ret

dot_row_mlt_256:
        ; N = 256: two halves of 128 using signed offsets -128..+127? No, 0..127 twice with one lea ix, ix+128
        .set    off1, 0
        .rept   128
        ld      a, (de)
        inc     de
        or      a, a
        jr      z, 1f
        ld      c, a
        ld      b, (ix+off1)
        mlt     bc
        add     hl, bc
1:
        .set    off1, off1+1
        .endr
        lea     ix, ix+127
        inc     ix
        .set    off2, 0
        .rept   128
        ld      a, (de)
        inc     de
        or      a, a
        jr      z, 1f
        ld      c, a
        ld      b, (ix+off2)
        mlt     bc
        add     hl, bc
1:
        .set    off2, off2+1
        .endr
        pop     ix
        ret
; EVOLVE-BLOCK-END
