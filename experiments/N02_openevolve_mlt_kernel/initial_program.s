; calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s
; E006 rung 3 / N02 seed: one dot product of uint8 weights with uint8 activations, inner product by MLT.
;
; Inputs are written by the C caller (src/main.c) before each call, as globals (C names get a leading underscore):
;   _mlt_row_pointer, _mlt_activation_pointer (24-bit pointers), _mlt_element_count (24-bit, 1..256; in the
;   256-64-64-10 MLP, _mlt_element_count is 256 for layer 1 and 64 for layers 2 and 3).
; Result: unsigned sum of weight * activation over the elements, returned in HL (24-bit, no overflow for 256 uint8 *
;   uint8 products: 256 * 255 * 255 < 2^24).
;
; Calling convention: preserve IX, IY, and SP. Return the 24-bit unsigned sum in HL.

        .assume adl=1
        .section .text.dot_row_mlt,"ax",@progbits
        .globl _dot_row_mlt_sum
_dot_row_mlt_sum:
; EVOLVE-BLOCK-START
        push    ix
        push    iy
        ld      ix, (_mlt_row_pointer)
        ld      iy, (_mlt_activation_pointer)
        ld      a, (_mlt_element_count)
        ld      de, 0
dot_row_mlt_loop:
        ld      b, (ix+0)
        ld      c, (iy+0)
        mlt     bc
        ld      hl, 0
        ld      l, c
        ld      h, b
        add     hl, de
        ex      de, hl
        inc     ix
        inc     iy
        dec     a
        jr      nz, dot_row_mlt_loop
        ex      de, hl
        pop     iy
        pop     ix
        ret
; EVOLVE-BLOCK-END
