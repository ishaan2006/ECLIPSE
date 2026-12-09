; calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s
; E006 rung 3 (P3-T03.2): one dot product of uint8 weights with uint8 activations, inner product by MLT.
;
; Inputs are written by the C caller (src/main.c) before each call, as globals (C names get a leading underscore):
;   _mlt_row_pointer, _mlt_activation_pointer (24-bit pointers), _mlt_element_count (24-bit, 1..256; 256 is stored as 0
;   in the low byte and the loop still runs 256 times).
; Result: unsigned sum of weight * activation over the elements, returned in HL (24-bit, no overflow for 256 uint8 *
;   uint8 products: 256 * 255 * 255 < 2^24).
;
; Why this avoids the unknown upper byte of MLT: after `mlt bc` only the low 16 bits (B:C) are used. HL is zeroed
; first, then only 8-bit loads write L and H, so bits 16..23 of the product are always zero.
; Registers: IX = weight pointer, IY = activation pointer, DE = accumulator, BC = operands, HL = product,
; A = remaining count. IX and IY are saved and restored because the C caller may rely on them.

        .assume adl=1
        .section .text.dot_row_mlt,"ax",@progbits
        .globl _dot_row_mlt_sum
_dot_row_mlt_sum:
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
