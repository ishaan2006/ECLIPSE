/* calc/infer_stage3_chat/src/stage3_kernels.c
   eZ80 assembly kernels for the Stage 3 dense layers (TI-84 Plus CE only).

   s3_dot_u8u8(a, b, n32)
       Returns sum(a[i] * b[i]) for i < 32*n32, modulo 2^24, using the eZ80
       MLT instruction (8x8 -> 16 unsigned). The loop streams 64 pairs
       per full pass, with a 32-pair entry for odd block counts.

   s3_decode_group(packed16, out32, lut16)
       Expands 16 packed INT4 bytes (low nibble first) to 32 bytes through a
       16-entry table that must be 16-byte aligned, and returns the sum of the
       32 output bytes.

   Both kernels use IY, which TI-OS interrupt handlers rely on, so they run
   with interrupts disabled and restore the previous interrupt state. */

#include <stdint.h>

#ifdef __ez80__

#define S3_MAC \
    "ld d,(hl)\n" \
    "inc hl\n" \
    "ld a,(bc)\n" \
    "inc bc\n" \
    "ld e,a\n" \
    "mlt de\n" \
    "add ix,de\n"

#define S3_MAC8 \
    S3_MAC S3_MAC S3_MAC S3_MAC S3_MAC S3_MAC S3_MAC S3_MAC

/* Attention Q.K MAC: a_u8[k] * (b_i8[k] ^ 0x80), also accumulates sum_b_u in BC. */
#define S3_U8I8_MAC(k) \
    "ld a,(iy+" #k ")\n" \
    "xor a,0x80\n" \
    "ld d,a\n" \
    "ld e,(ix+" #k ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "add a,c\n" \
    "ld c,a\n" \
    "jr nc,.Ls3u8i8_" #k "\n" \
    "inc b\n" \
    ".Ls3u8i8_" #k ":\n"

#define S3_U8I8_MAC8(k0, k1, k2, k3, k4, k5, k6, k7) \
    S3_U8I8_MAC(k0) S3_U8I8_MAC(k1) S3_U8I8_MAC(k2) S3_U8I8_MAC(k3) \
    S3_U8I8_MAC(k4) S3_U8I8_MAC(k5) S3_U8I8_MAC(k6) S3_U8I8_MAC(k7)

/* lo/hi nibble of the byte in B -> table lookup -> store and add to HL */
#define S3_NIB(k) \
    "ld a,(iy+" #k ")\n" \
    "ld b,a\n" \
    "and a,15\n" \
    "or a,c\n" \
    "ld e,a\n" \
    "ld a,(de)\n" \
    "ld (ix+2*" #k "),a\n" \
    "add a,l\n" \
    "ld l,a\n" \
    "jr nc,.Ls3n_a" #k "\n" \
    "inc h\n" \
    ".Ls3n_a" #k ":\n" \
    "ld a,b\n" \
    "rrca\n" \
    "rrca\n" \
    "rrca\n" \
    "rrca\n" \
    "and a,15\n" \
    "or a,c\n" \
    "ld e,a\n" \
    "ld a,(de)\n" \
    "ld (ix+2*" #k "+1),a\n" \
    "add a,l\n" \
    "ld l,a\n" \
    "jr nc,.Ls3n_b" #k "\n" \
    "inc h\n" \
    ".Ls3n_b" #k ":\n"

/* Fused nibble decode + P, Q, R accumulation for 1 byte (2 weights). */
#define S3_DD_BYTE(k, a0, a1, a2, a3) \
    "ld a,(ix+" #k ")\n" \
    "xor a,c\n" \
    "and a,15\n" \
    "xor a,c\n" \
    "ld c,a\n" \
    "ld a,(bc)\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a0 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "exx\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a1 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "add a,c\n" \
    "ld c,a\n" \
    "jr nc,.Ls3dd_l" #k "\n" \
    "inc b\n" \
    ".Ls3dd_l" #k ":\n" \
    "exx\n" \
    "ld a,(ix+" #k ")\n" \
    "rrca\n" \
    "rrca\n" \
    "rrca\n" \
    "rrca\n" \
    "xor a,c\n" \
    "and a,15\n" \
    "xor a,c\n" \
    "ld c,a\n" \
    "ld a,(bc)\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a2 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "exx\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a3 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "add a,c\n" \
    "ld c,a\n" \
    "jr nc,.Ls3dd_h" #k "\n" \
    "inc b\n" \
    ".Ls3dd_h" #k ":\n" \
    "exx\n"

/* Same as S3_DD_BYTE but skips R (sum of weights) when R is cached. */
#define S3_DD_BYTE_NOR(k, a0, a1, a2, a3) \
    "ld a,(ix+" #k ")\n" \
    "and a,15\n" \
    "ld d,a\n" \
    "ld a,c\n" \
    "and a,0xF0\n" \
    "or a,d\n" \
    "ld c,a\n" \
    "ld a,(bc)\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a0 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "exx\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a1 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "exx\n" \
    "ld a,(ix+" #k ")\n" \
    "rrca\n" \
    "rrca\n" \
    "rrca\n" \
    "rrca\n" \
    "and a,15\n" \
    "ld d,a\n" \
    "ld a,c\n" \
    "and a,0xF0\n" \
    "or a,d\n" \
    "ld c,a\n" \
    "ld a,(bc)\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a2 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "exx\n" \
    "ld d,a\n" \
    "ld e,(iy+" #a3 ")\n" \
    "mlt de\n" \
    "add hl,de\n" \
    "exx\n"

__asm__(
    ".pushsection .text._s3_dot_u8u8,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _s3_dot_u8u8\n"
    "_s3_dot_u8u8:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"              /* ix+6: return address, ix+9: a, ix+12: b, ix+15: n32 */
    "ld a,i\n"                 /* P/V <- IFF2 */
    "push af\n"
    "di\n"
    "ld a,(ix+15)\n"
    "dec a\n"                  /* Map a zero block byte to 256 blocks. */
    "srl a\n"                  /* Carry set for an even block count. */
    "inc a\n"                  /* Round up to a count of 64-pair passes. */
    "ld iyl,a\n"
    "ld bc,(ix+12)\n"
    "ld hl,(ix+9)\n"
    "ld ix,0\n"
    "ld de,0\n"                /* clears DEU; MLT only writes D:E */
    "jp nc,.Ls3_dot_half\n"
    ".Ls3_dot_loop:\n"
    S3_MAC8 S3_MAC8 S3_MAC8 S3_MAC8
    ".Ls3_dot_half:\n"
    S3_MAC8 S3_MAC8 S3_MAC8 S3_MAC8
    "dec iyl\n"
    "jp nz,.Ls3_dot_loop\n"
    "lea hl,ix+0\n"
    "pop af\n"
    "jp po,.Ls3_dot_noei\n"
    "ei\n"
    ".Ls3_dot_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"

    ".pushsection .text._s3_decode_group,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _s3_decode_group\n"
    "_s3_decode_group:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"              /* ix+9: packed16, ix+12: out32, ix+15: lut16 */
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld de,(ix+15)\n"
    "ld c,e\n"                 /* table low byte (low nibble is 0) */
    "ld iy,(ix+9)\n"
    "ld ix,(ix+12)\n"
    "ld hl,0\n"
    S3_NIB(0) S3_NIB(1) S3_NIB(2) S3_NIB(3) S3_NIB(4) S3_NIB(5) S3_NIB(6) S3_NIB(7)
    S3_NIB(8) S3_NIB(9) S3_NIB(10) S3_NIB(11) S3_NIB(12) S3_NIB(13) S3_NIB(14) S3_NIB(15)
    "pop af\n"
    "jp po,.Ls3_dec_noei\n"
    "ei\n"
    ".Ls3_dec_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"

    /* 16-byte aligned scratch table for s3_decode_group */
    ".pushsection .bss._s3_lut16,\"aw\",@nobits\n"
    ".balign 16\n"
    ".globl _s3_lut16\n"
    "_s3_lut16:\n"
    ".skip 16\n"
    ".popsection\n"

    ".pushsection .text._s3_decode_dot_groups,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _s3_decode_dot_groups\n"
    "_s3_decode_dot_groups:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"              /* ix+9: nibbles, ix+12: steps, ix+15: xhl, ix+18: n32, ix+21: pqr_out */
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld hl,(ix+21)\n"
    "push hl\n"                /* [sp]: pqr_out */
    "ld hl,(ix+18)\n"
    "push hl\n"                /* [sp]: n32 */
    "ld hl,(ix+12)\n"
    "push hl\n"                /* [sp]: steps */
    "ld iy,(ix+15)\n"          /* iy = xhl */
    "ld ix,(ix+9)\n"           /* ix = nibbles */
    "exx\n"
    "ld hl,0\n"                /* Q = 0 */
    "ld de,0\n"                /* clear DEU' */
    "ld bc,0\n"                /* R = 0 */
    "exx\n"
    "ld hl,0\n"                /* P = 0 */
    "ld de,0\n"                /* clear DEU */
    ".Ls3dd_group:\n"
    "pop de\n"                 /* steps */
    "ld a,(de)\n"
    "inc de\n"
    "push de\n"
    "ld d,a\n"
    "ld e,16\n"
    "mlt de\n"
    "push hl\n"                /* save P */
    "ld hl,_s3_wu_table\n"
    "add hl,de\n"
    "push hl\n"
    "pop bc\n"                 /* BC = lut16 */
    "pop hl\n"                 /* restore P */
    "ld de,0\n"                /* clear DEU */
    S3_DD_BYTE(0, 0, 1, 2, 3)
    S3_DD_BYTE(1, 4, 5, 6, 7)
    S3_DD_BYTE(2, 8, 9, 10, 11)
    S3_DD_BYTE(3, 12, 13, 14, 15)
    S3_DD_BYTE(4, 16, 17, 18, 19)
    S3_DD_BYTE(5, 20, 21, 22, 23)
    S3_DD_BYTE(6, 24, 25, 26, 27)
    S3_DD_BYTE(7, 28, 29, 30, 31)
    S3_DD_BYTE(8, 32, 33, 34, 35)
    S3_DD_BYTE(9, 36, 37, 38, 39)
    S3_DD_BYTE(10, 40, 41, 42, 43)
    S3_DD_BYTE(11, 44, 45, 46, 47)
    S3_DD_BYTE(12, 48, 49, 50, 51)
    S3_DD_BYTE(13, 52, 53, 54, 55)
    S3_DD_BYTE(14, 56, 57, 58, 59)
    S3_DD_BYTE(15, 60, 61, 62, 63)
    "lea ix,ix+16\n"
    "lea iy,iy+64\n"
    "pop de\n"                 /* steps */
    "pop bc\n"                 /* n32 */
    "dec c\n"
    "jr z,.Ls3dd_done\n"
    "push bc\n"
    "push de\n"
    "jp .Ls3dd_group\n"
    ".Ls3dd_done:\n"
    "pop iy\n"                 /* pqr_out */
    "ld (iy+0),hl\n"           /* P */
    "exx\n"
    "ld (iy+3),hl\n"           /* Q */
    "ld (iy+6),bc\n"           /* R */
    "pop af\n"
    "jp po,.Ls3dd_noei\n"
    "ei\n"
    ".Ls3dd_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"

    ".pushsection .text._s3_dot_u8_i8_64,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _s3_dot_u8_i8_64\n"
    "_s3_dot_u8_i8_64:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"              /* ix+9: a_u8, ix+12: b_i8, ix+15: sum_b_out */
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld hl,(ix+15)\n"
    "push hl\n"                /* [sp]: sum_b_out */
    "ld iy,(ix+12)\n"          /* iy = b_i8 */
    "ld ix,(ix+9)\n"           /* ix = a_u8 */
    "ld hl,0\n"
    "ld de,0\n"
    "ld bc,0\n"
    "ld a,2\n"
    ".Ls3_u8i8_loop:\n"
    "push af\n"
    S3_U8I8_MAC8(0, 1, 2, 3, 4, 5, 6, 7)
    S3_U8I8_MAC8(8, 9, 10, 11, 12, 13, 14, 15)
    S3_U8I8_MAC8(16, 17, 18, 19, 20, 21, 22, 23)
    S3_U8I8_MAC8(24, 25, 26, 27, 28, 29, 30, 31)
    "lea ix,ix+32\n"
    "lea iy,iy+32\n"
    "pop af\n"
    "dec a\n"
    "jp nz,.Ls3_u8i8_loop\n"
    "pop iy\n"                 /* sum_b_out */
    "ld (iy+0),bc\n"
    "pop af\n"
    "jp po,.Ls3u8i8_noei\n"
    "ei\n"
    ".Ls3u8i8_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"

    ".pushsection .text._s3_decode_dot_groups_nor,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _s3_decode_dot_groups_nor\n"
    "_s3_decode_dot_groups_nor:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"              /* ix+9: nibbles, ix+12: steps, ix+15: xhl, ix+18: n32, ix+21: pq_out */
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld hl,(ix+21)\n"
    "push hl\n"                /* [sp]: pq_out */
    "ld hl,(ix+18)\n"
    "push hl\n"                /* [sp]: n32 */
    "ld hl,(ix+12)\n"
    "push hl\n"                /* [sp]: steps */
    "ld iy,(ix+15)\n"          /* iy = xhl */
    "ld ix,(ix+9)\n"           /* ix = nibbles */
    "exx\n"
    "ld hl,0\n"                /* Q = 0 */
    "ld de,0\n"                /* clear DEU' */
    "exx\n"
    "ld hl,0\n"                /* P = 0 */
    "ld de,0\n"                /* clear DEU */
    ".Ls3ddnr_group:\n"
    "pop de\n"                 /* steps */
    "ld a,(de)\n"
    "inc de\n"
    "push de\n"
    "ld d,a\n"
    "ld e,16\n"
    "mlt de\n"
    "push hl\n"                /* save P */
    "ld hl,_s3_wu_table\n"
    "add hl,de\n"
    "push hl\n"
    "pop bc\n"                 /* BC = lut16 */
    "pop hl\n"                 /* restore P */
    "ld de,0\n"                /* clear DEU */
    S3_DD_BYTE_NOR(0, 0, 1, 2, 3)
    S3_DD_BYTE_NOR(1, 4, 5, 6, 7)
    S3_DD_BYTE_NOR(2, 8, 9, 10, 11)
    S3_DD_BYTE_NOR(3, 12, 13, 14, 15)
    S3_DD_BYTE_NOR(4, 16, 17, 18, 19)
    S3_DD_BYTE_NOR(5, 20, 21, 22, 23)
    S3_DD_BYTE_NOR(6, 24, 25, 26, 27)
    S3_DD_BYTE_NOR(7, 28, 29, 30, 31)
    S3_DD_BYTE_NOR(8, 32, 33, 34, 35)
    S3_DD_BYTE_NOR(9, 36, 37, 38, 39)
    S3_DD_BYTE_NOR(10, 40, 41, 42, 43)
    S3_DD_BYTE_NOR(11, 44, 45, 46, 47)
    S3_DD_BYTE_NOR(12, 48, 49, 50, 51)
    S3_DD_BYTE_NOR(13, 52, 53, 54, 55)
    S3_DD_BYTE_NOR(14, 56, 57, 58, 59)
    S3_DD_BYTE_NOR(15, 60, 61, 62, 63)
    "lea ix,ix+16\n"
    "lea iy,iy+64\n"
    "pop de\n"                 /* steps */
    "pop bc\n"                 /* n32 */
    "dec c\n"
    "jr z,.Ls3ddnr_done\n"
    "push bc\n"
    "push de\n"
    "jp .Ls3ddnr_group\n"
    ".Ls3ddnr_done:\n"
    "pop iy\n"                 /* pq_out */
    "ld (iy+0),hl\n"           /* P */
    "exx\n"
    "ld (iy+3),hl\n"           /* Q */
    "pop af\n"
    "jp po,.Ls3ddnr_noei\n"
    "ei\n"
    ".Ls3ddnr_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n"

    ".pushsection .text._s3_sparse_dot_32,\"ax\",@progbits\n"
    ".assume adl=1\n"
    ".globl _s3_sparse_dot_32\n"
    "_s3_sparse_dot_32:\n"
    "push ix\n"
    "push iy\n"
    "ld ix,0\n"
    "add ix,sp\n"              /* ix+9: nib_ptr, ix+12: step_ptr, ix+15: sp */
    "ld a,i\n"
    "push af\n"
    "di\n"
    "ld hl,(ix+12)\n"
    "push hl\n"                /* [sp+3]: step_ptr */
    "ld hl,(ix+9)\n"
    "push hl\n"                /* [sp+0]: nib_ptr */
    "ld iy,0\n"
    "add iy,sp\n"              /* iy+0: nib_ptr, iy+3: step_ptr */
    "ld ix,(ix+15)\n"          /* ix = sp (Stage3SparsePrep) */
    "exx\n"
    "ld hl,0\n"                /* P = 0 */
    "exx\n"
    "ld de,0\n"                /* DEU = 0, D = 0 */
    "ld b,16\n"
    ".Ls3sp_loop:\n"
    "ld hl,(iy+0)\n"           /* nib_ptr */
    "ld e,(ix+0)\n"            /* byte_off[k] */
    "add hl,de\n"
    "ld a,(hl)\n"              /* byte */
    "bit 0,(ix+16)\n"          /* is_hi[k] */
    "jr z,.Ls3sp_lo\n"
    "rrca\n"
    "rrca\n"
    "rrca\n"
    "rrca\n"
    ".Ls3sp_lo:\n"
    "and a,15\n"
    "ld c,a\n"                 /* C = nib */
    "ld hl,(iy+3)\n"           /* step_ptr */
    "ld e,(ix+32)\n"           /* grp_off[k] */
    "add hl,de\n"
    "ld d,(hl)\n"              /* D = step */
    "ld e,16\n"
    "mlt de\n"                 /* DE = step * 16 */
    "ld hl,_s3_wu_table\n"
    "add hl,de\n"
    "ld d,0\n"
    "ld e,c\n"                 /* DE = nib */
    "add hl,de\n"
    "ld d,(hl)\n"              /* D = w_u */
    "ld e,(ix+48)\n"           /* E = h_u8[k] */
    "mlt de\n"                 /* DE = w_u * h_u8[k] */
    "push de\n"
    "exx\n"
    "pop de\n"
    "add hl,de\n"              /* P += DE */
    "exx\n"
    "ld d,0\n"                 /* restore D = 0 */
    "lea ix,ix+1\n"
    "djnz .Ls3sp_loop\n"
    "exx\n"                    /* HL = P */
    "pop de\n"                 /* discard nib_ptr */
    "pop de\n"                 /* discard step_ptr */
    "pop af\n"
    "jp po,.Ls3sp_noei\n"
    "ei\n"
    ".Ls3sp_noei:\n"
    "pop iy\n"
    "pop ix\n"
    "ret\n"
    ".popsection\n");

#endif
