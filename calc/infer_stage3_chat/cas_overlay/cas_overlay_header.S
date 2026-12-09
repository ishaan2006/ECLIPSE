; calc/infer_stage3_chat/cas_overlay/cas_overlay_header.S
; Image header read by the loader (layout: struct stage3_cas_overlay_header), and the entry trampoline that
; switches to the overlay's own stack in VRAM so deep CAS recursion never touches the program's 4 KB stack.
	.assume	adl=1

	.section	.header,"ax",@progbits
	.globl	_cas_overlay_header
_cas_overlay_header:
	.ascii	"ECLCAS01"
	d24	___image_len
	d24	___bss_low
	d24	___bss_len
	d24	_cas_overlay_entry

	.section	.text.cas_overlay_entry,"ax",@progbits
	.globl	_cas_overlay_entry
_cas_overlay_entry:
	pop	de			; return address
	pop	hl			; struct stage3_cas_overlay_call *
	push	hl
	push	de
	ld	(cas_overlay_saved_sp), sp
	ld	sp, ___overlay_stack_top
	push	hl
	call	_cas_overlay_main	; bool in a
	ld	sp, (cas_overlay_saved_sp)
	ret

	.section	.bss.cas_overlay_saved_sp,"aw",@nobits
cas_overlay_saved_sp:
	.skip	3
