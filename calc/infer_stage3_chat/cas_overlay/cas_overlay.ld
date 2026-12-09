/* calc/infer_stage3_chat/cas_overlay/cas_overlay.ld: the CAS image, linked to run from VRAM.
   Addresses must match src/stage3_cas_overlay.h. */
MEMORY
{
    vram : ORIGIN = 0xD40000, LENGTH = 0xD63280 - 8192 - 0xD40000
}

ENTRY(_cas_overlay_entry)

SECTIONS
{
    .header : { KEEP (*(.header)) } >vram
    .text : { *(.text .text.*) } >vram
    .rodata : { *(.rodata .rodata.*) } >vram
    .data : { *(.data .data.*) } >vram
    ___image_len = . - 0xD40000;
    ___bss_low = .;
    .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) } >vram
    ___bss_len = . - ___bss_low;
    ___overlay_stack_top = 0xD63280;
}
